"""Autoregressive pretraining loop.

Design notes that matter more than the code:

* Loss is next-token cross entropy with ``ignore_index`` support, so the same
  loop trains instruction data with masked prompts.
* The learning rate for step *n* is a pure function of *n*. That is what makes
  resuming exact: no hidden scheduler state can drift.
* Every step boundary is a safe interruption point. SIGINT/SIGTERM and the
  control file take the same path: finish the step, checkpoint, exit cleanly.
* Out-of-memory is treated as a configuration event, not a crash: the micro
  batch halves and the step retries.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import signal
import threading
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import psutil
import torch

from graile.architecture.transformer import GraileLM
from graile.core.config import ModelConfig, TrainConfig, human_count
from graile.core.logging import get_logger
from graile.training.checkpoint import default_run_dir, load_checkpoint, save_checkpoint
from graile.training.control import ControlChannel
from graile.training.metrics import MetricsLogger, perplexity
from graile.training.optimizer import build_optimizer, grad_norm, set_lr
from graile.training.scheduler import CosineScheduler

log = get_logger(__name__)


class BatchSource(Protocol):
    """Anything that can supply (inputs, targets) batches plus its own state."""

    def sample_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]: ...

    def fixed_batches(
        self, batch_size: int, n_batches: int
    ) -> list[tuple[torch.Tensor, torch.Tensor]]: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: dict[str, Any]) -> None: ...


# --------------------------------------------------------------------------
# environment
# --------------------------------------------------------------------------
def resolve_device(spec: str = "auto") -> torch.device:
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if spec == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch cannot see a CUDA device")
        return torch.device("cuda")
    if spec == "mps":
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError("MPS was requested but is not available")
        return torch.device("mps")
    if spec == "cpu":
        return torch.device("cpu")
    raise ValueError(f"unknown device {spec!r}")


def choose_precision(requested: str, device: torch.device) -> str:
    """Resolve ``auto`` into a precision this device can actually run."""
    if requested == "auto":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return "bf16"
        if device.type == "mps":
            return "fp16"
        # CPU bf16 autocast exists, but without a measured win fp32 is the
        # honest default for a machine we have not benchmarked in this run.
        return "fp32"
    if requested in ("bf16", "fp16"):
        if device.type == "cpu":
            if requested == "fp16":
                raise ValueError("fp16 autocast is not supported on CPU; use bf16 or fp32")
            return requested
        if device.type == "cuda" and requested == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("this GPU does not support bf16")
        return requested
    return "fp32"


def _make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # pragma: no cover - older torch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _python_state() -> list[int] | None:
    state = random.getstate()
    return [int(state[0]), *[int(v) for v in state[1]]]


def _set_python_state(state: list[int] | None) -> None:
    if not state:
        return
    try:
        version = int(state[0])
        random.setstate((version, tuple(int(v) for v in state[1:]), None))
    except (ValueError, TypeError):  # pragma: no cover - corrupted state
        log.warning("could not restore python RNG state")


def _numpy_state() -> dict[str, Any] | None:
    try:
        state = np.random.get_state()
    except Exception:  # pragma: no cover
        return None
    return {
        "kind": str(state[0]),
        "keys": np.asarray(state[1]).astype(np.uint32).tolist(),
        "pos": int(state[2]),
        "has_gauss": int(state[3]),
        "cached_gaussian": float(state[4]),
    }


def _set_numpy_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    try:
        np.random.set_state(
            (
                state.get("kind", "MT19937"),
                np.asarray(state["keys"], dtype=np.uint32),
                int(state["pos"]),
                int(state["has_gauss"]),
                float(state["cached_gaussian"]),
            )
        )
    except (KeyError, ValueError, TypeError):  # pragma: no cover
        log.warning("could not restore numpy RNG state")


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception as exc:  # pragma: no cover - backend dependent
            log.warning("could not enable deterministic algorithms: %s", exc)


def env_thread_limit() -> None:
    """Respect GRAILE_THREADS / OMP_NUM_THREADS if the user set one."""
    for name in ("GRAILE_THREADS", "OMP_NUM_THREADS"):
        value = os.environ.get(name, "").strip()
        if value.isdigit() and int(value) > 0:
            torch.set_num_threads(int(value))
            return


def _fmt_eta(seconds: float | None) -> str:
    if seconds is None or not np.isfinite(seconds) or seconds < 0:
        return "unknown"
    seconds = int(seconds)
    days, rest = divmod(seconds, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    if days:
        return f"{days}d{hours:02d}h"
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


# --------------------------------------------------------------------------
# trainer
# --------------------------------------------------------------------------
class Trainer:
    """One training run: model + optimiser + data + checkpoints + reporting."""

    def __init__(
        self,
        model: GraileLM,
        model_config: ModelConfig,
        train_config: TrainConfig,
        train_source: BatchSource,
        val_source: BatchSource | None = None,
        tokenizer_info: dict[str, Any] | None = None,
        dataset_info: dict[str, Any] | None = None,
        run_dir: str | Path | None = None,
        device: str = "auto",
        resume_from: str | Path | None = None,
    ) -> None:
        if train_config.seq_len > model_config.max_seq_len:
            raise ValueError(
                f"train seq_len {train_config.seq_len} exceeds model "
                f"max_seq_len {model_config.max_seq_len}"
            )
        self.model = model
        self.model_config = model_config
        self.train_config = train_config
        self.train_source = train_source
        self.val_source = val_source
        self.tokenizer_info = tokenizer_info or {}
        self.dataset_info = dataset_info or {}

        self.device = resolve_device(device)
        self.model.to(self.device)
        self.precision = choose_precision(train_config.precision, self.device)
        self.scaler = _make_grad_scaler(self.precision == "fp16" and self.device.type == "cuda")

        self.optimizer = build_optimizer(self.model, train_config)
        self.scheduler = CosineScheduler(
            base_lr=train_config.lr,
            warmup_steps=train_config.warmup_steps,
            max_steps=train_config.max_steps,
            min_lr_ratio=train_config.min_lr_ratio,
        )
        self.micro_batch_size = train_config.micro_batch_size
        self.eval_batch_size = max(1, min(train_config.micro_batch_size, 8))

        self.run_dir = (
            Path(run_dir)
            if run_dir
            else default_run_dir(train_config.run_name, train_config.out_dir)
        )
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.control = ControlChannel(self.run_dir.name)

        self.step = 0
        self.tokens_seen = 0
        self.best_val_loss: float | None = None
        self.last_val_loss: float | None = None
        self.bad_evals = 0
        self.last_loss: float | None = None
        self.nonfinite_steps = 0
        self._interrupted = False
        self._old_handlers: dict[int, Any] = {}

        if train_config.num_threads:
            torch.set_num_threads(int(train_config.num_threads))

        seed_everything(train_config.seed, train_config.deterministic)
        if train_config.activation_checkpointing:
            self.model.gradient_checkpointing_enable()
        if resume_from:
            self.load(resume_from)
        self._write_run_meta()

    # -- setup --------------------------------------------------------------
    @contextlib.contextmanager
    def _autocast(self):
        if self.precision in ("bf16", "fp16"):
            dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
            with torch.autocast(device_type=self.device.type, dtype=dtype):
                yield
        else:
            yield

    def _write_run_meta(self) -> None:
        meta = {
            "run": self.run_dir.name,
            "model_config": self.model_config.to_dict(),
            "train_config": self.train_config.to_dict(),
            "tokenizer": self.tokenizer_info,
            "dataset": self.dataset_info,
            "device": str(self.device),
            "precision": self.precision,
            "parameters": self.model_config.num_params().to_dict(),
            "created_at": time.time(),
        }
        path = self.run_dir / "run.json"
        if not path.exists():
            path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def _install_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return

        def handler(signum: int, frame: Any) -> None:  # noqa: ARG001
            log.warning("received signal %s: finishing the current step", signum)
            self._interrupted = True

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                self._old_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, handler)
            except (ValueError, OSError):  # pragma: no cover - not main thread
                pass

    def _restore_signal_handlers(self) -> None:
        for sig, previous in self._old_handlers.items():
            try:
                signal.signal(sig, previous)
            except (ValueError, OSError):  # pragma: no cover
                pass
        self._old_handlers.clear()

    # -- control ------------------------------------------------------------
    def _poll_control(self) -> str | None:
        payload = self.control.poll()
        if payload:
            action = payload.get("action")
            if action in ("pause", "stop"):
                self.control.clear()
                log.info("control request: %s", action)
                return action
        if self._interrupted:
            return "pause"
        return None

    # -- single step --------------------------------------------------------
    def _train_step(self) -> tuple[float, float] | None:
        cfg = self.train_config
        attempts = 0
        while True:
            try:
                self.optimizer.zero_grad(set_to_none=True)
                accumulated = 0.0
                for _ in range(cfg.grad_accum):
                    x, y = self.train_source.sample_batch(self.micro_batch_size)
                    x = x.to(self.device, non_blocking=True)
                    y = y.to(self.device, non_blocking=True)
                    with self._autocast():
                        _, loss = self.model(x, targets=y)
                    if loss is None:
                        raise RuntimeError("model returned no loss")
                    if not torch.isfinite(loss):
                        self.nonfinite_steps += 1
                        self.optimizer.zero_grad(set_to_none=True)
                        log.warning(
                            "non-finite loss at step %d (%d consecutive)",
                            self.step,
                            self.nonfinite_steps,
                        )
                        if self.nonfinite_steps >= 5:
                            return None
                        return float("nan"), 0.0
                    accumulated += float(loss.detach())
                    self.scaler.scale(loss / cfg.grad_accum).backward()

                if cfg.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    gnorm = float(
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                    )
                else:
                    gnorm = grad_norm(self.model)

                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.nonfinite_steps = 0
                return accumulated / cfg.grad_accum, gnorm
            except RuntimeError as exc:
                message = str(exc).lower()
                if "out of memory" not in message or attempts >= 3:
                    raise
                attempts += 1
                self.micro_batch_size = max(1, self.micro_batch_size // 2)
                self.optimizer.zero_grad(set_to_none=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                log.warning(
                    "out of memory: micro batch reduced to %d and the step retried",
                    self.micro_batch_size,
                )

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        if self.val_source is None:
            return {}
        was_training = self.model.training
        self.model.eval()
        losses: list[float] = []
        try:
            batches = self.val_source.fixed_batches(
                self.eval_batch_size, self.train_config.eval_batches
            )
            for x, y in batches:
                x = x.to(self.device)
                y = y.to(self.device)
                with self._autocast():
                    _, loss = self.model(x, targets=y)
                if loss is not None and torch.isfinite(loss):
                    losses.append(float(loss))
        finally:
            if was_training:
                self.model.train()
        if not losses:
            return {}
        mean = sum(losses) / len(losses)
        self.last_val_loss = mean
        return {
            "val_loss": mean,
            "val_perplexity": perplexity(mean),
            "val_batches": len(losses),
        }

    # -- checkpoints --------------------------------------------------------
    def _checkpoint_payload(self) -> dict[str, Any]:
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        return {
            "format": "graile-checkpoint",
            "version": 1,
            "model_config": self.model_config.to_dict(),
            "train_config": self.train_config.to_dict(),
            "model_state": {k: v.detach().to("cpu") for k, v in self.model.state_dict().items()},
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "best_val_loss": self.best_val_loss,
            "val_loss": self.last_val_loss,
            "last_loss": self.last_loss,
            "micro_batch_size": self.micro_batch_size,
            "tokenizer": self.tokenizer_info,
            "dataset": self.dataset_info,
            "dataset_state": {
                "train": self.train_source.state_dict(),
                "val": self.val_source.state_dict() if self.val_source else {},
            },
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": cuda_state,
                "python": _python_state(),
                "numpy": _numpy_state(),
            },
            "created_at": time.time(),
        }

    def save(self, tag: str | None = None, is_best: bool = False):
        payload = self._checkpoint_payload()
        info = save_checkpoint(
            self.run_dir,
            payload,
            tag=tag,
            keep_last_n=self.train_config.keep_last_n,
            is_best=is_best,
        )
        log.info("saved checkpoint %s (step %d, %.1f MB)", info.name, info.step, info.size_mb)
        return info

    def load(self, path: str | Path) -> None:
        payload = load_checkpoint(path)
        cfg = ModelConfig.from_dict(payload["model_config"], strict=False)
        if cfg.fingerprint() != self.model_config.fingerprint():
            raise ValueError(
                "checkpoint architecture does not match the model being trained: "
                f"{cfg.fingerprint()} != {self.model_config.fingerprint()}"
            )
        self.model.load_state_dict(payload["model_state"])
        previous_dataset = payload.get("dataset") or {}
        previous_stage = previous_dataset.get("kind", "pretrain")
        current_stage = self.dataset_info.get("kind", previous_stage)
        stage_changed = current_stage != previous_stage
        same_run = self.run_dir.resolve() == Path(path).resolve().parent
        continue_run = same_run and not stage_changed
        if continue_run:
            self.optimizer.load_state_dict(payload["optimizer"])
        if continue_run and payload.get("scheduler"):
            self.scheduler.load_state_dict(payload["scheduler"])
            self.scheduler.base_lr = self.train_config.lr
            self.scheduler.warmup_steps = self.train_config.warmup_steps
            self.scheduler.max_steps = self.train_config.max_steps
            self.scheduler.min_lr = self.train_config.lr * self.train_config.min_lr_ratio
        self.step = int(payload["step"])
        if not continue_run or not payload.get("scheduler"):
            self.scheduler.start_step = self.step
            self.scheduler.step_index = self.step
        if continue_run and payload.get("scaler") and self.scaler.is_enabled():
            self.scaler.load_state_dict(payload["scaler"])
        self.tokens_seen = int(payload["tokens_seen"])
        self.best_val_loss = payload.get("best_val_loss") if continue_run else None
        self.last_val_loss = (
            payload.get("val_loss", self.best_val_loss) if continue_run else None
        )
        if not continue_run:
            self.last_loss = None
        if continue_run:
            self.micro_batch_size = int(payload.get("micro_batch_size", self.micro_batch_size))

        if continue_run:
            rng = payload.get("rng") or {}
            if rng.get("torch") is not None:
                torch.set_rng_state(rng["torch"])
            if rng.get("cuda") and torch.cuda.is_available():
                try:
                    torch.cuda.set_rng_state_all(rng["cuda"])
                except (RuntimeError, ValueError):  # pragma: no cover - different GPU count
                    log.warning("could not restore CUDA RNG state on this device")
            _set_python_state(rng.get("python"))
            _set_numpy_state(rng.get("numpy"))

            dataset_state = payload.get("dataset_state") or {}
            if dataset_state.get("train"):
                self.train_source.load_state_dict(dataset_state["train"])
            if self.val_source and dataset_state.get("val"):
                self.val_source.load_state_dict(dataset_state["val"])
        log.info(
            "%s %s at step %d (%.2fM tokens seen)",
            "resumed" if continue_run else "initialized from",
            Path(path).name,
            self.step,
            self.tokens_seen / 1e6,
        )

    # -- main loop ----------------------------------------------------------
    def train(self) -> dict[str, Any]:
        cfg = self.train_config
        self._install_signal_handlers()
        metrics = MetricsLogger(self.run_dir / "metrics.jsonl")
        start_step = self.step
        start_tokens = self.tokens_seen
        started = time.time()
        last_log_time = started
        last_log_tokens = self.tokens_seen
        status = "completed"
        reason = "max_steps"
        checkpoint_name: str | None = None
        checkpoint_step: int | None = None
        log.info(
            "training %s: step %d/%d, %s tokens/step, %s on %s",
            self.run_dir.name,
            self.step,
            cfg.max_steps,
            human_count(cfg.tokens_per_step),
            self.precision,
            self.device,
        )
        self.model.train()
        try:
            while self.step < cfg.max_steps:
                action = self._poll_control()
                if action == "stop":
                    status, reason = "stopped", "control:stop"
                    break
                if action == "pause":
                    status, reason = "paused", "control:pause"
                    break

                lr = self.scheduler.lr_at(self.step)
                set_lr(self.optimizer, lr)
                outcome = self._train_step()
                if outcome is None:
                    status, reason = "aborted", "non-finite loss"
                    break
                loss, gnorm = outcome
                self.last_loss = loss
                self.tokens_seen += self.micro_batch_size * cfg.grad_accum * cfg.seq_len
                self.step += 1
                self.scheduler.step_index = self.step

                now = time.time()
                if self.step == 1 or self.step % cfg.log_interval == 0:
                    window_seconds = max(1e-6, now - last_log_time)
                    window_tokens = self.tokens_seen - last_log_tokens
                    tokens_per_second = window_tokens / window_seconds
                    remaining_tokens = max(0, cfg.max_steps - self.step) * cfg.tokens_per_step
                    eta = remaining_tokens / tokens_per_second if tokens_per_second > 0 else None
                    record = {
                        "event": "step",
                        "step": self.step,
                        "loss": loss,
                        "lr": lr,
                        "grad_norm": gnorm,
                        "tokens_seen": self.tokens_seen,
                        "tokens_per_second": tokens_per_second,
                        "elapsed_s": now - started,
                        "eta_s": eta,
                        "cpu_percent": psutil.cpu_percent(interval=None),
                        "ram_gb": psutil.Process().memory_info().rss / 1e9,
                        "micro_batch": self.micro_batch_size,
                    }
                    if torch.cuda.is_available():
                        record["gpu_allocated_gb"] = torch.cuda.memory_allocated() / 1e9
                        record["gpu_reserved_gb"] = torch.cuda.memory_reserved() / 1e9
                    metrics.log(record)
                    log.info(
                        "step %d/%d loss %.4f ppl %.2f lr %.2e | %.0f tok/s | eta %s",
                        self.step,
                        cfg.max_steps,
                        loss,
                        perplexity(loss),
                        lr,
                        tokens_per_second,
                        _fmt_eta(eta),
                    )
                    last_log_time, last_log_tokens = now, self.tokens_seen

                is_best = False
                if self.val_source and cfg.eval_interval and self.step % cfg.eval_interval == 0:
                    evaluation = self.evaluate()
                    if evaluation:
                        metrics.log({"event": "eval", "step": self.step, **evaluation})
                        val_loss = evaluation["val_loss"]
                        if self.best_val_loss is None or val_loss < self.best_val_loss:
                            self.best_val_loss = val_loss
                            self.bad_evals = 0
                            is_best = True
                            log.info(
                                "step %d: new best val loss %.4f (ppl %.2f)",
                                self.step,
                                val_loss,
                                evaluation["val_perplexity"],
                            )
                            checkpoint_name = self.save(is_best=True).name
                            checkpoint_step = self.step
                        else:
                            self.bad_evals += 1
                            log.info(
                                "step %d: val loss %.4f (best %.4f)",
                                self.step,
                                val_loss,
                                self.best_val_loss,
                            )
                            patience = cfg.early_stop_patience
                            if patience and self.bad_evals >= patience:
                                status, reason = "early_stopped", "patience"
                                break

                if cfg.save_interval and self.step % cfg.save_interval == 0 and not is_best:
                    checkpoint_name = self.save().name
                    checkpoint_step = self.step
        finally:
            self._restore_signal_handlers()
            if status in ("stopped", "paused", "aborted", "early_stopped"):
                checkpoint_name = self.save(tag=status).name
                checkpoint_step = self.step
            elif checkpoint_step != self.step:
                checkpoint_name = self.save(tag="final").name
                checkpoint_step = self.step
            metrics.close()

        duration = time.time() - started
        tokens_this_session = self.tokens_seen - start_tokens
        summary = {
            "run": self.run_dir.name,
            "status": status,
            "reason": reason,
            "steps": self.step,
            "steps_this_session": self.step - start_step,
            "tokens_seen": self.tokens_seen,
            "tokens_this_session": tokens_this_session,
            "duration_s": duration,
            "tokens_per_second": tokens_this_session / duration if duration > 0 else None,
            "final_loss": self.last_loss,
            "best_val_loss": self.best_val_loss,
            "checkpoint": checkpoint_name,
            "run_dir": str(self.run_dir),
        }
        (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log.info(
            "training %s after %d steps in %.1fs (%s tokens total)",
            status,
            self.step,
            duration,
            human_count(self.tokens_seen),
        )
        return summary


def train_pretrain(
    model_config: ModelConfig,
    train_config: TrainConfig,
    train_source: BatchSource,
    val_source: BatchSource | None,
    tokenizer_info: dict[str, Any] | None = None,
    dataset_info: dict[str, Any] | None = None,
    run_dir: str | Path | None = None,
    device: str = "auto",
    resume_from: str | Path | None = None,
) -> dict[str, Any]:
    """Create a model from scratch (or resume one) and run the training loop."""
    model = GraileLM(model_config)
    trainer = Trainer(
        model=model,
        model_config=model_config,
        train_config=train_config,
        train_source=train_source,
        val_source=val_source,
        tokenizer_info=tokenizer_info,
        dataset_info=dataset_info,
        run_dir=run_dir,
        device=device,
        resume_from=resume_from,
    )
    return trainer.train()


def resume_training(
    checkpoint_path: str | Path,
    train_source: BatchSource,
    val_source: BatchSource | None,
    max_steps: int | None = None,
    device: str = "auto",
    tokenizer_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Continue a run inside its own run directory."""
    path = Path(checkpoint_path)
    payload = load_checkpoint(path)
    model_config = ModelConfig.from_dict(payload["model_config"], strict=False)
    train_config = TrainConfig.from_dict(payload["train_config"], strict=False)
    if max_steps is not None:
        train_config.max_steps = int(max_steps)
    if train_config.max_steps <= int(payload["step"]):
        raise ValueError(
            f"checkpoint is at step {payload['step']}; max_steps must be larger to resume"
        )
    return train_pretrain(
        model_config=model_config,
        train_config=train_config,
        train_source=train_source,
        val_source=val_source,
        tokenizer_info=tokenizer_info or payload.get("tokenizer") or {},
        dataset_info=payload.get("dataset") or {},
        run_dir=path.parent,
        device=device,
        resume_from=path,
    )
