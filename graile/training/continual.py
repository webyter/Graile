"""Continuous training: replay mixing, candidate evaluation, promotion gate.

Continuing a model on new data risks two things at once: catastrophic forgetting
of what it already knew, and silently shipping a worse model. This module
addresses both:

* **Experience replay** mixes a configurable fraction of older data into every
  batch, so the weights keep seeing the distribution they were trained on.
* **A promotion gate** evaluates the candidate and the deployed model on the
  same held-out batches and refuses to promote on a regression.

New data is never adopted automatically: ``graile train continual`` produces a
candidate, and an explicit decision (or ``--auto-promote``) is what moves the
inference pointer.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from graile.core.config import ModelConfig, TrainConfig
from graile.core.logging import get_logger
from graile.training.checkpoint import (
    build_model_from_payload,
    load_checkpoint,
    set_active,
)
from graile.training.metrics import perplexity
from graile.training.pretrain import BatchSource, Trainer, resolve_device

log = get_logger(__name__)


class MixedBatchSource:
    """Draws each batch from a primary source plus a replay source."""

    def __init__(
        self,
        primary: BatchSource,
        replay: BatchSource,
        replay_fraction: float = 0.1,
        seed: int = 0,
    ) -> None:
        if not 0.0 <= replay_fraction < 1.0:
            raise ValueError("replay_fraction must be in [0, 1)")
        self.primary = primary
        self.replay = replay
        self.replay_fraction = float(replay_fraction)
        self.rng = np.random.default_rng(seed)

    def sample_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        n_replay = int(self.rng.binomial(int(batch_size), self.replay_fraction))
        n_primary = int(batch_size) - n_replay
        parts: list[tuple[torch.Tensor, torch.Tensor]] = []
        if n_primary > 0:
            parts.append(self.primary.sample_batch(n_primary))
        if n_replay > 0:
            parts.append(self.replay.sample_batch(n_replay))
        if len(parts) == 1:
            return parts[0]
        x = torch.cat([p[0] for p in parts], dim=0)
        y = torch.cat([p[1] for p in parts], dim=0)
        return x, y

    def fixed_batches(
        self, batch_size: int, n_batches: int
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return self.primary.fixed_batches(batch_size, n_batches)

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": "mixed",
            "rng": self.rng.bit_generator.state,
            "replay_fraction": self.replay_fraction,
            "primary": self.primary.state_dict(),
            "replay": self.replay.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not state:
            return
        if state.get("kind") != "mixed":
            raise ValueError("checkpoint was written for a different batch source")
        rng_state = state.get("rng")
        if rng_state:
            self.rng.bit_generator.state = rng_state
        if state.get("primary"):
            self.primary.load_state_dict(state["primary"])
        if state.get("replay"):
            self.replay.load_state_dict(state["replay"])


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: str | Path,
    val_source: BatchSource,
    batch_size: int = 8,
    n_batches: int = 20,
    device: str = "auto",
) -> dict[str, Any]:
    """Held-out loss of one checkpoint, on exactly the same batches every time."""
    payload = load_checkpoint(checkpoint_path)
    model = build_model_from_payload(payload)
    target_device = resolve_device(device)
    model.to(target_device).eval()
    losses: list[float] = []
    for x, y in val_source.fixed_batches(batch_size, n_batches):
        _, loss = model(x.to(target_device), targets=y.to(target_device))
        if loss is not None:
            losses.append(float(loss))
    if not losses:
        raise RuntimeError("no validation batches produced a loss")
    mean = sum(losses) / len(losses)
    return {
        "checkpoint": str(checkpoint_path),
        "step": int(payload.get("step", 0)),
        "val_loss": mean,
        "val_perplexity": perplexity(mean),
        "batches": len(losses),
    }


def compare_models(
    candidate: dict[str, Any], deployed: dict[str, Any], max_regression: float = 0.02
) -> dict[str, Any]:
    """Decide whether the candidate may replace the deployed model."""
    if not deployed.get("val_loss"):
        return {
            "accepted": True,
            "relative_change": None,
            "reason": "no deployed baseline to compare against",
            "max_regression": max_regression,
        }
    relative = (candidate["val_loss"] - deployed["val_loss"]) / deployed["val_loss"]
    accepted = relative <= max_regression
    return {
        "accepted": accepted,
        "relative_change": relative,
        "max_regression": max_regression,
        "reason": (
            "candidate is at least as good within tolerance"
            if accepted
            else f"candidate regressed by {relative:.2%} (limit {max_regression:.0%})"
        ),
    }


def train_continual(
    checkpoint_path: str | Path,
    new_source: BatchSource,
    replay_source: BatchSource,
    val_source: BatchSource,
    steps: int,
    lr: float | None = None,
    replay_fraction: float = 0.1,
    run_dir: str | Path | None = None,
    device: str = "auto",
    max_regression: float = 0.02,
    auto_promote: bool = False,
) -> dict[str, Any]:
    """Continue training from a checkpoint and gate the result."""
    from graile.training.checkpoint import default_run_dir

    path = Path(checkpoint_path)
    payload = load_checkpoint(path)
    model_config = ModelConfig.from_dict(payload["model_config"], strict=False)
    previous = TrainConfig.from_dict(payload["train_config"], strict=False)
    start_step = int(payload.get("step", 0))

    continual = TrainConfig.from_dict(previous.to_dict(), strict=False)
    continual.max_steps = start_step + int(steps)
    continual.lr = float(lr if lr is not None else previous.lr * 0.5)
    continual.warmup_steps = min(previous.warmup_steps, max(0, int(steps) // 10))
    continual.run_name = f"continual-{path.parent.name}"

    target_dir = (
        Path(run_dir) if run_dir else default_run_dir(continual.run_name, previous.out_dir)
    )
    mixed = MixedBatchSource(new_source, replay_source, replay_fraction, seed=continual.seed)

    from graile.architecture.transformer import GraileLM

    streaming_paths = (
        {
            key: str(source.path)
            for key, source in (
                ("train_path", new_source),
                ("val_path", val_source),
                ("replay_path", replay_source),
            )
            if source is not None and getattr(source, "path", None) is not None
        }
        if getattr(new_source, "name", None) is not None
        else {}
    )
    dataset_info = {
        "kind": "continual",
        "replay_fraction": replay_fraction,
        "name": getattr(new_source, "name", None),
        **({"streaming": streaming_paths} if streaming_paths else {}),
    }

    trainer = Trainer(
        model=GraileLM(model_config),
        model_config=model_config,
        train_config=continual,
        train_source=mixed,
        val_source=val_source,
        tokenizer_info=payload.get("tokenizer") or {},
        dataset_info=dataset_info,
        run_dir=target_dir,
        device=device,
        resume_from=path,
    )
    summary = trainer.train()

    candidate_path = target_dir / f"{summary['checkpoint']}.pt" if summary.get("checkpoint") else None
    if candidate_path is None or not candidate_path.exists():
        from graile.training.checkpoint import latest_checkpoint

        candidate_path = latest_checkpoint(target_dir)
    result: dict[str, Any] = {"summary": summary, "candidate": str(candidate_path)}
    if candidate_path is None:
        result["decision"] = {"accepted": False, "reason": "no candidate checkpoint produced"}
        return result

    candidate = evaluate_checkpoint(candidate_path, val_source, device=device)
    deployed_path = path
    deployed = evaluate_checkpoint(deployed_path, val_source, device=device)
    decision = compare_models(candidate, deployed, max_regression=max_regression)
    decision["candidate_metrics"] = candidate
    decision["deployed_metrics"] = deployed
    result["decision"] = decision

    if decision["accepted"] and auto_promote:
        set_active(target_dir, candidate_path.stem)
        decision["promoted"] = True
        decision["promoted_at"] = time.time()
        pointer = target_dir / "promotion.json"
        pointer.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        log.info("promoted %s as the active model", candidate_path.name)
    else:
        decision["promoted"] = False
        log.info(
            "candidate not promoted automatically (%s); activate it with "
            "`graile model activate` if you accept the result",
            decision.get("reason"),
        )
    return result


def recommended_replay_fraction(old_documents: int, new_documents: int) -> float:
    """Replay more when the new data is small relative to what came before."""
    if new_documents <= 0:
        return 0.0
    if old_documents <= 0:
        return 0.0
    ratio = old_documents / max(1, old_documents + new_documents)
    return float(min(0.5, max(0.05, 0.5 * ratio)))
