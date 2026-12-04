"""Training: the model must actually learn, and the loop must be interruptible."""

from __future__ import annotations

import json

import pytest
import torch

from graile.architecture.transformer import GraileLM
from graile.core.config import TrainConfig
from graile.core.presets import get_preset
from graile.training.checkpoint import latest_checkpoint
from graile.training.control import ControlChannel
from graile.training.metrics import load_metrics, perplexity, summarize
from graile.training.optimizer import build_optimizer, decay_parameter_names
from graile.training.pretrain import Trainer
from graile.training.scheduler import CosineScheduler


def _config(**overrides) -> TrainConfig:
    defaults = dict(
        seq_len=32,
        micro_batch_size=4,
        grad_accum=1,
        max_steps=20,
        lr=3e-3,
        warmup_steps=2,
        eval_interval=10,
        eval_batches=2,
        save_interval=10,
        log_interval=5,
        keep_last_n=2,
        seed=7,
    )
    defaults.update(overrides)
    # Short CI runs must still satisfy the scheduler's invariants.
    defaults["warmup_steps"] = min(int(defaults["warmup_steps"]), int(defaults["max_steps"]) - 1)
    return TrainConfig(**defaults)


def _trainer(tiny_config, token_shard, run_dir, **overrides) -> Trainer:
    resume_from = overrides.pop("resume_from", None)
    return Trainer(
        model=GraileLM(tiny_config),
        model_config=tiny_config,
        train_config=_config(**overrides),
        train_source=token_shard["train"],
        val_source=token_shard["val"],
        run_dir=run_dir,
        device="cpu",
        resume_from=resume_from,
    )


def test_scheduler_shape():
    scheduler = CosineScheduler(base_lr=1.0, warmup_steps=4, max_steps=20, min_lr_ratio=0.1)
    assert scheduler.lr_at(0) == pytest.approx(0.25)
    assert scheduler.lr_at(3) == pytest.approx(1.0)
    assert scheduler.lr_at(20) == pytest.approx(0.1, abs=1e-6)
    values = [scheduler.lr_at(step) for step in range(21)]
    assert values[4] >= values[10] >= values[20]
    with pytest.raises(ValueError):
        CosineScheduler(base_lr=1.0, warmup_steps=20, max_steps=10)


def test_optimizer_groups():
    config = TrainConfig()
    model = GraileLM(get_preset("mini-s"))
    optimizer = build_optimizer(model, config)
    decay_names, no_decay_names = decay_parameter_names(model)
    assert decay_names and no_decay_names
    assert any("norm" in name for name in no_decay_names)
    assert all("tok_emb" not in name for name in decay_names)
    families = {group["name"]: group for group in optimizer.param_groups}
    assert families["no_decay"]["weight_decay"] == 0.0
    assert families["decay"]["weight_decay"] == config.weight_decay


def test_training_reduces_loss(tiny_config, token_shard, tmp_path):
    trainer = _trainer(tiny_config, token_shard, tmp_path / "run", max_steps=40, eval_interval=40)
    summary = trainer.train()
    records = load_metrics(tmp_path / "run" / "metrics.jsonl")
    losses = [record["loss"] for record in records if record.get("event") == "step"]
    assert losses[0] > losses[-1], f"loss did not decrease: {losses[0]:.3f} -> {losses[-1]:.3f}"
    assert summary["steps"] == 40
    assert summary["tokens_seen"] == 40 * 4 * 32
    assert (tmp_path / "run" / "summary.json").exists()
    evaluated = [record for record in records if record.get("event") == "eval"]
    assert evaluated and evaluated[-1]["val_loss"] > 0
    assert perplexity(evaluated[-1]["val_loss"]) > 1.0


def test_pause_request_stops_at_step_boundary(tiny_config, token_shard, tmp_path):
    channel = ControlChannel("run")
    channel.request("pause", note="test")
    trainer = _trainer(tiny_config, token_shard, tmp_path / "run", max_steps=50)
    summary = trainer.train()
    assert summary["status"] == "paused"
    assert summary["steps"] == 0
    assert list((tmp_path / "run").glob("*.pt")), "pausing must always write a checkpoint"
    assert not channel.path.exists(), "a consumed control request is cleared"


def test_resume_restores_progress(tiny_config, token_shard, tmp_path):
    run_dir = tmp_path / "run"
    first = _trainer(tiny_config, token_shard, run_dir, max_steps=6, eval_interval=6)
    first.train()
    checkpoint = latest_checkpoint(run_dir)
    assert checkpoint is not None

    second = _trainer(
        tiny_config, token_shard, run_dir, max_steps=12, eval_interval=6, resume_from=checkpoint
    )
    assert second.step == 6
    assert second.tokens_seen == 6 * 4 * 32
    summary = second.train()
    assert summary["steps"] == 12
    assert summary["best_val_loss"] is not None


def test_metrics_summary(tiny_config, token_shard, tmp_path):
    run_dir = tmp_path / "run"
    _trainer(tiny_config, token_shard, run_dir, max_steps=10).train()
    records = load_metrics(run_dir / "metrics.jsonl")
    summary = summarize(records)
    assert summary["steps"] > 0
    assert summary["mean_tokens_per_second"] > 0
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["model_config"]["d_model"] == tiny_config.d_model


def test_out_of_memory_message_is_recognised(tiny_config, token_shard, tmp_path, monkeypatch):
    """A CUDA OOM must shrink the micro batch instead of crashing the run."""
    trainer = _trainer(tiny_config, token_shard, tmp_path / "run", max_steps=3)
    original = trainer.train_source.sample_batch
    calls = {"count": 0}

    def flaky(batch_size: int):
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return original(batch_size)

    monkeypatch.setattr(trainer.train_source, "sample_batch", flaky)
    summary = trainer.train()
    assert summary["steps"] == 3
    assert trainer.micro_batch_size < trainer.train_config.micro_batch_size


def test_nan_loss_is_survived(tiny_config, token_shard, tmp_path, monkeypatch):
    trainer = _trainer(tiny_config, token_shard, tmp_path / "run", max_steps=3)
    real_forward = trainer.model.forward
    state = {"seen": 0}

    def poisoned(*args, **kwargs):
        logits, loss = real_forward(*args, **kwargs)
        state["seen"] += 1
        if state["seen"] == 1:
            return logits, loss * float("nan")
        return logits, loss

    monkeypatch.setattr(trainer.model, "forward", poisoned)
    summary = trainer.train()
    assert summary["steps"] == 3, "a single non-finite batch must not end the run"


def test_gradient_accumulation_scales_tokens(tiny_config, token_shard, tmp_path):
    trainer = _trainer(tiny_config, token_shard, tmp_path / "run", max_steps=2, grad_accum=3)
    summary = trainer.train()
    assert summary["tokens_seen"] == 2 * trainer.micro_batch_size * 3 * 32


def test_same_seed_gives_same_trajectory(tiny_config, token_shard, tmp_path):
    from graile.datasets.binshard import PackedShard

    def build(run_dir):
        torch.manual_seed(4242)
        model = GraileLM(tiny_config)
        train = PackedShard(token_shard["dir"] / "fixture.train.bin", seq_len=32, seed=0)
        return Trainer(
            model=model,
            model_config=tiny_config,
            train_config=_config(max_steps=2),
            train_source=train,
            run_dir=run_dir,
            device="cpu",
        )

    first_loss = build(tmp_path / "a").train()["final_loss"]
    second_loss = build(tmp_path / "b").train()["final_loss"]
    assert first_loss == pytest.approx(second_loss, rel=1e-5)


def test_trainer_rejects_mismatched_architecture(tiny_config, token_shard, tmp_path):
    run_dir = tmp_path / "run"
    _trainer(tiny_config, token_shard, run_dir, max_steps=2).train()
    checkpoint = latest_checkpoint(run_dir)
    wider = type(tiny_config)(
        **{**tiny_config.to_dict(), "d_model": 64, "n_heads": 4, "d_ff": 128}
    )
    with pytest.raises(ValueError, match="architecture does not match"):
        Trainer(
            model=GraileLM(wider),
            model_config=wider,
            train_config=_config(max_steps=4),
            train_source=token_shard["train"],
            run_dir=run_dir / "second",
            device="cpu",
            resume_from=checkpoint,
        )
