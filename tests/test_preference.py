"""Preference training (stage F): pairs load, DPO runs, artefacts are real."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from graile.architecture.transformer import GraileLM
from graile.core.config import ModelConfig
from graile.training.checkpoint import (
    CHECKPOINT_FORMAT,
    CHECKPOINT_VERSION,
    load_checkpoint,
    save_checkpoint,
)
from graile.training.preference import load_pairs, train_preference


@pytest.fixture()
def policy_checkpoint(tmp_path: Path, tokenizer) -> Path:
    config = ModelConfig(
        name="preference-test",
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=64,
        dropout=0.0,
    )
    model = GraileLM(config)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "model_config": config.to_dict(),
        "model_state": model.state_dict(),
        "step": 12,
        "tokens_seen": 4096,
        "tokenizer": {},
    }
    return Path(save_checkpoint(tmp_path / "policy", payload).path)


@pytest.fixture()
def pairs_file(tmp_path: Path) -> Path:
    rows = [
        {
            "prompt": "The river was",
            "chosen": "quiet in the morning.",
            "rejected": "LOUD and empty.",
        },
        {
            "prompt": "The function returns",
            "chosen": "the number of tokens.",
            "rejected": "a value.",
        },
        {
            "prompt": "A prime number is",
            "chosen": "greater than one with no divisors.",
            "rejected": "an odd number.",
        },
        {
            "prompt": "Snow covers",
            "chosen": "the mountain pass.",
            "rejected": "the pass.",
        },
    ]
    path = tmp_path / "pairs.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


def test_load_pairs_validates_shape_not_content(tmp_path: Path):
    missing = tmp_path / "missing.jsonl"
    missing.write_text(json.dumps({"prompt": "p", "chosen": "a"}), encoding="utf-8")
    with pytest.raises(ValueError, match="rejected"):
        load_pairs(missing)

    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no pairs"):
        load_pairs(empty)


def test_preference_run_writes_metrics_and_a_checkpoint(
    policy_checkpoint: Path, pairs_file: Path, tokenizer, tmp_path: Path
):
    summary = train_preference(
        pairs_file,
        checkpoint=policy_checkpoint,
        tokenizer=tokenizer,
        steps=3,
        lr=1e-3,
        beta=0.1,
        seq_len=64,
        run_name="pref-test",
        out_dir=tmp_path / "runs",
        device="cpu",
        eval_every=2,
        seed=7,
    )
    assert summary["steps"] == 3
    assert summary["pairs"] >= 2
    assert 0.0 <= summary["accuracy"] <= 1.0
    assert summary["checkpoint"] is not None

    records = [
        json.loads(line)
        for line in (Path(summary["run_dir"]) / "metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    steps = [record for record in records if record["event"] == "step"]
    assert len(steps) == 3
    assert all(record["preference_loss"] > 0 for record in steps)
    assert any(record["event"] == "eval" and "val_accuracy" in record for record in records)

    source = load_checkpoint(policy_checkpoint)
    trained = load_checkpoint(Path(summary["checkpoint"]))
    assert trained["step"] == 12, "the source training step is preserved"
    assert trained["preference"]["steps"] == 3
    assert trained["preference"]["beta"] == pytest.approx(0.1)
    assert any(
        not torch.equal(source["model_state"][key], trained["model_state"][key])
        for key in source["model_state"]
    ), "at least one weight moved"
