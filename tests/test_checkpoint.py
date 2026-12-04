"""Checkpoints: atomicity, integrity, safetensors export, exact resume."""

from __future__ import annotations

import json

import pytest
import torch

from graile.architecture.transformer import GraileLM
from graile.core.config import ModelConfig, TrainConfig
from graile.training.checkpoint import (
    CHECKPOINT_FORMAT,
    export_safetensors,
    latest_checkpoint,
    list_checkpoints,
    load_checkpoint,
    model_from_safetensors,
    save_checkpoint,
    set_active,
)


def _payload(model: GraileLM, config: ModelConfig, step: int = 1) -> dict:
    return {
        "format": CHECKPOINT_FORMAT,
        "version": 1,
        "model_config": config.to_dict(),
        "train_config": TrainConfig().to_dict(),
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer": {},
        "scheduler": {},
        "scaler": {},
        "step": step,
        "tokens_seen": step * 128,
        "created_at": 0.0,
    }


def test_save_and_load_roundtrip(tmp_path, tiny_model, tiny_config):
    info = save_checkpoint(tmp_path, _payload(tiny_model, tiny_config, step=3))
    assert info.name == "step-0000003"
    assert info.step == 3
    payload = load_checkpoint(info.path)
    assert payload["step"] == 3
    assert payload["tokens_seen"] == 384
    assert (tmp_path / "latest.json").exists()


def test_tampering_is_detected(tmp_path, tiny_model, tiny_config):
    info = save_checkpoint(tmp_path, _payload(tiny_model, tiny_config))
    path = tmp_path / f"{info.name}.pt"
    data = bytearray(path.read_bytes())
    data[-10] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises((ValueError, RuntimeError)):
        load_checkpoint(path)


def test_missing_keys_rejected(tmp_path):
    with pytest.raises(ValueError, match="missing keys"):
        save_checkpoint(tmp_path, {"format": CHECKPOINT_FORMAT, "version": 1})


def test_rotation_keeps_recent_and_best(tmp_path, tiny_model, tiny_config):
    for step in range(1, 7):
        save_checkpoint(
            tmp_path, _payload(tiny_model, tiny_config, step=step), keep_last_n=2, is_best=(step == 2)
        )
    names = {info.name for info in list_checkpoints(tmp_path)}
    assert "step-0000002" in names, "best checkpoint must survive rotation"
    assert "step-0000006" in names
    assert "step-0000001" not in names


def test_active_pointer(tmp_path, tiny_model, tiny_config):
    info = save_checkpoint(tmp_path, _payload(tiny_model, tiny_config, step=1))
    save_checkpoint(tmp_path, _payload(tiny_model, tiny_config, step=2))
    set_active(tmp_path, info.name)
    pointer = json.loads((tmp_path / "active.json").read_text(encoding="utf-8"))
    assert pointer["checkpoint"] == info.name
    assert latest_checkpoint(tmp_path) is not None


def test_safetensors_roundtrip(tmp_path, tiny_model, tiny_config):
    path = export_safetensors(
        tiny_model, tmp_path / "weights.safetensors", tiny_config, {"version": "1"}
    )
    restored, info = model_from_safetensors(path)
    assert info["model_config"]["d_model"] == tiny_config.d_model
    assert info["tokenizer"]["version"] == "1"
    x = torch.randint(1, 100, (1, 4))
    with torch.no_grad():
        a, _ = tiny_model(x)
        b, _ = restored(x)
    assert torch.allclose(a, b, atol=1e-6)


def test_digest_of_export_is_recorded(tmp_path, tiny_model, tiny_config):
    path = export_safetensors(tiny_model, tmp_path / "w.safetensors", tiny_config)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert len(meta["sha256"]) == 64
