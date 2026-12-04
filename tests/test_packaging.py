"""Portable packages: export, verify, import, and refuse a tampered file."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from graile.architecture.transformer import GraileLM
from graile.core import paths
from graile.core.config import ModelConfig
from graile.packaging import export_package, import_package, inspect_package
from graile.training.checkpoint import (
    CHECKPOINT_FORMAT,
    CHECKPOINT_VERSION,
    build_model_from_payload,
    load_checkpoint,
    save_checkpoint,
)


@pytest.fixture()
def checkpoint(tmp_path: Path, tokenizer) -> Path:
    tokenizer_path = paths.models_dir() / "packaging-test" / "tokenizer.json"
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(tokenizer_path)
    config = ModelConfig(
        name="packaging-test",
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
        "step": 7,
        "tokens_seen": 1234,
        "tokenizer": {"path": str(tokenizer_path), "vocab_size": tokenizer.vocab_size},
    }
    info = save_checkpoint(tmp_path / "run", payload)
    return Path(info.path)


def test_inference_package_round_trips(checkpoint: Path, tmp_path: Path):
    package = tmp_path / "model.graile"
    built = export_package(checkpoint, package, name="packaging-test")
    assert built["kind"] == "inference"
    manifest = inspect_package(package)
    names = {entry["name"] for entry in manifest["members"]}
    assert {"weights.safetensors", "config.json", "tokenizer.json"} <= names
    assert "checkpoint.pt" not in names

    imported = import_package(
        package, name="packaged-model", run_dir=tmp_path / "imported-run"
    )
    assert imported["kind"] == "inference"
    payload = load_checkpoint(Path(imported["checkpoint"]))
    assert payload["step"] == 7
    model = build_model_from_payload(payload)
    assert model.config.vocab_size == manifest["model"]["vocab_size"]
    assert imported["tokenizer"] and Path(imported["tokenizer"]).exists()


def test_training_package_carries_the_checkpoint(checkpoint: Path, tmp_path: Path):
    package = tmp_path / "train.graile"
    built = export_package(checkpoint, package, include_training=True)
    assert built["kind"] == "training"
    manifest = inspect_package(package)
    assert "checkpoint.pt" in {entry["name"] for entry in manifest["members"]}

    imported = import_package(package, run_dir=tmp_path / "resumed")
    restored = Path(imported["checkpoint"])
    assert load_checkpoint(restored)["step"] == 7
    assert restored.with_suffix(".json").exists(), "the local copy gets its own digest"


def test_altered_package_is_refused(checkpoint: Path, tmp_path: Path):
    package = tmp_path / "good.graile"
    export_package(checkpoint, package)
    forged = tmp_path / "forged.graile"
    with zipfile.ZipFile(package) as original, zipfile.ZipFile(forged, "w") as copy:
        for name in original.namelist():
            data = original.read(name)
            if name == "config.json":
                data = data + b" "
            copy.writestr(name, data)

    with pytest.raises(ValueError, match="integrity"):
        inspect_package(forged)
    with pytest.raises(ValueError):
        import_package(forged, run_dir=tmp_path / "never")
    assert not (tmp_path / "never").exists(), "a bad package is never installed"


def test_package_without_a_manifest_is_refused(tmp_path: Path):
    stray = tmp_path / "stray.graile"
    with zipfile.ZipFile(stray, "w") as archive:
        archive.writestr("weights.safetensors", b"not really weights")
    with pytest.raises(ValueError, match="manifest"):
        inspect_package(stray)
