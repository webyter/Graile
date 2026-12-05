"""Checkpointing with integrity checks.

A checkpoint is written to a temporary file, fsynced, then atomically renamed,
so a machine losing power mid-save leaves the previous checkpoint intact. Every
checkpoint gets a sidecar JSON with its SHA-256; loading verifies that digest
before deserialising, and ``torch.load`` runs with ``weights_only=True`` so a
tampered file cannot execute code.

A checkpoint carries everything needed for an exact resume: model, optimiser,
scheduler, gradient scaler, RNG states, dataset sampler state, token counts and
the configuration that produced it.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from graile.architecture.transformer import GraileLM
from graile.core import paths
from graile.core.config import ModelConfig
from graile.core.logging import get_logger

log = get_logger(__name__)

CHECKPOINT_FORMAT = "graile-checkpoint"
CHECKPOINT_VERSION = 1
REQUIRED_KEYS = ("format", "version", "model_config", "model_state", "step", "tokens_seen")


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _fsync(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@dataclass
class CheckpointInfo:
    name: str
    path: str
    step: int
    tokens_seen: int
    created_at: float
    size_bytes: int
    sha256: str
    val_loss: float | None = None
    is_best: bool = False
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckpointInfo:
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})

    @property
    def size_mb(self) -> float:
        return self.size_bytes / 1024**2


def _sidecar(path: Path) -> Path:
    return path.with_suffix(".json")


def save_checkpoint(
    run_dir: str | Path,
    payload: dict[str, Any],
    tag: str | None = None,
    keep_last_n: int = 3,
    is_best: bool = False,
) -> CheckpointInfo:
    """Atomically persist one checkpoint and maintain latest/best pointers."""
    missing = [key for key in REQUIRED_KEYS if key not in payload]
    if missing:
        raise ValueError(f"checkpoint payload missing keys: {missing}")
    if payload["format"] != CHECKPOINT_FORMAT:
        raise ValueError(f"unexpected checkpoint format {payload['format']!r}")

    directory = Path(run_dir)
    directory.mkdir(parents=True, exist_ok=True)
    step = int(payload["step"])
    name = tag or f"step-{step:07d}"
    target = directory / f"{name}.pt"
    tmp = directory / f".{name}.pt.tmp"

    torch.save(payload, tmp)
    _fsync(tmp)
    tmp.replace(target)
    _fsync(directory)

    info = CheckpointInfo(
        name=name,
        path=str(target),
        step=step,
        tokens_seen=int(payload.get("tokens_seen", 0)),
        created_at=float(payload.get("created_at", time.time())),
        size_bytes=target.stat().st_size,
        sha256=_sha256(target),
        val_loss=payload.get("val_loss"),
        is_best=is_best,
        tags=[tag] if tag else [],
    )
    _write_json_atomic(_sidecar(target), info.to_dict())
    _write_json_atomic(
        directory / "latest.json",
        {"checkpoint": name, "step": step, "created_at": info.created_at},
    )
    if is_best or (directory / "best.json").exists() is False:
        current_best = None
        best_path = directory / "best.json"
        if best_path.exists():
            try:
                current_best = json.loads(best_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                current_best = None
        if is_best or not current_best:
            _write_json_atomic(
                best_path,
                {"checkpoint": name, "step": step, "val_loss": info.val_loss},
            )

    prune_checkpoints(directory, keep_last_n=keep_last_n)
    return info


def list_checkpoints(run_dir: str | Path) -> list[CheckpointInfo]:
    directory = Path(run_dir)
    if not directory.exists():
        return []
    infos: list[CheckpointInfo] = []
    for path in sorted(directory.glob("*.pt")):
        sidecar = _sidecar(path)
        if sidecar.exists():
            try:
                infos.append(CheckpointInfo.from_dict(json.loads(sidecar.read_text("utf-8"))))
                continue
            except (json.JSONDecodeError, TypeError):
                pass
        infos.append(
            CheckpointInfo(
                name=path.stem,
                path=str(path),
                step=-1,
                tokens_seen=0,
                created_at=path.stat().st_mtime,
                size_bytes=path.stat().st_size,
                sha256="",
            )
        )
    infos.sort(key=lambda info: (info.step, info.created_at))
    return infos


def _pointer(run_dir: Path, name: str) -> str | None:
    path = run_dir / name
    if not path.exists():
        return None
    try:
        return str(json.loads(path.read_text(encoding="utf-8")).get("checkpoint"))
    except json.JSONDecodeError:
        return None


def latest_checkpoint(run_dir: str | Path) -> Path | None:
    directory = Path(run_dir)
    name = _pointer(directory, "latest.json")
    if name and (directory / f"{name}.pt").exists():
        return directory / f"{name}.pt"
    infos = list_checkpoints(directory)
    return Path(infos[-1].path) if infos else None


def best_checkpoint(run_dir: str | Path) -> Path | None:
    directory = Path(run_dir)
    name = _pointer(directory, "best.json")
    if name and (directory / f"{name}.pt").exists():
        return directory / f"{name}.pt"
    return None


def prune_checkpoints(
    run_dir: str | Path, keep_last_n: int = 3, keep_best: bool = True
) -> list[str]:
    """Delete old step checkpoints, never the best or the most recent N."""
    directory = Path(run_dir)
    if keep_last_n < 1:
        keep_last_n = 1
    infos = [info for info in list_checkpoints(directory) if info.name.startswith("step-")]
    keep_names = {info.name for info in infos[-keep_last_n:]}
    best_name = _pointer(directory, "best.json")
    if keep_best and best_name:
        keep_names.add(best_name)
    removed: list[str] = []
    for info in infos:
        if info.name in keep_names:
            continue
        path = Path(info.path)
        path.unlink(missing_ok=True)
        _sidecar(path).unlink(missing_ok=True)
        removed.append(info.name)
    if removed:
        _write_json_atomic(
            directory / "pruned.json",
            {"removed": removed, "pruned_at": time.time()},
        )
    return removed


def load_checkpoint(path: str | Path, verify: bool = True) -> dict[str, Any]:
    """Load a checkpoint, verifying its digest before deserialising."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(target)
    sidecar = _sidecar(target)
    if verify and sidecar.exists():
        try:
            recorded = json.loads(sidecar.read_text(encoding="utf-8")).get("sha256")
        except json.JSONDecodeError:
            recorded = None
        if recorded:
            actual = _sha256(target)
            if actual != recorded:
                raise ValueError(
                    f"checkpoint {target.name} failed its integrity check: expected "
                    f"{recorded[:12]}, computed {actual[:12]}"
                )
    try:
        payload = torch.load(target, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - any failure means "do not trust this file"
        raise RuntimeError(
            f"refusing to load {target}: not a safe Graile checkpoint ({exc})"
        ) from exc
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{target} is not a Graile checkpoint")
    if int(payload.get("version", 0)) > CHECKPOINT_VERSION:
        raise ValueError(
            f"{target} was written by a newer Graile (checkpoint version "
            f"{payload.get('version')}); upgrade Graile before loading it"
        )
    missing = [key for key in REQUIRED_KEYS if key not in payload]
    if missing:
        raise ValueError(f"{target} is incomplete: missing {missing}")
    return payload


def validate_checkpoint_tokenizer(payload: dict[str, Any], tokenizer: Any) -> None:
    """Reject tokenizers that cannot interpret a checkpoint's embedding rows."""
    config = ModelConfig.from_dict(payload["model_config"], strict=False)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError(
            f"tokenizer vocabulary {tokenizer.vocab_size} does not match checkpoint "
            f"vocabulary {config.vocab_size}"
        )
    tokenizer_info = payload.get("tokenizer")
    expected_fingerprint = (
        tokenizer_info.get("fingerprint") if isinstance(tokenizer_info, dict) else None
    )
    if expected_fingerprint and tokenizer.fingerprint() != expected_fingerprint:
        raise ValueError("tokenizer fingerprint does not match checkpoint tokenizer")


def set_active(run_dir: str | Path, checkpoint: str) -> Path:
    """Mark one checkpoint as the deployed model for inference."""
    directory = Path(run_dir)
    name = checkpoint[:-3] if checkpoint.endswith(".pt") else checkpoint
    target = directory / f"{name}.pt"
    if not target.exists():
        raise FileNotFoundError(target)
    pointer = directory / "active.json"
    _write_json_atomic(
        pointer, {"checkpoint": name, "activated_at": time.time(), "path": str(target)}
    )
    return pointer


def active_checkpoint(run_dir: str | Path) -> Path | None:
    directory = Path(run_dir)
    for pointer_name in ("active.json", "best.json", "latest.json"):
        name = _pointer(directory, pointer_name)
        if name and (directory / f"{name}.pt").exists():
            return directory / f"{name}.pt"
    return None


def build_model_from_payload(payload: dict[str, Any]) -> GraileLM:
    """Instantiate the architecture stored in a checkpoint and load its weights."""
    config = ModelConfig.from_dict(payload["model_config"], strict=False)
    model = GraileLM(config)
    state = payload["model_state"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError(
            f"checkpoint does not match the architecture: missing={missing[:5]}, "
            f"unexpected={unexpected[:5]}"
        )
    return model


def export_safetensors(
    model: nn.Module,
    path: str | Path,
    model_config: ModelConfig,
    tokenizer_info: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write weights-only safetensors plus a JSON sidecar describing them."""
    from safetensors.torch import save_file

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tensors = {
        key: value.detach().to("cpu").contiguous()
        for key, value in model.state_dict().items()
    }
    # A tied LM head shares storage with the embedding table. safetensors refuses
    # to serialise shared memory, and the tie is described by the config, so the
    # duplicate key is dropped and rebuilt by model_from_safetensors().
    config = getattr(model, "config", model_config)
    if getattr(config, "tie_embeddings", False):
        tensors.pop("lm_head.weight", None)
    metadata = {
        "format": "graile-safetensors",
        "version": str(CHECKPOINT_VERSION),
        "model_config": json.dumps(model_config.to_dict(), sort_keys=True),
        "tokenizer": json.dumps(tokenizer_info or {}, sort_keys=True),
        "extra": json.dumps(extra or {}, sort_keys=True),
    }
    tmp = target.with_suffix(target.suffix + ".tmp")
    save_file(tensors, str(tmp), metadata=metadata)
    tmp.replace(target)
    sidecar = target.with_suffix(".json")
    _write_json_atomic(
        sidecar,
        {
            "format": "graile-safetensors",
            "model_config": model_config.to_dict(),
            "tokenizer": tokenizer_info or {},
            "extra": extra or {},
            "sha256": _sha256(target),
            "created_at": time.time(),
            "parameters": int(sum(t.numel() for t in tensors.values())),
        },
    )
    return target


def load_safetensors(
    path: str | Path, verify: bool = True
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Read safetensors weights plus their metadata."""
    from safetensors import safe_open

    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(target)
    sidecar = target.with_suffix(".json")
    if verify and sidecar.exists():
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        if meta.get("sha256") and meta["sha256"] != _sha256(target):
            raise ValueError(f"{target.name} failed its integrity check")
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(target), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            tensors[key] = handle.get_tensor(key)
        metadata = dict(handle.metadata() or {})
    info = {
        "model_config": json.loads(metadata.get("model_config", "{}")),
        "tokenizer": json.loads(metadata.get("tokenizer", "{}")),
        "extra": json.loads(metadata.get("extra", "{}")),
    }
    return tensors, info


def model_from_safetensors(path: str | Path) -> tuple[GraileLM, dict[str, Any]]:
    """Rebuild a model from an exported safetensors file."""
    tensors, info = load_safetensors(path)
    config_data = info.get("model_config") or {}
    if not config_data:
        raise ValueError(f"{path} has no model configuration in its metadata")
    config = ModelConfig.from_dict(config_data, strict=False)
    model = GraileLM(config)
    missing, unexpected = model.load_state_dict(tensors, strict=False)
    allowed_missing = {"lm_head.weight"} if config.tie_embeddings else set()
    if set(missing) - allowed_missing or unexpected:
        raise ValueError(
            f"{path} does not match its declared architecture: "
            f"missing={missing[:5]}, unexpected={unexpected[:5]}"
        )
    return model, info


def default_run_dir(run_name: str, out_dir: str | Path | None = None) -> Path:
    base = paths.resolve(out_dir) if out_dir else paths.checkpoints_dir()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    safe = "".join(c if c.isalnum() or c in "-_." else "-" for c in run_name).strip("-")
    return base / f"{safe}-{stamp}"


def find_run_dir(run: str) -> Path:
    """Resolve a run name to its directory, newest match first."""
    base = paths.checkpoints_dir()
    direct = Path(run)
    if direct.exists() and direct.is_dir():
        return direct
    candidates = sorted(
        (p for p in base.glob(f"{run}*") if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        exact = base / run
        if exact.exists():
            return exact
        raise FileNotFoundError(f"no training run matching {run!r} under {base}")
    return candidates[0]
