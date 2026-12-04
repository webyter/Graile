"""Filesystem layout.

Every artifact Graile produces lives under one home directory so that moving
or backing up a Graile install is a single ``cp -r``. ``GRAILE_HOME`` overrides
the default, which is the repository root.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

_SUBDIRS = (
    "configs",
    "datasets/raw",
    "datasets/processed",
    "datasets/tokenized",
    "datasets/manifests",
    "checkpoints",
    "models",
    "storage",
    "storage/control",
    "storage/hardware",
    "logs",
    "benchmarks",
)


def home() -> Path:
    """Return the root directory Graile writes to."""
    override = os.environ.get("GRAILE_HOME", "").strip()
    return Path(override).expanduser().resolve() if override else PROJECT_ROOT


def resolve(path: str | Path) -> Path:
    """Resolve ``path`` against the Graile home unless it is already absolute."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else (home() / p)


def ensure_dirs() -> list[Path]:
    """Create every standard directory that does not exist yet."""
    created = []
    for sub in _SUBDIRS:
        d = home() / sub
        if not d.exists():
            d.mkdir(parents=True, exist_ok=True)
            created.append(d)
    return created


def raw_dir() -> Path:
    return home() / "datasets" / "raw"


def processed_dir() -> Path:
    return home() / "datasets" / "processed"


def tokenized_dir() -> Path:
    return home() / "datasets" / "tokenized"


def manifest_dir() -> Path:
    return home() / "datasets" / "manifests"


def checkpoints_dir() -> Path:
    return home() / "checkpoints"


def models_dir() -> Path:
    return home() / "models"


def storage_dir() -> Path:
    return home() / "storage"


def logs_dir() -> Path:
    return home() / "logs"


def benchmarks_dir() -> Path:
    return home() / "benchmarks"


def hardware_cache_path() -> Path:
    return storage_dir() / "hardware" / "hardware.json"


def control_dir() -> Path:
    return storage_dir() / "control"
