"""Environment-driven configuration for Graile."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    backend: str = "llama-server"
    model: str = "qwen3-4b-instruct"
    ctx: int = 8192
    threads: int = 4
    gpu_layers: int = 0
    llama_server: str = ""
    models_dir: Path = ROOT / ".tools" / "models"
    data_dir: Path = ROOT / ".tools" / "data"
    allow_web: bool = False
    embed_model: str = "nomic-embed"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            backend=os.environ.get("GRAILE_BACKEND", "llama-server").strip().lower(),
            model=os.environ.get("GRAILE_MODEL", "qwen3-4b-instruct").strip(),
            ctx=_int("GRAILE_CTX", 8192),
            threads=_int("GRAILE_THREADS", os.cpu_count() or 4),
            gpu_layers=_int("GRAILE_GPU_LAYERS", 0),
            llama_server=os.environ.get("GRAILE_LLAMA_SERVER", "").strip(),
            models_dir=Path(os.environ.get("GRAILE_MODELS_DIR", ROOT / ".tools" / "models")).expanduser(),
            data_dir=Path(os.environ.get("GRAILE_DATA_DIR", ROOT / ".tools" / "data")).expanduser(),
            allow_web=_flag("GRAILE_ALLOW_WEB"),
            embed_model=os.environ.get("GRAILE_EMBED_MODEL", "nomic-embed").strip(),
        )


settings = Settings.from_env()
