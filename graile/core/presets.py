"""Model size presets.

Presets are *configuration targets*, not trained artifacts. Only ``mini-s``
and ``mini`` have been trained in this project; ``medium`` and above are
architecture settings whose parameter counts are computed exactly by
:meth:`ModelConfig.num_params` and shown by ``graile model inspect``.
"""

from __future__ import annotations

from typing import Any

from graile.core.config import ModelConfig, human_count

PRESETS: dict[str, dict[str, Any]] = {
    # Tiny configuration used by the test suite and CI smoke runs.
    "mini-s": {
        "name": "graile-mini-s",
        "vocab_size": 8192,
        "d_model": 128,
        "n_layers": 4,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_ff": 344,
        "max_seq_len": 256,
        "dropout": 0.0,
    },
    # First real training target of this project (~10M parameters).
    "mini": {
        "name": "graile-mini",
        "vocab_size": 16384,
        "d_model": 256,
        "n_layers": 8,
        "n_heads": 8,
        "n_kv_heads": 2,
        "d_ff": 768,
        "max_seq_len": 512,
        "dropout": 0.0,
    },
    "medium": {
        "name": "graile-medium",
        "vocab_size": 32000,
        "d_model": 768,
        "n_layers": 16,
        "n_heads": 12,
        "n_kv_heads": 4,
        "d_ff": 2048,
        "max_seq_len": 1024,
        "dropout": 0.0,
    },
    "high": {
        "name": "graile-high",
        "vocab_size": 32000,
        "d_model": 2048,
        "n_layers": 24,
        "n_heads": 16,
        "n_kv_heads": 4,
        "d_ff": 5504,
        "max_seq_len": 2048,
        "dropout": 0.0,
    },
    "max": {
        "name": "graile-max",
        "vocab_size": 65536,
        "d_model": 3072,
        "n_layers": 32,
        "n_heads": 24,
        "n_kv_heads": 8,
        "d_ff": 8192,
        "max_seq_len": 4096,
        "dropout": 0.0,
    },
}

ALIASES = {
    "minis": "mini-s",
    "mini_s": "mini-s",
    "small": "mini-s",
    "tiny": "mini-s",
    "3m": "mini-s",
    "graile-mini-s": "mini-s",
    "graile-mini": "mini",
    "graile-medium": "medium",
    "graile-high": "high",
    "graile-max": "max",
}


def list_presets() -> list[str]:
    return list(PRESETS)


def get_preset(preset: str, **overrides: Any) -> ModelConfig:
    """Build a ModelConfig from a preset name, applying ``overrides``."""
    key = (preset or "").strip().lower()
    key = ALIASES.get(key, key)
    if key not in PRESETS:
        raise KeyError(f"unknown preset {preset!r}; available: {', '.join(PRESETS)}")
    payload = dict(PRESETS[key])
    payload.update({k: v for k, v in overrides.items() if v is not None})
    return ModelConfig.from_dict(payload)


def preset_table() -> list[dict[str, Any]]:
    """Rows for CLI display: preset, parameters, shape."""
    rows = []
    for name in PRESETS:
        cfg = get_preset(name)
        report = cfg.num_params()
        rows.append(
            {
                "preset": name,
                "params": human_count(report.total),
                "exact": report.total,
                "layers": cfg.n_layers,
                "d_model": cfg.d_model,
                "heads": cfg.n_heads,
                "kv_heads": cfg.n_kv_heads,
                "context": cfg.max_seq_len,
                "vocab": cfg.vocab_size,
            }
        )
    return rows
