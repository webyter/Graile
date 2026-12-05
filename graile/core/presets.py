"""Model size presets.

Presets are configuration targets, not trained artifacts. Their parameter
counts are computed exactly by :meth:`ModelConfig.num_params`.
"""

from __future__ import annotations

from typing import Any

from graile.core.config import ModelConfig, human_count

PRESETS: dict[str, dict[str, Any]] = {
    # Default small training target (~10M parameters).
    "low": {
        "name": "graile-low",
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
    "small": "low",
    "tiny": "low",
    "graile-low": "low",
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
