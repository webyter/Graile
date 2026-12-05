"""Configuration validation and parameter accounting."""

from __future__ import annotations

import pytest

from graile.core.config import (
    SPECIAL_TOKENS,
    ModelConfig,
    TokenizerConfig,
    TrainConfig,
    human_count,
)
from graile.core.presets import PRESETS, get_preset, preset_table


def test_presets_are_valid_and_ordered():
    rows = preset_table()
    assert [row["preset"] for row in rows] == list(PRESETS)
    counts = [row["exact"] for row in rows]
    assert counts == sorted(counts), "presets should increase in size"
    assert 8_000_000 < counts[0] < 15_000_000
    assert counts[-1] > 3_000_000_000


def test_preset_matches_target_ranges():
    low = get_preset("low").num_params().total
    medium = get_preset("medium").num_params().total
    high = get_preset("high").num_params().total
    assert 8_000_000 < low < 15_000_000
    assert 50_000_000 < medium < 500_000_000
    assert 900_000_000 < high < 1_600_000_000


def test_default_d_ff_rounds_to_64():
    config = ModelConfig(d_model=100, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=None)
    assert config.resolved_d_ff % 64 == 0
    assert config.resolved_d_ff >= int(8 * 100 / 3)


def test_invalid_shapes_are_rejected():
    with pytest.raises(ValueError):
        ModelConfig(d_model=30, n_heads=4)
    with pytest.raises(ValueError):
        ModelConfig(d_model=32, n_heads=4, n_kv_heads=3)
    with pytest.raises(ValueError):
        ModelConfig(sliding_window=999, max_seq_len=64)
    with pytest.raises(ValueError):
        ModelConfig(dropout=1.0)


def test_fingerprint_tracks_shape_not_name():
    a = ModelConfig(name="one", d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64)
    b = ModelConfig(name="two", d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64)
    c = ModelConfig(name="one", d_model=64, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64)
    assert a.fingerprint() == b.fingerprint()
    assert a.fingerprint() != c.fingerprint()


def test_train_config_validation_and_tokens_per_step():
    config = TrainConfig(micro_batch_size=2, grad_accum=4, seq_len=64)
    assert config.tokens_per_step == 2 * 4 * 64
    with pytest.raises(ValueError):
        TrainConfig(seq_len=0)
    with pytest.raises(ValueError):
        TrainConfig(precision="int4")  # type: ignore[arg-type]


def test_tokenizer_config_budget():
    config = TokenizerConfig(vocab_size=512, reserved_special=8)
    assert config.num_merges == 512 - 256 - len(SPECIAL_TOKENS) - 8
    assert len(config.reserved_tokens) == 8
    with pytest.raises(ValueError):
        TokenizerConfig(vocab_size=300)


def test_roundtrip_dict():
    config = get_preset("low")
    restored = ModelConfig.from_dict(config.to_dict())
    assert restored.fingerprint() == config.fingerprint()
    with pytest.raises(ValueError):
        ModelConfig.from_dict({"nonsense": 1})
    with pytest.raises(KeyError):
        get_preset("mini-s")
    with pytest.raises(KeyError):
        get_preset("mini")


def test_human_count():
    assert human_count(9_700_000) == "9.70M"
    assert human_count(1_200_000_000) == "1.20B"
    assert human_count(512) == "512"
