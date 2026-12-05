"""Tests for the simple local-training config generator."""

import pytest

from graile.training.quickstart import build_model_config


@pytest.mark.parametrize("vocab_size", [630, 8192, 16384])
def test_generated_model_matches_tokenizer_and_targets_five_million(vocab_size: int):
    config = build_model_config(vocab_size)
    assert config.vocab_size == vocab_size
    assert 4_500_000 <= config.num_params().total <= 5_500_000
