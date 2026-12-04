"""Attention: masks, causality, grouped heads, kernel equivalence."""

from __future__ import annotations

import torch

from graile.architecture.attention import CausalSelfAttention, build_causal_mask
from graile.core.config import ModelConfig


def test_mask_shape_and_content():
    mask = build_causal_mask(3, 3, torch.device("cpu"))
    assert mask.shape == (3, 3)
    assert mask.tolist() == [
        [True, False, False],
        [True, True, False],
        [True, True, True],
    ]


def test_mask_with_cache_offset():
    mask = build_causal_mask(2, 4, torch.device("cpu"))
    assert mask.tolist() == [
        [True, True, True, False],
        [True, True, True, True],
    ]


def test_sliding_window_mask():
    mask = build_causal_mask(4, 4, torch.device("cpu"), window=2)
    assert mask.tolist() == [
        [True, False, False, False],
        [True, True, False, False],
        [False, True, True, False],
        [False, False, True, True],
    ]


def test_mask_rejects_bad_shapes():
    import pytest

    with pytest.raises(ValueError):
        build_causal_mask(4, 2, torch.device("cpu"))


def test_gqa_head_expansion(tiny_config: ModelConfig):
    attn = CausalSelfAttention(tiny_config)
    assert attn.n_rep == 2
    x = torch.randn(2, 5, tiny_config.d_model)
    out = attn(x)
    assert out.shape == x.shape


def test_sdpa_and_naive_paths_agree(tiny_config: ModelConfig):
    torch.manual_seed(0)
    attn = CausalSelfAttention(tiny_config)
    attn.eval()
    x = torch.randn(2, 6, tiny_config.d_model)

    attn.use_sdpa = True
    with torch.no_grad():
        fast = attn(x)
    attn.use_sdpa = False
    with torch.no_grad():
        slow = attn(x)
    assert torch.allclose(fast, slow, atol=1e-5)


def test_causality_future_tokens_do_not_leak(tiny_config: ModelConfig):
    from graile.architecture.transformer import GraileLM

    torch.manual_seed(1)
    model = GraileLM(tiny_config).eval()
    x = torch.randint(1, 100, (1, 8))
    x_changed = x.clone()
    x_changed[0, -1] = (x[0, -1] + 7) % 100
    with torch.no_grad():
        logits_a, _ = model(x)
        logits_b, _ = model(x_changed)
    assert torch.allclose(logits_a[:, :-1], logits_b[:, :-1], atol=1e-6)
    assert not torch.allclose(logits_a[:, -1], logits_b[:, -1], atol=1e-6)


def test_attention_with_explicit_mask(tiny_config: ModelConfig):
    attn = CausalSelfAttention(tiny_config).eval()
    x = torch.randn(1, 4, tiny_config.d_model)
    mask = build_causal_mask(4, 4, torch.device("cpu"))
    with torch.no_grad():
        out = attn(x, attention_mask=mask)
    assert torch.isfinite(out).all()
