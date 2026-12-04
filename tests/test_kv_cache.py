"""KV cache: incremental decoding must reproduce the full forward pass."""

from __future__ import annotations

import pytest
import torch

from graile.architecture.kv_cache import KVCache
from graile.architecture.transformer import GraileLM


def test_incremental_matches_full_forward(tiny_model: GraileLM):
    tiny_model.eval()
    torch.manual_seed(0)
    x = torch.randint(1, 200, (1, 12))
    with torch.no_grad():
        full, _ = tiny_model(x)

        cache = tiny_model.kv_cache(batch_size=1)
        _, _ = tiny_model(x[:, :5], kv_cache=cache, start_pos=0)
        assert cache.length == 5

        chunks = []
        for position in range(5, 12):
            logits, _ = tiny_model(
                x[:, position : position + 1], kv_cache=cache, start_pos=cache.length
            )
            chunks.append(logits)
        incremental = torch.cat(chunks, dim=1)

    assert torch.allclose(full[:, 5:], incremental, atol=1e-5)


def test_cache_advances_and_resets(tiny_model: GraileLM):
    cache = tiny_model.kv_cache(batch_size=1)
    x = torch.randint(1, 200, (1, 4))
    with torch.no_grad():
        tiny_model(x, kv_cache=cache)
    assert cache.length == 4
    cache.reset()
    assert cache.length == 0


def test_start_pos_mismatch_is_rejected(tiny_model: GraileLM):
    cache = tiny_model.kv_cache(batch_size=1)
    x = torch.randint(1, 200, (1, 3))
    with pytest.raises(ValueError, match="does not match KV cache length"):
        tiny_model(x, kv_cache=cache, start_pos=5)


def test_overflow_raises():
    cache = KVCache(n_layers=1, n_kv_heads=1, head_dim=4, max_seq_len=2)
    k = torch.zeros(1, 1, 2, 4)
    v = torch.zeros(1, 1, 2, 4)
    cache.update(0, k, v)
    cache.advance(2)
    with pytest.raises(IndexError):
        cache.update(0, k, v)


def test_cache_reports_memory(tiny_model: GraileLM):
    cache = tiny_model.kv_cache(batch_size=2)
    x = torch.randint(1, 200, (2, 4))
    with torch.no_grad():
        tiny_model(x, kv_cache=cache)
    assert cache.nbytes > 0
    assert "KVCache" in repr(cache)


def test_batch_mismatch_is_rejected(tiny_model: GraileLM):
    cache = tiny_model.kv_cache(batch_size=2)
    x = torch.randint(1, 200, (1, 3))
    with pytest.raises((ValueError, RuntimeError)):
        tiny_model(x, kv_cache=cache)
