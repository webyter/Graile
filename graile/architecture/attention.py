"""Causal multi-head / grouped-query attention.

Two execution paths share one mask construction:

* ``torch.nn.functional.scaled_dot_product_attention`` when available (it picks
  a fused kernel: flash, memory-efficient or math, depending on the backend).
* An explicit softmax implementation kept for correctness testing and for
  devices where SDPA does not select a usable kernel.

GQA is implemented by repeating key/value heads to match the query heads, which
is what every production implementation does before the kernel call.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from graile.architecture.rope import RotaryEmbedding
from graile.core.config import ModelConfig


def build_causal_mask(
    q_len: int,
    k_len: int,
    device: torch.device,
    window: int | None = None,
) -> torch.Tensor:
    """Boolean mask ``[q_len, k_len]`` where ``True`` means "may attend".

    ``k_len`` may exceed ``q_len`` when a KV cache holds earlier tokens; the
    query at row ``i`` then sits at absolute position ``k_len - q_len + i``.
    """
    if q_len <= 0 or k_len <= 0:
        raise ValueError("mask dimensions must be positive")
    if k_len < q_len:
        raise ValueError("key length cannot be smaller than query length")
    offset = k_len - q_len
    rows = torch.arange(q_len, device=device).unsqueeze(1)
    cols = torch.arange(k_len, device=device).unsqueeze(0)
    allowed = cols <= (rows + offset)
    if window is not None:
        allowed = allowed & (cols > (rows + offset - window))
    return allowed


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = config.n_rep
        self.kv_dim = config.kv_dim
        self.dropout_p = config.dropout
        self.sliding_window = config.sliding_window
        self.use_sdpa = True

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.kv_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.kv_dim, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o_proj._graile_residual = True  # type: ignore[attr-defined]
        self.rope = RotaryEmbedding(config.head_dim, config.max_seq_len, config.rope_theta)

    def _naive_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None,
        is_causal: bool,
        dropout_p: float,
        q_len: int,
        k_len: int,
    ) -> torch.Tensor:
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if mask is None and is_causal:
            mask = build_causal_mask(q_len, k_len, q.device, self.sliding_window)
        if mask is not None:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
        weights = F.dropout(weights, p=dropout_p, training=self.training)
        return torch.matmul(weights, v)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache=None,
        layer_idx: int = 0,
        start_pos: int = 0,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, seq, _ = x.shape
        q = self.q_proj(x).view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = self.rope(q, k, offset=start_pos, seq_len=seq)

        if kv_cache is not None:
            k, v = kv_cache.update(layer_idx, k, v)
        k_len = k.shape[-2]

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        if attention_mask is not None:
            mask = attention_mask
            is_causal = False
        elif seq == 1 and self.sliding_window is None:
            # A single query sees the whole cache; no mask needed.
            mask, is_causal = None, False
        elif self.sliding_window is not None or seq != k_len:
            mask = build_causal_mask(seq, k_len, x.device, self.sliding_window)
            is_causal = False
        else:
            mask, is_causal = None, True

        dropout_p = self.dropout_p if self.training else 0.0
        if self.use_sdpa:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=dropout_p, is_causal=is_causal
            )
        else:
            out = self._naive_attention(q, k, v, mask, is_causal, dropout_p, seq, k_len)

        out = out.transpose(1, 2).contiguous().view(batch, seq, self.d_model)
        return self.o_proj(out)
