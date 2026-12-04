"""Rotary positional embeddings (RoPE), precomputed per sequence position.

The rotation is applied to query/key tensors of shape ``[B, H, T, D]``. The
cache is indexed by absolute position so an incremental decoder can reuse it:
``offset`` is the position of the first row being rotated.
"""

from __future__ import annotations

import torch
from torch import nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Map ``[x1, x2]`` to ``[-x2, x1]`` along the head dimension."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ``x`` with precomputed ``cos``/``sin`` of shape ``[T, D]``."""
    return (x * cos) + (rotate_half(x) * sin)


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        theta: float = 10_000.0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head_dim")
        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = float(theta)
        self.cache_dtype = dtype
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        cos, sin = self._build(max_seq_len, torch.device("cpu"), dtype)
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    def _build(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def _ensure(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> None:
        if (
            seq_len > self.cos_cached.shape[0]
            or self.cos_cached.device != device
            or self.cos_cached.dtype != dtype
        ):
            length = max(seq_len, self.max_seq_len)
            cos, sin = self._build(length, device, dtype)
            self.cos_cached = cos
            self.sin_cached = sin
            self.max_seq_len = length

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        offset: int = 0,
        seq_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t = q.shape[-2] if seq_len is None else seq_len
        if offset < 0:
            raise ValueError("offset cannot be negative")
        self._ensure(offset + t, q.device, torch.float32)
        cos = self.cos_cached[offset : offset + t].to(q.dtype)
        sin = self.sin_cached[offset : offset + t].to(q.dtype)
        # [T, D] -> [1, 1, T, D] so the same table broadcasts over batch/heads.
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
        return apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)

    def extra_repr(self) -> str:
        return f"head_dim={self.head_dim}, theta={self.theta:g}, max_seq_len={self.max_seq_len}"
