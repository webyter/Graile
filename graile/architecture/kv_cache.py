"""Key/value cache for incremental decoding.

One contiguous buffer per layer, written forward as tokens arrive, so attention
reads a dense ``[:length]`` view with no per-step concatenation.
"""

from __future__ import annotations

import torch


class KVCache:
    def __init__(
        self,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        batch_size: int = 1,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if n_layers <= 0 or n_kv_heads <= 0 or head_dim <= 0 or max_seq_len <= 0:
            raise ValueError("KVCache dimensions must be positive")
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.batch_size = batch_size
        self.device = device
        self.dtype = dtype
        self.length = 0
        self._k: list[torch.Tensor | None] = [None] * n_layers
        self._v: list[torch.Tensor | None] = [None] * n_layers

    # -- allocation ---------------------------------------------------------
    def _allocate(self, like: torch.Tensor) -> None:
        self.device = like.device
        self.dtype = like.dtype
        shape = (self.batch_size, self.n_kv_heads, self.max_seq_len, self.head_dim)
        for layer in range(self.n_layers):
            if self._k[layer] is None:
                self._k[layer] = torch.zeros(shape, device=like.device, dtype=like.dtype)
                self._v[layer] = torch.zeros(shape, device=like.device, dtype=like.dtype)

    # -- use ----------------------------------------------------------------
    def update(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write ``k``/``v`` for one layer and return the populated view."""
        if not 0 <= layer_idx < self.n_layers:
            raise IndexError(f"layer {layer_idx} outside cache of {self.n_layers} layers")
        if self._k[layer_idx] is None:
            self._allocate(k)
        n_new = k.shape[-2]
        end = self.length + n_new
        if end > self.max_seq_len:
            raise IndexError(
                f"KV cache overflow: {self.length}+{n_new} > {self.max_seq_len}; "
                "truncate or re-prefill the context"
            )
        if self._k[layer_idx].shape[0] != k.shape[0]:
            raise ValueError(
                f"cache batch {self._k[layer_idx].shape[0]} does not match input batch {k.shape[0]}"
            )
        self._k[layer_idx][:, :, self.length : end] = k.to(self._k[layer_idx].dtype)
        self._v[layer_idx][:, :, self.length : end] = v.to(self._v[layer_idx].dtype)
        return self._k[layer_idx][:, :, :end], self._v[layer_idx][:, :, :end]

    def advance(self, n_tokens: int) -> None:
        """Move the write cursor. Call once per forward pass, after all layers."""
        if n_tokens < 0:
            raise ValueError("cannot advance a KV cache by a negative number of tokens")
        if self.length + n_tokens > self.max_seq_len:
            raise IndexError("KV cache overflow while advancing")
        self.length += n_tokens

    def reset(self) -> None:
        self.length = 0

    def truncate(self, length: int) -> None:
        """Keep the first ``length`` cached positions."""
        if length < 0:
            raise ValueError("length cannot be negative")
        self.length = min(length, self.length)

    def reorder(self, indices: torch.Tensor) -> None:
        """Reorder the batch dimension (used by batched sampling)."""
        if self._k[0] is None:
            return
        for layer in range(self.n_layers):
            assert self._k[layer] is not None and self._v[layer] is not None
            self._k[layer] = self._k[layer][indices].contiguous()  # type: ignore[index]
            self._v[layer] = self._v[layer][indices].contiguous()  # type: ignore[index]

    # -- introspection ------------------------------------------------------
    @property
    def nbytes(self) -> int:
        if self._k[0] is None:
            return 0
        return sum(t.numel() * t.element_size() for t in self._k + self._v if t is not None)

    def __repr__(self) -> str:
        return (
            f"KVCache(layers={self.n_layers}, kv_heads={self.n_kv_heads}, "
            f"head_dim={self.head_dim}, len={self.length}/{self.max_seq_len}, "
            f"bytes={self.nbytes})"
        )
