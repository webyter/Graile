"""Root-mean-square layer normalisation.

Normalisation is computed in float32 and cast back, which keeps bf16/fp16
training from amplifying the variance estimate's error.
"""

from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        variance = xf.pow(2).mean(dim=-1, keepdim=True)
        xf = xf * torch.rsqrt(variance + self.eps)
        return (xf * self.weight.float()).to(dtype)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps:g}"
