"""SwiGLU feed-forward block.

Three bias-free projections: ``gate`` and ``up`` widen to ``d_ff``, ``down``
projects back. The gating is SiLU, as in the SwiGLU paper - this is cheaper
than a GELU MLP of the same width while training at least as well.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0, bias: bool = False) -> None:
        super().__init__()
        if d_model <= 0 or d_ff <= 0:
            raise ValueError("d_model and d_ff must be positive")
        self.gate_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.up_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.down_proj = nn.Linear(d_ff, d_model, bias=bias)
        # The down projection writes into the residual stream, so it is
        # initialised with the depth-scaled std (see GraileLM._init_weights).
        self.down_proj._graile_residual = True  # type: ignore[attr-defined]
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))
