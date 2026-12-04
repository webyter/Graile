"""Optimiser construction.

AdamW with decay applied only to matrices. Biases, RMSNorm gains and the token
embedding are excluded: decaying a normalisation gain or an embedding row has no
theoretical justification and measurably hurts small models.
"""

from __future__ import annotations

import torch
from torch import nn

from graile.core.config import TrainConfig


def decay_parameter_names(model: nn.Module) -> tuple[list[str], list[str]]:
    """Split parameter names into (weight-decayed, not decayed)."""
    decay: list[str] = []
    no_decay: list[str] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "tok_emb" in name or name.endswith("_norm.weight") or name == "norm.weight":
            no_decay.append(name)
        else:
            decay.append(name)
    return decay, no_decay


def build_optimizer(model: nn.Module, config: TrainConfig) -> torch.optim.AdamW:
    decay_names, no_decay_names = decay_parameter_names(model)
    lookup = dict(model.named_parameters())
    groups = [
        {
            "params": [lookup[n] for n in decay_names],
            "weight_decay": config.weight_decay,
            "name": "decay",
        },
        {
            "params": [lookup[n] for n in no_decay_names],
            "weight_decay": 0.0,
            "name": "no_decay",
        },
    ]
    groups = [group for group in groups if group["params"]]
    if not groups:
        raise ValueError("model has no trainable parameters")
    return torch.optim.AdamW(
        groups,
        lr=config.lr,
        betas=(config.beta1, config.beta2),
        eps=config.eps,
    )


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def grad_norm(model: nn.Module) -> float:
    """L2 norm of all gradients, for logging (not for clipping)."""
    total = 0.0
    for param in model.parameters():
        if param.grad is not None:
            total += float(param.grad.detach().pow(2).sum())
    return total**0.5
