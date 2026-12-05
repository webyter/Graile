"""Learning-rate schedule: linear warmup then cosine decay to a floor."""

from __future__ import annotations

import math
from typing import Any


class CosineScheduler:
    def __init__(
        self,
        base_lr: float,
        warmup_steps: int,
        max_steps: int,
        min_lr_ratio: float = 0.1,
        start_step: int = 0,
    ) -> None:
        if base_lr <= 0:
            raise ValueError("base_lr must be positive")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if warmup_steps < 0:
            raise ValueError("warmup_steps cannot be negative")
        if warmup_steps >= max_steps:
            raise ValueError("warmup_steps must be smaller than max_steps")
        if not 0.0 <= min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be in [0, 1]")
        self.base_lr = float(base_lr)
        self.warmup_steps = int(warmup_steps)
        self.max_steps = int(max_steps)
        self.min_lr = self.base_lr * float(min_lr_ratio)
        self.start_step = int(start_step)
        self.step_index = 0

    def lr_at(self, step: int) -> float:
        if step < 0:
            raise ValueError("step cannot be negative")
        relative_step = step - self.start_step
        if relative_step < 0:
            raise ValueError("step cannot be before the schedule start")
        if self.warmup_steps and relative_step < self.warmup_steps:
            return self.base_lr * float(relative_step + 1) / float(self.warmup_steps)
        total_steps = self.max_steps - self.start_step
        progress = (relative_step - self.warmup_steps) / max(
            1, total_steps - self.warmup_steps
        )
        progress = min(1.0, max(0.0, progress))
        coefficient = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * coefficient

    def step(self) -> float:
        lr = self.lr_at(self.step_index)
        self.step_index += 1
        return lr

    def state_dict(self) -> dict[str, Any]:
        return {
            "base_lr": self.base_lr,
            "warmup_steps": self.warmup_steps,
            "max_steps": self.max_steps,
            "min_lr": self.min_lr,
            "start_step": self.start_step,
            "step_index": self.step_index,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.base_lr = float(state.get("base_lr", self.base_lr))
        self.warmup_steps = int(state.get("warmup_steps", self.warmup_steps))
        self.max_steps = int(state.get("max_steps", self.max_steps))
        self.min_lr = float(state.get("min_lr", self.min_lr))
        self.start_step = int(state.get("start_step", self.start_step))
        self.step_index = int(state.get("step_index", 0))

    def __repr__(self) -> str:
        return (
            f"CosineScheduler(base_lr={self.base_lr:g}, warmup={self.warmup_steps}, "
            f"max_steps={self.max_steps}, min_lr={self.min_lr:g})"
        )
