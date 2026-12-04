"""Out-of-band control for a running training process.

``graile train pause`` cannot signal the trainer in memory, so control is a small
JSON file the trainer polls once per step. It is deliberately boring: a request
is applied at a step boundary, never in the middle of an optimiser update.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from graile.core import paths

ACTIONS = ("pause", "stop")


class ControlChannel:
    def __init__(self, run: str) -> None:
        if not run:
            raise ValueError("run name is required")
        self.run = run
        self.path = paths.control_dir() / f"{run}.json"

    def request(self, action: str, note: str = "") -> Path:
        if action not in ACTIONS:
            raise ValueError(f"unknown control action {action!r}; expected one of {ACTIONS}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"action": action, "note": note, "requested_at": time.time()}),
            encoding="utf-8",
        )
        tmp.replace(self.path)
        return self.path

    def poll(self) -> dict[str, Any] | None:
        if not self.path.exists():
            return None
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)

    def __repr__(self) -> str:
        return f"ControlChannel({self.run!r} at {self.path})"
