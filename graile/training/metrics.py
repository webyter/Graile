"""Training metrics: append-only JSONL, one record per logged event."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Iterable


class MetricsLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a", encoding="utf-8")

    def log(self, record: dict[str, Any]) -> None:
        payload = dict(record)
        payload.setdefault("wall_time", time.time())
        self._fh.write(json.dumps(payload) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> MetricsLogger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def load_metrics(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.exists():
        return []
    records: list[dict[str, Any]] = []
    with open(target, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def perplexity(loss: float) -> float:
    """exp(loss); guards against overflow on diverged runs."""
    if loss is None or not math.isfinite(loss):
        return float("inf")
    try:
        return math.exp(min(loss, 50.0))
    except OverflowError:  # pragma: no cover - defensive
        return float("inf")


def summarize(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Condense a metrics log into a run summary."""
    records = list(records)
    steps = [r for r in records if r.get("event") == "step"]
    evals = [r for r in records if r.get("event") == "eval"]
    if not steps:
        return {"records": len(records), "steps": 0}
    first, last = steps[0], steps[-1]
    duration = last.get("wall_time", 0.0) - first.get("wall_time", 0.0)
    return {
        "records": len(records),
        "steps": len(steps),
        "first_step": first.get("step"),
        "last_step": last.get("step"),
        "first_loss": first.get("loss"),
        "last_loss": last.get("loss"),
        "best_val_loss": min((e["val_loss"] for e in evals if "val_loss" in e), default=None),
        "evals": len(evals),
        "tokens_seen": last.get("tokens_seen"),
        "mean_tokens_per_second": (
            sum(r.get("tokens_per_second", 0.0) for r in steps) / len(steps)
        ),
        "duration_s": duration,
    }
