"""Append-only history of fixed-task scores.

A single accuracy number is easy to over-read. This module keeps every check
with its checkpoint and timestamp, so the question "is it getting smarter?"
is answered by the same probes over time rather than by a fresh anecdote.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

DEFAULT_HISTORY = "datasets/evaluation/intelligence-history.jsonl"


def history_path(path: str | Path | None = None) -> Path:
    from graile.core import paths

    return paths.resolve(path or DEFAULT_HISTORY)


def summarise(
    reports: Iterable[dict[str, Any]],
    *,
    checkpoint: str | Path | None = None,
    run: str | None = None,
    task_set: str = "all",
) -> dict[str, Any]:
    """Reduce per-set reports to one compact, comparable record."""
    sets: dict[str, dict[str, Any]] = {}
    correct_total = 0
    task_total = 0
    for report in reports:
        name = str(report.get("set", "unknown"))
        correct = int(report.get("correct", 0))
        tasks = int(report.get("tasks", 0))
        sets[name] = {
            "correct": correct,
            "tasks": tasks,
            "accuracy": correct / tasks if tasks else 0.0,
        }
        correct_total += correct
        task_total += tasks
    return {
        "recorded_at": time.time(),
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "run": run,
        "task_set": task_set,
        "overall": {
            "correct": correct_total,
            "tasks": task_total,
            "accuracy": correct_total / task_total if task_total else 0.0,
        },
        "sets": sets,
    }


def append_history(
    record: dict[str, Any], path: str | Path | None = None
) -> Path:
    """Append one JSON record, creating the file and its directory if needed."""
    target = history_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
    return target


def read_history(path: str | Path | None = None, limit: int = 50) -> list[dict[str, Any]]:
    """Read the newest ``limit`` records, ignoring a torn final line."""
    target = history_path(path)
    if not target.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records[-max(1, int(limit)) :]


def change(records: list[dict[str, Any]]) -> float | None:
    """Overall accuracy change between the last two records, if both exist."""
    if len(records) < 2:
        return None
    try:
        previous = float(records[-2]["overall"]["accuracy"])
        current = float(records[-1]["overall"]["accuracy"])
    except (KeyError, TypeError, ValueError):
        return None
    return current - previous
