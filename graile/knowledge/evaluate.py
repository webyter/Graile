"""Measure the retrieval index against labelled questions.

A labelled set is JSONL, one object per line::

    {"question": "quiet river", "source": "/notes/rivers.md", "contains": "quiet"}

``source`` is the file the answering passage comes from; ``contains`` (optional)
is a phrase the passage must also contain, so a document with several passages
does not score when the wrong passage is returned.

Two numbers are reported, both over *all* labelled questions:

* **recall@k** - the fraction whose answering passage is in the first *k* hits;
* **MRR** - the mean of ``1 / rank``, zero when the answer is not in the top *k*.

Nothing is guessed: an empty index or an empty label file raises instead of
reporting 0%. Misses are returned with what was returned instead, because a
miss a human cannot inspect is not a measurement.

The labels are yours. There is no standard benchmark in this repository, so a
number from this command describes your corpus and your questions, not a
published result.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from graile.knowledge.index import BM25Index, SearchHit


def load_labels(path: str | Path) -> list[dict[str, str]]:
    """Read a labelled question set; validate shape only, never content."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(target)
    labels: list[dict[str, str]] = []
    for number, line in enumerate(
        target.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {number} is not JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"line {number} is not an object")
        question = row.get("question")
        source = row.get("source")
        contains = row.get("contains", "")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"line {number} needs a non-empty question")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(
                f"line {number} needs the source path of the answering passage"
            )
        if not isinstance(contains, str):
            raise ValueError(f"line {number} has a non-string contains")
        labels.append(
            {
                "question": question.strip(),
                "source": source.strip(),
                "contains": contains.strip(),
            }
        )
    if not labels:
        raise ValueError(f"{target} has no labels")
    return labels


def _same_source(hit: SearchHit, source: str) -> bool:
    """Compare as paths: exact, or one a suffix of the other.

    A label may use the short form of a path the index stored absolutely; a
    suffix comparison is what lets both describe the same file.
    """
    return hit.path == source or hit.path.endswith(source) or source.endswith(hit.path)


def _is_answer(hit: SearchHit, label: dict[str, str]) -> bool:
    if not _same_source(hit, label["source"]):
        return False
    contains = label.get("contains") or ""
    if not contains:
        return True
    return contains.lower() in hit.text.lower()


def evaluate_retrieval(
    index: BM25Index, labels: Sequence[dict[str, str]], k: int = 5
) -> dict[str, Any]:
    """Score BM25 against ``labels``: recall@k, MRR, and every miss."""
    if k <= 0:
        raise ValueError("k must be positive")
    if not labels:
        raise ValueError("no labels to evaluate")
    stats = index.stats()
    if stats["chunks"] == 0:
        raise ValueError(
            "the retrieval index is empty; ingest the corpus first with "
            "`graile knowledge ingest <path>`"
        )
    found = 0
    reciprocal = 0.0
    misses: list[dict[str, Any]] = []
    for label in labels:
        hits = index.search(label["question"], limit=k)
        rank = next(
            (
                position
                for position, hit in enumerate(hits, start=1)
                if _is_answer(hit, label)
            ),
            None,
        )
        if rank is None:
            misses.append(
                {
                    "question": label["question"],
                    "source": label["source"],
                    "returned": [hit.path for hit in hits],
                }
            )
            continue
        found += 1
        reciprocal += 1.0 / rank
    total = len(labels)
    return {
        "questions": total,
        "found": found,
        "k": k,
        "recall_at_k": found / total,
        "mrr": reciprocal / total,
        "documents": stats["documents"],
        "chunks": stats["chunks"],
        "misses": misses,
    }
