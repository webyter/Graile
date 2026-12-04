"""Retrieval evaluation: recall@k and MRR against a labelled question set."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from graile.knowledge.evaluate import evaluate_retrieval, load_labels
from graile.knowledge.index import BM25Index
from graile.storage import db


def _index(tmp_path: Path) -> BM25Index:
    index = BM25Index(db.connect(tmp_path / "eval.db"))
    index.ingest(
        "/corpus/rivers.txt",
        "rivers.txt",
        "The river was quiet in the morning.\n\nThe mountain road climbs steeply.",
    )
    index.ingest(
        "/corpus/mountains.txt",
        "mountains.txt",
        "Snow covers the mountain pass in winter.",
    )
    index.ingest(
        "/corpus/primes.txt",
        "primes.txt",
        "A prime number has no divisors other than one and itself.",
    )
    return index


def test_labelled_questions_score_recall_and_mrr(tmp_path: Path):
    labels = [
        {"question": "quiet river", "source": "/corpus/rivers.txt", "contains": "quiet"},
        {"question": "mountain pass", "source": "/corpus/mountains.txt", "contains": ""},
        {
            "question": "prime divisors",
            "source": "/corpus/primes.txt",
            "contains": "divisors",
        },
    ]
    report = evaluate_retrieval(_index(tmp_path), labels, k=3)
    assert report["questions"] == 3
    assert report["found"] == 3
    assert report["recall_at_k"] == 1.0
    assert report["mrr"] > 0.0
    assert report["misses"] == []


def test_a_missed_label_is_reported_not_hidden(tmp_path: Path):
    labels = [{"question": "quiet river", "source": "/corpus/nowhere.txt"}]
    report = evaluate_retrieval(_index(tmp_path), labels, k=3)
    assert report["recall_at_k"] == 0.0
    assert report["mrr"] == 0.0
    assert report["misses"] and report["misses"][0]["returned"]


def test_empty_index_and_empty_labels_are_refused(tmp_path: Path):
    empty = BM25Index(db.connect(tmp_path / "empty.db"))
    with pytest.raises(ValueError, match="empty"):
        evaluate_retrieval(empty, [{"question": "x", "source": "/a"}])

    blank = tmp_path / "labels.jsonl"
    blank.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no labels"):
        load_labels(blank)

    malformed = tmp_path / "bad.jsonl"
    malformed.write_text(json.dumps({"question": "x"}), encoding="utf-8")
    with pytest.raises(ValueError, match="source"):
        load_labels(malformed)
