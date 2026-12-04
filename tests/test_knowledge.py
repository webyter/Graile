"""The retrieval index: chunking, BM25 ranking, replacement and deletion."""

from __future__ import annotations

from pathlib import Path

from graile.knowledge.index import BM25Index, chunk_text, terms
from graile.storage import db
from graile.storage.store import Store


def _index(tmp_path: Path) -> BM25Index:
    return BM25Index(db.connect(tmp_path / "index.db"))


def test_chunking_keeps_every_paragraph_and_never_overlaps():
    paragraphs = [f"Paragraph {index} " + "word " * 40 for index in range(6)]
    text = "\n\n".join(paragraphs)
    chunks = chunk_text(text, target_chars=300)
    assert len(chunks) >= 2
    assert all(chunk.strip() for chunk in chunks)
    joined = " ".join(" ".join(chunks).split())
    for index in range(6):
        assert f"Paragraph {index}" in joined


def test_terms_are_casefolded_words():
    assert terms("Graile GRAILE graile") == ["graile", "graile", "graile"]
    assert terms("a b cc") == ["cc"], "single letters are not terms"


def test_search_ranks_the_matching_passage_first(tmp_path: Path):
    index = _index(tmp_path)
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
    hits = index.search("mountain road")
    assert hits
    assert "mountain road" in hits[0].to_dict()["text"].lower()


def test_reingesting_a_path_replaces_it(tmp_path: Path):
    index = _index(tmp_path)
    index.ingest("/notes/a.txt", "a.txt", "alpha beta gamma")
    index.ingest("/notes/a.txt", "a.txt", "alpha beta gamma delta")
    assert index.stats()["documents"] == 1
    assert len(index.documents()) == 1
    assert len(index.search("delta")) == 1


def test_deleting_a_document_removes_its_postings(tmp_path: Path):
    index = _index(tmp_path)
    written = index.ingest("/notes/b.txt", "b.txt", "quasar nebula")
    assert index.search("quasar")
    assert index.delete_document(int(written["document_id"]))
    assert index.search("quasar") == []
    assert index.stats()["unique_terms"] == 0


def test_store_ingests_a_file_and_recalls_it_with_a_memory(tmp_path: Path):
    notes = tmp_path / "notes.md"
    notes.write_text(
        "# Rivers\n\nThe river was quiet in the morning.\n\n"
        "## Mountains\n\nSnow covers the mountain pass.\n",
        encoding="utf-8",
    )
    with Store(db.connect(tmp_path / "context.db")) as store:
        store.add_memory(
            "The user prefers British spelling.", kind="preference", importance=0.8
        )
        written = store.ingest(notes)
        assert written and written[0]["chunks"] >= 1
        context = store.context_for("quiet river and British spelling")
        kinds = {item["kind"] for item in context}
        assert "document" in kinds and "memory" in kinds
        assert any("quiet" in item["text"] for item in context)
