"""A local BM25 index over your own files, stored in the SQLite database.

Retrieval here is lexical, not neural, and that is a deliberate limitation:
Graile may not download a pretrained embedding model, and a randomly
initialised transformer produces vectors that are worse than BM25 for finding a
passage that mentions a word. So the index is Okapi BM25 over words, with the
inverted index (``terms``, ``postings``) and the passages (``chunks``) in the
same SQLite file as everything else.

Words, not BPE tokens: term frequency matters at word granularity, and the
tokenizer's merges would split the same word differently in different contexts.
The word tokenizer is documented below and is stable across corpus changes -
if it changed, the index would have to be rebuilt, so it must not.

Chunks never overlap: an overlapping chunk would be returned twice for one
answer and would double-count its terms in the average length.
"""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

K1 = 1.2
B = 0.75
DEFAULT_CHUNK_CHARS = 900

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def terms(text: str) -> list[str]:
    """Word terms, casefolded and NFKC-normalised, single characters dropped."""
    normalised = unicodedata.normalize("NFKC", text).casefold()
    return [word for word in _WORD_RE.findall(normalised) if len(word) > 1]


def chunk_text(text: str, target_chars: int = DEFAULT_CHUNK_CHARS) -> list[str]:
    """Split prose into passages of about ``target_chars``.

    Paragraph boundaries are preferred; a paragraph longer than the target is
    split on whitespace later. Blank strings are never returned, so every
    chunk has at least one term.
    """
    target_chars = max(120, int(target_chars))
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not paragraphs:
        paragraphs = [text.strip()] if text.strip() else []
    chunks: list[str] = []
    buffer = ""
    for paragraph in paragraphs:
        if len(paragraph) > target_chars:
            if buffer:
                chunks.append(buffer)
                buffer = ""
            chunks.extend(_split_long(paragraph, target_chars))
            continue
        candidate = f"{buffer}\n\n{paragraph}" if buffer else paragraph
        if len(candidate) <= target_chars:
            buffer = candidate
        else:
            chunks.append(buffer)
            buffer = paragraph
    if buffer:
        chunks.append(buffer)
    return [chunk for chunk in chunks if terms(chunk)]


def _split_long(paragraph: str, target_chars: int) -> list[str]:
    words = paragraph.split()
    parts: list[str] = []
    current: list[str] = []
    length = 0
    for word in words:
        if current and length + len(word) + 1 > target_chars:
            parts.append(" ".join(current))
            current, length = [], 0
        current.append(word)
        length += len(word) + 1
    if current:
        parts.append(" ".join(current))
    return parts


@dataclass
class SearchHit:
    chunk_id: int
    document_id: int
    path: str
    title: str
    ordinal: int
    text: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "path": self.path,
            "title": self.title,
            "ordinal": self.ordinal,
            "text": self.text,
            "score": round(self.score, 4),
        }


class BM25Index:
    """Read and write the inverted index kept in the Graile database."""

    def __init__(self, conn: sqlite3.Connection, chunk_chars: int = DEFAULT_CHUNK_CHARS) -> None:
        self.conn = conn
        self.chunk_chars = int(chunk_chars)

    # -- writing ------------------------------------------------------------
    def ingest(self, path: str, title: str, text: str) -> dict[str, Any]:
        """Index one file, replacing any earlier version of the same path.

        Replacing rather than appending is what keeps repeated ``ingest`` calls
        idempotent, which a watcher or a retried request depends on.
        """
        digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
        self.remove_path(path)
        pieces = chunk_text(text, self.chunk_chars)
        now = time.time()
        cursor = self.conn.execute(
            "INSERT INTO documents(path, title, bytes, chunks, digest, indexed_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (path, title, len(text.encode("utf-8", errors="ignore")), len(pieces), digest, now),
        )
        document_id = int(cursor.lastrowid or 0)
        term_total = 0
        for ordinal, piece in enumerate(pieces):
            piece_terms = terms(piece)
            cursor = self.conn.execute(
                "INSERT INTO chunks(document_id, ordinal, text, length) VALUES (?, ?, ?, ?)",
                (document_id, ordinal, piece, len(piece_terms)),
            )
            chunk_id = int(cursor.lastrowid or 0)
            counts: dict[str, int] = {}
            for term in piece_terms:
                counts[term] = counts.get(term, 0) + 1
            for term, frequency in counts.items():
                self.conn.execute(
                    "INSERT INTO postings(term, chunk_id, tf) VALUES (?, ?, ?)",
                    (term, chunk_id, frequency),
                )
                self.conn.execute(
                    "INSERT INTO terms(term, df) VALUES (?, 1) "
                    "ON CONFLICT(term) DO UPDATE SET df = df + 1",
                    (term,),
                )
            term_total += len(counts)
        return {
            "document_id": document_id,
            "path": path,
            "title": title,
            "chunks": len(pieces),
            "unique_terms": term_total,
            "indexed_at": now,
        }

    def remove_path(self, path: str) -> bool:
        row = self.conn.execute("SELECT id FROM documents WHERE path = ?", (path,)).fetchone()
        if row is None:
            return False
        return self.delete_document(int(row["id"]))

    def delete_document(self, document_id: int) -> bool:
        exists = self.conn.execute(
            "SELECT 1 FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
        if exists is None:
            return False
        for row in self.conn.execute(
            "SELECT term, COUNT(*) AS n FROM postings "
            "WHERE chunk_id IN (SELECT id FROM chunks WHERE document_id = ?) "
            "GROUP BY term",
            (document_id,),
        ):
            remaining = int(row["n"])
            self.conn.execute("UPDATE terms SET df = df - ? WHERE term = ?", (remaining, row["term"]))
        self.conn.execute(
            "DELETE FROM postings WHERE chunk_id IN "
            "(SELECT id FROM chunks WHERE document_id = ?)",
            (document_id,),
        )
        self.conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
        self.conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        self.conn.execute("DELETE FROM terms WHERE df <= 0")
        return True

    # -- reading ------------------------------------------------------------
    def search(self, query: str, limit: int = 8) -> list[SearchHit]:
        query_terms = sorted({term for term in terms(query) if term})
        if not query_terms:
            return []
        totals = self.conn.execute(
            "SELECT COUNT(*) AS chunks, AVG(length) AS avgdl FROM chunks"
        ).fetchone()
        total_chunks = int(totals["chunks"] or 0)
        if total_chunks == 0:
            return []
        average_length = float(totals["avgdl"] or 0.0) or 1.0

        placeholders = ",".join("?" for _ in query_terms)
        document_frequency = {
            str(row["term"]): int(row["df"])
            for row in self.conn.execute(
                f"SELECT term, df FROM terms WHERE term IN ({placeholders})",
                query_terms,
            )
        }
        if not document_frequency:
            return []

        scores: dict[int, float] = {}
        lengths: dict[int, int] = {}
        for row in self.conn.execute(
            "SELECT p.term, p.chunk_id, p.tf, c.length FROM postings p "
            f"JOIN chunks c ON c.id = p.chunk_id WHERE p.term IN ({placeholders})",
            query_terms,
        ):
            term = str(row["term"])
            df = document_frequency.get(term, 0)
            if df <= 0:
                continue
            idf = math.log(1.0 + (total_chunks - df + 0.5) / (df + 0.5))
            tf = int(row["tf"])
            length = int(row["length"])
            chunk_id = int(row["chunk_id"])
            lengths[chunk_id] = length
            denominator = tf + K1 * (1.0 - B + B * (length / average_length))
            scores[chunk_id] = scores.get(chunk_id, 0.0) + idf * (tf * (K1 + 1.0)) / denominator

        best = sorted(scores.items(), key=lambda item: item[1], reverse=True)[: max(1, limit)]
        if not best:
            return []
        ids = [chunk_id for chunk_id, _ in best]
        marks = ",".join("?" for _ in ids)
        rows = {
            int(row["id"]): row
            for row in self.conn.execute(
                "SELECT c.id, c.document_id, c.ordinal, c.text, d.path, d.title FROM chunks c "
                f"JOIN documents d ON d.id = c.document_id WHERE c.id IN ({marks})",
                ids,
            )
        }
        hits: list[SearchHit] = []
        for chunk_id, score in best:
            row = rows.get(chunk_id)
            if row is None:
                continue
            hits.append(
                SearchHit(
                    chunk_id=chunk_id,
                    document_id=int(row["document_id"]),
                    path=str(row["path"]),
                    title=str(row["title"]),
                    ordinal=int(row["ordinal"]),
                    text=str(row["text"]),
                    score=score,
                )
            )
        return hits

    def documents(self) -> list[dict[str, Any]]:
        return [
            {
                "id": int(row["id"]),
                "path": str(row["path"]),
                "title": str(row["title"]),
                "bytes": int(row["bytes"]),
                "chunks": int(row["chunks"]),
                "digest": str(row["digest"]),
                "indexed_at": float(row["indexed_at"]),
            }
            for row in self.conn.execute(
                "SELECT id, path, title, bytes, chunks, digest, indexed_at "
                "FROM documents ORDER BY indexed_at DESC, id DESC"
            )
        ]

    def stats(self) -> dict[str, Any]:
        document = self.conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(bytes), 0) AS bytes FROM documents"
        ).fetchone()
        chunk = self.conn.execute(
            "SELECT COUNT(*) AS n, COALESCE(AVG(length), 0) AS avg FROM chunks"
        ).fetchone()
        term = self.conn.execute("SELECT COUNT(*) AS n FROM terms").fetchone()
        return {
            "documents": int(document["n"]),
            "document_bytes": int(document["bytes"]),
            "chunks": int(chunk["n"]),
            "mean_chunk_terms": round(float(chunk["avg"]), 2),
            "unique_terms": int(term["n"]),
            "chunk_chars": self.chunk_chars,
        }

    def __repr__(self) -> str:
        found = self.stats()
        return (
            f"BM25Index(documents={found['documents']}, chunks={found['chunks']}, "
            f"terms={found['unique_terms']})"
        )


def combine_with_memory(
    hits: Sequence[SearchHit], memories: Iterable[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Turn retrieved passages and recalled memories into prompt context.

    Kept here rather than in the service so the API and the CLI build the same
    context for the same question.
    """
    context: list[dict[str, Any]] = []
    for hit in hits:
        context.append(
            {
                "kind": "document",
                "source": hit.path,
                "title": hit.title,
                "text": hit.text,
                "score": round(hit.score, 4),
            }
        )
    for memory in memories:
        context.append(
            {
                "kind": "memory",
                "source": str(memory.get("kind", "note")),
                "title": "memory",
                "text": str(memory.get("text", "")),
                "score": round(float(memory.get("score", 0.0)), 4),
            }
        )
    return context
