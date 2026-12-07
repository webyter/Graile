"""Dependency-light SQLite vector store for document chunks."""

from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from pathlib import Path

import numpy as np


class VectorStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def _init(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    chunks INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    dim INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS chunks_document ON chunks(document_id);
                """
            )

    def add_document(self, name: str, size: int, texts: list[str], vectors: list[list[float]]) -> dict:
        if len(texts) != len(vectors):
            raise ValueError("texts and vectors must be the same length")
        document_id = uuid.uuid4().hex
        created = time.time()
        with self._lock, self._connect() as connection:
            connection.execute(
                "INSERT INTO documents(id, name, size, created_at, chunks) VALUES (?, ?, ?, ?, ?)",
                (document_id, name, size, created, len(texts)),
            )
            connection.executemany(
                "INSERT INTO chunks(id, document_id, idx, text, embedding, dim) VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        uuid.uuid4().hex,
                        document_id,
                        index,
                        text,
                        np.asarray(vector, dtype=np.float32).tobytes(),
                        len(vector),
                    )
                    for index, (text, vector) in enumerate(zip(texts, vectors))
                ],
            )
        return {
            "id": document_id,
            "name": name,
            "size": size,
            "chunks": len(texts),
            "created_at": created,
        }

    def list_documents(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, name, size, created_at, chunks FROM documents ORDER BY created_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_document(self, document_id: str) -> dict | None:
        with self._connect() as connection:
            document = connection.execute(
                "SELECT id, name, size, created_at, chunks FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if not document:
                return None
            chunks = connection.execute(
                "SELECT idx, text FROM chunks WHERE document_id = ? ORDER BY idx", (document_id,)
            ).fetchall()
        return {**dict(document), "chunk_texts": [row["text"] for row in chunks]}

    def delete_document(self, document_id: str) -> bool:
        with self._lock, self._connect() as connection:
            cursor = connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            connection.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            return cursor.rowcount > 0

    def search(
        self, vector: list[float], limit: int = 4, *, document_ids: list[str] | None = None
    ) -> list[dict]:
        if document_ids == []:
            return []
        query = np.asarray(vector, dtype=np.float32)
        query_norm = float(np.linalg.norm(query)) or 1.0
        sql = (
            "SELECT c.text, c.embedding, c.idx, c.document_id, d.name AS document "
            "FROM chunks c JOIN documents d ON d.id = c.document_id"
        )
        params = ()
        if document_ids is not None:
            params = tuple(dict.fromkeys(document_ids))
            placeholders = ",".join("?" for _ in params)
            sql += f" WHERE c.document_id IN ({placeholders})"
        with self._connect() as connection:
            rows = connection.execute(sql, params).fetchall()
        scored: list[tuple[float, dict]] = []
        for row in rows:
            stored = np.frombuffer(row["embedding"], dtype=np.float32)
            if stored.size != query.size:
                continue
            denom = float(np.linalg.norm(stored)) or 1.0
            score = float(np.dot(query, stored) / (query_norm * denom))
            scored.append(
                (
                    score,
                    {
                        "document_id": row["document_id"],
                        "document": row["document"],
                        "index": row["idx"],
                        "text": row["text"],
                        "score": round(score, 4),
                    },
                )
            )
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[: max(1, limit)]]
