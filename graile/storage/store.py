"""Read and write every table the service and the CLI share.

The store is the only place that knows SQL. Endpoints and commands call
methods that return plain dictionaries, so the HTTP layer holds no query
strings and the CLI and the API cannot drift apart.

Training writes its own ``metrics.jsonl`` and checkpoints, as it did before
this layer existed; ``sync_runs`` imports that history into the database
(idempotently, by wall time) so the dashboard reads one place instead of
walking the filesystem per request.
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from graile.core import paths
from graile.core.logging import get_logger
from graile.knowledge import ingest as ingest_module
from graile.knowledge.index import BM25Index, terms
from graile.storage import db
from graile.training.metrics import load_metrics, summarize

log = get_logger(__name__)

# A run whose metrics stopped arriving this long ago is idle, not active.
RUN_ACTIVE_SECONDS = 180.0
MEMORY_MAX_CHARS = 4000


def _now() -> float:
    return time.time()


class Store:
    """Thread-safe access to the Graile database.

    FastAPI serves requests from a thread pool and the CLI opens the same file
    from another process. One lock per process, plus SQLite's own WAL locking,
    keeps writes from interleaving; readers never block each other.
    """

    def __init__(self, connection: sqlite3.Connection | None = None) -> None:
        self.conn = connection or db.connect()
        self._lock = threading.RLock()
        self._knowledge = BM25Index(self.conn)

    # -- lifecycle ----------------------------------------------------------
    @property
    def knowledge(self) -> BM25Index:
        return self._knowledge

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def counts(self) -> dict[str, int]:
        with self._lock:
            return db.table_counts(self.conn)

    def backup(self, target: str | Path | None = None) -> Path:
        with self._lock:
            return db.backup(target, conn=self.conn)

    # -- runs ---------------------------------------------------------------
    def sync_runs(self) -> int:
        """Import new metrics from every run directory. Returns how many."""
        base = paths.checkpoints_dir()
        if not base.exists():
            return 0
        touched = 0
        for directory in sorted(path for path in base.iterdir() if path.is_dir()):
            try:
                self._sync_run(directory)
                touched += 1
            except Exception as exc:  # noqa: BLE001 - one broken run, not all
                log.warning("could not import run %s: %s", directory.name, exc)
        return touched

    def _sync_run(self, directory: Path) -> None:
        records = load_metrics(directory / "metrics.jsonl")
        with self._lock:
            row = self.conn.execute(
                "SELECT id FROM runs WHERE name = ?", (directory.name,)
            ).fetchone()
            if row is None:
                cursor = self.conn.execute(
                    "INSERT INTO runs(name, directory, updated_at) VALUES (?, ?, ?)",
                    (directory.name, str(directory), _now()),
                )
                run_id = int(cursor.lastrowid or 0)
            else:
                run_id = int(row["id"])
                self.conn.execute(
                    "UPDATE runs SET directory = ? WHERE id = ?", (str(directory), run_id)
                )
            mark = self.conn.execute(
                "SELECT MAX(wall_time) AS mark FROM run_metrics WHERE run_id = ?", (run_id,)
            ).fetchone()["mark"]
            for record in records:
                wall_time = float(record.get("wall_time", 0.0))
                if mark is not None and wall_time <= float(mark):
                    continue
                self.conn.execute(
                    "INSERT OR IGNORE INTO run_metrics(run_id, event, step, wall_time, payload) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        run_id,
                        str(record.get("event", "step")),
                        record.get("step"),
                        wall_time,
                        json.dumps(record),
                    ),
                )
            summary = summarize(records)
            last_wall = max((float(r.get("wall_time", 0.0)) for r in records), default=_now())
            self.conn.execute(
                "UPDATE runs SET steps = ?, tokens_seen = ?, best_val_loss = ?, "
                "updated_at = ?, status = ? WHERE id = ?",
                (
                    int(summary.get("last_step") or 0),
                    int(summary.get("tokens_seen") or 0),
                    summary.get("best_val_loss"),
                    last_wall if records else _now(),
                    self._status_for(directory.name, last_wall if records else None),
                    run_id,
                ),
            )

    def _status_for(self, run_name: str, last_wall: float | None) -> str:
        """Derive the state from the control file and the metrics clock."""
        control = paths.control_dir() / f"{run_name}.json"
        if control.exists():
            try:
                action = json.loads(control.read_text(encoding="utf-8")).get("action")
            except json.JSONDecodeError:
                action = None
            if action == "pause":
                return "pausing"
            if action == "stop":
                return "stopping"
        if last_wall is None:
            return "no metrics"
        return "active" if _now() - last_wall < RUN_ACTIVE_SECONDS else "idle"

    def _run_row(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "name": str(row["name"]),
            "directory": str(row["directory"]),
            "status": str(row["status"]),
            "preset": str(row["preset"]),
            "started_at": row["started_at"],
            "updated_at": row["updated_at"],
            "steps": int(row["steps"]),
            "tokens_seen": int(row["tokens_seen"]),
            "best_val_loss": row["best_val_loss"],
            "notes": str(row["notes"]),
        }

    def list_runs(self) -> list[dict[str, Any]]:
        self.sync_runs()
        with self._lock:
            rows = list(
                self.conn.execute(
                    "SELECT * FROM runs ORDER BY COALESCE(updated_at, 0) DESC, name"
                )
            )
        return [self._run_row(row) for row in rows]

    def run_id(self, name: str) -> tuple[int, str] | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT id, name FROM runs WHERE name = ?", (name,)
            ).fetchone()
            if row is None:
                row = self.conn.execute(
                    "SELECT id, name FROM runs WHERE name LIKE ? "
                    "ORDER BY COALESCE(updated_at, 0) DESC LIMIT 1",
                    (f"{name}%",),
                ).fetchone()
        if row is None:
            return None
        return int(row["id"]), str(row["name"])

    def run(self, name: str) -> dict[str, Any] | None:
        self.sync_runs()
        found = self.run_id(name)
        if found is None:
            return None
        run_id, resolved = found
        with self._lock:
            row = self.conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        payload = self._run_row(row)
        payload["name"] = resolved
        payload["checkpoints"] = self.checkpoints(resolved)
        payload["metrics"] = self.metrics(resolved, limit=200)
        return payload

    def metrics(
        self, name: str, *, limit: int = 400, event: str | None = None
    ) -> list[dict[str, Any]]:
        found = self.run_id(name)
        if found is None:
            return []
        run_id, _ = found
        limit = max(1, min(int(limit), 5000))
        with self._lock:
            if event:
                rows = list(
                    self.conn.execute(
                        "SELECT event, step, wall_time, payload FROM run_metrics "
                        "WHERE run_id = ? AND event = ? ORDER BY wall_time DESC LIMIT ?",
                        (run_id, event, limit),
                    )
                )
            else:
                rows = list(
                    self.conn.execute(
                        "SELECT event, step, wall_time, payload FROM run_metrics "
                        "WHERE run_id = ? ORDER BY wall_time DESC LIMIT ?",
                        (run_id, limit),
                    )
                )
        records = []
        for row in rows:
            record = json.loads(str(row["payload"]))
            records.append(record)
        records.reverse()
        return records

    def checkpoints(self, name: str) -> list[dict[str, Any]]:
        from graile.training.checkpoint import find_run_dir, list_checkpoints

        try:
            directory = find_run_dir(name)
        except FileNotFoundError:
            return []
        found = []
        for info in list_checkpoints(directory):
            found.append(
                {
                    "name": info.name,
                    "path": str(info.path),
                    "step": int(info.step),
                    "tokens_seen": int(info.tokens_seen),
                    "val_loss": getattr(info, "val_loss", None),
                    "size_bytes": int(info.size_bytes),
                    "sha256": str(info.sha256),
                    "created_at": float(info.created_at),
                }
            )
        return found

    def control(self, name: str, action: str) -> dict[str, Any]:
        from graile.training.checkpoint import find_run_dir
        from graile.training.control import ControlChannel

        directory = find_run_dir(name)
        channel = ControlChannel(directory.name)
        channel.request(action)
        return {"run": directory.name, "action": action}

    # -- conversations ------------------------------------------------------
    def create_conversation(self, title: str = "", model: str = "") -> dict[str, Any]:
        now = _now()
        with self._lock:
            cursor = self.conn.execute(
                "INSERT INTO conversations(title, model, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (title.strip()[:120], model, now, now),
            )
            conversation_id = int(cursor.lastrowid or 0)
        return self.conversation(conversation_id) or {}

    def list_conversations(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = list(
                self.conn.execute(
                    "SELECT c.*, (SELECT COUNT(*) FROM messages m "
                    "WHERE m.conversation_id = c.id) AS messages "
                    "FROM conversations c ORDER BY c.updated_at DESC LIMIT ?",
                    (max(1, min(int(limit), 500)),),
                )
            )
        return [
            {
                "id": int(row["id"]),
                "title": str(row["title"]),
                "model": str(row["model"]),
                "created_at": float(row["created_at"]),
                "updated_at": float(row["updated_at"]),
                "messages": int(row["messages"]),
            }
            for row in rows
        ]

    def conversation(self, conversation_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM conversations WHERE id = ?", (int(conversation_id),)
            ).fetchone()
            if row is None:
                return None
            messages = list(
                self.conn.execute(
                    "SELECT m.*, r.rating FROM messages m "
                    "LEFT JOIN response_ratings r ON r.assistant_message_id = m.id "
                    "WHERE m.conversation_id = ? ORDER BY m.id",
                    (int(conversation_id),),
                )
            )
        return {
            "id": int(row["id"]),
            "title": str(row["title"]),
            "model": str(row["model"]),
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
            "messages": [
                {
                    "id": int(message["id"]),
                    "role": str(message["role"]),
                    "content": str(message["content"]),
                    "tokens": int(message["tokens"]),
                    "created_at": float(message["created_at"]),
                    "rating": int(message["rating"]) if message["rating"] is not None else None,
                }
                for message in messages
            ],
        }

    def add_message(
        self, conversation_id: int, role: str, content: str, tokens: int = 0
    ) -> dict[str, Any] | None:
        now = _now()
        with self._lock:
            exists = self.conn.execute(
                "SELECT title FROM conversations WHERE id = ?", (int(conversation_id),)
            ).fetchone()
            if exists is None:
                return None
            cursor = self.conn.execute(
                "INSERT INTO messages(conversation_id, role, content, tokens, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (int(conversation_id), role, content, int(tokens), now),
            )
            message_id = int(cursor.lastrowid or 0)
            title = str(exists["title"])
            if not title and role == "user":
                title = content.strip().splitlines()[0][:60] if content.strip() else ""
            self.conn.execute(
                "UPDATE conversations SET updated_at = ?, title = ? WHERE id = ?",
                (now, title, int(conversation_id)),
            )
        return {
            "id": message_id,
            "conversation_id": int(conversation_id),
            "role": role,
            "content": content,
            "tokens": int(tokens),
            "created_at": now,
            "title": title,
        }

    def rename_conversation(self, conversation_id: int, title: str) -> bool:
        with self._lock:
            cursor = self.conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (title.strip()[:120], _now(), int(conversation_id)),
            )
        return cursor.rowcount > 0

    def delete_conversation(self, conversation_id: int) -> bool:
        with self._lock:
            cursor = self.conn.execute(
                "DELETE FROM conversations WHERE id = ?", (int(conversation_id),)
            )
        return cursor.rowcount > 0

    def rate_response(
        self, conversation_id: int, assistant_message_id: int, rating: int
    ) -> dict[str, Any] | None:
        if rating not in (-1, 1):
            raise ValueError("rating must be 1 (like) or -1 (unlike)")
        with self._lock:
            assistant = self.conn.execute(
                "SELECT content FROM messages "
                "WHERE id = ? AND conversation_id = ? AND role = 'assistant'",
                (int(assistant_message_id), int(conversation_id)),
            ).fetchone()
            if assistant is None:
                return None
            prompt = self.conn.execute(
                "SELECT content FROM messages "
                "WHERE conversation_id = ? AND id < ? AND role = 'user' "
                "ORDER BY id DESC LIMIT 1",
                (int(conversation_id), int(assistant_message_id)),
            ).fetchone()
            if prompt is None:
                raise ValueError("the assistant reply has no preceding user message")

            now = _now()
            self.conn.execute(
                "INSERT INTO response_ratings "
                "(conversation_id, assistant_message_id, prompt, response, rating, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(assistant_message_id) DO UPDATE SET "
                "prompt = excluded.prompt, response = excluded.response, "
                "rating = excluded.rating, updated_at = excluded.updated_at",
                (
                    int(conversation_id),
                    int(assistant_message_id),
                    str(prompt["content"]),
                    str(assistant["content"]),
                    int(rating),
                    now,
                    now,
                ),
            )
            row = self.conn.execute(
                "SELECT id, created_at, updated_at FROM response_ratings "
                "WHERE assistant_message_id = ?",
                (int(assistant_message_id),),
            ).fetchone()
        return {
            "id": int(row["id"]),
            "conversation_id": int(conversation_id),
            "assistant_message_id": int(assistant_message_id),
            "rating": int(rating),
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
        }

    def feedback_ratings(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = list(
                self.conn.execute(
                    "SELECT id, conversation_id, assistant_message_id, prompt, response, "
                    "rating, created_at, updated_at FROM response_ratings ORDER BY id"
                )
            )
        return [
            {
                "id": int(row["id"]),
                "conversation_id": int(row["conversation_id"]),
                "assistant_message_id": int(row["assistant_message_id"]),
                "prompt": str(row["prompt"]),
                "response": str(row["response"]),
                "rating": int(row["rating"]),
                "created_at": float(row["created_at"]),
                "updated_at": float(row["updated_at"]),
            }
            for row in rows
        ]

    def preference_pairs(self) -> list[dict[str, Any]]:
        groups: dict[str, dict[str, Any]] = {}
        for item in self.feedback_ratings():
            prompt = " ".join(str(item["prompt"]).split())
            key = prompt.casefold()
            group = groups.setdefault(key, {"prompt": prompt, "likes": [], "unlikes": []})
            bucket = "likes" if item["rating"] == 1 else "unlikes"
            group[bucket].append(item)

        pairs: list[dict[str, Any]] = []
        for group in groups.values():
            unlikes = list(group["unlikes"])
            for liked in group["likes"]:
                rejected_index = next(
                    (
                        index
                        for index, unliked in enumerate(unlikes)
                        if str(unliked["response"]).strip()
                        != str(liked["response"]).strip()
                    ),
                    None,
                )
                if rejected_index is None:
                    continue
                unliked = unlikes.pop(rejected_index)
                pairs.append(
                    {
                        "prompt": group["prompt"],
                        "chosen": str(liked["response"]),
                        "rejected": str(unliked["response"]),
                        "liked_message_id": int(liked["assistant_message_id"]),
                        "unliked_message_id": int(unliked["assistant_message_id"]),
                    }
                )
        return pairs

    def feedback_summary(self) -> dict[str, int]:
        ratings = self.feedback_ratings()
        return {
            "likes": sum(item["rating"] == 1 for item in ratings),
            "unlikes": sum(item["rating"] == -1 for item in ratings),
            "pairs_ready": len(self.preference_pairs()),
        }

    # -- memories -----------------------------------------------------------
    def add_memory(
        self,
        text: str,
        kind: str = "note",
        importance: float = 0.5,
        source: str = "",
    ) -> dict[str, Any]:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("a memory cannot be empty")
        if len(cleaned) > MEMORY_MAX_CHARS:
            raise ValueError(f"a memory is limited to {MEMORY_MAX_CHARS} characters")
        kind = (kind or "note").strip()[:32]
        importance = min(1.0, max(0.0, float(importance)))
        with self._lock:
            self.conn.execute(
                "INSERT INTO memories(text, kind, importance, source, created_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(text) DO UPDATE SET kind = excluded.kind, "
                "importance = MAX(memories.importance, excluded.importance)",
                (cleaned, kind, importance, source, _now()),
            )
            row = self.conn.execute(
                "SELECT * FROM memories WHERE text = ?", (cleaned,)
            ).fetchone()
        return self._memory_row(row)

    def _memory_row(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "text": str(row["text"]),
            "kind": str(row["kind"]),
            "importance": float(row["importance"]),
            "source": str(row["source"]),
            "created_at": float(row["created_at"]),
            "used_at": row["used_at"],
            "uses": int(row["uses"]),
        }

    def list_memories(self, limit: int = 100, kind: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if kind:
                rows = list(
                    self.conn.execute(
                        "SELECT * FROM memories WHERE kind = ? "
                        "ORDER BY importance DESC, created_at DESC LIMIT ?",
                        (kind, max(1, min(int(limit), 500))),
                    )
                )
            else:
                rows = list(
                    self.conn.execute(
                        "SELECT * FROM memories "
                        "ORDER BY importance DESC, created_at DESC LIMIT ?",
                        (max(1, min(int(limit), 500)),),
                    )
                )
        return [self._memory_row(row) for row in rows]

    def search_memories(self, query: str, limit: int = 6) -> list[dict[str, Any]]:
        """Rank memories by term overlap, importance and recency.

        Terms carry half the score: a memory that shares no word with the
        question is not recalled however important it is, and an important
        memory without a matching word still surfaces ahead of an unimportant
        one that matches equally.
        """
        query_terms = {term for term in terms(query)}
        if not query_terms:
            return []
        with self._lock:
            rows = list(self.conn.execute("SELECT * FROM memories"))
        scored: list[tuple[float, sqlite3.Row]] = []
        for row in rows:
            memory_terms = {term for term in terms(str(row["text"]))}
            if not memory_terms:
                continue
            overlap = len(query_terms & memory_terms) / math.sqrt(len(memory_terms))
            overlap = min(1.0, overlap / math.sqrt(len(query_terms)) * 1.4)
            if overlap <= 0.0:
                continue
            age_days = max(0.0, (_now() - float(row["created_at"])) / 86400.0)
            recency = math.exp(-age_days / 30.0)
            score = 0.55 * overlap + 0.30 * float(row["importance"]) + 0.15 * recency
            scored.append((score, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        chosen = scored[: max(1, min(int(limit), 100))]
        found: list[dict[str, Any]] = []
        for score, row in chosen:
            payload = self._memory_row(row)
            payload["score"] = round(score, 4)
            found.append(payload)
        if found:
            ids = [int(payload["id"]) for payload in found]
            marks = ",".join("?" for _ in ids)
            with self._lock:
                self.conn.execute(
                    f"UPDATE memories SET uses = uses + 1, used_at = ? WHERE id IN ({marks})",
                    [_now(), *ids],
                )
        return found

    def forget_memory(self, memory_id: int) -> bool:
        with self._lock:
            cursor = self.conn.execute(
                "DELETE FROM memories WHERE id = ?", (int(memory_id),)
            )
        return cursor.rowcount > 0

    def consolidate_conversation(
        self, conversation_id: int, max_chars: int = 600
    ) -> dict[str, Any] | None:
        """Fold one conversation into one memory, extractively.

        Not a model-written summary: it keeps the first question and the last
        answer, collapsed to a single paragraph, because that is what a later
        turn can use and it needs no loaded model. A learned summariser is a
        later stage; this deterministic form always works offline.

        Repeated consolidation is idempotent: ``add_memory`` upserts on the
        text, so the same conversation yields the same memory row.
        """
        conversation = self.conversation(int(conversation_id))
        if conversation is None:
            return None
        messages = conversation["messages"]
        first_user = next((row for row in messages if row["role"] == "user"), None)
        last_assistant = next(
            (row for row in reversed(messages) if row["role"] == "assistant"), None
        )
        if first_user is None or last_assistant is None:
            return None
        title = str(conversation["title"] or "conversation")
        text = f"{title}. {first_user['content']} -> {last_assistant['content']}"
        text = " ".join(text.split())[: max(120, int(max_chars))]
        return self.add_memory(
            text,
            kind="conversation",
            importance=0.4,
            source=f"conversation:{int(conversation_id)}",
        )

    def consolidate_all(
        self, min_messages: int = 4, max_chars: int = 600
    ) -> list[dict[str, Any]]:
        """Consolidate every conversation with at least ``min_messages``."""
        found: list[dict[str, Any]] = []
        for summary in self.list_conversations(limit=500):
            if int(summary["messages"]) < max(2, int(min_messages)):
                continue
            memory = self.consolidate_conversation(
                int(summary["id"]), max_chars=max_chars
            )
            if memory is not None:
                found.append(memory)
        return found

    # -- knowledge ----------------------------------------------------------
    def ingest(self, path: str | Path) -> list[dict[str, Any]]:
        """Index a file or a directory. This is reading, not filtering."""
        with self._lock:
            results = ingest_module.ingest_path(self._knowledge, path)
        return [result.to_dict() for result in results]

    def documents(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._knowledge.documents()

    def search_knowledge(self, query: str, limit: int = 6) -> list[dict[str, Any]]:
        with self._lock:
            hits = self._knowledge.search(query, limit=limit)
        return [hit.to_dict() for hit in hits]

    def forget_document(self, document_id: int) -> bool:
        with self._lock:
            return self._knowledge.delete_document(int(document_id))

    def knowledge_stats(self) -> dict[str, Any]:
        with self._lock:
            return self._knowledge.stats()

    def evaluate_retrieval(
        self, labels: list[dict[str, str]], k: int = 5
    ) -> dict[str, Any]:
        """Recall@k and MRR on a labelled question set, over this index."""
        from graile.knowledge import evaluate as retrieval_eval

        with self._lock:
            return retrieval_eval.evaluate_retrieval(self._knowledge, labels, k=k)

    # -- context ------------------------------------------------------------
    def context_for(
        self, question: str, *, memories: int = 4, passages: int = 5
    ) -> list[dict[str, Any]]:
        """Everything retrieval can offer for one question, in one list."""
        from graile.knowledge.index import combine_with_memory

        with self._lock:
            hits = self._knowledge.search(question, limit=passages)
        recalled = self.search_memories(question, limit=memories)
        return combine_with_memory(hits, recalled)

    def __repr__(self) -> str:
        counts = self.counts()
        return (
            f"Store(runs={counts['runs']}, conversations={counts['conversations']}, "
            f"memories={counts['memories']}, documents={counts['documents']})"
        )
