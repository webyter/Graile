"""SQLite storage: migrations, runs, conversations, memories, backups."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from graile.storage import db
from graile.storage.store import Store


def _store(tmp_path: Path) -> Store:
    return Store(db.connect(tmp_path / "store.db"))


def test_migration_is_idempotent(tmp_path: Path):
    path = tmp_path / "graile.db"
    conn = db.connect(path)
    assert db.current_version(conn) == db.LATEST_VERSION
    conn.close()

    conn = db.connect(path)
    assert db.current_version(conn) == db.LATEST_VERSION
    counts = db.table_counts(conn)
    assert counts["runs"] == 0 and counts["memories"] == 0
    conn.close()


def test_v1_database_migrates_without_losing_conversations(tmp_path: Path):
    path = tmp_path / "v1.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at REAL NOT NULL)"
    )
    for statement in db.V1_STATEMENTS:
        conn.execute(statement)
    conn.execute("INSERT INTO schema_migrations(version, applied_at) VALUES (1, 0)")
    conn.execute(
        "INSERT INTO conversations(title, model, created_at, updated_at) VALUES ('keep', '', 1, 1)"
    )
    conn.commit()
    conn.close()

    conn = db.connect(path)
    assert db.current_version(conn) == db.LATEST_VERSION
    assert conn.execute("SELECT title FROM conversations").fetchone()["title"] == "keep"
    assert db.table_counts(conn)["feedback_corrections"] == 0
    assert db.table_counts(conn)["response_ratings"] == 0
    conn.close()


def test_v2_corrections_migrate_to_unlike_ratings(tmp_path: Path):
    path = tmp_path / "v2.db"
    conn = sqlite3.connect(path)
    for statement in db.V1_STATEMENTS + db.V2_STATEMENTS:
        conn.execute(statement)
    conn.execute(
        "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at REAL NOT NULL)"
    )
    conn.executemany(
        "INSERT INTO schema_migrations(version, applied_at) VALUES (?, 0)",
        [(1,), (2,)],
    )
    conn.execute(
        "INSERT INTO conversations(title, created_at, updated_at) VALUES ('keep', 1, 1)"
    )
    conn.execute(
        "INSERT INTO messages(conversation_id, role, content, created_at) "
        "VALUES (1, 'user', 'What is two plus two?', 2)"
    )
    conn.execute(
        "INSERT INTO messages(conversation_id, role, content, created_at) "
        "VALUES (1, 'assistant', 'Five.', 3)"
    )
    conn.execute(
        "INSERT INTO feedback_corrections "
        "(conversation_id, assistant_message_id, prompt, original_response, correction, "
        "created_at, updated_at) VALUES (1, 2, 'What is two plus two?', 'Five.', 'Four.', 4, 5)"
    )
    conn.commit()
    conn.close()

    conn = db.connect(path)
    row = conn.execute("SELECT prompt, response, rating FROM response_ratings").fetchone()
    assert tuple(row) == ("What is two plus two?", "Five.", -1)
    assert db.table_counts(conn)["feedback_corrections"] == 1
    conn.close()


def test_newer_schema_is_refused(tmp_path: Path):
    path = tmp_path / "newer.db"
    conn = db.connect(path)
    conn.execute(
        "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)",
        (db.LATEST_VERSION + 1, 0.0),
    )
    conn.close()
    with pytest.raises(ValueError, match="newer Graile"):
        db.connect(path)


def test_memory_roundtrip_and_recall(tmp_path: Path):
    with _store(tmp_path) as store:
        store.add_memory(
            "The user prefers British spelling in documentation.",
            kind="preference",
            importance=0.9,
        )
        store.add_memory("The project directory is called Graile.", kind="fact", importance=0.4)
        assert len(store.list_memories()) == 2

        hits = store.search_memories("British spelling in documentation")
        assert hits and hits[0]["kind"] == "preference"
        assert store.list_memories()[0]["uses"] == 1, "recall marks the memory as used"

        assert store.search_memories("nothing shares these words here") == []
        assert store.forget_memory(hits[0]["id"])
        assert len(store.list_memories()) == 1


def test_a_memory_is_stored_once(tmp_path: Path):
    with _store(tmp_path) as store:
        first = store.add_memory("keep me once", importance=0.2)
        second = store.add_memory("keep me once", importance=0.8)
        assert first["id"] == second["id"]
        assert second["importance"] == pytest.approx(0.8)
        assert len(store.list_memories()) == 1


def test_conversations_keep_messages_and_delete_them(tmp_path: Path):
    with _store(tmp_path) as store:
        created = store.create_conversation()
        first = store.add_message(created["id"], "user", "Why is the river quiet?")
        assert first["title"].startswith("Why is the river quiet?")
        store.add_message(created["id"], "assistant", "Because it is early.")
        conversation = store.conversation(created["id"])
        assert [message["role"] for message in conversation["messages"]] == [
            "user",
            "assistant",
        ]
        assert store.list_conversations()[0]["messages"] == 2
        assert store.delete_conversation(created["id"])
        assert store.conversation(created["id"]) is None
        assert store.counts()["messages"] == 0, "messages go with the conversation"


def test_ratings_form_same_prompt_preference_pairs_and_cascade(tmp_path: Path):
    with _store(tmp_path) as store:
        conversations = []
        answers = []
        for answer_text in ("Five.", "Four."):
            conversation = store.create_conversation()
            conversations.append(conversation)
            store.add_message(conversation["id"], "user", "What is two plus two?")
            answers.append(store.add_message(conversation["id"], "assistant", answer_text))

        assert store.rate_response(
            conversations[0]["id"], answers[0]["id"], -1
        )["rating"] == -1
        assert store.rate_response(
            conversations[1]["id"], answers[1]["id"], 1
        )["rating"] == 1
        assert store.feedback_summary() == {"likes": 1, "unlikes": 1, "pairs_ready": 1}
        pair = store.preference_pairs()[0]
        assert pair["prompt"] == "What is two plus two?"
        assert pair["chosen"] == "Four."
        assert pair["rejected"] == "Five."
        assert store.conversation(conversations[0]["id"])["messages"][-1]["rating"] == -1
        assert store.rate_response(conversations[0]["id"], 99999, 1) is None
        with pytest.raises(ValueError, match="rating"):
            store.rate_response(conversations[0]["id"], answers[0]["id"], 0)

        store.delete_conversation(conversations[0]["id"])
        assert store.feedback_summary() == {"likes": 1, "unlikes": 0, "pairs_ready": 0}


def test_sync_imports_real_metrics_once(tmp_path: Path, graile_home: Path):
    run_dir = graile_home / "checkpoints" / "unit-run-20240101-000000"
    run_dir.mkdir(parents=True)
    records = [
        {
            "event": "step",
            "step": 1,
            "loss": 4.0,
            "tokens_seen": 512,
            "tokens_per_second": 100.0,
            "wall_time": 1000.0,
        },
        {
            "event": "step",
            "step": 2,
            "loss": 3.5,
            "tokens_seen": 1024,
            "tokens_per_second": 120.0,
            "wall_time": 1001.0,
        },
        {"event": "eval", "step": 2, "val_loss": 3.6, "wall_time": 1001.5},
    ]
    (run_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records), encoding="utf-8"
    )
    with _store(tmp_path) as store:
        store.sync_runs()
        store.sync_runs()
        run = store.run("unit-run")
        assert run is not None
        assert run["steps"] == 2
        assert run["tokens_seen"] == 1024
        assert run["best_val_loss"] == pytest.approx(3.6)
        assert len(store.metrics("unit-run")) == 3, "records are imported once"


def test_conversation_consolidation_is_extractive_and_idempotent(tmp_path: Path):
    with _store(tmp_path) as store:
        created = store.create_conversation()
        store.add_message(created["id"], "user", "Why is the river quiet in the morning?")
        store.add_message(
            created["id"], "assistant", "Because the valley blocks the wind."
        )
        memory = store.consolidate_conversation(created["id"])
        assert memory is not None
        assert memory["source"] == f"conversation:{created['id']}"
        assert memory["kind"] == "conversation"
        assert "river" in memory["text"] and "valley" in memory["text"]

        again = store.consolidate_conversation(created["id"])
        assert again is not None and again["id"] == memory["id"]
        assert len(store.list_memories(kind="conversation")) == 1

        assert len(store.consolidate_all(min_messages=2)) == 1
        assert store.consolidate_all(min_messages=10) == []


def test_backup_is_a_consistent_copy(tmp_path: Path):
    with _store(tmp_path) as store:
        store.add_memory("backup me", importance=0.3)
        written = store.backup(tmp_path / "copy.db")
    assert written.exists() and written.stat().st_size > 0
    other = db.connect(written)
    assert db.table_counts(other)["memories"] == 1
    other.close()
