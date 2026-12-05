"""SQLite storage: one database file under ``storage/``, WAL, explicit migrations.

Why SQLite rather than Postgres or Redis: Graile is a single-user, offline
program. One file can be copied, backed up with ``VACUUM INTO`` and deleted, and
it needs no daemon to start before the thing that uses it. WAL mode lets the
dashboard read while a training process writes.

Migrations are a numbered list, each applied once and recorded in
``schema_migrations``. A database written by a newer Graile is refused rather
than opened and quietly mis-read.

Every connection enables ``foreign_keys`` and uses ``Row``, so deleting a
conversation really deletes its messages and callers can address columns by
name.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from graile.core import paths

DB_NAME = "graile.db"

# Bump this and append a migration; never edit an applied one.
LATEST_VERSION = 3

V1_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE runs (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        directory TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'unknown',
        preset TEXT NOT NULL DEFAULT '',
        started_at REAL,
        updated_at REAL,
        steps INTEGER NOT NULL DEFAULT 0,
        tokens_seen INTEGER NOT NULL DEFAULT 0,
        best_val_loss REAL,
        notes TEXT NOT NULL DEFAULT ''
    )
    """,
    """
    CREATE TABLE run_metrics (
        run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        event TEXT NOT NULL,
        step INTEGER,
        wall_time REAL NOT NULL,
        payload TEXT NOT NULL,
        PRIMARY KEY (run_id, event, wall_time)
    )
    """,
    """
    CREATE TABLE conversations (
        id INTEGER PRIMARY KEY,
        title TEXT NOT NULL DEFAULT '',
        model TEXT NOT NULL DEFAULT '',
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
    """
    CREATE TABLE messages (
        id INTEGER PRIMARY KEY,
        conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        tokens INTEGER NOT NULL DEFAULT 0,
        created_at REAL NOT NULL
    )
    """,
    "CREATE INDEX messages_by_conversation ON messages(conversation_id, id)",
    """
    CREATE TABLE memories (
        id INTEGER PRIMARY KEY,
        text TEXT NOT NULL UNIQUE,
        kind TEXT NOT NULL DEFAULT 'note',
        importance REAL NOT NULL DEFAULT 0.5,
        source TEXT NOT NULL DEFAULT '',
        created_at REAL NOT NULL,
        used_at REAL,
        uses INTEGER NOT NULL DEFAULT 0
    )
    """,
    """
    CREATE TABLE documents (
        id INTEGER PRIMARY KEY,
        path TEXT NOT NULL UNIQUE,
        title TEXT NOT NULL,
        bytes INTEGER NOT NULL,
        chunks INTEGER NOT NULL,
        digest TEXT NOT NULL,
        indexed_at REAL NOT NULL
    )
    """,
    """
    CREATE TABLE chunks (
        id INTEGER PRIMARY KEY,
        document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        ordinal INTEGER NOT NULL,
        text TEXT NOT NULL,
        length INTEGER NOT NULL
    )
    """,
    "CREATE INDEX chunks_by_document ON chunks(document_id, ordinal)",
    """
    CREATE TABLE terms (
        term TEXT PRIMARY KEY,
        df INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE postings (
        term TEXT NOT NULL,
        chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
        tf INTEGER NOT NULL,
        PRIMARY KEY (term, chunk_id)
    )
    """,
    "CREATE INDEX postings_by_chunk ON postings(chunk_id)",
    """
    CREATE TABLE sessions (
        token TEXT PRIMARY KEY,
        csrf TEXT NOT NULL,
        created_at REAL NOT NULL,
        expires_at REAL NOT NULL,
        ip TEXT NOT NULL DEFAULT ''
    )
    """,
)

V2_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE feedback_corrections (
        id INTEGER PRIMARY KEY,
        conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        assistant_message_id INTEGER NOT NULL UNIQUE REFERENCES messages(id) ON DELETE CASCADE,
        prompt TEXT NOT NULL,
        original_response TEXT NOT NULL,
        correction TEXT NOT NULL,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
)

V3_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE response_ratings (
        id INTEGER PRIMARY KEY,
        conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        assistant_message_id INTEGER NOT NULL UNIQUE REFERENCES messages(id) ON DELETE CASCADE,
        prompt TEXT NOT NULL,
        response TEXT NOT NULL,
        rating INTEGER NOT NULL CHECK (rating IN (-1, 1)),
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
    "CREATE INDEX response_ratings_by_prompt ON response_ratings(prompt)",
    """
    INSERT INTO response_ratings
        (conversation_id, assistant_message_id, prompt, response, rating, created_at, updated_at)
    SELECT conversation_id, assistant_message_id, prompt, original_response, -1, created_at, updated_at
    FROM feedback_corrections
    WHERE 1
    ON CONFLICT(assistant_message_id) DO NOTHING
    """,
)

MIGRATIONS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (1, V1_STATEMENTS),
    (2, V2_STATEMENTS),
    (3, V3_STATEMENTS),
)


def database_path() -> Path:
    """The database file used unless a caller passes another one."""
    return paths.storage_dir() / DB_NAME


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    """Open (and migrate) the database. ``:memory:`` is accepted for tests."""
    target = Path(path) if path is not None else database_path()
    if str(target) != ":memory:":
        target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        str(target),
        timeout=15.0,
        isolation_level=None,  # explicit transactions only
        check_same_thread=False,  # FastAPI and the CLI share one Store
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    migrate(conn)
    return conn


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def _applied(conn: sqlite3.Connection) -> set[int]:
    if not _has_table(conn, "schema_migrations"):
        return set()
    return {int(row["version"]) for row in conn.execute("SELECT version FROM schema_migrations")}


def current_version(conn: sqlite3.Connection) -> int:
    versions = _applied(conn)
    return max(versions, default=0)


def migrate(conn: sqlite3.Connection) -> int:
    """Apply every migration the database has not seen. Returns the version.

    Each migration runs inside one transaction, so a failure leaves the database
    at the previous version instead of half-migrated.
    """
    applied = _applied(conn)
    newest = max(applied, default=0)
    if newest > LATEST_VERSION:
        raise ValueError(
            f"this database was written by a newer Graile (schema {newest}, "
            f"this build understands {LATEST_VERSION}); upgrade Graile before using it"
        )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        "version INTEGER PRIMARY KEY, applied_at REAL NOT NULL)"
    )
    for version, statements in MIGRATIONS:
        if version in applied:
            continue
        conn.execute("BEGIN")
        try:
            for statement in statements:
                conn.execute(statement)
            conn.execute(
                "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                (version, time.time()),
            )
        except Exception:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")
    return current_version(conn)


def backup(target: str | Path | None = None, conn: sqlite3.Connection | None = None) -> Path:
    """Write a consistent copy with ``VACUUM INTO``, atomically renamed.

    ``VACUUM INTO`` reads through a single transaction, so a copy taken while
    training writes is never a torn file. The copy is written beside the
    destination first and renamed, so a failure cannot replace a good backup.
    """
    close_after = conn is None
    connection = conn or connect()
    destination = (
        Path(target)
        if target is not None
        else paths.storage_dir() / "backups" / time.strftime("graile-%Y%m%d-%H%M%S.db")
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.unlink(missing_ok=True)
    try:
        connection.execute("VACUUM INTO ?", (str(temporary),))
    finally:
        if close_after:
            connection.close()
    temporary.replace(destination)
    return destination


def table_counts(conn: sqlite3.Connection) -> dict[str, int]:
    """Row counts per table, for the dashboard's System page."""
    names = [
        "runs",
        "run_metrics",
        "conversations",
        "messages",
        "feedback_corrections",
        "response_ratings",
        "memories",
        "documents",
        "chunks",
        "terms",
        "sessions",
    ]
    counts: dict[str, int] = {}
    for name in names:
        if not _has_table(conn, name):
            counts[name] = 0
            continue
        counts[name] = int(conn.execute(f"SELECT COUNT(*) AS n FROM {name}").fetchone()["n"])
    return counts
