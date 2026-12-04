"""Single-user password auth for the local service.

* The password is stored only as an Argon2id hash in ``storage/service.json``,
  written atomically with mode 0600. Argon2id is the current password-hashing
  recommendation: memory-hard, so a GPU cannot brute-force a stolen file.
* A session is a random 32-byte token in an ``HttpOnly`` cookie; the database
  holds its SHA-256, so a copy of the database does not hand out live sessions.
* State-changing requests must also carry the session's CSRF token in
  ``X-CSRF-Token``. A cookie alone would let another site POST here; the header
  cannot be set cross-origin without a CORS preflight, which this app refuses.
* Login attempts are rate limited per client address, so the one password
  cannot be guessed at wire speed.

This authenticates one person on one machine. It is not multi-user
authorisation, and it is not a substitute for keeping the service bound to
127.0.0.1.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from graile.core import paths

CONFIG_NAME = "service.json"
SESSION_COOKIE = "graile_session"
SESSION_SECONDS = 12 * 3600
MIN_PASSWORD_CHARS = 10

# Argon2id parameters: 64 MiB, three passes, two lanes. Measured on the
# reference machine at roughly a tenth of a second, which is slow enough to
# hurt an attacker and fast enough for a login form.
ARGON2_TIME_COST = 3
ARGON2_MEMORY_COST = 65536
ARGON2_PARALLELISM = 2


def config_path() -> Path:
    return paths.storage_dir() / CONFIG_NAME


def _argon2():
    try:
        from argon2 import PasswordHasher, exceptions
    except ImportError as exc:  # pragma: no cover - install-time problem
        raise RuntimeError(
            "argon2-cffi is not installed, so the service password cannot be "
            "verified. Install the pinned requirements (requirements-cpu.txt or "
            "requirements-gpu.txt) and try again."
        ) from exc
    return PasswordHasher, exceptions


def hash_password(password: str) -> str:
    """Argon2id hash, salted and formatted by argon2-cffi."""
    hasher, _ = _argon2()
    ph = hasher(
        time_cost=ARGON2_TIME_COST,
        memory_cost=ARGON2_MEMORY_COST,
        parallelism=ARGON2_PARALLELISM,
    )
    return ph.hash(password)


def verify_password(stored: str, password: str) -> bool:
    hasher, exceptions = _argon2()
    ph = hasher(
        time_cost=ARGON2_TIME_COST,
        memory_cost=ARGON2_MEMORY_COST,
        parallelism=ARGON2_PARALLELISM,
    )
    try:
        return bool(ph.verify(stored, password))
    except (exceptions.VerifyMismatchError, exceptions.VerificationError):
        return False
    except exceptions.InvalidHashError:
        return False


class Credentials:
    """The one password, or the fact that none has been set yet."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else config_path()

    def _read(self) -> dict[str, Any] | None:
        if not self.path.exists():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        return data if isinstance(data, dict) else None

    def has_password(self) -> bool:
        data = self._read()
        return bool(data and data.get("password_hash"))

    def password_hash(self) -> str | None:
        data = self._read()
        return str(data.get("password_hash")) if data and data.get("password_hash") else None

    def set_password(self, password: str) -> None:
        if len(password) < MIN_PASSWORD_CHARS:
            raise ValueError(
                f"the service password needs at least {MIN_PASSWORD_CHARS} characters"
            )
        payload = {
            "format": "graile-service-v1",
            "password_hash": hash_password(password),
            "created_at": time.time(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.chmod(0o600)
        temporary.replace(self.path)

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)

    def verify(self, password: str) -> bool:
        stored = self.password_hash()
        if not stored:
            return False
        return verify_password(stored, password)


class Sessions:
    """Server-side sessions: a random token in the cookie, its hash on disk."""

    def __init__(self, conn, seconds: int = SESSION_SECONDS) -> None:
        self.conn = conn
        self.seconds = int(seconds)
        self._lock = threading.RLock()

    @staticmethod
    def _digest(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def create(self, ip: str = "") -> dict[str, Any]:
        token = secrets.token_urlsafe(32)
        csrf = secrets.token_urlsafe(24)
        now = time.time()
        expires = now + self.seconds
        with self._lock:
            self.conn.execute(
                "INSERT INTO sessions(token, csrf, created_at, expires_at, ip) "
                "VALUES (?, ?, ?, ?, ?)",
                (self._digest(token), csrf, now, expires, ip[:64]),
            )
        return {"token": token, "csrf": csrf, "expires_at": expires}

    def get(self, token: str | None) -> dict[str, Any] | None:
        if not token:
            return None
        digest = self._digest(token)
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM sessions WHERE token = ?", (digest,)
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_at"]) <= time.time():
                self.conn.execute("DELETE FROM sessions WHERE token = ?", (digest,))
                return None
        return {
            "csrf": str(row["csrf"]),
            "created_at": float(row["created_at"]),
            "expires_at": float(row["expires_at"]),
            "ip": str(row["ip"]),
        }

    def delete(self, token: str | None) -> bool:
        if not token:
            return False
        with self._lock:
            cursor = self.conn.execute(
                "DELETE FROM sessions WHERE token = ?", (self._digest(token),)
            )
        return cursor.rowcount > 0

    def purge(self) -> int:
        with self._lock:
            cursor = self.conn.execute(
                "DELETE FROM sessions WHERE expires_at <= ?", (time.time(),)
            )
        return int(cursor.rowcount)

    def count(self) -> int:
        with self._lock:
            row = self.conn.execute(
                "SELECT COUNT(*) AS n FROM sessions WHERE expires_at > ?", (time.time(),)
            ).fetchone()
        return int(row["n"])


class RateLimiter:
    """A sliding window per key, in memory, for one process."""

    def __init__(self, limit: int, window: float) -> None:
        self.limit = max(1, int(limit))
        self.window = float(window)
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.time()
        with self._lock:
            stamps = self._events.setdefault(key, deque())
            while stamps and now - stamps[0] > self.window:
                stamps.popleft()
            if len(stamps) >= self.limit:
                return False
            stamps.append(now)
            if len(self._events) > 2048:
                self._events = {
                    name: values for name, values in self._events.items() if values
                }
            return True

    def retry_after(self, key: str) -> float:
        with self._lock:
            stamps = self._events.get(key)
            if not stamps:
                return 0.0
            return max(0.0, self.window - (time.time() - stamps[0]))
