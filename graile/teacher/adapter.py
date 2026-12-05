"""Configurable teacher inference with local response caching and bounded retries."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

Backend = Literal["transformers", "ollama", "openai-compatible", "llama.cpp"]
_RETRYABLE_HTTP = {408, 425, 429, 500, 502, 503, 504}


class TeacherConfigurationError(RuntimeError):
    """Teacher credentials or endpoint configuration are invalid."""


@dataclass(frozen=True)
class TeacherConfig:
    backend: Backend
    model_id: str
    base_url: str = ""
    revision: str | None = None
    api_key_env: str = ""
    timeout_seconds: float = 120.0
    retries: int = 2
    temperature: float = 0.2
    max_new_tokens: int = 256
    cache_path: str = ""

    def __post_init__(self) -> None:
        if self.backend not in ("transformers", "ollama", "openai-compatible", "llama.cpp"):
            raise ValueError(f"unsupported teacher backend {self.backend!r}")
        if not self.model_id.strip():
            raise ValueError("teacher model_id is required")
        if self.backend != "transformers" and not self.base_url.strip():
            raise ValueError(f"base_url is required for the {self.backend} backend")
        if not 0.1 <= self.timeout_seconds <= 600:
            raise ValueError("timeout_seconds must be between 0.1 and 600")
        if not 0 <= self.retries <= 5:
            raise ValueError("retries must be between 0 and 5")
        if not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if not 1 <= self.max_new_tokens <= 8192:
            raise ValueError("max_new_tokens must be between 1 and 8192")

    @classmethod
    def from_env(cls) -> TeacherConfig:
        """Load explicit teacher settings without embedding credentials or model revisions."""
        backend = os.environ.get("GRAILE_TEACHER_BACKEND", "transformers").strip().lower()
        model_id = (
            os.environ.get("GRAILE_TEACHER_MODEL_ID")
            or os.environ.get("GRAILE_PRETRAINED_MODEL_ID")
            or ""
        ).strip()
        return cls(
            backend=backend,  # type: ignore[arg-type]
            model_id=model_id,
            base_url=os.environ.get("GRAILE_TEACHER_BASE_URL", "").strip(),
            revision=os.environ.get("GRAILE_TEACHER_REVISION")
            or os.environ.get("GRAILE_PRETRAINED_REVISION")
            or None,
            api_key_env=os.environ.get("GRAILE_TEACHER_API_KEY_ENV", "").strip(),
            timeout_seconds=float(os.environ.get("GRAILE_TEACHER_TIMEOUT", "120")),
            retries=int(os.environ.get("GRAILE_TEACHER_RETRIES", "2")),
            temperature=float(os.environ.get("GRAILE_TEACHER_TEMPERATURE", "0.2")),
            max_new_tokens=int(os.environ.get("GRAILE_TEACHER_MAX_NEW_TOKENS", "256")),
            cache_path=os.environ.get("GRAILE_TEACHER_CACHE", "").strip(),
        )


class TeacherAdapter:
    """Generate cached text using Transformers, Ollama or compatible HTTP endpoints."""

    def __init__(
        self,
        config: TeacherConfig,
        *,
        local_generator: Any | None = None,
        cache_path: str | Path | None = None,
    ) -> None:
        self.config = config
        self._local_generator = local_generator
        self._lock = threading.Lock()
        self._stats = {"requests": 0, "cache_hits": 0, "generated": 0, "failures": 0}
        if config.backend == "transformers" and self._local_generator is None:
            from graile.inference.pretrained import PretrainedGenerator

            self._local_generator = PretrainedGenerator.from_pretrained(
                config.model_id, revision=config.revision
            )

        if cache_path is None:
            from graile.core import paths

            configured_path = config.cache_path or os.environ.get("GRAILE_TEACHER_CACHE", "")
            cache_path = configured_path or paths.models_dir() / "teacher-responses.sqlite3"
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache = sqlite3.connect(self.cache_path, check_same_thread=False)
        self._cache.execute(
            """
            CREATE TABLE IF NOT EXISTS teacher_responses (
                cache_key TEXT PRIMARY KEY,
                response TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self._cache.commit()
        try:
            self.cache_path.chmod(0o600)
        except OSError:
            pass

    def close(self) -> None:
        with self._lock:
            self._cache.close()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self._stats)

    def _cache_key(self, prompt: str, system: str) -> str:
        value = {
            "backend": self.config.backend,
            "model_id": self.config.model_id,
            "base_url": self.config.base_url.rstrip("/"),
            "revision": self.config.revision,
            "temperature": self.config.temperature,
            "max_new_tokens": self.config.max_new_tokens,
            "system": system,
            "prompt": prompt,
        }
        return hashlib.sha256(
            json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

    def _read_cache(self, key: str) -> str | None:
        with self._lock:
            row = self._cache.execute(
                "SELECT response FROM teacher_responses WHERE cache_key = ?", (key,)
            ).fetchone()
            if row:
                self._stats["cache_hits"] += 1
                return str(row[0])
        return None

    def _write_cache(self, key: str, response: str) -> None:
        with self._lock:
            self._cache.execute(
                "INSERT OR REPLACE INTO teacher_responses(cache_key, response, created_at) "
                "VALUES (?, ?, ?)",
                (key, response, time.time()),
            )
            self._cache.commit()

    @staticmethod
    def _messages(prompt: str, system: str) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        return messages

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key_env:
            api_key = os.environ.get(self.config.api_key_env)
            if not api_key:
                raise TeacherConfigurationError(
                    f"teacher API key environment variable {self.config.api_key_env!r} is unset"
                )
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    @staticmethod
    def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(url, data=body, headers=headers, method="POST")
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _http_generate(self, prompt: str, system: str) -> str:
        base = self.config.base_url.rstrip("/")
        messages = self._messages(prompt, system)
        if self.config.backend == "ollama":
            endpoint = base if base.endswith("/api/chat") else f"{base}/api/chat"
            payload = {
                "model": self.config.model_id,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": self.config.temperature,
                    "num_predict": self.config.max_new_tokens,
                },
            }
        else:
            endpoint = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
            payload = {
                "model": self.config.model_id,
                "messages": messages,
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_new_tokens,
                "stream": False,
            }
        data = self._post_json(
            endpoint,
            payload,
            self._headers(),
            self.config.timeout_seconds,
        )
        if self.config.backend == "ollama":
            content = (data.get("message") or {}).get("content")
        else:
            choices = data.get("choices")
            content = (
                (choices[0].get("message") or {}).get("content")
                if isinstance(choices, list) and choices
                else None
            )
        if not isinstance(content, str) or not content.strip():
            raise ValueError("teacher response contained no message content")
        return content.strip()

    def _generate_once(self, prompt: str, system: str) -> str:
        if self.config.backend == "transformers":
            from graile.inference.chat import format_prompt
            from graile.inference.engine import SamplingParams

            formatted = format_prompt(
                [{"role": "user", "content": prompt}],
                system=system or None,
            )
            response = self._local_generator.generate(
                formatted,
                SamplingParams(
                    max_new_tokens=self.config.max_new_tokens,
                    temperature=self.config.temperature,
                    greedy=self.config.temperature == 0,
                ),
            )
            if not isinstance(response, str) or not response.strip():
                raise ValueError("teacher response was empty")
            return response.strip()
        return self._http_generate(prompt, system)

    def generate(self, prompt: str, *, system: str = "") -> str:
        """Return one response, retrying transient failures and caching successes."""
        if not prompt.strip():
            raise ValueError("teacher prompt cannot be empty")
        key = self._cache_key(prompt, system)
        cached = self._read_cache(key)
        if cached is not None:
            return cached
        with self._lock:
            self._stats["requests"] += 1

        last_error: Exception | None = None
        attempts_made = 0
        for attempt in range(self.config.retries + 1):
            attempts_made = attempt + 1
            try:
                response = self._generate_once(prompt, system)
                self._write_cache(key, response)
                with self._lock:
                    self._stats["generated"] += 1
                return response
            except TeacherConfigurationError as exc:
                last_error = exc
                break
            except HTTPError as exc:
                last_error = exc
                if exc.code not in _RETRYABLE_HTTP:
                    break
            except (URLError, TimeoutError, ValueError, RuntimeError) as exc:
                last_error = exc
            if attempt < self.config.retries:
                time.sleep(min(2**attempt, 8))
        with self._lock:
            self._stats["failures"] += 1
        raise RuntimeError(
            f"{self.config.backend} teacher request failed after "
            f"{attempts_made} attempt(s): {last_error}"
        ) from last_error

    def generate_batch(
        self,
        prompts: Sequence[str],
        *,
        system: str = "",
    ) -> list[str]:
        """Generate a deterministic ordered batch, reusing cached responses."""
        return [self.generate(prompt, system=system) for prompt in prompts]
