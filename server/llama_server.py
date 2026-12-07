"""Managed llama.cpp ``llama-server`` process and OpenAI-compatible client."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import socket
import time
from collections import deque
from contextlib import aclosing, suppress
from pathlib import Path
from typing import AsyncIterator

import httpx

from .config import ROOT, Settings
from .engine import EngineNotReady, GenParams
from .models import ResolvedModel, resolve_model

log = logging.getLogger("graile.llama")

DEFAULT_CTX = 8192


def find_llama_server(settings: Settings) -> Path:
    candidates = [
        settings.llama_server,
        shutil.which("llama-server"),
        str(ROOT / ".tools" / "llama" / "llama-server"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return path
    raise FileNotFoundError(
        "llama-server was not found. Run ./scripts/bootstrap.sh, or set GRAILE_LLAMA_SERVER."
    )


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LlamaServer:
    """A single llama-server child process."""

    def __init__(
        self,
        settings: Settings,
        model_path: Path,
        *,
        embeddings: bool = False,
        ctx: int | None = None,
    ) -> None:
        self.settings = settings
        self.model_path = Path(model_path)
        self.embedding_mode = embeddings
        self.ctx = int(ctx or settings.ctx)
        self.binary = find_llama_server(settings)
        self.port = 0
        self.proc: asyncio.subprocess.Process | None = None
        self._drain_task: asyncio.Task | None = None
        self._log: deque[str] = deque(maxlen=80)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    def tail(self, lines: int = 12) -> str:
        return "\n".join(list(self._log)[-lines:])

    async def start(self) -> None:
        self.port = free_port()
        command = [
            str(self.binary),
            "-m",
            str(self.model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-c",
            str(self.ctx),
            "-t",
            str(max(1, self.settings.threads)),
            "-ngl",
            str(max(0, self.settings.gpu_layers)),
            "--jinja",
            "-fa",
            "on",
            "--cache-prompt",
            "--no-webui",
        ]
        if self.embedding_mode:
            command += ["--embeddings", "--pooling", "mean"]
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"{self.binary.parent}:{env.get('LD_LIBRARY_PATH', '')}"
        log.info("starting %s", " ".join(command))
        self.proc = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        self._drain_task = asyncio.create_task(self._drain())
        await self._wait_health()

    async def _drain(self) -> None:
        assert self.proc and self.proc.stderr
        while True:
            line = await self.proc.stderr.readline()
            if not line:
                break
            text = line.decode("utf-8", "replace").rstrip()
            if text:
                self._log.append(text)

    async def _wait_health(self, timeout: float = 240.0) -> None:
        deadline = time.monotonic() + timeout
        async with httpx.AsyncClient(timeout=2.0) as client:
            while time.monotonic() < deadline:
                if self.proc is None or self.proc.returncode is not None:
                    raise RuntimeError(
                        f"llama-server exited with {self.proc.returncode if self.proc else '?'}\n{self.tail()}"
                    )
                try:
                    response = await client.get(f"{self.base_url}/health")
                    if response.status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.4)
        raise TimeoutError(f"llama-server did not become ready\n{self.tail()}")

    async def stop(self) -> None:
        if self._drain_task:
            self._drain_task.cancel()
            self._drain_task = None
        if self.proc is None:
            return
        if self.proc.returncode is None:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), timeout=15)
            except asyncio.TimeoutError:
                self.proc.kill()
                await self.proc.wait()
        self.proc = None

    async def chat_stream(
        self,
        messages: list[dict],
        params: GenParams,
        tools: list[dict] | None = None,
        cancel=None,
    ) -> AsyncIterator[tuple[str, dict]]:
        payload = {
            "model": "graile",
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": params.max_new_tokens,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "min_p": params.min_p,
            "repeat_penalty": params.repetition_penalty,
            "seed": params.seed,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": bool(params.thinking)},
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        started = time.perf_counter()
        usage: dict = {}
        timings: dict = {}
        tool_calls: dict[int, dict] = {}
        cancelled = False
        stream_ended = False
        finish_reason: str | None = None

        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream(
                    "POST", f"{self.base_url}/v1/chat/completions", json=payload
                ) as response:
                    if response.status_code != 200:
                        body = (await response.aread()).decode("utf-8", "replace")
                        yield "error", {"message": f"llama-server {response.status_code}: {body[:400]}"}
                        return
                    async for line in response.aiter_lines():
                        if cancel is not None and cancel.is_set():
                            cancelled = True
                            break
                        if not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            stream_ended = True
                            break
                        try:
                            chunk = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        if chunk.get("timings"):
                            timings = chunk["timings"]
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        reason = choice.get("finish_reason")
                        if reason in ("stop", "length", "tool_calls", "content_filter"):
                            finish_reason = reason
                        delta = choice.get("delta") or {}
                        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                        if reasoning:
                            yield "reasoning", {"text": reasoning}
                        content = delta.get("content")
                        if content:
                            yield "delta", {"text": content}
                        for call in delta.get("tool_calls") or []:
                            index = int(call.get("index", 0))
                            acc = tool_calls.setdefault(
                                index, {"id": "", "name": "", "arguments": ""}
                            )
                            if call.get("id"):
                                acc["id"] = call["id"]
                            function = call.get("function") or {}
                            if function.get("name"):
                                acc["name"] = function["name"]
                            if function.get("arguments"):
                                acc["arguments"] += function["arguments"]
        except httpx.HTTPError as exc:
            yield "error", {"message": f"llama-server connection failed: {exc}"}
            return

        cancelled = cancelled or (cancel is not None and cancel.is_set())
        if not cancelled and not stream_ended and finish_reason is None:
            yield "error", {"message": "The model connection closed before the reply finished."}
            return

        if not cancelled and finish_reason in (None, "tool_calls", "stop"):
            for call in tool_calls.values():
                if call["name"]:
                    yield "tool_call", call

        prompt_tokens = max(
            int(timings.get("prompt_n") or 0),
            int(usage.get("prompt_tokens") or usage.get("prompt_tokens_total") or 0),
        )
        completion_tokens = max(
            int(timings.get("predicted_n") or 0),
            int(usage.get("completion_tokens") or 0),
        )
        elapsed = max(1e-6, time.perf_counter() - started)
        tps = float(timings.get("predicted_per_second") or 0.0)
        if not tps and completion_tokens:
            tps = completion_tokens / elapsed
        yield "done", {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "seconds": round(elapsed, 3),
            "tokens_per_second": round(tps, 2),
            "cancelled": cancelled,
            "finish_reason": None if cancelled else finish_reason,
        }

    async def complete(self, messages: list[dict], params: GenParams) -> str:
        payload = {
            "model": "graile",
            "messages": messages,
            "stream": False,
            "max_tokens": params.max_new_tokens,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "min_p": params.min_p,
            "repeat_penalty": params.repetition_penalty,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": bool(params.thinking)},
        }
        async with httpx.AsyncClient(timeout=180.0) as client:
            response = await client.post(f"{self.base_url}/v1/chat/completions", json=payload)
            response.raise_for_status()
            data = response.json()
        return data["choices"][0]["message"].get("content") or ""

    async def embeddings(self, texts: list[str]) -> list[list[float]]:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{self.base_url}/v1/embeddings",
                json={"model": "embed", "input": texts},
            )
            response.raise_for_status()
            data = response.json()
        items = sorted(data.get("data", []), key=lambda item: item.get("index", 0))
        return [item["embedding"] for item in items]

    async def tokenize(self, text: str) -> int:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(f"{self.base_url}/tokenize", json={"content": text})
            response.raise_for_status()
            data = response.json()
        return len(data.get("tokens", []))


class LlamaServerEngine:
    """Engine backed by a managed llama-server process."""

    def __init__(self, settings: Settings, model_ref: str | None = None) -> None:
        self.settings = settings
        self.model: ResolvedModel = resolve_model(settings, model_ref)
        self.model_id = self.model.id
        self.server: LlamaServer | None = None
        self.load_error: str | None = None
        self._ready = False
        self._load_task: asyncio.Task | None = None
        self._switch_lock = asyncio.Lock()
        self._last_tps = 0.0

    @property
    def ready(self) -> bool:
        return self._ready and self.server is not None and self.server.alive

    def load_in_background(self) -> object:
        if self._load_task is not None:
            return self._load_task
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            raise RuntimeError("LlamaServerEngine must be started inside the application event loop")
        self._load_task = loop.create_task(self._start())
        return self._load_task

    async def _start(self) -> None:
        server: LlamaServer | None = None
        try:
            if self.model.path is None or not self.model.path.is_file():
                raise FileNotFoundError(
                    f"{self.model.label} is not installed. Download it from Settings or run "
                    "./scripts/bootstrap.sh."
                )
            server = LlamaServer(self.settings, self.model.path)
            await server.start()
            self.server = server
            self._ready = True
            self.load_error = None
        except (Exception, asyncio.CancelledError) as exc:
            if server is not None:
                with suppress(Exception):
                    await server.stop()
            self._ready = False
            if isinstance(exc, asyncio.CancelledError):
                raise
            self.load_error = f"{type(exc).__name__}: {exc}"
            log.exception("model failed to start")

    def info(self) -> dict:
        if self.load_error:
            status = "error"
        elif self.ready:
            status = "ready"
        else:
            status = "loading"
        return {
            "status": status,
            "model": self.model_id,
            "label": self.model.label,
            "backend": "llama-server",
            "device": "cpu" if self.settings.gpu_layers == 0 else "gpu",
            "dtype": "gguf",
            "quant": self.model.quant,
            "threads": self.settings.threads,
            "gpu_layers": self.settings.gpu_layers,
            "context_tokens": self.settings.ctx,
            "tokens_per_second": self._last_tps,
            "error": self.load_error,
        }

    async def stream_chat(
        self,
        messages: list[dict],
        params: GenParams,
        cancel=None,
        tools: list[dict] | None = None,
    ) -> AsyncIterator[tuple[str, dict]]:
        if not self.ready:
            raise EngineNotReady(self.load_error or "The model is still warming up.")
        assert self.server is not None
        async with aclosing(self.server.chat_stream(messages, params, tools, cancel)) as stream:
            async for kind, payload in stream:
                if kind == "done":
                    self._last_tps = float(payload.get("tokens_per_second") or 0.0)
                yield kind, payload

    async def switch_model(self, model_id: str) -> dict:
        async with self._switch_lock:
            resolved = resolve_model(self.settings, model_id)
            if resolved.path is None or not resolved.path.is_file():
                raise FileNotFoundError(
                    f"{resolved.label} is not installed. Download it first."
                )
            if self._load_task is not None and not self._load_task.done():
                await asyncio.shield(self._load_task)
            if self.ready and self.model == resolved:
                return self.info()
            previous = self.model
            restore = self.ready
            self._ready = False
            if self.server:
                await self.server.stop()
            self.server = None
            self.model = resolved
            self.model_id = resolved.id
            self.load_error = None
            await self._start()
            if self.ready:
                self._last_tps = 0.0
                return self.info()
            problem = self.load_error or "model failed to start"
            if restore:
                self.model = previous
                self.model_id = previous.id
                self.load_error = None
                await self._start()
                if self.ready:
                    raise RuntimeError(f"{resolved.label} could not start. Previous model restored.")
                raise RuntimeError(f"{problem}; previous model could not restart: {self.load_error}")
            raise RuntimeError(problem)

    async def complete(self, messages: list[dict], params: GenParams) -> str:
        if not self.ready or not self.server:
            raise EngineNotReady(self.load_error or "The model is still warming up.")
        return await self.server.complete(messages, params)

    async def embeddings(self, texts: list[str]) -> list[list[float]]:
        if not self.ready or not self.server:
            raise EngineNotReady(self.load_error or "The model is still warming up.")
        return await self.server.embeddings(texts)

    async def tokenize(self, text: str) -> int:
        if not self.ready or not self.server:
            return max(1, len(text) // 4)
        return await self.server.tokenize(text)

    async def shutdown(self) -> None:
        if self._load_task is not None and not self._load_task.done():
            self._load_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._load_task
        self._load_task = None
        if self.server:
            await self.server.stop()
        self.server = None
        self._ready = False
