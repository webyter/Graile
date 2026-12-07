"""PyTorch/transformers fallback engine.

Kept for environments where llama.cpp cannot be provisioned. The default
backend is ``llama-server``; see ``server.llama_server``.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from typing import AsyncIterator

from .engine import EngineNotReady, GenParams, Stats

DEFAULT_FALLBACK_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


class TransformersEngine:
    def __init__(
        self,
        model_id: str = DEFAULT_FALLBACK_MODEL,
        dtype: str = "bfloat16",
        max_context_tokens: int = 6144,
    ) -> None:
        self.model_id = model_id
        self.dtype_name = dtype
        self.max_context_tokens = max_context_tokens
        self.tokenizer = None
        self.model = None
        self.device = "cpu"
        self.load_error: str | None = None
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._last_tps = 0.0

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        try:
            torch.set_num_threads(max(1, (os.cpu_count() or 2)))
            dtype = getattr(torch, self.dtype_name, torch.float32)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self.model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=dtype)
            self.model.eval()
            self.dtype_name = str(self.model.dtype).replace("torch.", "")
            self._ready.set()
        except Exception as exc:  # surfaced through /api/health
            self.load_error = f"{type(exc).__name__}: {exc}"
            raise

    def load_in_background(self) -> threading.Thread:
        thread = threading.Thread(target=self._safe_load, name="model-loader", daemon=True)
        thread.start()
        return thread

    def _safe_load(self) -> None:
        try:
            self.load()
        except Exception:
            pass  # stored in self.load_error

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
            "backend": "transformers",
            "device": self.device,
            "dtype": self.dtype_name,
            "quant": self.dtype_name,
            "threads": max(1, os.cpu_count() or 1),
            "gpu_layers": 0,
            "context_tokens": self.max_context_tokens,
            "tokens_per_second": self._last_tps,
            "error": self.load_error,
        }

    def _encode(self, messages: list[dict], budget: int):
        """Trim history from the oldest end, then apply the chat template."""
        tokenizer = self.tokenizer
        system = [m for m in messages if m["role"] == "system"]
        rest = [m for m in messages if m["role"] != "system"]

        kept: list[dict] = []
        used = 0
        for message in reversed(rest):
            cost = len(tokenizer(message["content"], add_special_tokens=False)["input_ids"]) + 8
            if kept and used + cost > budget:
                break
            kept.append(message)
            used += cost
        kept.reverse()

        prompt_messages = system[:1] + kept
        return tokenizer.apply_chat_template(
            prompt_messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )

    async def stream_chat(
        self,
        messages: list[dict],
        params: GenParams,
        cancel: threading.Event | None = None,
        tools: list[dict] | None = None,
    ) -> AsyncIterator[tuple[str, dict]]:
        if not self.ready:
            raise EngineNotReady(self.load_error or "The model is still warming up.")

        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        cancel = cancel or threading.Event()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        result: dict = {}

        def emit(kind: str, payload: dict) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, (kind, payload))

        class StopOnCancel(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs) -> bool:  # type: ignore[override]
                return cancel.is_set()

        def worker() -> None:
            try:
                with self._lock:
                    budget = max(256, self.max_context_tokens - params.max_new_tokens)
                    enc = self._encode(messages, budget)
                    prompt_tokens = int(enc["input_ids"].shape[1])

                    streamer = TextIteratorStreamer(
                        self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=180.0
                    )
                    kwargs = dict(
                        **enc,
                        max_new_tokens=params.max_new_tokens,
                        pad_token_id=self.tokenizer.eos_token_id,
                        streamer=streamer,
                        stopping_criteria=StoppingCriteriaList([StopOnCancel()]),
                    )
                    if params.temperature > 0:
                        kwargs.update(
                            do_sample=True,
                            temperature=params.temperature,
                            top_p=params.top_p,
                            repetition_penalty=params.repetition_penalty,
                        )
                    else:
                        kwargs.update(do_sample=False, repetition_penalty=params.repetition_penalty)

                    started = time.perf_counter()

                    def run() -> None:
                        with torch.inference_mode():
                            out = self.model.generate(**kwargs)
                        result["completion_tokens"] = int(out.shape[1] - prompt_tokens)

                    thread = threading.Thread(target=run, name="generator", daemon=True)
                    thread.start()

                    for piece in streamer:
                        if piece:
                            emit("delta", {"text": piece})

                    thread.join(timeout=30)
                    elapsed = max(1e-6, time.perf_counter() - started)
                    stats = Stats(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=result.get("completion_tokens", 0),
                        seconds=elapsed,
                        tokens_per_second=result.get("completion_tokens", 0) / elapsed,
                    )
                    self._last_tps = stats.tokens_per_second
                    emit("done", {**stats.as_dict(), "cancelled": cancel.is_set()})
            except Exception as exc:  # keep the stream well-formed on failure
                emit("error", {"message": f"{type(exc).__name__}: {exc}"})

        threading.Thread(target=worker, name="stream", daemon=True).start()

        while True:
            try:
                kind, payload = await asyncio.wait_for(queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                if cancel.is_set():
                    return
                continue
            yield kind, payload
            if kind in ("done", "error"):
                return

    async def complete(self, messages: list[dict], params: GenParams, cancel=None) -> str:
        pieces: list[str] = []
        async for kind, payload in self.stream_chat(messages, params, cancel):
            if kind == "delta":
                pieces.append(payload.get("text", ""))
            elif kind == "error":
                raise RuntimeError(payload.get("message", "generation failed"))
        return "".join(pieces)

    async def tokenize(self, text: str) -> int:
        if self.tokenizer is None:
            return max(1, len(text) // 4)
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    async def embeddings(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError("Embeddings require the llama-server backend")

    async def shutdown(self) -> None:
        return None
