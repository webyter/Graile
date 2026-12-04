"""Text generation with incremental KV caching and streaming.

The decode loop keeps a single cache for the whole generation. When the context
fills up it re-prefills from the tail of the sequence instead of silently
producing garbage past ``max_seq_len``.

Streaming decodes the whole produced id list each step and emits only the new
characters. That is exact - a token boundary can fall inside a UTF-8 sequence,
and decoding the full list avoids ever emitting mojibake.
"""

from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import dataclass, field
from typing import Iterator, Sequence

import torch

from graile.architecture.transformer import GraileLM
from graile.core.logging import get_logger
from graile.tokenizer.vocab import Tokenizer

log = get_logger(__name__)


def _pick_device(spec: str) -> torch.device:
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if spec == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(spec)


@dataclass
class SamplingParams:
    max_new_tokens: int = 128
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    repetition_penalty: float = 1.0
    greedy: bool = False
    seed: int | None = None
    stop_sequences: tuple[str, ...] = field(default_factory=tuple)

    def validate(self) -> None:
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if self.temperature < 0:
            raise ValueError("temperature cannot be negative")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k cannot be negative")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")


class Generator:
    """Batch-size-1 generator (batch generation is a later optimisation)."""

    def __init__(
        self,
        model: GraileLM,
        tokenizer: Tokenizer,
        device: str = "auto",
        max_seq_len: int | None = None,
        compile_model: bool = False,
        num_threads: int | None = None,
        precision: str = "fp32",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = _pick_device(device)
        self.model.to(self.device)
        self.model.eval()
        self.max_seq_len = min(
            int(max_seq_len or model.config.max_seq_len), model.config.max_seq_len
        )
        if self.max_seq_len < 8:
            raise ValueError("max_seq_len is too small for generation")
        self.keep_tokens = max(8, self.max_seq_len // 2)
        self.precision = precision
        if num_threads:
            torch.set_num_threads(int(num_threads))
        if compile_model:
            try:
                self.model = torch.compile(self.model)  # type: ignore[assignment]
                log.info("torch.compile applied to the inference model")
            except Exception as exc:  # pragma: no cover - platform dependent
                log.warning("torch.compile unavailable, using eager execution: %s", exc)
        self._warmed_up = False

    # -- helpers ------------------------------------------------------------
    @contextlib.contextmanager
    def _autocast(self):
        if self.precision == "bf16":
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
                yield
        elif self.precision == "fp16":
            with torch.autocast(device_type=self.device.type, dtype=torch.float16):
                yield
        else:
            yield

    def _make_generator(self, params: SamplingParams) -> torch.Generator | None:
        if params.seed is None:
            return None
        generator = torch.Generator(device=self.device.type if self.device.type != "mps" else "cpu")
        generator.manual_seed(int(params.seed))
        return generator

    @torch.no_grad()
    def warmup(self, tokens: int = 8) -> float:
        """Run a tiny forward pass to allocate buffers; returns milliseconds."""
        ids = torch.randint(1, 200, (1, max(2, tokens)), device=self.device)
        started = time.perf_counter()
        self.model(ids, last_logits_only=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self._warmed_up = True
        return (time.perf_counter() - started) * 1000.0

    def _decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(ids, skip_special=True, errors="ignore")

    def _prepare_ids(self, prompt_ids: Sequence[int], params: SamplingParams) -> list[int]:
        ids = list(prompt_ids)
        if not ids:
            raise ValueError("prompt produced no tokens")
        budget = max(2, self.max_seq_len - params.max_new_tokens)
        if len(ids) > budget:
            ids = ids[-budget:]
        return ids

    def _sample(
        self,
        logits: torch.Tensor,
        params: SamplingParams,
        history: Sequence[int],
        generator: torch.Generator | None,
    ) -> int:
        scores = logits.detach().float().clone()
        if params.repetition_penalty != 1.0 and history:
            penalty = float(params.repetition_penalty)
            for token_id in {int(t) for t in history[-64:]}:
                if 0 <= token_id < scores.numel():
                    if scores[token_id] > 0:
                        scores[token_id] /= penalty
                    else:
                        scores[token_id] *= penalty
        if params.greedy or params.temperature <= 0:
            return int(torch.argmax(scores).item())

        scores = scores / float(params.temperature)
        if params.top_k and params.top_k > 0:
            k = min(int(params.top_k), scores.numel())
            threshold = torch.topk(scores, k).values[-1]
            scores = torch.where(
                scores < threshold, torch.full_like(scores, float("-inf")), scores
            )
        if params.top_p and params.top_p < 1.0:
            sorted_scores, sorted_indices = torch.sort(scores, descending=True)
            probs = torch.softmax(sorted_scores, dim=-1)
            cumulative = torch.cumsum(probs, dim=-1)
            keep = (cumulative - probs) < params.top_p
            keep[0] = True
            filtered = torch.where(
                keep, sorted_scores, torch.full_like(sorted_scores, float("-inf"))
            )
            scores = torch.full_like(scores, float("-inf")).scatter(0, sorted_indices, filtered)
        probs = torch.softmax(scores, dim=-1)
        if not torch.isfinite(probs).all() or float(probs.sum()) <= 0:
            return int(torch.argmax(scores).item())
        sample = torch.multinomial(probs, num_samples=1, generator=generator)
        return int(sample.item())

    # -- generation ---------------------------------------------------------
    @torch.no_grad()
    def iter_tokens(
        self,
        prompt_ids: Sequence[int],
        params: SamplingParams,
        cancel: threading.Event | None = None,
    ) -> Iterator[tuple[int, str]]:
        """Yield ``(token_id, new_text)`` pairs as generation proceeds."""
        params.validate()
        ids = self._prepare_ids(prompt_ids, params)
        cache = self.model.kv_cache(batch_size=1, device=self.device, dtype=torch.float32)
        generator = self._make_generator(params)
        produced: list[int] = []
        emitted = ""
        blocked = {self.tokenizer.eos_id, self.tokenizer.pad_id}

        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        with self._autocast():
            logits, _ = self.model(x, kv_cache=cache, start_pos=0, last_logits_only=True)

        for _ in range(params.max_new_tokens):
            if cancel is not None and cancel.is_set():
                return
            next_id = self._sample(logits[0, -1, :], params, ids + produced, generator)
            if next_id in blocked:
                return
            produced.append(next_id)

            full = self._decode(produced)
            stop_at: int | None = None
            for stop in params.stop_sequences:
                if not stop:
                    continue
                index = full.find(stop)
                if index != -1 and (stop_at is None or index < stop_at):
                    stop_at = index
            limit = len(full) if stop_at is None else stop_at
            if limit > len(emitted):
                delta = full[len(emitted) : limit]
                emitted = full[:limit]
                yield next_id, delta
            if stop_at is not None:
                return

            if cache.length >= self.max_seq_len:
                tail = (ids + produced)[-self.keep_tokens :]
                cache.reset()
                with self._autocast():
                    logits, _ = self.model(
                        torch.tensor([tail], dtype=torch.long, device=self.device),
                        kv_cache=cache,
                        start_pos=0,
                        last_logits_only=True,
                    )
            else:
                with self._autocast():
                    logits, _ = self.model(
                        torch.tensor([[next_id]], dtype=torch.long, device=self.device),
                        kv_cache=cache,
                        start_pos=cache.length,
                        last_logits_only=True,
                    )

    def stream(
        self,
        prompt: str | Sequence[int],
        params: SamplingParams | None = None,
        cancel: threading.Event | None = None,
    ) -> Iterator[str]:
        params = params or SamplingParams()
        prompt_ids = (
            self.tokenizer.encode(prompt, allow_special=True)
            if isinstance(prompt, str)
            else list(prompt)
        )
        for _, delta in self.iter_tokens(prompt_ids, params, cancel=cancel):
            if delta:
                yield delta

    def generate(
        self,
        prompt: str | Sequence[int],
        params: SamplingParams | None = None,
        cancel: threading.Event | None = None,
    ) -> str:
        return "".join(self.stream(prompt, params, cancel=cancel))

    def complete(self, text: str, params: SamplingParams | None = None) -> str:
        """Raw continuation of ``text`` with no chat template applied."""
        return self.generate(text, params)

    def __repr__(self) -> str:
        return (
            f"Generator(device={self.device}, ctx={self.max_seq_len}, "
            f"precision={self.precision})"
        )
