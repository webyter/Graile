"""Engine protocol and shared generation types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import AsyncIterator, Protocol, runtime_checkable


class EngineNotReady(RuntimeError):
    pass


@dataclass(frozen=True)
class GenParams:
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 40
    min_p: float = 0.05
    max_new_tokens: int = 512
    repetition_penalty: float = 1.05
    seed: int = -1
    thinking: bool = False


@dataclass
class Stats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    tokens_per_second: float = 0.0

    def as_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "seconds": round(self.seconds, 3),
            "tokens_per_second": round(self.tokens_per_second, 2),
        }


@runtime_checkable
class Engine(Protocol):
    model_id: str

    @property
    def ready(self) -> bool: ...

    def info(self) -> dict: ...

    def load_in_background(self) -> object: ...

    def stream_chat(
        self,
        messages: list[dict],
        params: GenParams,
        cancel=None,
        tools: list[dict] | None = None,
    ) -> AsyncIterator[tuple[str, dict]]: ...
