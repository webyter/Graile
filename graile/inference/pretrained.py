"""Optional Transformers adapter for a configured teacher model."""

from __future__ import annotations

import os
import re
import threading
from typing import Any, Iterator, Sequence

import torch

from graile.core import paths
from graile.core.logging import get_logger
from graile.inference.engine import SamplingParams

log = get_logger(__name__)

_ROLE_MARKER = re.compile(r"<\|(system|user|assistant|tool)\|>\n")


def graile_prompt_to_messages(prompt: str) -> list[dict[str, str]]:
    """Translate Graile's training prompt into standard chat messages."""
    parts = _ROLE_MARKER.split(prompt)
    if len(parts) == 1:
        return [{"role": "user", "content": prompt}]

    messages: list[dict[str, str]] = []
    for index in range(1, len(parts), 2):
        role = parts[index]
        content = parts[index + 1]
        if content.endswith("<|eos|>\n"):
            content = content[: -len("<|eos|>\n")]
        elif content.endswith("<|eos|>"):
            content = content[: -len("<|eos|>")]
        if role == "tool":
            role = "user"
            content = f"Tool output:\n{content}"
        if role == "assistant" and not content:
            continue
        messages.append({"role": role, "content": content})
    return messages or [{"role": "user", "content": prompt}]


class PretrainedGenerator:
    """Drop-in streaming generation adapter for the Graile chat routes."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        model_id: str,
        revision: str | None,
        device: str = "cpu",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.revision = revision
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()
        self.max_seq_len = int(getattr(model.config, "max_position_embeddings", 32768))

    @classmethod
    def from_pretrained(
        cls,
        model_id: str | None = None,
        revision: str | None = None,
        device: str = "cpu",
    ) -> PretrainedGenerator:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "pretrained inference dependencies are missing; install Graile's "
                "Transformers dependencies"
            ) from exc

        model_id = model_id or os.environ.get("GRAILE_PRETRAINED_MODEL_ID", "").strip()
        if not model_id:
            raise RuntimeError(
                "set GRAILE_PRETRAINED_MODEL_ID or pass model_id to configure the teacher"
            )
        if revision is None:
            revision = os.environ.get("GRAILE_PRETRAINED_REVISION") or None

        cache_dir = paths.models_dir() / "huggingface"
        cache_dir.mkdir(parents=True, exist_ok=True)
        threads = int(os.environ.get("GRAILE_THREADS", "1") or "1")
        if threads > 0:
            torch.set_num_threads(threads)
        log.info("loading pretrained model %s at %s", model_id, revision or "default revision")
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            revision=revision,
            cache_dir=cache_dir,
            trust_remote_code=False,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            cache_dir=cache_dir,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        )
        return cls(model, tokenizer, model_id, revision, device=device)

    def stream(
        self,
        prompt: str | Sequence[int],
        params: SamplingParams | None = None,
        cancel: threading.Event | None = None,
    ) -> Iterator[str]:
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        params = params or SamplingParams()
        params.validate()
        if isinstance(prompt, str):
            messages = graile_prompt_to_messages(prompt)
        else:
            messages = graile_prompt_to_messages(
                self.tokenizer.decode(list(prompt), skip_special_tokens=False)
            )
        input_ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        max_input_tokens = max(1, self.max_seq_len - params.max_new_tokens)
        if input_ids.shape[1] > max_input_tokens:
            input_ids = input_ids[:, -max_input_tokens:]
        input_ids = input_ids.to(self.device)

        do_sample = not params.greedy and params.temperature > 0
        generation: dict[str, Any] = {
            "input_ids": input_ids,
            "max_new_tokens": params.max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": params.repetition_penalty,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            "use_cache": True,
            "temperature": params.temperature if do_sample else 1.0,
            "top_p": params.top_p if do_sample else 1.0,
            "top_k": (params.top_k if params.top_k > 0 else 0) if do_sample else 50,
        }

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            timeout=600,
        )
        failures: list[Exception] = []
        stop_event = threading.Event()

        class StopOnCancel(StoppingCriteria):
            def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs):
                return stop_event.is_set() or bool(cancel and cancel.is_set())

        generation["stopping_criteria"] = StoppingCriteriaList([StopOnCancel()])

        def generate() -> None:
            try:
                with torch.inference_mode():
                    self.model.generate(**generation, streamer=streamer)
            except Exception as exc:
                failures.append(exc)
                streamer.end()

        worker = threading.Thread(target=generate, name="graile-pretrained-generate", daemon=True)
        worker.start()
        completed = False
        try:
            for text in streamer:
                if text:
                    yield text
            completed = True
        finally:
            if not completed:
                stop_event.set()
            worker.join()
        if failures:
            raise RuntimeError("pretrained model generation failed") from failures[0]

    def generate(self, prompt: str, params: SamplingParams | None = None) -> str:
        return "".join(self.stream(prompt, params))

    def info(self) -> dict[str, Any]:
        return {
            "backend": "transformers",
            "model_id": self.model_id,
            "revision": self.revision,
            "device": str(self.device),
            "parameters": sum(parameter.numel() for parameter in self.model.parameters()),
        }

    def __repr__(self) -> str:
        return f"PretrainedGenerator(model={self.model_id!r}, device={self.device})"
