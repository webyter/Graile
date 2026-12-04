"""Supervised instruction training (stage D) and reasoning-style data (stage E).

The data format is one JSON object per line::

    {"messages": [{"role": "user", "content": "..."},
                  {"role": "assistant", "content": "..."}]}

Only assistant content contributes to the loss; prompts and role markers are
masked with ``-100``. The batch source exposes the same interface as a token
shard, so the pretraining loop trains instruction data unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from graile.architecture.transformer import GraileLM
from graile.core.config import ModelConfig, TrainConfig
from graile.core.logging import get_logger
from graile.inference.chat import build_supervised_example
from graile.tokenizer.vocab import Tokenizer
from graile.training.pretrain import Trainer, train_pretrain

log = get_logger(__name__)


def load_examples(path: str | Path) -> list[list[dict[str, Any]]]:
    """Read an instruction dataset; returns one message list per example."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(target)
    examples: list[list[dict[str, Any]]] = []
    with open(target, "r", encoding="utf-8", errors="replace") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                log.warning("%s:%d is not valid JSON (%s); skipped", target.name, lineno, exc)
                continue
            messages = record.get("messages")
            if not messages and "prompt" in record and "response" in record:
                messages = [
                    {"role": "user", "content": record["prompt"]},
                    {"role": "assistant", "content": record["response"]},
                ]
            if not isinstance(messages, list) or not messages:
                log.warning("%s:%d has no messages; skipped", target.name, lineno)
                continue
            cleaned = [
                {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
                for m in messages
                if isinstance(m, dict)
            ]
            if any(m["role"] == "assistant" and m["content"] for m in cleaned):
                examples.append(cleaned)
    if not examples:
        raise ValueError(f"{target} contains no usable instruction examples")
    return examples


class SFTBatchSource:
    """Masked instruction batches with the token-shard batch interface."""

    def __init__(
        self,
        examples: Sequence[Sequence[dict[str, Any]]],
        tokenizer: Tokenizer,
        seq_len: int,
        seed: int = 0,
    ) -> None:
        if seq_len < 4:
            raise ValueError("seq_len is too small for instruction training")
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.rng = np.random.default_rng(seed)
        self.encoded: list[tuple[list[int], list[int]]] = []
        skipped = 0
        for messages in examples:
            built = build_supervised_example(messages, tokenizer, self.seq_len)
            if built is None:
                skipped += 1
                continue
            ids, labels = built
            if len(ids) < 2:
                skipped += 1
                continue
            self.encoded.append((ids, labels))
        if not self.encoded:
            raise ValueError("no instruction example survived tokenisation")
        log.info("instruction data: %d usable examples (%d skipped)", len(self.encoded), skipped)

    def __len__(self) -> int:
        return len(self.encoded)

    def _build(self, indices: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        pad_id = self.tokenizer.pad_id
        longest = min(self.seq_len, max(len(self.encoded[i][0]) for i in indices))
        inputs: list[list[int]] = []
        targets: list[list[int]] = []
        for index in indices:
            ids, labels = self.encoded[index]
            ids = ids[:longest]
            labels = labels[:longest]
            x = ids[:-1]
            y = labels[1:]
            padding = (longest - 1) - len(x)
            inputs.append(x + [pad_id] * padding)
            targets.append(y + [-100] * padding)
        return (
            torch.tensor(inputs, dtype=torch.long),
            torch.tensor(targets, dtype=torch.long),
        )

    def sample_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        indices = self.rng.integers(0, len(self.encoded), size=int(batch_size))
        return self._build([int(i) for i in indices])

    def fixed_batches(
        self, batch_size: int, n_batches: int
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        batches = []
        total = len(self.encoded)
        for start in range(0, min(total, batch_size * n_batches), batch_size):
            indices = list(range(start, min(start + batch_size, total)))
            if indices:
                batches.append(self._build(indices))
        return batches

    def state_dict(self) -> dict[str, Any]:
        return {"kind": "sft", "rng": self.rng.bit_generator.state, "size": len(self.encoded)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not state:
            return
        if state.get("kind") not in (None, "sft"):
            raise ValueError("checkpoint was written for a different batch source")
        rng_state = state.get("rng")
        if rng_state:
            self.rng.bit_generator.state = rng_state
        if state.get("size") not in (None, len(self.encoded)):
            log.warning(
                "instruction dataset size changed from %s to %d since the checkpoint",
                state.get("size"),
                len(self.encoded),
            )


def split_examples(
    examples: Sequence[Sequence[dict[str, Any]]], val_fraction: float = 0.05
) -> tuple[list[Sequence[dict[str, Any]]], list[Sequence[dict[str, Any]]]]:
    """Deterministic split: every 1/val_fraction-th example goes to validation."""
    if not 0.0 <= val_fraction < 0.5:
        raise ValueError("val_fraction must be in [0, 0.5)")
    if val_fraction == 0 or len(examples) < 20:
        return list(examples), []
    step = max(2, int(round(1.0 / val_fraction)))
    train, val = [], []
    for index, example in enumerate(examples):
        (val if index % step == 0 else train).append(example)
    return train, val


def train_instruct(
    examples_path: str | Path,
    model_config: ModelConfig,
    train_config: TrainConfig,
    tokenizer: Tokenizer,
    run_dir: str | Path | None = None,
    device: str = "auto",
    resume_from: str | Path | None = None,
    val_fraction: float = 0.05,
) -> dict[str, Any]:
    """Run stage D/E supervised training."""
    examples = load_examples(examples_path)
    train_examples, val_examples = split_examples(examples, val_fraction)
    train_source = SFTBatchSource(
        train_examples, tokenizer, seq_len=train_config.seq_len, seed=train_config.seed
    )
    val_source = (
        SFTBatchSource(
            val_examples, tokenizer, seq_len=train_config.seq_len, seed=train_config.seed + 1
        )
        if val_examples
        else None
    )
    return train_pretrain(
        model_config=model_config,
        train_config=train_config,
        train_source=train_source,
        val_source=val_source,
        tokenizer_info=tokenizer.info(),
        dataset_info={"kind": "instruction", "path": str(examples_path), "examples": len(examples)},
        run_dir=run_dir,
        device=device,
        resume_from=resume_from,
    )


def build_trainer(
    examples_path: str | Path,
    model_config: ModelConfig,
    train_config: TrainConfig,
    tokenizer: Tokenizer,
    run_dir: str | Path | None = None,
    device: str = "auto",
) -> Trainer:
    """Expose an unstarted trainer (used by tests and scheduled training)."""
    examples = load_examples(examples_path)
    train_examples, val_examples = split_examples(examples)
    return Trainer(
        model=GraileLM(model_config),
        model_config=model_config,
        train_config=train_config,
        train_source=SFTBatchSource(
            train_examples, tokenizer, seq_len=train_config.seq_len, seed=train_config.seed
        ),
        val_source=SFTBatchSource(
            val_examples, tokenizer, seq_len=train_config.seq_len, seed=train_config.seed + 1
        )
        if val_examples
        else None,
        tokenizer_info=tokenizer.info(),
        run_dir=run_dir,
        device=device,
    )
