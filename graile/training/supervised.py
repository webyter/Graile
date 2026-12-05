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
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from graile.architecture.transformer import GraileLM
from graile.core.config import ModelConfig, TrainConfig
from graile.core.logging import get_logger
from graile.inference.chat import build_supervised_example
from graile.tokenizer.vocab import Tokenizer
from graile.training.pretrain import Trainer, train_pretrain

log = get_logger(__name__)


def load_examples_with_categories(
    path: str | Path,
) -> tuple[list[list[dict[str, Any]]], list[str | None]]:
    """Read instruction messages and optional category labels from JSONL."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(target)
    examples: list[list[dict[str, Any]]] = []
    categories: list[str | None] = []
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
                category = record.get("category")
                categories.append(
                    category.strip()
                    if isinstance(category, str) and category.strip()
                    else None
                )
    if not examples:
        raise ValueError(f"{target} contains no usable instruction examples")
    return examples, categories


def load_examples(path: str | Path) -> list[list[dict[str, Any]]]:
    """Read an instruction dataset; returns one message list per example."""
    examples, _ = load_examples_with_categories(path)
    return examples


class SFTBatchSource:
    """Masked instruction batches with the token-shard batch interface."""

    def __init__(
        self,
        examples: Sequence[Sequence[dict[str, Any]]],
        tokenizer: Tokenizer,
        seq_len: int,
        seed: int = 0,
        categories: Sequence[str | None] | None = None,
        category_weights: Mapping[str, float] | None = None,
    ) -> None:
        if seq_len < 4:
            raise ValueError("seq_len is too small for instruction training")
        if categories is not None and len(categories) != len(examples):
            raise ValueError("categories must have one entry per example")
        weights = dict(category_weights or {})
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
            for value in weights.values()
        ):
            raise ValueError("category weights must be finite positive numbers")
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.rng = np.random.default_rng(seed)
        self.encoded: list[tuple[list[int], list[int]]] = []
        self.encoded_categories: list[str] = []
        skipped = 0
        for index, messages in enumerate(examples):
            built = build_supervised_example(messages, tokenizer, self.seq_len)
            if built is None:
                skipped += 1
                continue
            ids, labels = built
            if len(ids) < 2:
                skipped += 1
                continue
            self.encoded.append((ids, labels))
            category = categories[index] if categories is not None else None
            self.encoded_categories.append(category or "uncategorized")
        if not self.encoded:
            raise ValueError("no instruction example survived tokenisation")
        self.category_weights = weights
        self.sampling_probabilities = self._sampling_probabilities()
        log.info("instruction data: %d usable examples (%d skipped)", len(self.encoded), skipped)

    def __len__(self) -> int:
        return len(self.encoded)

    def _sampling_probabilities(self) -> np.ndarray | None:
        if not self.category_weights:
            return None
        counts: dict[str, int] = {}
        for category in self.encoded_categories:
            counts[category] = counts.get(category, 0) + 1
        masses = {
            category: self.category_weights.get(category, 1.0)
            for category in counts
        }
        total_mass = sum(masses.values())
        probabilities = np.asarray(
            [
                masses[category] / total_mass / counts[category]
                for category in self.encoded_categories
            ],
            dtype=np.float64,
        )
        return probabilities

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
        if self.sampling_probabilities is None:
            indices = self.rng.integers(0, len(self.encoded), size=int(batch_size))
        else:
            indices = self.rng.choice(
                len(self.encoded),
                size=int(batch_size),
                replace=True,
                p=self.sampling_probabilities,
            )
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
        return {
            "kind": "sft",
            "rng": self.rng.bit_generator.state,
            "size": len(self.encoded),
            "category_weights": self.category_weights,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not state:
            return
        if state.get("kind") not in (None, "sft"):
            raise ValueError("checkpoint was written for a different batch source")
        saved_weights = state.get("category_weights")
        if saved_weights is not None and saved_weights != self.category_weights:
            raise ValueError("checkpoint instruction sampler uses different category weights")
        rng_state = state.get("rng")
        if rng_state:
            self.rng.bit_generator.state = rng_state
        if state.get("size") not in (None, len(self.encoded)):
            log.warning(
                "instruction dataset size changed from %s to %d since the checkpoint",
                state.get("size"),
                len(self.encoded),
            )


def _split_indices(
    size: int,
    val_fraction: float,
    categories: Sequence[str | None] | None,
) -> tuple[list[int], list[int]]:
    if not 0.0 <= val_fraction < 0.5:
        raise ValueError("val_fraction must be in [0, 0.5)")
    if categories is not None and len(categories) != size:
        raise ValueError("categories must have one entry per example")
    if val_fraction == 0 or size < 20:
        return list(range(size)), []
    if categories is not None and any(category for category in categories):
        buckets: dict[str, list[int]] = {}
        for index, category in enumerate(categories):
            buckets.setdefault(category or "uncategorized", []).append(index)
        validation_indices: set[int] = set()
        for indices in buckets.values():
            if len(indices) < 2:
                continue
            n_val = min(len(indices) - 1, max(1, round(len(indices) * val_fraction)))
            for offset in range(n_val):
                validation_indices.add(indices[offset * len(indices) // n_val])
        if validation_indices:
            return (
                [index for index in range(size) if index not in validation_indices],
                sorted(validation_indices),
            )

    step = max(2, int(round(1.0 / val_fraction)))
    val_indices = [index for index in range(size) if index % step == 0]
    val_set = set(val_indices)
    return [index for index in range(size) if index not in val_set], val_indices


def split_examples(
    examples: Sequence[Sequence[dict[str, Any]]],
    val_fraction: float = 0.05,
    categories: Sequence[str | None] | None = None,
) -> tuple[list[Sequence[dict[str, Any]]], list[Sequence[dict[str, Any]]]]:
    """Split deterministically, stratifying labelled datasets by category."""
    train_indices, val_indices = _split_indices(len(examples), val_fraction, categories)
    return [examples[index] for index in train_indices], [examples[index] for index in val_indices]


def category_weights_from_report(report: Any) -> dict[str, float]:
    """Turn task-set accuracies into bounded training emphasis weights."""
    if isinstance(report, dict):
        rows = report.get("category_accuracy", report.get("reports", report))
    else:
        rows = report
    if not isinstance(rows, (dict, list)):
        raise ValueError("weakness report must contain category accuracies")

    accuracy_by_category: dict[str, float] = {}
    if isinstance(rows, dict):
        for category, accuracy in rows.items():
            if not isinstance(accuracy, bool) and isinstance(accuracy, (int, float)):
                accuracy_by_category[str(category)] = float(accuracy)
    else:
        for row in rows:
            if isinstance(row, dict) and isinstance(row.get("set"), str):
                accuracy = row.get("accuracy")
                if not isinstance(accuracy, bool) and isinstance(accuracy, (int, float)):
                    accuracy_by_category[row["set"]] = float(accuracy)
    if not accuracy_by_category:
        raise ValueError("weakness report contains no numeric category accuracies")
    if any(
        not math.isfinite(value) or not 0 <= value <= 1
        for value in accuracy_by_category.values()
    ):
        raise ValueError("category accuracies must be finite values in [0, 1]")

    aliases = {
        "arithmetic": ("mathematics",),
        "math": ("mathematics",),
        "code": ("programming",),
        "instruction": ("instruction_following",),
    }
    weights: dict[str, float] = {}
    for category, accuracy in accuracy_by_category.items():
        weight = 0.5 + 1.5 * (1.0 - accuracy)
        destinations = aliases.get(category, (category,))
        for destination in destinations:
            weights[destination] = weight
    return weights


def train_instruct(
    examples_path: str | Path,
    model_config: ModelConfig,
    train_config: TrainConfig,
    tokenizer: Tokenizer,
    run_dir: str | Path | None = None,
    device: str = "auto",
    resume_from: str | Path | None = None,
    val_fraction: float = 0.05,
    category_weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Run stage D/E supervised training."""
    examples, categories = load_examples_with_categories(examples_path)
    if category_weights:
        available_categories = {category for category in categories if category}
        if not available_categories:
            raise ValueError(
                "weakness-weighted training requires a category field on instruction rows"
            )
        if not available_categories.intersection(category_weights):
            raise ValueError(
                "none of the weakness-report categories match instruction dataset categories"
            )
    train_indices, val_indices = _split_indices(len(examples), val_fraction, categories)
    train_examples = [examples[index] for index in train_indices]
    val_examples = [examples[index] for index in val_indices]
    train_categories = [categories[index] for index in train_indices]
    val_categories = [categories[index] for index in val_indices]
    train_source = SFTBatchSource(
        train_examples,
        tokenizer,
        seq_len=train_config.seq_len,
        seed=train_config.seed,
        categories=train_categories,
        category_weights=category_weights,
    )
    val_source = (
        SFTBatchSource(
            val_examples,
            tokenizer,
            seq_len=train_config.seq_len,
            seed=train_config.seed + 1,
            categories=val_categories,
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
        dataset_info={
            "kind": "instruction",
            "path": str(examples_path),
            "examples": len(examples),
            "category_weights": dict(category_weights or {}),
        },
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
    examples, categories = load_examples_with_categories(examples_path)
    train_indices, val_indices = _split_indices(len(examples), 0.05, categories)
    train_examples = [examples[index] for index in train_indices]
    val_examples = [examples[index] for index in val_indices]
    return Trainer(
        model=GraileLM(model_config),
        model_config=model_config,
        train_config=train_config,
        train_source=SFTBatchSource(
            train_examples,
            tokenizer,
            seq_len=train_config.seq_len,
            seed=train_config.seed,
            categories=[categories[index] for index in train_indices],
        ),
        val_source=SFTBatchSource(
            val_examples,
            tokenizer,
            seq_len=train_config.seq_len,
            seed=train_config.seed + 1,
            categories=[categories[index] for index in val_indices],
        )
        if val_examples
        else None,
        tokenizer_info=tokenizer.info(),
        run_dir=run_dir,
        device=device,
    )
