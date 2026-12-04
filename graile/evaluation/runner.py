"""Held-out evaluation with versioned reports.

What is measured here, and how:

* **Loss and perplexity** on a fixed held-out shard, identical batches for every
  checkpoint, so numbers are comparable.
* **Continuation agreement**: greedy continuation of a held-out prompt compared
  with the true continuation. Reported for the validation shard and, when given,
  the training shard; a large gap between the two is the signature of
  memorisation rather than generalisation.
* **Repetition**: distinct-n ratios and the longest repeated token run over
  generated samples.
* **Throughput**: tokens per second, measured during this run.
* **Samples**: the raw generations are stored in the report so a human can judge
  quality rather than trusting a number.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from graile import __version__
from graile.core import paths
from graile.core.logging import get_logger
from graile.datasets.binshard import PackedShard
from graile.inference.engine import Generator, SamplingParams
from graile.tokenizer.vocab import Tokenizer
from graile.training.metrics import perplexity

log = get_logger(__name__)

DEFAULT_PROMPTS = (
    "Once upon a time",
    "The function returns",
    "In mathematics, a prime number is",
)


@dataclass
class EvalReport:
    model: str
    checkpoint: str
    step: int
    dataset: str
    split: str
    val_loss: float | None
    val_perplexity: float | None
    batches: int
    continuation: dict[str, Any] = field(default_factory=dict)
    repetition: dict[str, Any] = field(default_factory=dict)
    throughput: dict[str, Any] = field(default_factory=dict)
    samples: list[dict[str, str]] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    graile_version: str = __version__

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path | None = None) -> Path:
        target = (
            Path(path)
            if path
            else paths.benchmarks_dir() / f"eval-{self.model}-{int(self.created_at)}.json"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    def summary_lines(self) -> list[str]:
        lines = [
            f"model       : {self.model} (step {self.step})",
            f"dataset     : {self.dataset}/{self.split}, {self.batches} batches",
            f"val loss    : "
            f"{'n/a' if self.val_loss is None else f'{self.val_loss:.4f}'}",
            f"perplexity  : "
            f"{'n/a' if self.val_perplexity is None else f'{self.val_perplexity:.2f}'}",
        ]
        if self.continuation:
            val_match = self.continuation.get("val_token_match")
            train_match = self.continuation.get("train_token_match")
            if val_match is not None:
                lines.append(f"continuation: {val_match:.1%} tokens match held-out truth")
            if train_match is not None:
                lines.append(f"             : {train_match:.1%} match on training data (memorisation)")
        if self.repetition:
            lines.append(
                f"repetition  : distinct-1 {self.repetition.get('distinct_1', 0):.2f}, "
                f"longest run {self.repetition.get('longest_repeat', 0)}"
            )
        if self.throughput:
            lines.append(f"throughput  : {self.throughput.get('tokens_per_second', 0):.1f} tok/s")
        return lines


def _distinct_ratio(tokens: Sequence[int], n: int) -> float:
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / len(grams)


def _longest_repeat(tokens: Sequence[int]) -> int:
    best = 0
    run = 1
    for previous, current in zip(tokens, tokens[1:]):
        if previous == current:
            run += 1
            best = max(best, run)
        else:
            run = 1
    return best


@torch.no_grad()
def _continuation_match(
    model,
    tokenizer: Tokenizer,
    shard: PackedShard,
    device: str,
    prompts: int = 3,
    prompt_tokens: int = 16,
    check_tokens: int = 8,
    seed: int = 1234,
) -> float | None:
    """Fraction of greedy continuations that match the true next tokens."""
    if shard.n_tokens < prompt_tokens + check_tokens + 1:
        return None
    generator = Generator(model, tokenizer, device=device, precision="fp32")
    rng = np.random.default_rng(seed)
    matches = 0
    total = 0
    for _ in range(prompts):
        start = int(rng.integers(0, max(1, shard.n_tokens - prompt_tokens - check_tokens - 1)))
        window = np.asarray(shard.data[start : start + prompt_tokens + check_tokens]).astype(int)
        prompt = window[:prompt_tokens].tolist()
        truth = window[prompt_tokens:].tolist()
        produced: list[int] = []
        params = SamplingParams(max_new_tokens=check_tokens, greedy=True)
        for token_id, _ in generator.iter_tokens(prompt, params):
            produced.append(token_id)
            if len(produced) >= check_tokens:
                break
        for produced_id, true_id in zip(produced, truth):
            total += 1
            matches += int(produced_id == true_id)
    if not total:
        return None
    return matches / total


@torch.no_grad()
def evaluate_model(
    model,
    tokenizer: Tokenizer,
    val_shard: PackedShard | None,
    model_name: str = "model",
    checkpoint: str = "",
    step: int = 0,
    dataset: str = "",
    split: str = "val",
    train_shard: PackedShard | None = None,
    device: str = "auto",
    prompts: Sequence[str] = DEFAULT_PROMPTS,
    samples: int = 3,
    max_new_tokens: int = 48,
    batch_size: int = 8,
    n_batches: int = 20,
    config: dict[str, Any] | None = None,
) -> EvalReport:
    """Evaluate one model. Never raises for an unremarkable result."""
    losses: list[float] = []
    if val_shard is not None:
        target_device = next(model.parameters()).device
        model.eval()
        for x, y in val_shard.fixed_batches(batch_size, n_batches):
            _, loss = model(x.to(target_device), targets=y.to(target_device))
            if loss is not None and torch.isfinite(loss):
                losses.append(float(loss))
    val_loss = sum(losses) / len(losses) if losses else None

    generator = Generator(model, tokenizer, device=device, precision="fp32")
    generator.warmup()

    sample_records: list[dict[str, str]] = []
    all_tokens: list[int] = []
    started = time.perf_counter()
    produced_tokens = 0
    for prompt in list(prompts)[: max(1, samples)]:
        ids = tokenizer.encode(prompt, allow_special=False)
        params = SamplingParams(max_new_tokens=max_new_tokens, temperature=0.8, top_k=40, seed=7)
        text_parts: list[str] = []
        for token_id, delta in generator.iter_tokens(ids, params):
            all_tokens.append(token_id)
            produced_tokens += 1
            text_parts.append(delta)
        sample_records.append({"prompt": prompt, "completion": "".join(text_parts)})
    elapsed = max(1e-6, time.perf_counter() - started)

    repetition = {
        "distinct_1": _distinct_ratio(all_tokens, 1),
        "distinct_2": _distinct_ratio(all_tokens, 2),
        "longest_repeat": _longest_repeat(all_tokens),
        "generated_tokens": len(all_tokens),
    }

    continuation: dict[str, Any] = {}
    if val_shard is not None:
        match = _continuation_match(model, tokenizer, val_shard, str(generator.device))
        if match is not None:
            continuation["val_token_match"] = match
    if train_shard is not None:
        match = _continuation_match(model, tokenizer, train_shard, str(generator.device))
        if match is not None:
            continuation["train_token_match"] = match

    report = EvalReport(
        model=model_name,
        checkpoint=checkpoint,
        step=step,
        dataset=dataset,
        split=split,
        val_loss=val_loss,
        val_perplexity=perplexity(val_loss) if val_loss is not None else None,
        batches=len(losses),
        continuation=continuation,
        repetition=repetition,
        throughput={
            "tokens_per_second": produced_tokens / elapsed,
            "seconds": elapsed,
            "device": str(generator.device),
        },
        samples=sample_records,
        config=config or {},
    )
    log.info(
        "evaluation: val loss %s, ppl %s, %.1f tok/s",
        "n/a" if val_loss is None else f"{val_loss:.4f}",
        "n/a" if report.val_perplexity is None else f"{report.val_perplexity:.2f}",
        report.throughput["tokens_per_second"],
    )
    return report


def load_report(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(target)
    return json.loads(target.read_text(encoding="utf-8"))


def list_reports() -> list[Path]:
    base = paths.benchmarks_dir()
    if not base.exists():
        return []
    return sorted(base.glob("eval-*.json"))


def check_regression(
    candidate: dict[str, Any], baseline: dict[str, Any], max_regression: float = 0.02
) -> dict[str, Any]:
    """Compare two eval reports and report whether the candidate regressed."""
    candidate_loss = candidate.get("val_loss")
    baseline_loss = baseline.get("val_loss")
    if candidate_loss is None or baseline_loss is None:
        return {"comparable": False, "reason": "one of the reports has no loss"}
    change = (candidate_loss - baseline_loss) / baseline_loss
    return {
        "comparable": True,
        "baseline_loss": baseline_loss,
        "candidate_loss": candidate_loss,
        "relative_change": change,
        "within_tolerance": change <= max_regression,
        "max_regression": max_regression,
    }
