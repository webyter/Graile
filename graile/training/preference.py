"""Preference optimisation (stage F): learn from chosen and rejected answers.

The objective is DPO (Direct Preference Optimisation). For one pair the policy
scores the chosen and the rejected answer; a frozen copy of the starting
checkpoint scores the same two. The loss pushes the policy's *margin* between
chosen and rejected above the reference's margin:

    logits = beta * ((logp_policy(chosen) - logp_policy(rejected))
                     - (logp_ref(chosen) - logp_ref(rejected)))
    loss   = -logsigmoid(logits)

Only the answer tokens are scored: the same assistant-only masking the
instruction trainer uses decides where the response starts, so the prompt
cannot be rewarded for being long.

Why DPO rather than PPO or an RL loop: it needs no reward model, no sampling
loop and no execution harness, so it runs on the same CPU as everything else
and every number is reproducible. Verifiable RL (stage G) needs a sandbox and
is not implemented.

Stated limits rather than hidden ones: one pair per step (no batching), the
reference lives in memory for the run, the pairs are visited in order and
cycled, and a pair whose two answers are identical is skipped because it
teaches nothing. A run writes its own checkpoint; it is not promoted
automatically - `graile model activate` is the explicit step.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from graile.core.logging import get_logger
from graile.inference.chat import build_supervised_example
from graile.tokenizer.vocab import Tokenizer
from graile.training.checkpoint import (
    CheckpointInfo,
    build_model_from_payload,
    default_run_dir,
    load_checkpoint,
    save_checkpoint,
)
from graile.training.metrics import MetricsLogger
from graile.training.pretrain import resolve_device

log = get_logger(__name__)

EVAL_PAIRS = 8


@dataclass
class Example:
    ids: list[int]
    start: int


def load_pairs(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL pairs file.

    One object per line: ``prompt`` (a string, or a list of role/content
    messages), ``chosen`` and ``rejected`` answers. This validates shape
    only - no pair is dropped for what it says.
    """
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(target)
    pairs: list[dict[str, Any]] = []
    for number, line in enumerate(
        target.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {number} is not JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"line {number} is not an object")
        prompt = row.get("prompt")
        if isinstance(prompt, str) and prompt.strip():
            messages: list[dict[str, str]] = [
                {"role": "user", "content": prompt.strip()}
            ]
        elif isinstance(prompt, list) and prompt:
            messages = [
                {
                    "role": str(item.get("role", "user")),
                    "content": str(item.get("content", "")),
                }
                for item in prompt
                if isinstance(item, dict)
            ]
        else:
            raise ValueError(f"line {number} needs a prompt string or a messages list")
        chosen = row.get("chosen")
        rejected = row.get("rejected")
        if not isinstance(chosen, str) or not chosen.strip():
            raise ValueError(f"line {number} needs a non-empty chosen answer")
        if not isinstance(rejected, str) or not rejected.strip():
            raise ValueError(f"line {number} needs a non-empty rejected answer")
        pairs.append(
            {
                "prompt": messages,
                "chosen": chosen.strip(),
                "rejected": rejected.strip(),
            }
        )
    if not pairs:
        raise ValueError(f"{target} has no pairs")
    return pairs


def _encode(
    messages: Sequence[dict[str, Any]], tokenizer: Tokenizer, seq_len: int
) -> Example | None:
    built = build_supervised_example(messages, tokenizer, seq_len)
    if built is None:
        return None
    ids, labels = built
    start = next(
        (index for index, label in enumerate(labels) if label != -100), None
    )
    if start is None or start <= 0 or start >= len(ids):
        return None
    return Example(ids=ids, start=start)


def encode_pairs(
    pairs: Sequence[dict[str, Any]], tokenizer: Tokenizer, seq_len: int
) -> list[dict[str, Example]]:
    """Turn prompt/chosen/rejected into scorable token sequences."""
    encoded: list[dict[str, Example]] = []
    for pair in pairs:
        if pair["chosen"] == pair["rejected"]:
            continue
        chosen = _encode(
            [*pair["prompt"], {"role": "assistant", "content": pair["chosen"]}],
            tokenizer,
            seq_len,
        )
        rejected = _encode(
            [*pair["prompt"], {"role": "assistant", "content": pair["rejected"]}],
            tokenizer,
            seq_len,
        )
        if chosen is None or rejected is None:
            continue
        encoded.append({"chosen": chosen, "rejected": rejected})
    return encoded


def sequence_logprob(
    model: torch.nn.Module, example: Example, device: torch.device
) -> torch.Tensor:
    """Sum of log-probabilities of the answer tokens, prompt excluded."""
    ids = torch.tensor([example.ids], dtype=torch.long, device=device)
    logits, _ = model(ids)
    logits = logits[0, example.start - 1 : -1, :].float()
    labels = ids[0, example.start :]
    log_probs = torch.log_softmax(logits, dim=-1)
    return log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1).sum()


def pair_loss(
    policy: torch.nn.Module,
    reference: torch.nn.Module,
    pair: dict[str, Example],
    beta: float,
    device: torch.device,
) -> tuple[torch.Tensor, float, bool]:
    """DPO loss for one pair, the policy margin, and whether it is positive."""
    policy_chosen = sequence_logprob(policy, pair["chosen"], device)
    policy_rejected = sequence_logprob(policy, pair["rejected"], device)
    with torch.no_grad():
        reference_chosen = sequence_logprob(reference, pair["chosen"], device)
        reference_rejected = sequence_logprob(reference, pair["rejected"], device)
    margin = (policy_chosen - policy_rejected) - (
        reference_chosen - reference_rejected
    )
    scaled = beta * margin
    return -F.logsigmoid(scaled), float(margin.detach().item()), bool(
        scaled.detach().item() > 0
    )


def evaluate_pairs(
    policy: torch.nn.Module,
    reference: torch.nn.Module,
    examples: Sequence[dict[str, Example]],
    beta: float,
    device: torch.device,
    limit: int = EVAL_PAIRS,
) -> dict[str, float]:
    was_training = policy.training
    policy.eval()
    losses: list[float] = []
    correct: list[bool] = []
    with torch.no_grad():
        for pair in list(examples)[: max(1, int(limit))]:
            loss, _margin, better = pair_loss(policy, reference, pair, beta, device)
            losses.append(float(loss.item()))
            correct.append(better)
    if was_training:
        policy.train()
    return {
        "val_loss": sum(losses) / len(losses),
        "val_accuracy": sum(1 for value in correct if value) / len(correct),
        "val_pairs": float(len(losses)),
    }


def _save(
    directory: Path,
    payload: dict[str, Any],
    policy: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    beta: float,
    lr: float,
    pairs: int,
    accuracy: float,
    loss: float,
) -> CheckpointInfo:
    updated = dict(payload)
    updated["model_state"] = policy.state_dict()
    updated["optimizer_state"] = optimizer.state_dict()
    # The source training step stays as it was: preference steps are a
    # different count, recorded separately so neither number misleads.
    updated["preference"] = {
        "beta": beta,
        "lr": lr,
        "steps": step,
        "pairs": pairs,
        "accuracy": accuracy,
        "loss": loss,
    }
    updated["train_config"] = {
        **(payload.get("train_config") or {}),
        "stage": "preference",
    }
    return save_checkpoint(directory, updated, tag=f"preference-{step:07d}")


def train_preference(
    pairs: str | Path,
    *,
    checkpoint: str | Path,
    tokenizer: Tokenizer,
    steps: int = 50,
    lr: float = 5e-5,
    beta: float = 0.1,
    seq_len: int = 256,
    run_name: str = "preference",
    out_dir: str | Path | None = None,
    device: str = "auto",
    eval_every: int = 10,
    eval_pairs: int = EVAL_PAIRS,
    seed: int = 1337,
) -> dict[str, Any]:
    """Run DPO for ``steps`` pairs and return the measured summary."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    if lr <= 0:
        raise ValueError("lr must be positive")
    if beta <= 0:
        raise ValueError("beta must be positive")
    if seq_len < 16:
        raise ValueError("seq_len must be at least 16")
    random.seed(seed)
    torch.manual_seed(seed)

    resolved = resolve_device(device)
    source = Path(checkpoint)
    payload = load_checkpoint(source)
    examples = encode_pairs(load_pairs(pairs), tokenizer, seq_len)
    if not examples:
        raise ValueError(
            "no usable pairs after tokenisation: every pair was skipped as "
            "identical, oversized or without an answer span"
        )

    policy = build_model_from_payload(payload).to(resolved)
    policy.train()
    reference = build_model_from_payload(payload).to(resolved)
    reference.eval()
    reference.requires_grad_(False)

    directory = default_run_dir(run_name, out_dir)
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0
    )
    started = time.perf_counter()
    losses: list[float] = []
    correct: list[bool] = []
    evaluation: dict[str, float] | None = None
    checkpoint_info: CheckpointInfo | None = None
    tokens_total = 0

    with MetricsLogger(directory / "metrics.jsonl") as metrics:
        for step in range(1, steps + 1):
            pair = examples[(step - 1) % len(examples)]
            optimizer.zero_grad(set_to_none=True)
            loss, margin, better = pair_loss(policy, reference, pair, beta, resolved)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0))
            optimizer.step()

            value = float(loss.detach().item())
            losses.append(value)
            correct.append(better)
            tokens_total += len(pair["chosen"].ids) + len(pair["rejected"].ids)
            elapsed = max(time.perf_counter() - started, 1e-9)
            accuracy = sum(1 for item in correct if item) / len(correct)
            metrics.log(
                {
                    "event": "step",
                    "step": step,
                    "loss": value,
                    "preference_loss": value,
                    "margin": margin,
                    "chosen_better": better,
                    "accuracy": accuracy,
                    "grad_norm": grad_norm,
                    "lr": lr,
                    "beta": beta,
                    "tokens_seen": tokens_total,
                    "tokens_per_second": tokens_total / elapsed,
                    "elapsed_s": elapsed,
                    "wall_time": time.time(),
                }
            )
            if eval_every > 0 and step % eval_every == 0:
                evaluation = evaluate_pairs(
                    policy,
                    reference,
                    examples,
                    beta,
                    resolved,
                    limit=eval_pairs,
                )
                metrics.log(
                    {
                        "event": "eval",
                        "step": step,
                        **evaluation,
                        "wall_time": time.time(),
                    }
                )

        checkpoint_info = _save(
            directory,
            payload,
            policy,
            optimizer,
            steps,
            beta,
            lr,
            len(examples),
            sum(1 for item in correct if item) / len(correct),
            losses[-1],
        )

    duration = time.perf_counter() - started
    summary = {
        "run": directory.name,
        "run_dir": str(directory),
        "stage": "preference",
        "steps": steps,
        "pairs": len(examples),
        "beta": beta,
        "lr": lr,
        "seq_len": seq_len,
        "device": str(resolved),
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "mean_loss": sum(losses) / len(losses),
        "accuracy": sum(1 for item in correct if item) / len(correct),
        "eval": evaluation,
        "tokens_seen": tokens_total,
        "duration_s": duration,
        "checkpoint": str(checkpoint_info.path) if checkpoint_info else None,
    }
    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    log.info(
        "preference run %s: %d steps on %d pairs, loss %.4f -> %.4f",
        directory.name,
        steps,
        len(examples),
        losses[0],
        losses[-1],
    )
    return summary
