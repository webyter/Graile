"""INT8 dynamic quantisation for CPU inference.

Dynamic quantisation rewrites ``nn.Linear`` as ``nn.quantized.dynamic.Linear``,
which quantises activations per batch at runtime. It is CPU-only and lossy, so
this module always reports the measured effect on both loss and speed, and says
plainly when a model is not a good candidate.

Nothing here is applied automatically: the CLI asks, and the unoptimised model
stays the default.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from graile.core.logging import get_logger
from graile.training.checkpoint import build_model_from_payload, load_checkpoint

log = get_logger(__name__)


def dynamic_int8(model: torch.nn.Module) -> torch.nn.Module | None:
    """Return an INT8 copy of ``model``, or ``None`` if unsupported here."""
    if next(model.parameters()).device.type != "cpu":
        log.warning("dynamic INT8 quantisation is CPU-only; move the model to CPU first")
        return None
    try:
        from torch.ao.quantization import quantize_dynamic

        model.eval()
        return quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    except Exception as exc:  # pragma: no cover - backend dependent
        log.warning("dynamic INT8 quantisation unavailable: %s", exc)
        return None


@torch.no_grad()
def _measure_loss(
    model: torch.nn.Module, val_source, batch_size: int, n_batches: int
) -> float | None:
    losses: list[float] = []
    model.eval()
    for x, y in val_source.fixed_batches(batch_size, n_batches):
        try:
            _, loss = model(x, targets=y)
        except Exception as exc:  # pragma: no cover - quantised kernel gaps
            log.warning("quantised forward pass failed: %s", exc)
            return None
        if loss is not None and torch.isfinite(loss):
            losses.append(float(loss))
    if not losses:
        return None
    return sum(losses) / len(losses)


@torch.no_grad()
def _measure_speed(model: torch.nn.Module, seq_len: int = 128, steps: int = 5) -> float | None:
    tokens = torch.randint(1, 200, (1, seq_len))
    try:
        model(tokens)
        started = time.perf_counter()
        for _ in range(steps):
            model(tokens)
        elapsed = max(1e-6, time.perf_counter() - started)
        return seq_len * steps / elapsed
    except Exception as exc:  # pragma: no cover
        log.warning("timed forward pass failed: %s", exc)
        return None


def evaluate_quantization(
    checkpoint_path: str | Path,
    val_source,
    batch_size: int = 8,
    n_batches: int = 10,
) -> dict[str, Any]:
    """Compare fp32 and INT8 on the same held-out batches, same machine."""
    payload = load_checkpoint(checkpoint_path)
    fp32_model = build_model_from_payload(payload).eval()
    result: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "parameters": sum(p.numel() for p in fp32_model.parameters()),
    }

    fp32_loss = _measure_loss(fp32_model, val_source, batch_size, n_batches)
    fp32_speed = _measure_speed(fp32_model)
    result["fp32"] = {"val_loss": fp32_loss, "tokens_per_second": fp32_speed}

    quantized = dynamic_int8(fp32_model)
    if quantized is None:
        result["int8"] = None
        result["compatible"] = False
        result["reason"] = "torch dynamic quantisation is unavailable on this build/device"
        return result

    int8_loss = _measure_loss(quantized, val_source, batch_size, n_batches)
    int8_speed = _measure_speed(quantized)
    result["int8"] = {"val_loss": int8_loss, "tokens_per_second": int8_speed}
    result["compatible"] = int8_loss is not None
    if int8_loss is not None and fp32_loss:
        result["loss_change"] = (int8_loss - fp32_loss) / fp32_loss
    if int8_speed and fp32_speed:
        result["speedup"] = int8_speed / fp32_speed
    return result
