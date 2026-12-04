"""Measured hardware benchmarks.

These numbers are always produced by running work on this machine right now.
Nothing in this module substitutes a vendor spec sheet for a measurement, and
a benchmark that cannot run records ``None`` plus a note instead of a guess.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from graile.core import paths
from graile.core.config import human_count
from graile.core.logging import get_logger
from graile.hardware.detect import HardwareProfile, detect

log = get_logger(__name__)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass
class BenchmarkResult:
    started_at: float
    finished_at: float
    device: str
    threads: int
    matmul_gflops: dict[str, float | None] = field(default_factory=dict)
    attention_ms: float | None = None
    train_tokens_per_second: float | None = None
    train_steps_per_second: float | None = None
    infer_tokens_per_second: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return max(0.0, self.finished_at - self.started_at)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["duration_s"] = self.duration_s
        return data

    def summary_lines(self) -> list[str]:
        def fmt(value: float | None, unit: str) -> str:
            return "n/a" if value is None else f"{value:,.2f} {unit}"

        lines = [
            f"Device      : {self.device} ({self.threads} threads)",
            f"Duration    : {self.duration_s:.1f}s",
        ]
        for dtype, value in sorted(self.matmul_gflops.items()):
            lines.append(f"Matmul {dtype:>5}: {fmt(value, 'GFLOPS')}")
        lines.append(f"Attention   : {fmt(self.attention_ms, 'ms/step')}")
        lines.append(f"Train speed : {fmt(self.train_tokens_per_second, 'tokens/s')}")
        lines.append(f"Steps       : {fmt(self.train_steps_per_second, 'steps/s')}")
        lines.append(f"Inference   : {fmt(self.infer_tokens_per_second, 'tokens/s')}")
        for note in self.notes:
            lines.append(f"Note        : {note}")
        return lines

    def save(self, path: str | Path | None = None) -> Path:
        target = (
            Path(path)
            if path
            else paths.benchmarks_dir() / f"benchmark-{int(self.started_at)}.json"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target


def _resolve_device(profile: HardwareProfile, requested: str) -> torch.device:
    if requested == "auto":
        requested = profile.preferred_device
    if requested == "cuda":
        if not profile.cuda_available:
            raise RuntimeError("CUDA was requested but torch cannot see a CUDA device")
        return torch.device("cuda")
    if requested == "mps":
        if not profile.mps_available:
            raise RuntimeError("MPS was requested but torch cannot see an MPS device")
        return torch.device("mps")
    if requested != "cpu":
        raise ValueError(f"unknown device {requested!r}")
    return torch.device("cpu")


def _matmul_gflops(device: torch.device, dtype: torch.dtype, size: int, iters: int) -> float:
    a = torch.randn(size, size, device=device, dtype=dtype)
    b = torch.randn(size, size, device=device, dtype=dtype)
    torch.matmul(a, b)
    _sync(device)
    start = time.perf_counter()
    for _ in range(iters):
        torch.matmul(a, b)
    _sync(device)
    elapsed = time.perf_counter() - start
    if elapsed <= 0:
        raise RuntimeError("timer produced a zero-length interval")
    flops = 2.0 * (size**3) * iters
    return flops / elapsed / 1e9


def _attention_ms(device: torch.device, heads: int, seq: int, head_dim: int, iters: int) -> float:
    q = torch.randn(1, heads, seq, head_dim, device=device)
    k = torch.randn(1, heads, seq, head_dim, device=device)
    v = torch.randn(1, heads, seq, head_dim, device=device)
    fn = torch.nn.functional.scaled_dot_product_attention
    fn(q, k, v, is_causal=True)
    _sync(device)
    start = time.perf_counter()
    for _ in range(iters):
        fn(q, k, v, is_causal=True)
    _sync(device)
    return (time.perf_counter() - start) * 1000.0 / iters


def _training_speed(device: torch.device, seq_len: int, batch: int, steps: int) -> tuple[float, float]:
    """Tokens/second and steps/second for a real forward+backward pass."""
    from graile.architecture.transformer import GraileLM
    from graile.core.presets import get_preset

    cfg = get_preset("mini-s")
    cfg.max_seq_len = max(cfg.max_seq_len, seq_len)
    model = GraileLM(cfg).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    tokens = torch.randint(0, cfg.vocab_size, (batch, seq_len + 1), device=device)

    def one_step() -> None:
        x, y = tokens[:, :-1], tokens[:, 1:]
        _, loss = model(x, targets=y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    one_step()  # warmup allocator and kernels
    _sync(device)
    start = time.perf_counter()
    for _ in range(steps):
        one_step()
    _sync(device)
    elapsed = time.perf_counter() - start
    total_steps = steps
    tokens_per_step = batch * seq_len
    return tokens_per_step * total_steps / elapsed, total_steps / elapsed


def _inference_speed(device: torch.device, new_tokens: int) -> float:
    from graile.architecture.transformer import GraileLM
    from graile.core.presets import get_preset

    cfg = get_preset("mini-s")
    model = GraileLM(cfg).to(device).eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, 8), device=device)
    with torch.no_grad():
        logits, _ = model(prompt)
        start = time.perf_counter()
        for _ in range(new_tokens):
            nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            logits, _ = model(nxt)
        _sync(device)
        elapsed = time.perf_counter() - start
    if elapsed <= 0:
        raise RuntimeError("timer produced a zero-length interval")
    return new_tokens / elapsed


def run_benchmark(
    profile: HardwareProfile | None = None,
    device: str = "auto",
    quick: bool = False,
    threads: int | None = None,
) -> BenchmarkResult:
    """Measure matmul, attention, training and inference speed on this machine."""
    started = time.time()
    profile = profile or detect()
    torch_device = _resolve_device(profile, device)

    notes: list[str] = []
    if torch_device.type == "cpu":
        thread_count = int(threads or max(1, profile.logical_cores))
        torch.set_num_threads(thread_count)
    else:
        thread_count = int(threads or 1)

    matmul: dict[str, float | None] = {}
    size = 256 if quick else 1024
    iters = 1 if quick else 3
    try:
        matmul["fp32"] = _matmul_gflops(torch_device, torch.float32, size, iters)
    except Exception as exc:  # pragma: no cover - device specific
        matmul["fp32"] = None
        notes.append(f"fp32 matmul benchmark failed: {exc}")

    bf16_supported = torch_device.type == "cuda" and torch.cuda.is_bf16_supported()
    if not bf16_supported and torch_device.type == "cpu":
        bf16_supported = profile.has_flag("avx512_bf16") or profile.has_flag("amx_bf16")
    if bf16_supported:
        try:
            matmul["bf16"] = _matmul_gflops(torch_device, torch.bfloat16, size, iters)
        except Exception as exc:  # pragma: no cover
            matmul["bf16"] = None
            notes.append(f"bf16 matmul benchmark failed: {exc}")
    else:
        notes.append("bf16 matmul not measured: CPU/flags do not advertise bf16 support")

    attention: float | None = None
    try:
        attention = _attention_ms(
            torch_device, heads=8, seq=128 if quick else 256, head_dim=64, iters=1 if quick else 3
        )
    except Exception as exc:  # pragma: no cover
        notes.append(f"attention benchmark failed: {exc}")

    train_tps: float | None = None
    steps_ps: float | None = None
    try:
        train_tps, steps_ps = _training_speed(
            torch_device, seq_len=128, batch=2 if quick else 4, steps=1 if quick else 3
        )
    except Exception as exc:  # pragma: no cover - catches OOM on small machines
        notes.append(f"training throughput benchmark failed: {exc}")

    infer_tps: float | None = None
    try:
        infer_tps = _inference_speed(torch_device, new_tokens=8 if quick else 32)
    except Exception as exc:  # pragma: no cover
        notes.append(f"inference benchmark failed: {exc}")

    result = BenchmarkResult(
        started_at=started,
        finished_at=time.time(),
        device=str(torch_device),
        threads=thread_count,
        matmul_gflops={k: (None if v is None else round(v, 3)) for k, v in matmul.items()},
        attention_ms=None if attention is None else round(attention, 3),
        train_tokens_per_second=None if train_tps is None else round(train_tps, 1),
        train_steps_per_second=None if steps_ps is None else round(steps_ps, 3),
        infer_tokens_per_second=None if infer_tps is None else round(infer_tps, 1),
        notes=notes,
    )
    log.info(
        "benchmark: %s @ %s, train %s tokens/s",
        "ok" if train_tps else "partial",
        result.device,
        "n/a" if train_tps is None else human_count(train_tps),
    )
    return result


def estimate_training_hours(
    tokens_to_train: int, tokens_per_second: float | None
) -> float | None:
    """Wall-clock estimate from a measured throughput, never from a guess."""
    if not tokens_per_second or tokens_per_second <= 0:
        return None
    return tokens_to_train / tokens_per_second / 3600.0


def format_eta(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "unknown"
    seconds = int(seconds)
    days, rest = divmod(seconds, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    if days:
        return f"{days}d {hours:02d}h"
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"
