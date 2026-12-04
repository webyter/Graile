"""Turn measurements into safe default settings.

The recommendation is deliberately conservative: Graile would rather run a
smaller batch that finishes than a larger one that swaps the machine to death.
Every number here comes either from the detected profile or from the benchmark
run, and each decision is explained in ``rationale`` so the user can see why.
"""

from __future__ import annotations

import math
from typing import Any

from graile.core.config import ModelConfig
from graile.core.presets import get_preset
from graile.hardware.benchmark import BenchmarkResult, estimate_training_hours
from graile.hardware.detect import HardwareProfile


def _precision(profile: HardwareProfile, bench: BenchmarkResult | None) -> tuple[str, str]:
    if bench and bench.device.startswith("cuda"):
        return "bf16", "CUDA device: bf16 keeps fp32-range stability at half the bandwidth"
    if bench and bench.device.startswith("mps"):
        return "fp16", "MPS: fp16 is the supported reduced-precision path"
    if profile.has_flag("avx512_bf16") or profile.has_flag("amx_bf16"):
        if bench and bench.matmul_gflops.get("bf16"):
            return "bf16", "CPU advertises bf16 and the measured bf16 matmul succeeded"
    return "fp32", "no verified reduced-precision path on this hardware; fp32 is the safe default"


def _micro_batch(ram_budget_gb: float) -> int:
    if ram_budget_gb < 1.0:
        return 1
    if ram_budget_gb < 2.0:
        return 2
    if ram_budget_gb < 4.0:
        return 4
    if ram_budget_gb < 8.0:
        return 8
    if ram_budget_gb < 16.0:
        return 16
    return 32


def recommend_training(
    profile: HardwareProfile,
    bench: BenchmarkResult | None = None,
    model_cfg: ModelConfig | None = None,
) -> dict[str, Any]:
    """Suggest micro-batch, sequence length, accumulation and precision."""
    model_cfg = model_cfg or get_preset("mini")
    rationale: list[str] = []

    if profile.logical_cores >= 4:
        threads = max(1, profile.logical_cores // 2)
        rationale.append(
            f"{profile.logical_cores} logical cores: using {threads} threads leaves headroom "
            "for the OS and data loading"
        )
    else:
        threads = max(1, profile.logical_cores)
        rationale.append(f"{profile.logical_cores} logical core(s): using all of them")

    precision, why = _precision(profile, bench)
    rationale.append(why)

    ram_budget = max(0.25, profile.ram_available_gb * 0.55)
    if profile.has_gpu and bench and bench.device.startswith("cuda"):
        vram_gb = max((g.total_vram_gb for g in profile.gpus), default=0.0)
        ram_budget = max(0.5, vram_gb * 0.75) if vram_gb else ram_budget
        rationale.append(f"GPU budget: {ram_budget:.1f} GB of the detected VRAM")
    else:
        rationale.append(f"CPU budget: {ram_budget:.1f} GB of available RAM")

    micro_batch = _micro_batch(ram_budget)
    params = model_cfg.num_params().total
    if params > 50_000_000 and micro_batch > 4:
        micro_batch = 4
        rationale.append("model above 50M parameters: capped micro-batch at 4 for CPU/GPU safety")

    seq_len = model_cfg.max_seq_len
    if ram_budget < 2.0:
        seq_len = min(seq_len, 256)
        rationale.append("under 2 GB of budget: sequence length capped at 256")
    elif ram_budget < 8.0:
        seq_len = min(seq_len, 512)

    activation_checkpointing = bool(ram_budget < 3.0 and params > 20_000_000)
    if activation_checkpointing:
        rationale.append("tight memory: activation checkpointing trades ~30% speed for memory")

    target_tokens_per_step = 65_536
    grad_accum = max(1, math.ceil(target_tokens_per_step / (micro_batch * seq_len)))
    rationale.append(
        f"grad_accum {grad_accum} brings one optimiser step to "
        f"{micro_batch * seq_len * grad_accum:,} tokens"
    )

    tokens_per_second = None
    if bench and bench.train_tokens_per_second:
        scale = (micro_batch * seq_len) / (4 * 128)  # benchmark ran 4x128
        tokens_per_second = bench.train_tokens_per_second * min(1.0, scale) ** 0.0
        rationale.append(
            f"throughput from the benchmark run ({bench.train_tokens_per_second:,.0f} tokens/s "
            "on a 1.8M-parameter model); a bigger model will be slower"
        )
    hours_per_100m = estimate_training_hours(100_000_000, tokens_per_second)

    return {
        "model": model_cfg.name,
        "params": params,
        "micro_batch_size": micro_batch,
        "seq_len": seq_len,
        "grad_accum": grad_accum,
        "precision": precision,
        "num_threads": threads,
        "activation_checkpointing": activation_checkpointing,
        "estimated_tokens_per_second": tokens_per_second,
        "estimated_hours_per_100m_tokens": hours_per_100m,
        "rationale": rationale,
    }
