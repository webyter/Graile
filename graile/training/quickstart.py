"""Build a CPU-friendly, roughly 5M-parameter training configuration."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from graile.core.config import ModelConfig
from graile.tokenizer.vocab import Tokenizer


def build_model_config(vocab_size: int) -> ModelConfig:
    target_params = 5_000_000
    candidates: list[ModelConfig] = []
    for d_model in (128, 192, 256):
        n_heads = d_model // 32
        for n_kv_heads in (1, 2, 4):
            if n_kv_heads > n_heads or n_heads % n_kv_heads:
                continue
            for n_layers in range(2, 25):
                for d_ff in range(d_model * 2, d_model * 4 + 1, 64):
                    candidates.append(
                        ModelConfig(
                            name="graile-5m",
                            vocab_size=vocab_size,
                            d_model=d_model,
                            n_layers=n_layers,
                            n_heads=n_heads,
                            n_kv_heads=n_kv_heads,
                            d_ff=d_ff,
                            max_seq_len=128,
                            tie_embeddings=True,
                        )
                    )

    return min(
        candidates,
        key=lambda config: (
            abs(config.num_params().total - target_params),
            config.num_params().total > target_params,
        ),
    )


def write_training_config(
    tokenizer_path: Path,
    run_name: str,
    steps: int,
    output: Path,
) -> ModelConfig:
    tokenizer = Tokenizer.load(tokenizer_path)
    model = build_model_config(tokenizer.vocab_size)
    interval = max(1, min(100, steps // 4))
    config = {
        "model": model.to_dict(),
        "train": {
            "run_name": run_name,
            "seq_len": 128,
            "micro_batch_size": 2,
            "grad_accum": 1,
            "max_steps": steps,
            "lr": 1.0e-3,
            "min_lr_ratio": 0.1,
            "warmup_steps": min(100, max(1, steps // 10)),
            "weight_decay": 0.1,
            "grad_clip": 1.0,
            "precision": "auto",
            "seed": 1337,
            "log_interval": max(1, min(10, steps // 20)),
            "eval_interval": interval,
            "eval_batches": 5,
            "save_interval": interval,
            "keep_last_n": 2,
            "activation_checkpointing": False,
            "compile": False,
            "out_dir": "checkpoints",
        },
        "tokenizer": {
            "vocab_size": tokenizer.vocab_size,
            "version": tokenizer.version,
        },
        "runtime": {"device": "auto", "precision": "auto"},
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    model = write_training_config(args.tokenizer, args.run_name, args.steps, args.output)
    print(
        f"Model: {model.num_params().total:,} parameters "
        f"({model.n_layers} layers × {model.d_model} width, "
        f"vocab {model.vocab_size:,}); {args.steps:,} steps"
    )
