"""Typed configuration for the model, the tokenizer and a training run.

Every shape that affects a weight tensor lives in :class:`ModelConfig`, so a
checkpoint can carry the exact architecture that produced it and refuse to load
into a model that does not match. Training hyper-parameters live in
:class:`TrainConfig`. Both serialise to plain JSON/YAML-friendly dicts.

``config_fingerprint()`` hashes a model configuration; checkpoints store it and
loading a checkpoint whose fingerprint differs is an error, not a warning.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Literal

Precision = Literal["auto", "fp32", "bf16", "fp16"]
DeviceSpec = Literal["auto", "cpu", "cuda", "mps"]

#: Byte-level tokenizer special tokens. Ids are assigned after the merge table,
#: so adding a token here only invalidates tokenizers trained before it - which
#: is exactly what the stored tokenizer version is for.
SPECIAL_TOKENS: tuple[str, ...] = (
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<|unk|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|reasoning|>",
    "<|answer|>",
    "<|code|>",
    "<|tool|>",
    "<|result|>",
    "<|context|>",
    "<|memory|>",
    "<|verify|>",
    "<|correct|>",
    "<|doc|>",
)

BASE_VOCAB_SIZE = 256


def human_count(n: int | float) -> str:
    """Format a parameter or token count the way model cards do."""
    value = float(n)
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(value) >= div:
            return f"{value / div:.2f}{unit}"
    return str(int(value))


@dataclass
class ParamReport:
    """Analytic parameter count for a :class:`ModelConfig`."""

    total: int
    embedding: int
    per_layer: int
    final_norm: int

    @property
    def non_embedding(self) -> int:
        return self.total - self.embedding

    def to_dict(self) -> dict[str, int]:
        return {
            "total": self.total,
            "non_embedding": self.non_embedding,
            "embedding": self.embedding,
            "per_layer": self.per_layer,
            "final_norm": self.final_norm,
        }

    def summary(self) -> str:
        return (
            f"{human_count(self.total)} params "
            f"({human_count(self.non_embedding)} non-embedding, "
            f"{human_count(self.per_layer)} per layer)"
        )


@dataclass
class ModelConfig:
    """Shape of a GraileLM decoder-only transformer."""

    name: str = "graile-low"
    vocab_size: int = 16384
    d_model: int = 256
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 2
    d_ff: int | None = None
    max_seq_len: int = 512
    dropout: float = 0.0
    norm_eps: float = 1e-5
    rope_theta: float = 10_000.0
    tie_embeddings: bool = True
    sliding_window: int | None = None
    init_std: float = 0.02

    def __post_init__(self) -> None:
        errors: list[str] = []
        if self.vocab_size < BASE_VOCAB_SIZE + len(SPECIAL_TOKENS):
            errors.append(f"vocab_size must be >= {BASE_VOCAB_SIZE + len(SPECIAL_TOKENS)}")
        if self.d_model <= 0 or self.n_layers <= 0:
            errors.append("d_model and n_layers must be positive")
        if self.n_heads <= 0 or self.n_kv_heads <= 0:
            errors.append("n_heads and n_kv_heads must be positive")
        elif self.d_model % self.n_heads != 0:
            errors.append(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        elif self.n_heads % self.n_kv_heads != 0:
            errors.append(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads")
        if self.d_ff is not None and self.d_ff <= 0:
            errors.append("d_ff must be positive when set")
        if self.max_seq_len <= 0:
            errors.append("max_seq_len must be positive")
        if not 0.0 <= self.dropout < 1.0:
            errors.append("dropout must be in [0, 1)")
        if self.sliding_window is not None and self.sliding_window <= 0:
            errors.append("sliding_window must be positive when set")
        if self.sliding_window is not None and self.sliding_window > self.max_seq_len:
            errors.append("sliding_window cannot exceed max_seq_len")
        if errors:
            raise ValueError("invalid ModelConfig: " + "; ".join(errors))

    # -- derived shapes -----------------------------------------------------
    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def n_rep(self) -> int:
        """How many query heads share one key/value head."""
        return self.n_heads // self.n_kv_heads

    @property
    def resolved_d_ff(self) -> int:
        """SwiGLU hidden size, rounded to a multiple of 64 for kernel friendliness."""
        if self.d_ff is not None:
            return self.d_ff
        hidden = int(8 * self.d_model / 3)
        return ((hidden + 63) // 64) * 64

    # -- serialisation ------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        # d_ff is stored resolved so a reloaded config describes the same model
        # even if the rounding rule ever changes.
        data = asdict(self)
        data["d_ff"] = self.resolved_d_ff
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any], strict: bool = True) -> ModelConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown and strict:
            raise ValueError(f"unknown ModelConfig keys: {sorted(unknown)}")
        return cls(**{k: v for k, v in data.items() if k in known})

    def fingerprint(self) -> str:
        """Stable hash of every shape that affects a weight tensor."""
        payload = self.to_dict()
        payload.pop("name", None)
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    # -- parameter accounting ----------------------------------------------
    def num_params(self) -> ParamReport:
        """Analytic parameter count; checked against the built model in tests."""
        d, dff = self.d_model, self.resolved_d_ff
        attn = d * d + 2 * d * self.kv_dim + d * d  # q, k, v, o
        mlp = 3 * d * dff  # gate, up, down
        norms = 2 * d  # two RMSNorm gains per block
        per_layer = attn + mlp + norms
        embedding = self.vocab_size * d * (1 if self.tie_embeddings else 2)
        final_norm = d
        total = embedding + self.n_layers * per_layer + final_norm
        return ParamReport(
            total=total, embedding=embedding, per_layer=per_layer, final_norm=final_norm
        )


@dataclass
class TrainConfig:
    """Everything the training loop needs that is not the architecture."""

    run_name: str = "run"
    seq_len: int = 512
    micro_batch_size: int = 8
    grad_accum: int = 4
    max_steps: int = 2000
    lr: float = 3e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    precision: Precision = "auto"
    seed: int = 1337
    deterministic: bool = False
    log_interval: int = 10
    eval_interval: int = 100
    eval_batches: int = 20
    save_interval: int = 200
    keep_last_n: int = 3
    activation_checkpointing: bool = False
    compile: bool = False
    num_threads: int | None = None
    early_stop_patience: int | None = None
    out_dir: str = "checkpoints"

    def __post_init__(self) -> None:
        errors: list[str] = []
        for name in (
            "seq_len",
            "micro_batch_size",
            "grad_accum",
            "max_steps",
            "log_interval",
            "eval_interval",
            "eval_batches",
            "save_interval",
            "keep_last_n",
        ):
            if getattr(self, name) <= 0:
                errors.append(f"{name} must be positive")
        if self.lr <= 0:
            errors.append("lr must be positive")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            errors.append("min_lr_ratio must be in [0, 1]")
        if self.warmup_steps < 0:
            errors.append("warmup_steps cannot be negative")
        if self.grad_clip < 0:
            errors.append("grad_clip cannot be negative")
        if self.precision not in ("auto", "fp32", "bf16", "fp16"):
            errors.append(f"unknown precision {self.precision!r}")
        if self.keep_last_n < 1:
            errors.append("keep_last_n must be at least 1")
        if errors:
            raise ValueError("invalid TrainConfig: " + "; ".join(errors))

    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch_size * self.grad_accum * self.seq_len

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any], strict: bool = True) -> TrainConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown and strict:
            raise ValueError(f"unknown TrainConfig keys: {sorted(unknown)}")
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class TokenizerConfig:
    """Vocabulary budget for the byte-level BPE tokenizer.

    ``vocab_size`` counts byte tokens (256), merges, the named special tokens
    and a reserve of disabled tokens kept for future multimodal inputs.
    """

    vocab_size: int = 16384
    min_frequency: int = 2
    max_train_bytes: int = 32 * 1024 * 1024
    reserved_special: int = 8
    version: str = "2"

    def __post_init__(self) -> None:
        floor = BASE_VOCAB_SIZE + len(SPECIAL_TOKENS) + self.reserved_special + 64
        if self.vocab_size < floor:
            raise ValueError(f"vocab_size must be >= {floor}")
        if self.min_frequency < 1:
            raise ValueError("min_frequency must be >= 1")
        if self.reserved_special < 0:
            raise ValueError("reserved_special cannot be negative")

    @property
    def special_tokens(self) -> list[str]:
        return list(SPECIAL_TOKENS)

    @property
    def reserved_tokens(self) -> list[str]:
        return [f"<|reserved_{i}|>" for i in range(self.reserved_special)]

    @property
    def num_merges(self) -> int:
        return self.vocab_size - BASE_VOCAB_SIZE - len(SPECIAL_TOKENS) - self.reserved_special

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any], strict: bool = True) -> TokenizerConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown and strict:
            raise ValueError(f"unknown TokenizerConfig keys: {sorted(unknown)}")
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class RuntimeConfig:
    """Device and threading policy for inference, evaluation and benchmarks."""

    device: DeviceSpec = "auto"
    threads: int | None = None
    precision: Precision = "auto"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any], strict: bool = True) -> RuntimeConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown and strict:
            raise ValueError(f"unknown RuntimeConfig keys: {sorted(unknown)}")
        return cls(**{k: v for k, v in data.items() if k in known})


CONFIG_TYPES: dict[str, type] = {
    "model": ModelConfig,
    "train": TrainConfig,
    "tokenizer": TokenizerConfig,
    "runtime": RuntimeConfig,
}


def to_dict(obj: Any) -> dict[str, Any]:
    """Serialise any Graile config dataclass."""
    if hasattr(obj, "to_dict"):
        return obj.to_dict()  # type: ignore[no-any-return]
    return asdict(obj)


def load_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    return data


def save_yaml(path: str | Path, data: dict[str, Any]) -> Path:
    import yaml

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, default_flow_style=False)
    return out


def load_experiment(path: str | Path) -> dict[str, Any]:
    """Load an experiment file and return parsed config objects by section.

    A file may be flat (model keys at the top level) or sectioned:
    ``model:``, ``train:``, ``tokenizer:``, ``runtime:``.
    """
    raw = load_yaml(path)
    sections = {k: v for k, v in raw.items() if k in CONFIG_TYPES and isinstance(v, dict)}
    if not sections:
        # Flat file: assume it describes a model config.
        return {"model": ModelConfig.from_dict(raw)}
    parsed: dict[str, Any] = {}
    for key, payload in sections.items():
        parsed[key] = CONFIG_TYPES[key].from_dict(payload)
    leftovers = set(raw) - set(sections)
    if leftovers:
        raise ValueError(f"unknown config sections in {path}: {sorted(leftovers)}")
    return parsed


def load_config(path: str | Path, kind: str) -> Any:
    """Load a single config section from a file."""
    if kind not in CONFIG_TYPES:
        raise ValueError(f"unknown config kind {kind!r}")
    sectioned = load_experiment(path)
    if kind in sectioned:
        return sectioned[kind]
    if set(sectioned) == {"model"} and kind != "model":
        raise ValueError(f"{path} does not contain a '{kind}' section")
    raise ValueError(f"{path} does not contain a '{kind}' section")
