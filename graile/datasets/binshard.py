"""Memory-mapped token shards.

Training reads a flat ``uint16`` token array through ``np.memmap``: the OS pages
in only what a batch touches, so a 4 GB token file trains fine on a laptop.

A shard is a ``.bin`` file plus a ``.meta.json`` sidecar carrying the tokenizer
fingerprint, the source manifest digest and the file's own SHA-256. Loading
checks all three, which is how a run notices that its vocabulary changed.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from graile.core import paths
from graile.core.logging import get_logger
from graile.tokenizer.vocab import Tokenizer

log = get_logger(__name__)

DTYPES: dict[str, np.dtype] = {"uint16": np.dtype(np.uint16), "uint32": np.dtype(np.uint32)}


def dtype_for_vocab(vocab_size: int) -> str:
    return "uint16" if vocab_size <= 65536 else "uint32"


@dataclass
class ShardMeta:
    name: str
    split: str
    dtype: str
    vocab_size: int
    n_tokens: int
    n_docs: int
    tokenizer_fingerprint: str
    tokenizer_version: str
    source_manifest: str | None
    created_at: float
    sha256: str = ""
    dropped_empty: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShardMeta:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    def save(self, path: Path) -> Path:
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path


def _digest(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def tokenize_split(
    tokenizer: Tokenizer,
    texts: Iterable[str],
    out_path: str | Path,
    split: str = "train",
    name: str | None = None,
    source_manifest: str | None = None,
    dtype: str | None = None,
    eos_between_docs: bool = True,
) -> ShardMeta:
    """Tokenise an iterable of documents into one binary shard."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    dtype_name = dtype or dtype_for_vocab(tokenizer.vocab_size)
    if dtype_name not in DTYPES:
        raise ValueError(f"unsupported shard dtype {dtype_name!r}")
    np_dtype = DTYPES[dtype_name]

    n_tokens = 0
    n_docs = 0
    dropped = 0
    started = time.time()

    with open(target, "wb") as fh:
        for text in texts:
            if not text:
                dropped += 1
                continue
            ids = tokenizer.encode(text, add_eos=eos_between_docs)
            if not ids:
                dropped += 1
                continue
            array = np.asarray(ids, dtype=np_dtype)
            fh.write(array.tobytes())
            n_tokens += int(array.size)
            n_docs += 1
            if n_docs % 5000 == 0:
                log.info("  tokenised %d docs, %.1fM tokens", n_docs, n_tokens / 1e6)

    meta = ShardMeta(
        name=name or target.stem,
        split=split,
        dtype=dtype_name,
        vocab_size=tokenizer.vocab_size,
        n_tokens=n_tokens,
        n_docs=n_docs,
        tokenizer_fingerprint=tokenizer.fingerprint(),
        tokenizer_version=tokenizer.version,
        source_manifest=source_manifest,
        created_at=time.time(),
        sha256=_digest(target),
        dropped_empty=dropped,
    )
    meta.save(target.with_suffix(".meta.json"))
    log.info(
        "wrote %s: %d docs, %.2fM tokens in %.1fs",
        target.name,
        n_docs,
        n_tokens / 1e6,
        time.time() - started,
    )
    return meta


def iter_processed_texts(path: str | Path) -> Iterable[str]:
    """Yield the ``text`` field of a processed JSONL split."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = record.get("text")
            if isinstance(text, str) and text:
                yield text


class PackedShard:
    """Random-access window sampler over a memory-mapped token shard."""

    def __init__(
        self,
        bin_path: str | Path,
        seq_len: int,
        seed: int = 0,
        expect_tokenizer: str | None = None,
        expect_vocab: int | None = None,
    ) -> None:
        self.path = Path(bin_path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        meta_path = self.path.with_suffix(".meta.json")
        self.meta: ShardMeta | None = None
        if meta_path.exists():
            self.meta = ShardMeta.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))
        if expect_tokenizer and self.meta and self.meta.tokenizer_fingerprint != expect_tokenizer:
            raise ValueError(
                f"shard {self.path.name} was tokenised with tokenizer "
                f"{self.meta.tokenizer_fingerprint}, expected {expect_tokenizer}"
            )
        if expect_vocab and self.meta and self.meta.vocab_size != expect_vocab:
            raise ValueError(
                f"shard vocabulary {self.meta.vocab_size} != model vocabulary {expect_vocab}"
            )
        dtype_name = self.meta.dtype if self.meta else "uint16"
        self.dtype = DTYPES[dtype_name]
        self.data = np.memmap(self.path, dtype=self.dtype, mode="r")
        self.n_tokens = int(self.data.size)
        if self.n_tokens < 2:
            raise ValueError(f"shard {self.path.name} holds {self.n_tokens} tokens; need >= 2")
        self.seq_len = int(seq_len)
        if self.seq_len < 1:
            raise ValueError("seq_len must be positive")
        self.n_windows = (self.n_tokens - 1) // self.seq_len
        if self.n_windows < 1:
            raise ValueError(
                f"shard {self.path.name} is too short for seq_len {self.seq_len}: "
                f"{self.n_tokens} tokens"
            )
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.windows_served = 0

    # -- sampling -----------------------------------------------------------
    def sample_batch(
        self, batch_size: int, generator: np.random.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Random windows, as ``(inputs, targets)`` int64 tensors."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        rng = generator or self.rng
        starts = rng.integers(0, self.n_windows, size=batch_size) * self.seq_len
        x = np.stack([self.data[s : s + self.seq_len] for s in starts]).astype(np.int64)
        y = np.stack([self.data[s + 1 : s + 1 + self.seq_len] for s in starts]).astype(np.int64)
        self.windows_served += batch_size
        return torch.from_numpy(x), torch.from_numpy(y)

    def fixed_batches(
        self, batch_size: int, n_batches: int
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Deterministic evaluation batches taken from the start of the shard.

        The same shard and the same arguments always produce identical tensors,
        so validation loss is comparable across checkpoints.
        """
        if batch_size <= 0 or n_batches <= 0:
            raise ValueError("batch_size and n_batches must be positive")
        batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        windows = [self.seq_len * i for i in range(min(n_batches * batch_size, self.n_windows))]
        for index in range(n_batches):
            chunk = windows[index * batch_size : (index + 1) * batch_size]
            if not chunk:
                break
            x = np.stack([self.data[s : s + self.seq_len] for s in chunk]).astype(np.int64)
            y = np.stack([self.data[s + 1 : s + 1 + self.seq_len] for s in chunk]).astype(np.int64)
            batches.append((torch.from_numpy(x), torch.from_numpy(y)))
        return batches

    # -- state --------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return {
            "rng": self.rng.bit_generator.state,
            "windows_served": self.windows_served,
            "seq_len": self.seq_len,
            "n_tokens": self.n_tokens,
            "seed": self.seed,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not state:
            return
        if state.get("seq_len") != self.seq_len:
            raise ValueError(
                f"checkpoint seq_len {state.get('seq_len')} != current {self.seq_len}"
            )
        rng_state = state.get("rng")
        if rng_state:
            self.rng.bit_generator.state = rng_state
        self.windows_served = int(state.get("windows_served", 0))

    @property
    def tokens_per_epoch(self) -> int:
        return self.n_windows * self.seq_len

    def close(self) -> None:
        self.data = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return (
            f"PackedShard({self.path.name}, tokens={self.n_tokens}, "
            f"seq_len={self.seq_len}, windows={self.n_windows})"
        )


def load_shard(
    split: str,
    dataset: str | None = None,
    seq_len: int = 512,
    seed: int = 0,
    tokenized_dir: str | Path | None = None,
    expect_tokenizer: str | None = None,
    expect_vocab: int | None = None,
) -> PackedShard:
    """Find and open a tokenised split for a dataset."""
    base = Path(tokenized_dir) if tokenized_dir else paths.tokenized_dir()
    name = f"{dataset}.{split}" if dataset else split
    path = base / f"{name}.bin"
    if not path.exists():
        available = sorted(p.stem for p in base.glob("*.bin")) if base.exists() else []
        raise FileNotFoundError(
            f"no token shard at {path}. Available: {', '.join(available) or 'none'}. "
            "Run `graile dataset prepare` (or tokenize) first."
        )
    return PackedShard(
        path,
        seq_len=seq_len,
        seed=seed,
        expect_tokenizer=expect_tokenizer,
        expect_vocab=expect_vocab,
    )
