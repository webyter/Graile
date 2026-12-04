"""The Graile tokenizer: byte-level BPE with explicit special tokens.

Layout of the id space (fixed for a given tokenizer version):

===========  =====================================================
ids          meaning
===========  =====================================================
0 - 255      raw bytes, so any UTF-8 text is representable
256 + i      merge ``i`` of the learned merge table
then         special tokens (BOS, EOS, PAD, role markers, ...)
then         reserved tokens kept for future multimodal inputs
===========  =====================================================

Because merges only ever reference earlier ids, the whole vocabulary can be
rebuilt from ``(merges, special_tokens)`` - no token strings are stored, so
there is no encoding ambiguity in the saved file.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from graile.core.config import SPECIAL_TOKENS, TokenizerConfig
from graile.tokenizer.bpe import pretokenize, train_bpe

BASE_VOCAB = 256
_CACHE_LIMIT = 200_000


class Tokenizer:
    """Byte-level BPE encoder/decoder."""

    FORMAT = "graile-bpe"

    def __init__(
        self,
        merges: Sequence[tuple[int, int]],
        special_tokens: Sequence[str] | None = None,
        version: str = "1",
        config: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.merges: list[tuple[int, int]] = [tuple(m) for m in merges]  # type: ignore[misc]
        self.special_tokens: list[str] = list(
            SPECIAL_TOKENS if special_tokens is None else special_tokens
        )
        self.version = version
        self.config = config or {}
        self.metadata = metadata or {}
        self._cache: dict[bytes, tuple[int, ...]] = {}

        self.ranks: dict[tuple[int, int], int] = {}
        self._id_to_bytes: list[bytes] = [bytes([i]) for i in range(BASE_VOCAB)]
        for index, pair in enumerate(self.merges):
            if pair in self.ranks:
                raise ValueError(f"duplicate merge {pair} in merge table")
            a, b = pair
            if not (0 <= a < len(self._id_to_bytes) and 0 <= b < len(self._id_to_bytes)):
                raise ValueError(f"merge {index} references unknown ids {pair}")
            self.ranks[pair] = index
            self._id_to_bytes.append(self._id_to_bytes[a] + self._id_to_bytes[b])

        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        for token in self.special_tokens:
            if token in self.special_to_id:
                raise ValueError(f"duplicate special token {token!r}")
            idx = len(self._id_to_bytes)
            self.special_to_id[token] = idx
            self.id_to_special[idx] = token
            self._id_to_bytes.append(token.encode("utf-8"))

        self._special_pattern = (
            self._build_special_pattern(self.special_tokens) if self.special_tokens else None
        )

    # -- construction -------------------------------------------------------
    @staticmethod
    def _build_special_pattern(tokens: Sequence[str]):
        import re

        ordered = sorted((t for t in tokens if t), key=len, reverse=True)
        if not ordered:
            return None
        return re.compile("(" + "|".join(re.escape(t) for t in ordered) + ")")

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        config: TokenizerConfig,
        callback: Callable[[int, int], None] | None = None,
    ) -> Tokenizer:
        """Learn a tokenizer from a corpus iterator."""
        merges, consumed, unique_words = train_bpe(
            texts,
            num_merges=config.num_merges,
            min_frequency=config.min_frequency,
            max_bytes=config.max_train_bytes,
            callback=callback,
        )
        specials = config.special_tokens + config.reserved_tokens
        return cls(
            merges,
            specials,
            version=config.version,
            config=config.to_dict(),
            metadata={
                "trained_on_bytes": consumed,
                "unique_pretokens": unique_words,
                "created_at": time.time(),
            },
        )

    # -- properties ---------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return len(self._id_to_bytes)

    @property
    def n_merges(self) -> int:
        return len(self.merges)

    def __len__(self) -> int:
        return self.vocab_size

    def get_special(self, name: str) -> int | None:
        return self.special_to_id.get(name)

    @property
    def bos_id(self) -> int:
        return self._require_special("<|bos|>")

    @property
    def eos_id(self) -> int:
        return self._require_special("<|eos|>")

    @property
    def pad_id(self) -> int:
        return self._require_special("<|pad|>")

    def _require_special(self, name: str) -> int:
        idx = self.special_to_id.get(name)
        if idx is None:
            raise KeyError(f"tokenizer has no special token {name!r}")
        return idx

    # -- encoding -----------------------------------------------------------
    def _encode_word(self, data: bytes) -> tuple[int, ...]:
        cached = self._cache.get(data)
        if cached is not None:
            return cached
        ids = list(data)
        while len(ids) >= 2:
            best_rank: int | None = None
            best_pos = -1
            for i in range(len(ids) - 1):
                rank = self.ranks.get((ids[i], ids[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pos = i
            if best_rank is None:
                break
            ids[best_pos : best_pos + 2] = [BASE_VOCAB + best_rank]
        result = tuple(ids)
        if len(self._cache) > _CACHE_LIMIT:
            self._cache.clear()
        self._cache[data] = result
        return result

    def _encode_plain(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in pretokenize(text):
            data = piece.encode("utf-8")
            if data:
                out.extend(self._encode_word(data))
        return out

    def encode(
        self,
        text: str,
        allow_special: bool = True,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Encode text to token ids.

        ``allow_special`` recognises literal special-token strings in the input;
        with it disabled they are encoded as ordinary text.
        """
        if not isinstance(text, str):
            raise TypeError("encode expects str")
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        if allow_special and self._special_pattern is not None:
            for chunk in self._special_pattern.split(text):
                if not chunk:
                    continue
                special = self.special_to_id.get(chunk)
                if special is not None:
                    ids.append(special)
                else:
                    ids.extend(self._encode_plain(chunk))
        else:
            ids.extend(self._encode_plain(text))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def encode_batch(
        self,
        texts: Sequence[str],
        add_bos: bool = False,
        add_eos: bool = False,
        allow_special: bool = True,
    ) -> list[list[int]]:
        return [
            self.encode(t, allow_special=allow_special, add_bos=add_bos, add_eos=add_eos)
            for t in texts
        ]

    def encode_document(self, text: str, bos: bool = True, eos: bool = True) -> list[int]:
        return self.encode(text, add_bos=bos, add_eos=eos)

    # -- decoding -----------------------------------------------------------
    def decode(self, ids: Iterable[int], skip_special: bool = True, errors: str = "replace") -> str:
        chunks: list[bytes] = []
        for token_id in ids:
            token_id = int(token_id)
            if token_id < 0 or token_id >= len(self._id_to_bytes):
                raise IndexError(f"token id {token_id} outside vocabulary of {self.vocab_size}")
            if skip_special and token_id in self.id_to_special:
                continue
            chunks.append(self._id_to_bytes[token_id])
        return b"".join(chunks).decode("utf-8", errors=errors)

    def decode_batch(self, batch: Iterable[Iterable[int]], skip_special: bool = True) -> list[str]:
        return [self.decode(ids, skip_special=skip_special) for ids in batch]

    def token_bytes(self, token_id: int) -> bytes:
        """Raw bytes of one token (empty for a malformed id)."""
        if not 0 <= token_id < len(self._id_to_bytes):
            raise IndexError(f"token id {token_id} outside vocabulary")
        return self._id_to_bytes[token_id]

    def token_repr(self, token_id: int) -> str:
        return repr(self._id_to_bytes[token_id])[2:-1]

    # -- persistence --------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.FORMAT,
            "version": self.version,
            "base_vocab": BASE_VOCAB,
            "merges": [list(pair) for pair in self.merges],
            "special_tokens": self.special_tokens,
            "config": self.config,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Tokenizer:
        if data.get("format") != cls.FORMAT:
            raise ValueError(f"not a Graile tokenizer file: format={data.get('format')!r}")
        if int(data.get("base_vocab", BASE_VOCAB)) != BASE_VOCAB:
            raise ValueError("unsupported base vocabulary size")
        return cls(
            [tuple(pair) for pair in data["merges"]],
            data.get("special_tokens") or list(SPECIAL_TOKENS),
            version=str(data.get("version", "1")),
            config=data.get("config") or {},
            metadata=data.get("metadata") or {},
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        payload["fingerprint"] = self.fingerprint()
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> Tokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tokenizer = cls.from_dict(data)
        recorded = data.get("fingerprint")
        if recorded and recorded != tokenizer.fingerprint():
            raise ValueError(
                f"tokenizer file {path} is corrupted: stored fingerprint {recorded} "
                f"does not match computed {tokenizer.fingerprint()}"
            )
        return tokenizer

    def fingerprint(self) -> str:
        payload = {
            "merges": [list(p) for p in self.merges],
            "special_tokens": self.special_tokens,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    # -- reporting ----------------------------------------------------------
    def info(self) -> dict[str, Any]:
        return {
            "format": self.FORMAT,
            "version": self.version,
            "fingerprint": self.fingerprint(),
            "vocab_size": self.vocab_size,
            "merges": self.n_merges,
            "special_tokens": dict(self.special_to_id),
            "trained_on_bytes": self.metadata.get("trained_on_bytes"),
        }

    def describe(self, limit: int = 20) -> list[str]:
        """Human-readable token dump used by ``graile tokenizer inspect``."""
        lines = [f"vocab_size={self.vocab_size} merges={self.n_merges} version={self.version}"]
        for token in self.special_tokens:
            lines.append(f"  {self.special_to_id[token]:>6}  special  {token}")
        for idx in range(min(limit, self.n_merges)):
            token_id = BASE_VOCAB + idx
            lines.append(f"  {token_id:>6}  merge    {self.token_repr(token_id)}")
        return lines

    def __repr__(self) -> str:
        return f"Tokenizer(vocab_size={self.vocab_size}, merges={self.n_merges}, version={self.version})"
