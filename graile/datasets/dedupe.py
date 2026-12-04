"""Exact and near-duplicate detection.

Two passes:

* an exact pass on a cryptographic hash of the normalised text, which catches
  re-ingested copies at no measurable cost;
* a MinHash + LSH pass estimating 5-gram Jaccard similarity, which catches the
  paraphrased boilerplate that dominates web crawls.

Signatures are computed with a fixed permutation family derived from a constant
seed, so the same corpus always produces the same decisions.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

_PRIME = (1 << 61) - 1
_SEED = 0x677261696C65  # "graile"


def _hash64(value: str) -> int:
    digest = hashlib.blake2b(value.encode("utf-8", errors="ignore"), digest_size=8, key=b"graile")
    return int.from_bytes(digest.digest(), "little")


def exact_hash(text: str) -> str:
    """Stable hash of a document used for exact duplicate detection."""
    return hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=16).hexdigest()


class MinHashDeduplicator:
    """LSH-backed near-duplicate detector."""

    def __init__(
        self,
        threshold: float = 0.8,
        num_perm: int = 32,
        shingle_size: int = 5,
        bands: int = 8,
        max_tokens: int = 4000,
    ) -> None:
        if num_perm % bands != 0:
            raise ValueError("num_perm must be divisible by bands")
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold = threshold
        self.num_perm = num_perm
        self.shingle_size = shingle_size
        self.bands = bands
        self.rows = num_perm // bands
        self.max_tokens = max_tokens

        rng = np.random.default_rng(_SEED)
        self._a = rng.integers(1, _PRIME, size=num_perm, dtype=np.uint64)
        self._b = rng.integers(0, _PRIME, size=num_perm, dtype=np.uint64)

        self._buckets: list[dict[bytes, list[int]]] = [{} for _ in range(bands)]
        self._signatures: list[np.ndarray] = []
        self._labels: list[str] = []
        self.exact: dict[str, int] = {}
        self.duplicates = 0
        self.checked = 0

    # -- signature ----------------------------------------------------------
    def signature(self, text: str) -> np.ndarray:
        tokens = text.lower().split()[: self.max_tokens]
        if not tokens:
            return np.zeros(self.num_perm, dtype=np.uint64)
        if len(tokens) < self.shingle_size:
            shingles = [" ".join(tokens)]
        else:
            shingles = {
                " ".join(tokens[i : i + self.shingle_size])
                for i in range(len(tokens) - self.shingle_size + 1)
            }
        hashes = np.fromiter(
            (_hash64(shingle) for shingle in shingles), dtype=np.uint64, count=len(shingles)
        )
        # Universal hashing: one (min) reduction over a permuted copy per row.
        mixed = hashes[:, None] * self._a[None, :] + self._b[None, :]
        return np.min(mixed, axis=0)

    # -- lsh ----------------------------------------------------------------
    def _band_keys(self, signature: np.ndarray) -> list[bytes]:
        return [
            signature[band * self.rows : (band + 1) * self.rows].tobytes()
            for band in range(self.bands)
        ]

    def _candidates(self, keys: list[bytes]) -> set[int]:
        found: set[int] = set()
        for band, key in enumerate(keys):
            found.update(self._buckets[band].get(key, ()))
        return found

    def similarity(self, left: np.ndarray, right: np.ndarray) -> float:
        if left.shape != right.shape:
            raise ValueError("signature shapes differ")
        return float(np.count_nonzero(left == right)) / left.shape[0]

    def add(self, text: str, label: str = "") -> tuple[bool, float, int | None]:
        """Register a document.

        Returns ``(is_duplicate, best_similarity, duplicate_of_index)``.
        """
        self.checked += 1
        digest = exact_hash(text)
        if digest in self.exact:
            self.duplicates += 1
            return True, 1.0, self.exact[digest]

        signature = self.signature(text)
        keys = self._band_keys(signature)
        best_similarity = 0.0
        best_index: int | None = None
        for candidate in self._candidates(keys):
            similarity = self.similarity(signature, self._signatures[candidate])
            if similarity > best_similarity:
                best_similarity, best_index = similarity, candidate
        if best_similarity >= self.threshold:
            self.duplicates += 1
            return True, best_similarity, best_index

        index = len(self._signatures)
        self._signatures.append(signature)
        self._labels.append(label or str(index))
        for band, key in enumerate(keys):
            self._buckets[band].setdefault(key, []).append(index)
        self.exact[digest] = index
        return False, best_similarity, None

    # -- reporting ----------------------------------------------------------
    @property
    def unique(self) -> int:
        return len(self._signatures)

    def stats(self) -> dict[str, Any]:
        return {
            "checked": self.checked,
            "kept": self.unique,
            "duplicates": self.duplicates,
            "threshold": self.threshold,
            "num_perm": self.num_perm,
            "bands": self.bands,
            "shingle_size": self.shingle_size,
        }
