"""Byte-level BPE merge learning.

The merge loop is the classic algorithm: count adjacent symbol pairs weighted by
word frequency, merge the most frequent pair, repeat. Two implementation choices
keep it usable on real corpora:

* words are tuples of integer ids, so no string is rebuilt per merge;
* pair counts are maintained incrementally with a lazily-invalidated heap,
  instead of rescanning every pair on every merge.

The heap can accumulate stale entries, so it is compacted when it grows past a
multiple of the live pair count. Everything is deterministic: ties are broken by
the pair itself, never by dictionary order.
"""

from __future__ import annotations

import heapq
import re
from collections import Counter
from collections.abc import Callable, Iterable
from typing import TypeAlias

Word: TypeAlias = tuple[int, ...]
Pair: TypeAlias = tuple[int, int]

#: A GPT-2 style splitter, extended to keep underscores and to never drop a
#: character. Anything the pattern does not match is emitted as its own chunk by
#: :func:`pretokenize`, so ``"".join(pretokenize(text)) == text`` always holds -
#: that property is asserted in the test suite, because losing a character here
#: would silently corrupt every training token.
PRETOKEN_PATTERN = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)"""  # contractions
    r"""|[^\W\d_]+"""  # letters (unicode)
    r"""|_+"""  # underscores
    r"""|\d{1,3}"""  # digits in groups of at most three
    r"""| ?[^\s\w]+[\r\n]*"""  # punctuation / symbols, optional leading space
    r"""|[\r\n]+"""  # newlines
    r"""|\s+(?!\S)"""  # trailing whitespace
    r"""|\s+""",  # any other whitespace run
    re.UNICODE,
)

_MAX_HEAP_FACTOR = 4
_MIN_HEAP_ENTRIES = 200_000


def pretokenize(text: str) -> list[str]:
    """Split text into BPE pre-tokens without losing a single character."""
    if not text:
        return []
    pieces: list[str] = []
    position = 0
    for match in PRETOKEN_PATTERN.finditer(text):
        if match.start() > position:
            pieces.append(text[position : match.start()])
        pieces.append(match.group(0))
        position = match.end()
    if position < len(text):
        pieces.append(text[position:])
    return pieces


def _increment(
    word: Word,
    freq: int,
    pair_counts: Counter[Pair],
    pair_words: dict[Pair, set[Word]],
    heap: list[tuple[int, int, int]],
) -> None:
    for pair in zip(word, word[1:]):
        count = pair_counts.get(pair, 0) + freq
        pair_counts[pair] = count
        pair_words.setdefault(pair, set()).add(word)
        heapq.heappush(heap, (-count, pair[0], pair[1]))


def _decrement(
    word: Word,
    freq: int,
    pair_counts: Counter[Pair],
    pair_words: dict[Pair, set[Word]],
    heap: list[tuple[int, int, int]],
) -> None:
    for pair in zip(word, word[1:]):
        count = pair_counts.get(pair, 0) - freq
        if count <= 0:
            pair_counts.pop(pair, None)
            pair_words.pop(pair, None)
            continue
        pair_counts[pair] = count
        heapq.heappush(heap, (-count, pair[0], pair[1]))
        words = pair_words.get(pair)
        if words is not None:
            words.discard(word)
            if not words:
                pair_words.pop(pair, None)


def _replace_pair(word: Word, pair: Pair, new_id: int) -> Word:
    out: list[int] = []
    i = 0
    n = len(word)
    while i < n:
        if i < n - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


def _compact(
    pair_counts: Counter[Pair], heap: list[tuple[int, int, int]]
) -> list[tuple[int, int, int]]:
    return [(-count, pair[0], pair[1]) for pair, count in pair_counts.items()]


def count_words(
    texts: Iterable[str], max_bytes: int | None = None
) -> tuple[dict[Word, int], int]:
    """Build the word-frequency table for a corpus.

    Returns ``(words, bytes_consumed)``. ``max_bytes`` truncates the corpus so
    tokenizer training stays bounded in time; it is reported back to the caller
    so the resulting tokenizer can record what it actually saw.
    """
    words: dict[Word, int] = {}
    consumed = 0
    for text in texts:
        if max_bytes is not None:
            remaining = max_bytes - consumed
            if remaining <= 0:
                break
            if len(text.encode("utf-8", errors="ignore")) > remaining:
                # Cut on a character boundary close to the byte budget.
                text = text.encode("utf-8", errors="ignore")[:remaining].decode(
                    "utf-8", errors="ignore"
                )
        consumed += len(text.encode("utf-8", errors="ignore"))
        for piece in pretokenize(text):
            data = piece.encode("utf-8")
            if not data:
                continue
            key = tuple(data)
            words[key] = words.get(key, 0) + 1
    return words, consumed


def train_bpe(
    texts: Iterable[str],
    num_merges: int,
    min_frequency: int = 2,
    max_bytes: int | None = None,
    callback: Callable[[int, int], None] | None = None,
) -> tuple[list[Pair], int, int]:
    """Learn byte-pair merges.

    Returns ``(merges, bytes_consumed, unique_words)``. Merges are ordered: the
    id of a merged symbol is ``256 + index`` in this list.
    """
    if num_merges < 0:
        raise ValueError("num_merges cannot be negative")
    words, consumed = count_words(texts, max_bytes=max_bytes)
    pair_counts: Counter[Pair] = Counter()
    pair_words: dict[Pair, set[Word]] = {}
    heap: list[tuple[int, int, int]] = []

    for word, freq in words.items():
        _increment(word, freq, pair_counts, pair_words, heap)
    heapq.heapify(heap)

    merges: list[Pair] = []
    live_words = dict(words)
    for step in range(num_merges):
        pair: Pair | None = None
        while heap:
            neg_count, a, b = heap[0]
            candidate = (a, b)
            if pair_counts.get(candidate) == -neg_count:
                pair = candidate
                break
            heapq.heappop(heap)
        if pair is None:
            break
        heapq.heappop(heap)
        if pair_counts[pair] < min_frequency:
            break

        new_id = 256 + len(merges)
        merges.append(pair)
        affected = list(pair_words.get(pair, ()))
        for word in affected:
            freq = live_words.pop(word, None)
            if freq is None:
                continue
            _decrement(word, freq, pair_counts, pair_words, heap)
            merged = _replace_pair(word, pair, new_id)
            live_words[merged] = live_words.get(merged, 0) + freq
            _increment(merged, freq, pair_counts, pair_words, heap)

        pair_counts.pop(pair, None)
        pair_words.pop(pair, None)
        if len(heap) > max(_MIN_HEAP_ENTRIES, _MAX_HEAP_FACTOR * max(1, len(pair_counts))):
            heap = _compact(pair_counts, heap)
            heapq.heapify(heap)
        if callback is not None:
            callback(step + 1, len(merges))

    return merges, consumed, len(words)
