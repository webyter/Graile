"""On-demand batches from prepared JSONL without writing token shards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from graile.tokenizer.vocab import Tokenizer


class JsonlStreamingBatchSource:
    """Random document windows tokenized only when a training batch is requested."""

    def __init__(
        self,
        path: str | Path,
        tokenizer: Tokenizer,
        seq_len: int,
        seed: int = 0,
    ) -> None:
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.name = self.path.parent.name
        if seq_len < 1:
            raise ValueError("seq_len must be positive")
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.offsets = self._index_documents()
        if not self.offsets:
            raise ValueError(f"{self.path} contains no non-empty text records")
        stat = self.path.stat()
        self.file_size = stat.st_size
        self.file_mtime_ns = stat.st_mtime_ns
        self.tokenizer_fingerprint = tokenizer.fingerprint()
        self.windows_served = 0

    def _parse_text(self, raw: bytes, line_number: int) -> str:
        try:
            record = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"invalid JSONL record at {self.path}:{line_number}") from exc
        if not isinstance(record, dict) or not isinstance(record.get("text"), str):
            raise ValueError(f"record at {self.path}:{line_number} has no text field")
        return record["text"]

    def _index_documents(self) -> list[int]:
        offsets: list[int] = []
        with self.path.open("rb") as source:
            line_number = 0
            while True:
                offset = source.tell()
                raw = source.readline()
                if not raw:
                    break
                line_number += 1
                if not raw.strip():
                    continue
                text = self._parse_text(raw, line_number)
                if text.strip():
                    offsets.append(offset)
        return offsets

    def _text_at(self, index: int) -> str:
        with self.path.open("rb") as source:
            source.seek(self.offsets[index])
            raw = source.readline()
        return self._parse_text(raw, index + 1)

    def _encode_at(self, index: int, max_chars: int, random_crop: bool = False) -> list[int]:
        text = self._text_at(index)
        if len(text) > max_chars:
            if random_crop:
                start = int(self.rng.integers(len(text) - max_chars + 1))
                text = text[start : start + max_chars]
            else:
                text = text[:max_chars]
        return self.tokenizer.encode(text, add_eos=True)

    def sample_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        inputs: list[list[int]] = []
        targets: list[list[int]] = []
        required = self.seq_len + 1
        max_chars = max(256, self.seq_len * 16)
        for _ in range(batch_size):
            tokens: list[int] = []
            while len(tokens) < required:
                document = self._encode_at(
                    int(self.rng.integers(len(self.offsets))),
                    max_chars=max_chars,
                    random_crop=True,
                )
                if not tokens and len(document) >= required:
                    start = int(self.rng.integers(len(document) - self.seq_len))
                    tokens = document[start : start + required]
                else:
                    tokens.extend(document[: required - len(tokens)])
            start = int(self.rng.integers(len(tokens) - self.seq_len))
            window = tokens[start : start + required]
            inputs.append(window[:-1])
            targets.append(window[1:])
        self.windows_served += batch_size
        return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)

    def fixed_batches(
        self, batch_size: int, n_batches: int
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        if batch_size <= 0 or n_batches <= 0:
            raise ValueError("batch_size and n_batches must be positive")
        required = batch_size * n_batches * self.seq_len + 1
        max_chars = max(256, required * 16)
        tokens: list[int] = []
        for index in range(len(self.offsets)):
            document = self._encode_at(index, max_chars=max_chars)
            tokens.extend(document[: max(0, required - len(tokens))])
            if len(tokens) >= required:
                break

        n_windows = min(n_batches * batch_size, max(0, (len(tokens) - 1) // self.seq_len))
        batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for batch_index in range(0, n_windows, batch_size):
            inputs: list[list[int]] = []
            targets: list[list[int]] = []
            for window_index in range(batch_index, min(batch_index + batch_size, n_windows)):
                start = window_index * self.seq_len
                inputs.append(tokens[start : start + self.seq_len])
                targets.append(tokens[start + 1 : start + self.seq_len + 1])
            batches.append(
                (torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long))
            )
        return batches

    def state_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "file_size": self.file_size,
            "file_mtime_ns": self.file_mtime_ns,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "seq_len": self.seq_len,
            "seed": self.seed,
            "rng": self.rng.bit_generator.state,
            "windows_served": self.windows_served,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not state:
            return
        expected = {
            "path": str(self.path),
            "file_size": self.file_size,
            "file_mtime_ns": self.file_mtime_ns,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "seq_len": self.seq_len,
        }
        mismatches = [key for key, value in expected.items() if state.get(key) != value]
        if mismatches:
            raise ValueError(
                "streaming dataset changed since checkpoint: " + ", ".join(mismatches)
            )
        self.rng.bit_generator.state = state["rng"]
        self.windows_served = int(state.get("windows_served", 0))
