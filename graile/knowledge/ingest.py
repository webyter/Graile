"""Read your own files into the retrieval index.

This is ingestion, not filtering: every supported file is read with the same
readers the dataset pipeline uses (text, markdown, html, json, jsonl, csv,
parquet, source code), and nothing is dropped for what it says. A file that
cannot be decoded or parsed is reported and skipped, because there is no text to
index.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from graile.core.logging import get_logger
from graile.datasets.pipeline import iter_documents
from graile.knowledge.index import BM25Index

log = get_logger(__name__)

SUPPORTED_SUFFIXES = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".rst",
        ".html",
        ".htm",
        ".json",
        ".jsonl",
        ".csv",
        ".toml",
        ".yaml",
        ".yml",
        ".py",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".c",
        ".h",
        ".cc",
        ".cpp",
        ".hpp",
        ".java",
        ".go",
        ".rs",
        ".rb",
        ".php",
        ".sh",
        ".sql",
    }
)

MAX_FILE_BYTES = 4_000_000
MAX_FILES = 2000


@dataclass
class IngestResult:
    path: str
    document_id: int
    chunks: int
    bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "document_id": self.document_id,
            "chunks": self.chunks,
            "bytes": self.bytes,
        }


def _collect(path: Path, limit: int) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        return []
    found: list[Path] = []
    for candidate in sorted(path.rglob("*")):
        if len(found) >= limit:
            break
        if not candidate.is_file():
            continue
        if candidate.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if any(part.startswith(".") for part in candidate.parts):
            continue
        try:
            if candidate.stat().st_size > MAX_FILE_BYTES:
                continue
        except OSError:
            continue
        found.append(candidate)
    return found


def _document_text(path: Path) -> tuple[str, int]:
    """Concatenate every reader document of one file, in source order."""
    pieces: list[str] = []
    for document in iter_documents(path):
        text = document.text.strip()
        if text:
            pieces.append(text)
    joined = "\n\n".join(pieces)
    return joined, len(joined.encode("utf-8", errors="ignore"))


def ingest_path(
    index: BM25Index,
    path: str | Path,
    *,
    max_files: int = MAX_FILES,
    recursive: bool = True,
) -> list[IngestResult]:
    """Index one file or every supported file under a directory.

    Returns one result per file. Errors are logged per file and do not stop the
    rest of a directory: a single unreadable file must not lose the batch.
    """
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"{target} does not exist")
    files = _collect(target, max_files) if recursive else [target] if target.is_file() else []
    results: list[IngestResult] = []
    for file_path in files:
        try:
            text, byte_count = _document_text(file_path)
        except Exception as exc:  # noqa: BLE001 - one bad file, not the batch
            log.warning("skipping %s: %s", file_path, exc)
            continue
        if not text:
            log.debug("no text in %s", file_path)
            continue
        title = file_path.name
        written = index.ingest(str(file_path), title, text)
        results.append(
            IngestResult(
                path=str(file_path),
                document_id=int(written["document_id"]),
                chunks=int(written["chunks"]),
                bytes=byte_count,
            )
        )
    return results


def iter_supported(path: Path) -> Iterator[Path]:
    """Yield the files ``ingest_path`` would read, without reading them."""
    for file_path in _collect(path, MAX_FILES):
        yield file_path


def summary(results: list[IngestResult], started: float) -> dict[str, Any]:
    return {
        "documents": len(results),
        "chunks": sum(result.chunks for result in results),
        "bytes": sum(result.bytes for result in results),
        "seconds": round(time.time() - started, 3),
    }
