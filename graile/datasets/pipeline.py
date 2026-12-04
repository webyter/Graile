"""Reading documents out of the formats Graile accepts.

Every reader yields :class:`Document` objects lazily; a 240 MB parquet shard is
streamed batch by batch and never materialised in memory as a list.

Normalisation is deliberately conservative. Code and Markdown depend on leading
whitespace and line structure, so only line endings, control characters and
trailing spaces are touched.
"""

from __future__ import annotations

import csv
import html
import json
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from graile.core.logging import get_logger

log = get_logger(__name__)

CODE_EXTENSIONS = {
    ".py",
    ".pyi",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".html",
    ".htm",
    ".css",
    ".scss",
    ".c",
    ".h",
    ".cc",
    ".cpp",
    ".hpp",
    ".rs",
    ".go",
    ".java",
    ".kt",
    ".sh",
    ".bash",
    ".zsh",
    ".sql",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".md",
    ".rst",
    ".tex",
}

_TEXT_COLUMNS = ("text", "content", "code", "body", "story", "document", "raw_content")
_MAX_DOC_CHARS = 200_000


@dataclass
class Document:
    text: str
    source: str
    doc_id: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.text)


_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TRAILING_WS_RE = re.compile(r"[ \t]+$", re.MULTILINE)
_BLANK_RUN_RE = re.compile(r"\n{4,}")


def normalize_text(text: str, *, strip_trailing: bool = True) -> str:
    """Normalise line endings and control characters without rewriting content."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)
    text = _CONTROL_RE.sub("", text)
    if strip_trailing:
        text = _TRAILING_WS_RE.sub("", text)
    text = _BLANK_RUN_RE.sub("\n\n\n", text)
    return text.strip("\n")


def _split_long(text: str, limit: int = _MAX_DOC_CHARS) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + limit)
        if end < len(text):
            cut = text.rfind("\n\n", start + limit // 2, end)
            if cut > start:
                end = cut
        chunks.append(text[start:end])
        start = end
    return chunks


class _HTMLTextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in ("p", "br", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"):
            self.chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag in ("p", "div", "li", "tr"):
            self.chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self.chunks.append(data)

    def text(self) -> str:
        raw = "".join(self.chunks)
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def html_to_text(markup: str) -> str:
    parser = _HTMLTextExtractor()
    try:
        parser.feed(markup)
        parser.close()
    except Exception as exc:  # pragma: no cover - malformed markup
        log.debug("html parse issue: %s", exc)
        return html.unescape(re.sub(r"<[^>]+>", " ", markup))
    return parser.text()


def _pick_text(record: dict[str, Any]) -> str | None:
    for column in _TEXT_COLUMNS:
        value = record.get(column)
        if isinstance(value, str) and value.strip():
            return value
    # Fall back to the longest string field, which is nearly always the payload.
    best: str | None = None
    for value in record.values():
        if isinstance(value, str) and (best is None or len(value) > len(best)):
            best = value
    return best


def _iter_text_file(path: Path, source: str, split_paragraphs: bool = False) -> Iterator[Document]:
    text = path.read_text(encoding="utf-8", errors="replace")
    normalised = normalize_text(text)
    if not split_paragraphs:
        for index, chunk in enumerate(_split_long(normalised)):
            if chunk.strip():
                yield Document(text=chunk, source=source, doc_id=f"{path.name}:{index}", meta={})
        return
    # Plain text corpora are split on blank lines: one paragraph per document
    # gives deduplication and splitting a useful granularity, and keeps a whole
    # book from becoming a single 10 MB document.
    index = 0
    for block in re.split(r"\n\s*\n", normalised):
        block = block.strip("\n")
        if len(block.strip()) < 2:
            continue
        for chunk in _split_long(block):
            yield Document(
                text=chunk, source=source, doc_id=f"{path.name}:{index}", meta={}
            )
            index += 1


def _iter_markdown(path: Path, source: str) -> Iterator[Document]:
    text = normalize_text(path.read_text(encoding="utf-8", errors="replace"))
    # Split on headings so a README becomes several topical documents.
    parts = re.split(r"(?m)^(?=#{1,3} )", text)
    index = 0
    for part in parts:
        part = part.strip()
        if not part:
            continue
        for chunk in _split_long(part):
            yield Document(
                text=chunk,
                source=source,
                doc_id=f"{path.name}:{index}",
                meta={"format": "markdown"},
            )
            index += 1


def _iter_jsonl(path: Path, source: str) -> Iterator[Document]:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for lineno, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, str):
                text = record
                meta: dict[str, Any] = {}
            elif isinstance(record, dict):
                text = _pick_text(record) or ""
                meta = {k: v for k, v in record.items() if isinstance(v, (str, int, float))}
            else:
                continue
            text = normalize_text(text)
            if text:
                yield Document(text=text, source=source, doc_id=f"{path.name}:{lineno}", meta=meta)


def _iter_json(path: Path, source: str) -> Iterator[Document]:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        try:
            payload = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not valid JSON: {exc}") from exc

    records: list[Any]
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        for key in ("data", "records", "documents", "rows"):
            if isinstance(payload.get(key), list):
                records = payload[key]
                break
        else:
            records = [payload]
    else:
        raise ValueError(f"{path} contains neither a list nor an object")

    for index, record in enumerate(records):
        if isinstance(record, str):
            text, meta = record, {}
        elif isinstance(record, dict):
            text = _pick_text(record) or ""
            meta = {k: v for k, v in record.items() if isinstance(v, (str, int, float))}
        else:
            continue
        text = normalize_text(text)
        if text:
            yield Document(text=text, source=source, doc_id=f"{path.name}:{index}", meta=meta)


def _iter_parquet(path: Path, source: str, batch_size: int = 64) -> Iterator[Document]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - pyarrow is a hard dependency
        raise RuntimeError("pyarrow is required to read parquet datasets") from exc

    parquet = pq.ParquetFile(path)
    index = 0
    for batch in parquet.iter_batches(batch_size=batch_size):
        for record in batch.to_pylist():
            text = _pick_text(record) if isinstance(record, dict) else None
            if not text:
                continue
            meta = {
                key: record[key]
                for key in ("id", "url", "title")
                if isinstance(record, dict) and key in record and isinstance(record[key], str)
            }
            normalized = normalize_text(text)
            if normalized:
                yield Document(
                    text=normalized, source=source, doc_id=f"{path.name}:{index}", meta=meta
                )
                index += 1


def _iter_csv(path: Path, source: str) -> Iterator[Document]:
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for index, record in enumerate(reader):
            text = _pick_text({k: v for k, v in record.items() if isinstance(v, str)})
            if not text:
                continue
            normalized = normalize_text(text)
            if normalized:
                yield Document(
                    text=normalized, source=source, doc_id=f"{path.name}:{index}", meta={}
                )


def _iter_html(path: Path, source: str) -> Iterator[Document]:
    markup = path.read_text(encoding="utf-8", errors="replace")
    for index, chunk in enumerate(_split_long(normalize_text(html_to_text(markup)))):
        if chunk.strip():
            yield Document(
                text=chunk, source=source, doc_id=f"{path.name}:{index}", meta={"format": "html"}
            )


def iter_documents(path: str | Path, source: str | None = None) -> Iterator[Document]:
    """Yield documents from one file, choosing a reader by suffix."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(target)
    if target.is_dir():
        for child in sorted(target.rglob("*")):
            if child.is_file():
                yield from iter_documents(child, source=source or target.name)
        return

    label = source or target.stem
    suffix = target.suffix.lower()
    if suffix == ".parquet":
        yield from _iter_parquet(target, label)
    elif suffix == ".jsonl" or suffix == ".ndjson":
        yield from _iter_jsonl(target, label)
    elif suffix == ".json":
        yield from _iter_json(target, label)
    elif suffix == ".csv":
        yield from _iter_csv(target, label)
    elif suffix in (".html", ".htm"):
        yield from _iter_html(target, label)
    elif suffix == ".md":
        yield from _iter_markdown(target, label)
    elif suffix == ".txt":
        yield from _iter_text_file(target, label, split_paragraphs=True)
    elif suffix in CODE_EXTENSIONS:
        yield from _iter_text_file(target, label)
    else:
        log.warning("skipping unsupported file type: %s", target)
