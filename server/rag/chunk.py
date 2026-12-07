"""Text extraction and heading-aware chunking for document RAG."""

from __future__ import annotations

import io
import re
from pathlib import Path

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


def _strip_html(text: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return re.sub(r"[ \t]+", " ", text)


def extract_text(filename: str, data: bytes) -> str:
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("File is larger than 20 MB")
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    if b"\x00" in data[:4096]:
        raise ValueError("Binary files are not supported")
    text = data.decode("utf-8", "replace")
    if suffix in {".html", ".htm", ".xml"}:
        text = _strip_html(text)
    return text


def chunk_text(text: str, max_chars: int = 800, overlap: int = 120) -> list[str]:
    """Split on headings/blank lines, then pack passages up to ``max_chars``."""
    if max_chars < 1 or not 0 <= overlap < max_chars:
        raise ValueError("Require 0 <= overlap < max_chars")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    blocks: list[str] = []
    current: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            if current:
                blocks.append("\n".join(current))
                current = []
            continue
        if stripped.startswith("#") and current:
            blocks.append("\n".join(current))
            current = []
        current.append(line.rstrip())
    if current:
        blocks.append("\n".join(current))

    chunks: list[str] = []
    buffer = ""
    for block in blocks:
        if not buffer:
            buffer = block
        elif len(buffer) + len(block) + 2 <= max_chars:
            buffer += "\n\n" + block
        else:
            chunks.append(buffer.strip())
            tail = buffer[-overlap:] if overlap else ""
            buffer = (tail + "\n\n" + block).strip() if tail else block
    if buffer.strip():
        chunks.append(buffer.strip())

    # A single huge paragraph still needs splitting.
    result: list[str] = []
    for chunk in chunks:
        while len(chunk) > max_chars:
            result.append(chunk[:max_chars].strip())
            chunk = chunk[max_chars - overlap :].strip()
        if chunk:
            result.append(chunk)
    return [chunk for chunk in result if len(chunk) >= 20]
