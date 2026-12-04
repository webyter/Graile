"""Dataset acquisition, cleaning, deduplication and tokenisation."""

from graile.datasets.pipeline import Document, iter_documents, normalize_text
from graile.datasets.sources import SOURCES, fetch_source, list_sources
from graile.datasets.binshard import PackedShard, tokenize_split

__all__ = [
    "SOURCES",
    "Document",
    "PackedShard",
    "fetch_source",
    "iter_documents",
    "list_sources",
    "normalize_text",
    "tokenize_split",
]
