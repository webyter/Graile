"""Long-term memory and retrieval-augmented context.

The memory is rows in the same SQLite file as everything else: what you asked
Graile to remember, conversations it kept, and the passages it indexed from
your files. Retrieval is BM25 in ``index.py`` - lexical, offline, and built
from your own corpus, because pretrained embedding weights are not part of this
project.
"""

from graile.knowledge.evaluate import evaluate_retrieval, load_labels
from graile.knowledge.index import BM25Index, SearchHit, chunk_text, combine_with_memory, terms
from graile.knowledge.ingest import IngestResult, ingest_path, iter_supported

__all__ = [
    "BM25Index",
    "IngestResult",
    "SearchHit",
    "chunk_text",
    "combine_with_memory",
    "evaluate_retrieval",
    "ingest_path",
    "iter_supported",
    "load_labels",
    "terms",
]
