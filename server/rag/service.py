"""Document ingestion and retrieval."""

from __future__ import annotations

from ..config import Settings
from .chunk import chunk_text, extract_text
from .embed import Embedder
from .store import VectorStore


class RagService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = VectorStore(settings.data_dir / "graile.db")
        self.embedder = Embedder(settings)

    async def add_document(self, name: str, data: bytes) -> dict:
        text = extract_text(name, data)
        if not text.strip():
            raise ValueError("No readable text was found in that file")
        chunks = chunk_text(text)
        if not chunks:
            raise ValueError("The document is too short to index")
        if len(chunks) > 2000:
            raise ValueError("The document produces too many chunks (limit 2000)")
        vectors = await self.embedder.embed(chunks, kind="document")
        return self.store.add_document(name, len(data), chunks, vectors)

    async def search(
        self, query: str, limit: int = 4, *, document_ids: list[str] | None = None
    ) -> list[dict]:
        vectors = await self.embedder.embed([query], kind="query")
        if not vectors:
            return []
        return self.store.search(vectors[0], limit=limit, document_ids=document_ids)

    async def shutdown(self) -> None:
        await self.embedder.shutdown()
