"""Local embeddings through a dedicated llama-server instance."""

from __future__ import annotations

import asyncio

from ..config import Settings
from ..llama_server import LlamaServer
from ..models import resolve_model


class Embedder:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.server: LlamaServer | None = None
        self._lock = asyncio.Lock()

    async def ensure(self) -> LlamaServer:
        async with self._lock:
            if self.server is not None and self.server.alive:
                return self.server
            resolved = resolve_model(self.settings, self.settings.embed_model)
            if resolved.path is None or not resolved.path.is_file():
                raise RuntimeError(
                    f"Embedding model {resolved.label} is not installed. "
                    "Download it from Settings or run ./scripts/bootstrap.sh."
                )
            server = LlamaServer(self.settings, resolved.path, embeddings=True, ctx=2048)
            await server.start()
            self.server = server
            return server

    async def embed(self, texts: list[str], kind: str = "document") -> list[list[float]]:
        if not texts:
            return []
        server = await self.ensure()
        prefix = "search_query: " if kind == "query" else "search_document: "
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 16):
            batch = [prefix + text for text in texts[start : start + 16]]
            vectors.extend(await server.embeddings(batch))
        return vectors

    async def shutdown(self) -> None:
        if self.server:
            await self.server.stop()
        self.server = None
