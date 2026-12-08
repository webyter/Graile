"""Graile HTTP API: local inference, RAG, tools and SSE streaming."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import anyio
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .agent import SKILL, stream_agent
from .config import Settings, settings as default_settings
from .context import ContextTooLong, fit_messages, output_limit
from .engine import EngineNotReady, GenParams
from .engine_factory import build_engine
from .models import MODELS, list_models, progress_for, start_download, thinking_supported
from .rag.chunk import MAX_UPLOAD_BYTES
from .rag.service import RagService

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
log = logging.getLogger("graile.api")

SYSTEM_PROMPT = (
    "You are Graile, a concise and friendly AI assistant running locally on the "
    "user's computer. Answer clearly and directly. Use Markdown when it helps, "
    "and keep answers as short as the question allows. If numbered sources are "
    "provided, ground your answer in them and cite them like [1]. If no sources "
    "are provided, do not add citation markers. Do not invent facts or identities. "
    "If a nickname, handle, or short name does not identify a specific person or "
    "thing with confidence from the conversation, say you are not sure which one "
    "they mean and ask for a detail. Answer directly when the reference is clear."
)


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = Field(min_length=1, max_length=32_000)

    @field_validator("content")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content must not be blank")
        return value


MAX_CHAT_DOCUMENTS = 20
MAX_CHAT_MESSAGES = 200


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=MAX_CHAT_MESSAGES)
    system: str | None = Field(default=None, max_length=4_000)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    top_k: int = Field(default=40, ge=0, le=200)
    min_p: float = Field(default=0.05, ge=0.0, le=1.0)
    max_new_tokens: int = Field(default=512, ge=1, le=4096)
    repetition_penalty: float = Field(default=1.05, ge=1.0, le=1.5)
    seed: int = Field(default=-1, ge=-1, le=2_147_483_647)
    thinking: bool = False
    tools: bool = True
    web: bool = True
    documents: list[str] = Field(default_factory=list, max_length=MAX_CHAT_DOCUMENTS)

    @field_validator("messages")
    @classmethod
    def _ends_with_user(cls, messages: list[Message]) -> list[Message]:
        if messages[-1].role != "user":
            raise ValueError("the last message must come from the user")
        return messages


def sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def source_block(sources: list[dict]) -> str:
    lines = [
        "The user attached these sources. Ground your answer in them and cite "
        "the relevant numbers like [1].",
    ]
    for index, source in enumerate(sources, start=1):
        lines.append(f"[{index}] {source['document']}")
        lines.append(source.get("snippet") or source.get("text", ""))
    return "\n\n".join(lines)


def create_app(engine=None, settings: Settings | None = None) -> FastAPI:
    config = settings or default_settings
    engine = engine or build_engine(config)
    rag: RagService | None = None

    def get_rag() -> RagService:
        nonlocal rag
        if rag is None:
            rag = RagService(config)
        return rag

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not engine.ready:
            engine.load_in_background()
        yield
        if rag is not None:
            await rag.shutdown()
        shutdown = getattr(engine, "shutdown", None)
        if shutdown is not None:
            await shutdown()

    app = FastAPI(title="Graile", version="2.0.0", lifespan=lifespan)
    app.state.engine = engine
    app.state.settings = config

    @app.get("/api/health")
    async def health():
        info = engine.info()
        info["capabilities"] = {
            "thinking": thinking_supported(engine),
            "rag": True,
            "tools": True,
            "web": config.allow_web,
        }
        return JSONResponse(info, status_code=503 if info["status"] == "error" else 200)

    @app.get("/api/config")
    async def app_config():
        return {
            "default_system": SYSTEM_PROMPT,
            "max_chat_documents": MAX_CHAT_DOCUMENTS,
            "max_chat_messages": MAX_CHAT_MESSAGES,
            "max_new_tokens": min(4096, output_limit(config.ctx)),
            "samplers": {
                "temperature": 0.7,
                "top_p": 0.95,
                "top_k": 40,
                "min_p": 0.05,
                "repetition_penalty": 1.05,
            },
            "capabilities": {
                "thinking": thinking_supported(engine),
                "rag": True,
                "tools": True,
                "web": config.allow_web,
            },
            "models": list_models(config, current=getattr(engine, "model_id", None)),
            "presets": [
                {"id": "assistant", "label": "Assistant", "prompt": SYSTEM_PROMPT},
                {
                    "id": "tutor",
                    "label": "Tutor",
                    "prompt": (
                        "You are a patient tutor. Explain ideas step by step, check "
                        "understanding with a short question at the end, and avoid jargon."
                    ),
                },
                {
                    "id": "engineer",
                    "label": "Engineer",
                    "prompt": (
                        "You are a senior software engineer. Give correct, runnable "
                        "answers with short code blocks and call out trade-offs."
                    ),
                },
                {
                    "id": "writer",
                    "label": "Writer",
                    "prompt": (
                        "You are an editor with a crisp style. Rewrite text so it is "
                        "clear and direct, and explain the main change you made."
                    ),
                },
            ],
        }

    @app.get("/api/models")
    async def models():
        current = getattr(engine, "model_id", None)
        items = list_models(config, current=current)
        for item in items:
            progress = progress_for(item["id"])
            if progress:
                item["progress"] = progress
        return {"current": current, "models": items}

    @app.post("/api/models/{model_id}/download")
    async def download(model_id: str):
        spec = MODELS.get(model_id)
        if spec is None:
            raise HTTPException(status_code=404, detail="unknown model")
        path = config.models_dir / spec.filename
        if path.is_file():
            return {"status": "installed", "model": model_id}
        progress = progress_for(model_id)
        if progress and progress.get("status") == "downloading":
            return JSONResponse({"status": "downloading", "model": model_id}, status_code=202)
        start_download(config, spec)
        return JSONResponse({"status": "downloading", "model": model_id}, status_code=202)

    @app.post("/api/models/{model_id}/activate")
    async def activate(model_id: str):
        if model_id not in MODELS:
            raise HTTPException(status_code=404, detail="unknown model")
        spec = MODELS[model_id]
        if spec.kind != "chat":
            raise HTTPException(status_code=400, detail="this model cannot be used for chat")
        path = config.models_dir / spec.filename
        if not path.is_file():
            raise HTTPException(status_code=409, detail="model is not downloaded")
        switch = getattr(engine, "switch_model", None)
        if switch is None:
            raise HTTPException(status_code=400, detail="this backend cannot switch models")
        try:
            return await switch(model_id)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/api/documents")
    async def documents():
        return {"documents": get_rag().store.list_documents()}

    @app.post("/api/documents")
    async def upload_document(file: UploadFile = File(...)):
        try:
            data = await file.read(MAX_UPLOAD_BYTES + 1)
        finally:
            await file.close()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File is larger than 20 MB")
        try:
            document = await get_rag().add_document(file.filename or "document", data)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return document

    @app.get("/api/documents/{document_id}")
    async def get_document(document_id: str):
        document = get_rag().store.get_document(document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="document not found")
        return document

    @app.delete("/api/documents/{document_id}")
    async def delete_document(document_id: str):
        return {"deleted": get_rag().store.delete_document(document_id)}

    @app.post("/api/chat")
    async def chat(payload: ChatRequest, request: Request):
        messages = [m.model_dump() for m in payload.messages]
        system = (payload.system or SYSTEM_PROMPT).strip()
        if system:
            messages = [{"role": "system", "content": system}] + [
                m for m in messages if m["role"] != "system"
            ]

        params = GenParams(
            temperature=payload.temperature,
            top_p=payload.top_p,
            top_k=payload.top_k,
            min_p=payload.min_p,
            max_new_tokens=min(payload.max_new_tokens, output_limit(config.ctx, tools=payload.tools)),
            repetition_penalty=payload.repetition_penalty,
            seed=payload.seed,
            thinking=payload.thinking,
        )
        cancel = threading.Event()
        sources: list[dict] = []
        retrieval_notice = None

        if payload.documents:
            try:
                results = await get_rag().search(
                    messages[-1]["content"], limit=4, document_ids=payload.documents
                )
                if results:
                    block = source_block(results)
                    if messages[0]["role"] == "system":
                        messages[0]["content"] += "\n\n" + block
                    else:
                        messages.insert(0, {"role": "system", "content": block})
                    sources = [
                        {
                            "index": index,
                            "document": item["document"],
                            "document_id": item["document_id"],
                            "snippet": item["text"][:500],
                            "score": item["score"],
                        }
                        for index, item in enumerate(results, start=1)
                    ]
                else:
                    retrieval_notice = "No passages were found in the attached documents."
            except Exception as exc:
                log.warning("retrieval failed: %s", exc)
                retrieval_notice = "Document search is unavailable. This reply will not use your attachments."

        if payload.tools:
            note = SKILL
            if messages[0]["role"] == "system":
                messages[0]["content"] = messages[0]["content"].rstrip() + "\n\n" + note
            else:
                messages.insert(0, {"role": "system", "content": note})
        try:
            messages = await fit_messages(
                engine, messages, config.ctx, params.max_new_tokens, tools=payload.tools
            )
        except ContextTooLong as exc:
            raise HTTPException(
                status_code=422, detail=str(exc), headers={"X-Graile-Error": "context-limit"}
            ) from exc

        if payload.tools:
            generator = stream_agent(
                engine, messages, params, cancel,
                allow_web=payload.web and config.allow_web and not payload.documents,
            )
        else:
            generator = engine.stream_chat(messages, params, cancel)

        async def events():
            try:
                if retrieval_notice:
                    yield sse("notice", {"message": retrieval_notice})
                if sources:
                    yield sse("sources", {"sources": sources})
                async for kind, body in generator:
                    if await request.is_disconnected():
                        cancel.set()
                        break
                    yield sse(kind, body)
            except EngineNotReady as exc:
                yield sse("error", {"message": str(exc)})
            except asyncio.CancelledError:
                cancel.set()
                raise
            finally:
                cancel.set()
                with anyio.CancelScope(shield=True):
                    await generator.aclose()

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    @app.get("/")
    async def index():
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


app = create_app()
