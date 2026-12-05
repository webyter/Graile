"""The local FastAPI service.

What it is: one process, one user, one machine, bound to 127.0.0.1 by default.
Remote binds require explicit opt-in, TLS, and password authentication. Every
endpoint reads actual state from the database, checkpoints, dataset manifests,
or detected hardware.

What it is not: a hosted API or a multi-user service.

Auth: a password stored as an Argon2id hash, an HttpOnly session cookie, a
CSRF header on writes and a login rate limit. See ``auth.py`` for why each
part is there.

Chat: ``POST /api/chat`` completes a reply and ``POST /api/chat/stream``
streams it as SSE. Streaming is a POST rather than an EventSource GET because
a GET that writes messages would be wrong, and because a POST can carry the
CSRF header and the parameters in one place.

Retrieval: when ``use_context`` is on, the reply is built from BM25 passages
from your indexed files plus recalled memories, appended to the chat
template's neutral system line. No instruction, refusal or filter is added.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Iterator

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from graile import __version__
from graile.core import paths
from graile.core.logging import get_logger
from graile.service.auth import (
    SESSION_COOKIE,
    SESSION_SECONDS,
    MIN_PASSWORD_CHARS,
    Credentials,
    RateLimiter,
    Sessions,
)
from graile.service.schemas import (
    BackupRequest,
    ChatRequest,
    ControlRequest,
    ConversationCreate,
    ConversationRename,
    IngestRequest,
    LoginRequest,
    MemoryCreate,
    PasswordChange,
    ResponseRating,
)
from graile.storage import db as storage_db
from graile.storage.store import Store

log = get_logger(__name__)

LOGIN_LIMIT = 10
LOGIN_WINDOW = 900.0
WRITE_LIMIT = 120
WRITE_WINDOW = 60.0


def dashboard_dist() -> Path:
    """Where the built React dashboard lives (``cd frontend && npm run build``)."""
    return Path(__file__).resolve().parents[2] / "frontend" / "dist"


def _event(name: str, payload: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _client(request: Request) -> str:
    return request.client.host if request.client is not None else "unknown"


# --------------------------------------------------------------------------
# auth dependencies
# --------------------------------------------------------------------------
def require_session(request: Request) -> dict[str, Any]:
    if not request.app.state.require_auth:
        return {"csrf": "", "expires_at": 0.0, "anonymous": True}
    store: Store = request.app.state.store
    sessions = Sessions(store.conn)
    session = sessions.get(request.cookies.get(SESSION_COOKIE))
    if session is None:
        raise HTTPException(status_code=401, detail="not signed in")
    return session


def require_csrf(request: Request, session: dict[str, Any] = Depends(require_session)) -> dict[str, Any]:
    if request.app.state.require_auth:
        header = request.headers.get("x-csrf-token", "")
        expected = str(session.get("csrf", ""))
        if not header or not expected or not secrets.compare_digest(header, expected):
            raise HTTPException(status_code=403, detail="missing or invalid CSRF token")
    return session


# --------------------------------------------------------------------------
# model loading and prompt building
# --------------------------------------------------------------------------
def _resolve_generator_checkpoint(run: str | None) -> tuple[Path, str]:
    from graile.training.checkpoint import (
        active_checkpoint,
        best_checkpoint,
        find_run_dir,
        latest_checkpoint,
    )

    if run:
        try:
            directory = find_run_dir(run)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        candidate = (
            active_checkpoint(directory)
            or best_checkpoint(directory)
            or latest_checkpoint(directory)
        )
        if candidate is None:
            raise HTTPException(
                status_code=409,
                detail=f"run {directory.name} has no checkpoint yet; train it first",
            )
        return candidate, directory.name
    base = paths.checkpoints_dir()
    for pointer in sorted(
        base.glob("*/active.json"), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        try:
            name = str(json.loads(pointer.read_text(encoding="utf-8"))["checkpoint"])
        except (json.JSONDecodeError, KeyError):
            continue
        candidate = pointer.parent / f"{name}.pt"
        if candidate.exists():
            return candidate, pointer.parent.name
    raise HTTPException(
        status_code=409,
        detail="no trained checkpoint found; run `graile train pretrain` first",
    )


def _generator_for(app: FastAPI, run: str | None):
    from graile.training.checkpoint import (
        build_model_from_payload,
        load_checkpoint,
        validate_checkpoint_tokenizer,
    )

    state = app.state
    with state.model_lock:
        if state.generator is not None and (run is None or state.model_name == run):
            return state.generator
        if run is None:
            import os

            backend = os.environ.get("GRAILE_CHAT_BACKEND", "graile").strip().lower()
            if backend == "pretrained":
                from graile.inference.pretrained import PretrainedGenerator

                generator = PretrainedGenerator.from_pretrained()
                state.generator = generator
                state.model_name = generator.model_id
                state.model_path = generator.model_id
                state.model_step = 0
                log.info("loaded pretrained chat model %s", generator.model_id)
                return generator
            if backend != "graile":
                raise HTTPException(
                    status_code=500,
                    detail="GRAILE_CHAT_BACKEND must be 'pretrained' or 'graile'",
                )
        path, name = _resolve_generator_checkpoint(run)
        payload = load_checkpoint(path)
        model = build_model_from_payload(payload)
        tokenizer, _ = _tokenizer_from_payload(payload)
        try:
            validate_checkpoint_tokenizer(payload, tokenizer)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        from graile.inference.engine import Generator

        state.generator = Generator(model, tokenizer, device="auto")
        state.model_name = name
        state.model_path = str(path)
        state.model_step = int(payload.get("step", 0))
        log.info("loaded %s step %s from %s", name, state.model_step, path)
        return state.generator


def _tokenizer_from_payload(payload: dict[str, Any]):
    from graile.core.tokenizer_lookup import find_tokenizer
    from graile.tokenizer.vocab import Tokenizer

    declared = (payload.get("tokenizer") or {}).get("path")
    try:
        path = find_tokenizer(declared)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=409,
            detail="no tokenizer found for this checkpoint; train one with "
            "`graile tokenizer train`",
        ) from exc
    return Tokenizer.load(path), path


def _history_for(store: Store, conversation_id: int | None) -> tuple[int, list[dict[str, str]]]:
    if conversation_id is None:
        created = store.create_conversation()
        return int(created["id"]), []
    conversation = store.conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    history = [
        {"role": str(row["role"]), "content": str(row["content"])}
        for row in conversation["messages"]
        if row["role"] in ("user", "assistant")
    ]
    return conversation_id, history


def _system_with_context(items: list[dict[str, Any]]) -> str:
    from graile.inference.chat import system_with_context

    return system_with_context(items)


# --------------------------------------------------------------------------
# app factory
# --------------------------------------------------------------------------
def create_app(
    store: Store | None = None,
    *,
    require_auth: bool = True,
    credentials: Credentials | None = None,
    bind_address: str = "127.0.0.1",
) -> FastAPI:
    owns_store = store is None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if getattr(app.state, "store", None) is None:
            app.state.store = Store()
        Sessions(app.state.store.conn).purge()
        yield
        if owns_store:
            app.state.store.close()

    app = FastAPI(
        title="Graile",
        version=__version__,
        description="Local Graile service: models, training, memory and retrieval.",
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.require_auth = bool(require_auth)
    app.state.credentials = credentials or Credentials()
    app.state.bind_address = bind_address
    app.state.login_limiter = RateLimiter(LOGIN_LIMIT, LOGIN_WINDOW)
    app.state.write_limiter = RateLimiter(WRITE_LIMIT, WRITE_WINDOW)
    app.state.generator = None
    app.state.model_name = ""
    app.state.model_path = ""
    app.state.model_step = 0
    app.state.model_lock = threading.Lock()

    def store_of(request: Request) -> Store:
        return request.app.state.store

    # -- health and auth ----------------------------------------------------
    @app.get("/api/health")
    def health(request: Request) -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "auth_required": bool(request.app.state.require_auth),
        }

    @app.get("/api/auth/session")
    def auth_session(request: Request) -> dict[str, Any]:
        credentials: Credentials = request.app.state.credentials
        if not request.app.state.require_auth:
            return {
                "authenticated": True,
                "auth_required": False,
                "password_set": credentials.has_password(),
                "csrf": "",
            }
        sessions = Sessions(store_of(request).conn)
        session = sessions.get(request.cookies.get(SESSION_COOKIE))
        return {
            "authenticated": session is not None,
            "auth_required": True,
            "password_set": credentials.has_password(),
            "csrf": str(session["csrf"]) if session else None,
            "expires_at": session["expires_at"] if session else None,
        }

    @app.post("/api/auth/login")
    def login(request: Request, body: LoginRequest, response: Response) -> dict[str, Any]:
        credentials: Credentials = request.app.state.credentials
        limiter: RateLimiter = request.app.state.login_limiter
        client = _client(request)
        if not limiter.allow(client):
            raise HTTPException(
                status_code=429,
                detail=f"too many attempts; retry in {limiter.retry_after(client):.0f}s",
            )
        if not credentials.has_password():
            raise HTTPException(
                status_code=409,
                detail="no service password is set; run `graile serve --set-password`",
            )
        if not credentials.verify(body.password):
            raise HTTPException(status_code=401, detail="wrong password")
        session = Sessions(store_of(request).conn).create(ip=client)
        response.set_cookie(
            SESSION_COOKIE,
            session["token"],
            max_age=SESSION_SECONDS,
            httponly=True,
            samesite="strict",
            secure=request.url.scheme == "https",  # plain http on loopback by default
            path="/",
        )
        return {
            "authenticated": True,
            "csrf": session["csrf"],
            "expires_at": session["expires_at"],
        }

    @app.post("/api/auth/logout")
    def logout(request: Request, response: Response) -> dict[str, Any]:
        token = request.cookies.get(SESSION_COOKIE)
        removed = Sessions(store_of(request).conn).delete(token)
        response.delete_cookie(SESSION_COOKIE, path="/")
        return {"signed_out": removed}

    @app.post("/api/auth/password")
    def change_password(
        request: Request,
        body: PasswordChange,
        session: dict[str, Any] = Depends(require_csrf),
    ) -> dict[str, Any]:
        credentials: Credentials = request.app.state.credentials
        if not credentials.verify(body.current_password):
            raise HTTPException(status_code=401, detail="current password is wrong")
        if len(body.new_password) < MIN_PASSWORD_CHARS:
            raise HTTPException(
                status_code=400,
                detail=f"the new password needs {MIN_PASSWORD_CHARS} characters",
            )
        credentials.set_password(body.new_password)
        Sessions(store_of(request).conn).delete(request.cookies.get(SESSION_COOKIE))
        return {"changed": True, "signed_out": True}

    # -- system -------------------------------------------------------------
    @app.get("/api/system")
    def system(request: Request, session: dict[str, Any] = Depends(require_session)) -> dict[str, Any]:
        store = store_of(request)
        counts = store.counts()
        database = storage_db.database_path()
        size = database.stat().st_size if database.exists() else 0
        try:
            import torch

            torch_version = torch.__version__
            cuda = bool(torch.cuda.is_available())
            mps = bool(
                getattr(getattr(torch, "backends", None), "mps", None)
                and torch.backends.mps.is_available()
            )
            threads = torch.get_num_threads()
        except Exception:  # noqa: BLE001 - torch is a required dependency
            torch_version, cuda, mps, threads = "unavailable", False, False, 0
        profile = _hardware_profile()
        return {
            "version": __version__,
            "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "torch": torch_version,
            "cuda": cuda,
            "mps": mps,
            "threads": threads,
            "home": str(paths.home()),
            "database": {"path": str(database), "bytes": int(size), "counts": counts},
            "dashboard_built": (dashboard_dist() / "index.html").exists(),
            "auth": {
                "required": bool(request.app.state.require_auth),
                "password_set": request.app.state.credentials.has_password(),
                "sessions": Sessions(store.conn).count(),
            },
            "hardware": profile,
            "model": {
                "loaded": request.app.state.generator is not None,
                "run": request.app.state.model_name,
                "checkpoint": request.app.state.model_path,
                "step": request.app.state.model_step,
            },
        }

    @app.get("/api/overview")
    def overview(request: Request, session: dict[str, Any] = Depends(require_session)) -> dict[str, Any]:
        store = store_of(request)
        runs = store.list_runs()
        return {
            "version": __version__,
            "runs": runs[:10],
            "runs_total": len(runs),
            "datasets": _dataset_summaries(),
            "evaluations": _evaluation_summaries()[:5],
            "intelligence": _intelligence_latest(),
            "knowledge": store.knowledge_stats(),
            "memories": len(store.list_memories(limit=500)),
            "conversations": len(store.list_conversations(limit=500)),
            "hardware": _hardware_profile(),
            "dashboard_built": (dashboard_dist() / "index.html").exists(),
        }

    @app.get("/api/presets")
    def presets(session: dict[str, Any] = Depends(require_session)) -> list[dict[str, Any]]:
        from graile.core.presets import preset_table

        return preset_table()

    @app.get("/api/hardware")
    def hardware(session: dict[str, Any] = Depends(require_session)) -> dict[str, Any]:
        return {"profile": _hardware_profile(), "benchmarks": _benchmark_summaries()}

    @app.post("/api/maintenance/backup")
    def backup(
        request: Request,
        body: BackupRequest,
        session: dict[str, Any] = Depends(require_csrf),
    ) -> dict[str, Any]:
        store = store_of(request)
        target = None
        if body.name:
            safe = "".join(c if c.isalnum() or c in "-_." else "-" for c in body.name)
            target = paths.storage_dir() / "backups" / f"{safe}.db"
        written = store.backup(target)
        return {"path": str(written), "bytes": written.stat().st_size}

    @app.get("/api/security")
    def security(request: Request, session: dict[str, Any] = Depends(require_session)) -> dict[str, Any]:
        store = store_of(request)
        backups = sorted((paths.storage_dir() / "backups").glob("*.db"))
        return {
            "auth_required": bool(request.app.state.require_auth),
            "password_set": request.app.state.credentials.has_password(),
            "sessions": Sessions(store.conn).count(),
            "login_limit": {"attempts": LOGIN_LIMIT, "window_s": LOGIN_WINDOW},
            "write_limit": {"attempts": WRITE_LIMIT, "window_s": WRITE_WINDOW},
            "bind": request.app.state.bind_address,
            "cookies": {
                "http_only": True,
                "same_site": "strict",
                "tls": request.url.scheme == "https",
            },
            "csrf": "X-CSRF-Token header on every state-changing request",
            "backups": [
                {"name": path.name, "bytes": path.stat().st_size} for path in backups[-10:]
            ],
        }

    # -- runs ---------------------------------------------------------------
    @app.get("/api/runs")
    def runs(request: Request, session: dict[str, Any] = Depends(require_session)) -> list[dict[str, Any]]:
        return store_of(request).list_runs()

    @app.get("/api/runs/{name}")
    def run_detail(
        name: str, request: Request, session: dict[str, Any] = Depends(require_session)
    ) -> dict[str, Any]:
        found = store_of(request).run(name)
        if found is None:
            raise HTTPException(status_code=404, detail=f"no run matching {name!r}")
        return found

    @app.get("/api/runs/{name}/metrics")
    def run_metrics(
        name: str,
        request: Request,
        limit: int = 400,
        event: str | None = None,
        session: dict[str, Any] = Depends(require_session),
    ) -> list[dict[str, Any]]:
        return store_of(request).metrics(name, limit=limit, event=event)

    @app.post("/api/runs/{name}/control")
    def run_control(
        name: str,
        request: Request,
        body: ControlRequest,
        session: dict[str, Any] = Depends(require_csrf),
    ) -> dict[str, Any]:
        if body.action not in ("pause", "stop"):
            raise HTTPException(
                status_code=400, detail="action must be 'pause' or 'stop'"
            )
        try:
            return store_of(request).control(name, body.action)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/runs/{name}/stream")
    def run_stream(
        name: str, request: Request, session: dict[str, Any] = Depends(require_session)
    ) -> StreamingResponse:
        store = store_of(request)
        found = store.run_id(name)
        if found is None:
            raise HTTPException(status_code=404, detail=f"no run matching {name!r}")
        _, resolved = found
        return StreamingResponse(
            _metric_events(request.app, resolved),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # -- datasets and evaluations -------------------------------------------
    @app.get("/api/datasets")
    def datasets(session: dict[str, Any] = Depends(require_session)) -> list[dict[str, Any]]:
        return _dataset_summaries()

    @app.get("/api/datasets/{name}")
    def dataset_manifest(
        name: str, session: dict[str, Any] = Depends(require_session)
    ) -> dict[str, Any]:
        from graile.datasets.prepare import load_manifest

        try:
            return load_manifest(name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/evaluations")
    def evaluations(session: dict[str, Any] = Depends(require_session)) -> list[dict[str, Any]]:
        return _evaluation_summaries()

    @app.get("/api/evaluations/{name}")
    def evaluation(
        name: str, session: dict[str, Any] = Depends(require_session)
    ) -> dict[str, Any]:
        target = paths.benchmarks_dir() / f"{name}.json"
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"no report {name!r}")
        return json.loads(target.read_text(encoding="utf-8"))

    # -- intelligence -------------------------------------------------------
    @app.get("/api/intelligence")
    def intelligence(session: dict[str, Any] = Depends(require_session)) -> dict[str, Any]:
        records = _intelligence_history()
        return {"history": records, "latest": records[-1] if records else None}

    @app.post("/api/intelligence/run")
    def intelligence_run(
        request: Request, session: dict[str, Any] = Depends(require_csrf)
    ) -> dict[str, Any]:
        from graile.evaluation.history import append_history, read_history, summarise
        from graile.evaluation.tasks import evaluate_task_sets

        generator = _generator_for(request.app, None)
        path, name = _resolve_generator_checkpoint(None)
        reports = evaluate_task_sets(generator, sets=None, max_new_tokens=24)
        record = summarise(reports, checkpoint=path, run=name)
        append_history(record)
        return {"record": record, "history": read_history(limit=30)}

    # -- chat ---------------------------------------------------------------
    @app.get("/api/chat/models")
    def chat_models(
        request: Request, session: dict[str, Any] = Depends(require_session)
    ) -> dict[str, Any]:
        store = store_of(request)
        available = []
        for run in store.list_runs():
            checkpoints = store.checkpoints(run["name"])
            if not checkpoints:
                continue
            available.append(
                {
                    "run": run["name"],
                    "step": run["steps"],
                    "best_val_loss": run["best_val_loss"],
                    "checkpoints": len(checkpoints),
                }
            )
        return {
            "models": available,
            "loaded": request.app.state.generator is not None,
            "run": request.app.state.model_name,
            "step": request.app.state.model_step,
        }

    @app.post("/api/chat")
    async def chat(
        request: Request,
        body: ChatRequest,
        session: dict[str, Any] = Depends(require_csrf),
    ) -> dict[str, Any]:
        store = store_of(request)
        limiter: RateLimiter = request.app.state.write_limiter
        if not limiter.allow(f"chat:{_client(request)}"):
            raise HTTPException(status_code=429, detail="too many requests; slow down")
        conversation_id, history = _history_for(store, body.conversation_id)
        context = store.context_for(body.message) if body.use_context else []
        started = time.perf_counter()
        try:
            reply, tokens, tool = await asyncio.to_thread(
                _complete,
                request.app,
                body,
                history,
                context,
            )
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001 - generation failed, report it
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        store.add_message(conversation_id, "user", body.message)
        store.add_message(conversation_id, "assistant", reply, tokens=tokens)
        return {
            "conversation_id": conversation_id,
            "reply": reply,
            "tokens": tokens,
            "seconds": round(time.perf_counter() - started, 3),
            "context": context,
            "tool": tool,
            "model": {"run": request.app.state.model_name, "step": request.app.state.model_step},
        }

    @app.post("/api/chat/stream")
    def chat_stream(
        request: Request,
        body: ChatRequest,
        session: dict[str, Any] = Depends(require_csrf),
    ) -> StreamingResponse:
        limiter: RateLimiter = request.app.state.write_limiter
        if not limiter.allow(f"chat:{_client(request)}"):
            raise HTTPException(status_code=429, detail="too many requests; slow down")
        return StreamingResponse(
            _chat_events(request.app, body),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/conversations")
    def conversations(
        request: Request, limit: int = 100, session: dict[str, Any] = Depends(require_session)
    ) -> list[dict[str, Any]]:
        return store_of(request).list_conversations(limit=limit)

    @app.post("/api/conversations")
    def create_conversation(
        request: Request,
        body: ConversationCreate,
        session: dict[str, Any] = Depends(require_csrf),
    ) -> dict[str, Any]:
        return store_of(request).create_conversation(title=body.title)

    @app.get("/api/conversations/{conversation_id}")
    def conversation(
        conversation_id: int,
        request: Request,
        session: dict[str, Any] = Depends(require_session),
    ) -> dict[str, Any]:
        found = store_of(request).conversation(conversation_id)
        if found is None:
            raise HTTPException(status_code=404, detail="conversation not found")
        return found

    @app.patch("/api/conversations/{conversation_id}")
    def rename_conversation(
        conversation_id: int,
        request: Request,
        body: ConversationRename,
        session: dict[str, Any] = Depends(require_csrf),
    ) -> dict[str, Any]:
        changed = store_of(request).rename_conversation(conversation_id, body.title)
        if not changed:
            raise HTTPException(status_code=404, detail="conversation not found")
        return {"id": conversation_id, "title": body.title}

    @app.delete("/api/conversations/{conversation_id}")
    def delete_conversation(
        conversation_id: int,
        request: Request,
        session: dict[str, Any] = Depends(require_csrf),
    ) -> dict[str, Any]:
        removed = store_of(request).delete_conversation(conversation_id)
        if not removed:
            raise HTTPException(status_code=404, detail="conversation not found")
        return {"deleted": conversation_id}

    @app.get("/api/feedback/status")
    def feedback_status(
        request: Request, session: dict[str, Any] = Depends(require_session)
    ) -> dict[str, int]:
        return store_of(request).feedback_summary()

    @app.post("/api/feedback/ratings")
    def rate_response(
        request: Request,
        body: ResponseRating,
        session: dict[str, Any] = Depends(require_csrf),
    ) -> dict[str, Any]:
        try:
            rating = store_of(request).rate_response(
                body.conversation_id, body.assistant_message_id, body.rating
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if rating is None:
            raise HTTPException(status_code=404, detail="assistant message not found")
        return rating

    @app.get("/api/feedback/export")
    def export_feedback(
        request: Request, session: dict[str, Any] = Depends(require_session)
    ) -> Response:
        pairs = store_of(request).preference_pairs()
        if not pairs:
            raise HTTPException(
                status_code=409,
                detail="no prompt has both a like and an unlike rating yet",
            )
        lines = [
            json.dumps(
                {
                    "prompt": item["prompt"],
                    "chosen": item["chosen"],
                    "rejected": item["rejected"],
                    "liked_message_id": item["liked_message_id"],
                    "unliked_message_id": item["unliked_message_id"],
                },
                ensure_ascii=False,
            )
            for item in pairs
        ]
        return Response(
            content="\n".join(lines) + "\n",
            media_type="application/x-ndjson",
            headers={"Content-Disposition": 'attachment; filename="graile-preferences.jsonl"'},
        )

    # -- memory -------------------------------------------------------------
    @app.get("/api/memory")
    def memory(
        request: Request,
        query: str = "",
        limit: int = 50,
        kind: str | None = None,
        session: dict[str, Any] = Depends(require_session),
    ) -> list[dict[str, Any]]:
        store = store_of(request)
        if query.strip():
            return store.search_memories(query, limit=limit)
        return store.list_memories(limit=limit, kind=kind)

    @app.post("/api/memory")
    def add_memory(
        request: Request,
        body: MemoryCreate,
        session: dict[str, Any] = Depends(require_csrf),
    ) -> dict[str, Any]:
        try:
            return store_of(request).add_memory(
                body.text, kind=body.kind, importance=body.importance, source=body.source
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/memory/{memory_id}")
    def forget_memory(
        memory_id: int,
        request: Request,
        session: dict[str, Any] = Depends(require_csrf),
    ) -> dict[str, Any]:
        removed = store_of(request).forget_memory(memory_id)
        if not removed:
            raise HTTPException(status_code=404, detail="memory not found")
        return {"deleted": memory_id}

    # -- knowledge ----------------------------------------------------------
    @app.get("/api/knowledge")
    def knowledge(
        request: Request, session: dict[str, Any] = Depends(require_session)
    ) -> dict[str, Any]:
        store = store_of(request)
        return {"stats": store.knowledge_stats(), "documents": store.documents()}

    @app.post("/api/knowledge/ingest")
    def ingest(
        request: Request,
        body: IngestRequest,
        session: dict[str, Any] = Depends(require_csrf),
    ) -> dict[str, Any]:
        store = store_of(request)
        started = time.time()
        written: list[dict[str, Any]] = []
        for entry in body.paths:
            try:
                written.extend(store.ingest(paths.resolve(entry)))
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "documents": written,
            "seconds": round(time.time() - started, 3),
            "stats": store.knowledge_stats(),
        }

    @app.get("/api/knowledge/search")
    def knowledge_search(
        request: Request,
        q: str,
        limit: int = 6,
        session: dict[str, Any] = Depends(require_session),
    ) -> list[dict[str, Any]]:
        return store_of(request).search_knowledge(q, limit=limit)

    @app.delete("/api/knowledge/documents/{document_id}")
    def forget_document(
        document_id: int,
        request: Request,
        session: dict[str, Any] = Depends(require_csrf),
    ) -> dict[str, Any]:
        removed = store_of(request).forget_document(document_id)
        if not removed:
            raise HTTPException(status_code=404, detail="document not found")
        return {"deleted": document_id}

    # -- dashboard ----------------------------------------------------------
    dist = dashboard_dist()
    if (dist / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="dashboard")
    else:

        @app.get("/", response_class=HTMLResponse)
        def dashboard_missing() -> str:
            return _build_page()

    return app


# --------------------------------------------------------------------------
# helpers behind the endpoints
# --------------------------------------------------------------------------
def _tool_reply(message: str) -> tuple[str, dict[str, Any]] | None:
    from graile.tools.calculator import CalculatorError, try_calculate_prompt
    from graile.tools.dates import DateTimeToolError, try_datetime_prompt
    from graile.tools.units import UnitConversionError, try_convert_prompt

    try:
        conversion = try_convert_prompt(message)
    except UnitConversionError as exc:
        return (
            f"I couldn't safely convert those units: {exc}.",
            {"name": "unit_conversion", "verified": False, "error": str(exc)},
        )
    if conversion is not None:
        return (
            conversion.answer,
            {
                "name": "unit_conversion",
                "verified": True,
                "expression": conversion.expression,
            },
        )
    try:
        date_result = try_datetime_prompt(message)
    except DateTimeToolError as exc:
        return (
            f"I couldn't safely calculate that date: {exc}.",
            {"name": "date_time", "verified": False, "error": str(exc)},
        )
    if date_result is not None:
        return (
            date_result.answer,
            {
                "name": "date_time",
                "verified": True,
                "expression": date_result.expression,
            },
        )
    try:
        calculation = try_calculate_prompt(message)
    except CalculatorError as exc:
        return (
            f"I couldn't safely evaluate that expression: {exc}.",
            {"name": "calculator", "verified": False, "error": str(exc)},
        )
    if calculation is None:
        return None
    return (
        calculation.answer,
        {
            "name": "calculator",
            "verified": True,
            "expression": calculation.expression,
        },
    )


def _complete(
    app: FastAPI,
    body: ChatRequest,
    history: list[dict[str, str]],
    context: list[dict[str, Any]],
) -> tuple[str, int, dict[str, Any] | None]:
    from graile.inference.chat import format_prompt
    from graile.inference.engine import SamplingParams

    tool_result = _tool_reply(body.message)
    if tool_result is not None:
        reply, tool = tool_result
        return reply, 0, tool
    generator = _generator_for(app, body.run)
    system = _system_with_context(context)
    prompt = format_prompt(
        history + [{"role": "user", "content": body.message}], system=system
    )
    params = SamplingParams(
        max_new_tokens=body.max_new_tokens,
        temperature=body.temperature,
        top_k=body.top_k,
        top_p=body.top_p,
    )
    reply = generator.generate(prompt, params)
    return reply, len(generator.tokenizer.encode(reply, allow_special=True)), None


def _chat_events(app: FastAPI, body: ChatRequest) -> Iterator[str]:
    from graile.inference.chat import format_prompt
    from graile.inference.engine import SamplingParams

    store: Store = app.state.store
    started = time.perf_counter()
    try:
        conversation_id, history = _history_for(store, body.conversation_id)
        context = store.context_for(body.message) if body.use_context else []
        yield _event("conversation", {"conversation_id": conversation_id})
        yield _event("context", {"items": context})
        tool_result = _tool_reply(body.message)
        if tool_result is not None:
            reply, tool = tool_result
            yield _event("tool", tool)
            store.add_message(conversation_id, "user", body.message)
            assistant_message = store.add_message(conversation_id, "assistant", reply, tokens=0)
            yield _event("token", {"text": reply})
            yield _event(
                "done",
                {
                    "conversation_id": conversation_id,
                    "assistant_message_id": (
                        int(assistant_message["id"]) if assistant_message is not None else None
                    ),
                    "text": reply,
                    "tool": tool,
                    "seconds": round(time.perf_counter() - started, 3),
                },
            )
            return
        generator = _generator_for(app, body.run)
        yield _event(
            "model",
            {"run": app.state.model_name, "step": app.state.model_step},
        )
        system = _system_with_context(context)
        prompt = format_prompt(history + [{"role": "user", "content": body.message}], system=system)
        params = SamplingParams(
            max_new_tokens=body.max_new_tokens,
            temperature=body.temperature,
            top_k=body.top_k,
            top_p=body.top_p,
        )
        store.add_message(conversation_id, "user", body.message)
        parts: list[str] = []
        for chunk in generator.stream(prompt, params):
            parts.append(chunk)
            yield _event("token", {"text": chunk})
        reply = "".join(parts)
        assistant_message = store.add_message(
            conversation_id,
            "assistant",
            reply,
            tokens=len(generator.tokenizer.encode(reply, allow_special=True)),
        )
        yield _event(
            "done",
            {
                "conversation_id": conversation_id,
                "assistant_message_id": (
                    int(assistant_message["id"]) if assistant_message is not None else None
                ),
                "text": reply,
                "tool": None,
                "seconds": round(time.perf_counter() - started, 3),
            },
        )
    except Exception as exc:  # noqa: BLE001 - one broken stream, not the server
        yield _event("error", {"message": str(exc)})


def _metric_events(app: FastAPI, run: str, timeout: float = 900.0) -> Iterator[str]:
    """Tail a run's stored metrics as SSE, newest last."""
    store: Store = app.state.store
    seen: set[tuple[str, float]] = set()
    started = time.time()
    while True:
        records = store.metrics(run, limit=400)
        fresh = [
            record
            for record in records
            if (str(record.get("event", "")), float(record.get("wall_time", 0.0))) not in seen
        ]
        for record in fresh:
            seen.add((str(record.get("event", "")), float(record.get("wall_time", 0.0))))
        if fresh:
            yield _event("metrics", {"run": run, "records": fresh})
        elif time.time() - started > 2.0:
            yield ": keepalive\n\n"
        if time.time() - started > timeout:
            yield _event("timeout", {"run": run})
            return
        time.sleep(1.5)


def _hardware_profile() -> dict[str, Any] | None:
    from graile.hardware.detect import load_profile

    profile = load_profile()
    if profile is None:
        return None
    to_dict = getattr(profile, "to_dict", None)
    if callable(to_dict):
        try:
            return dict(to_dict())
        except Exception:  # noqa: BLE001 - unparsable cache is reported as absent
            return None
    return None


def _dataset_summaries() -> list[dict[str, Any]]:
    from graile.datasets.prepare import list_datasets

    try:
        return list_datasets()
    except Exception:  # noqa: BLE001 - a broken manifest must not break the page
        return []


def _evaluation_summaries() -> list[dict[str, Any]]:
    base = paths.benchmarks_dir()
    if not base.exists():
        return []
    found: list[dict[str, Any]] = []
    for path in sorted(base.glob("eval-*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        found.append(
            {
                "name": path.stem,
                "model": report.get("model"),
                "dataset": report.get("dataset"),
                "split": report.get("split"),
                "step": report.get("step"),
                "val_loss": report.get("val_loss"),
                "val_perplexity": report.get("val_perplexity"),
                "created_at": report.get("created_at"),
            }
        )
    return found


def _intelligence_history(limit: int = 30) -> list[dict[str, Any]]:
    from graile.evaluation.history import read_history

    try:
        return read_history(limit=limit)
    except OSError:
        return []


def _intelligence_latest() -> dict[str, Any] | None:
    records = _intelligence_history(limit=1)
    return records[-1] if records else None


def _benchmark_summaries() -> list[dict[str, Any]]:
    base = paths.benchmarks_dir()
    if not base.exists():
        return []
    found: list[dict[str, Any]] = []
    for path in sorted(base.glob("benchmark-*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        found.append({"name": path.stem, "result": payload})
    return found


def _build_page() -> str:
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Graile dashboard is not built</title>
<style>
body{{font:16px/1.55 -apple-system,system-ui,sans-serif;margin:0;padding:48px 24px;
background:#0e1013;color:#e8eaed}}
main{{max-width:640px;margin:0 auto}}
code{{background:#1b1f26;padding:2px 6px;border-radius:4px;font-size:14px}}
pre{{background:#1b1f26;padding:16px;border-radius:8px;overflow-x:auto}}
a{{color:#8ab4f8}}
</style></head><body><main>
<h1>Graile dashboard</h1>
<p>The API is running (version {__version__}). The React dashboard has not
been built on this machine yet.</p>
<pre>cd frontend
npm install
npm run build</pre>
<p>Then reload this page. Until then the API is at
<a href="/docs">/docs</a> and <code>/api/overview</code>.</p>
</main></body></html>"""
