"""GGUF model registry, resolution and downloads."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import httpx

from .config import Settings


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    repo: str
    filename: str
    size_mb: int
    context: int
    quant: str
    kind: str = "chat"
    thinking: bool = False

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/main/{self.filename}?download=true"


MODELS: dict[str, ModelSpec] = {
    "qwen3-4b-instruct": ModelSpec(
        id="qwen3-4b-instruct",
        label="Qwen3 4B Instruct",
        repo="bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF",
        filename="Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        size_mb=2500,
        context=262144,
        quant="Q4_K_M",
    ),
    "qwen3-1.7b": ModelSpec(
        id="qwen3-1.7b",
        label="Qwen3 1.7B (fast)",
        repo="bartowski/Qwen_Qwen3-1.7B-GGUF",
        filename="Qwen_Qwen3-1.7B-Q4_K_M.gguf",
        size_mb=1100,
        context=32768,
        quant="Q4_K_M",
    ),
    "qwen3-4b": ModelSpec(
        id="qwen3-4b",
        label="Qwen3 4B (thinking)",
        repo="Qwen/Qwen3-4B-GGUF",
        filename="Qwen3-4B-Q4_K_M.gguf",
        size_mb=2500,
        context=32768,
        quant="Q4_K_M",
        thinking=True,
    ),
    "nomic-embed": ModelSpec(
        id="nomic-embed",
        label="Nomic Embed v1.5",
        repo="nomic-ai/nomic-embed-text-v1.5-GGUF",
        filename="nomic-embed-text-v1.5.Q8_0.gguf",
        size_mb=140,
        context=8192,
        quant="Q8_0",
        kind="embed",
    ),
}


@dataclass(frozen=True)
class ResolvedModel:
    id: str
    label: str
    path: Path | None
    quant: str
    context: int
    kind: str
    thinking: bool = False


def spec_path(settings: Settings, spec: ModelSpec) -> Path:
    return settings.models_dir / spec.filename


def resolve_model(settings: Settings, ref: str | None = None) -> ResolvedModel:
    value = (ref or settings.model).strip()
    if value in MODELS:
        spec = MODELS[value]
        return ResolvedModel(
            id=spec.id,
            label=spec.label,
            path=spec_path(settings, spec),
            quant=spec.quant,
            context=spec.context,
            kind=spec.kind,
            thinking=spec.thinking,
        )
    candidate = Path(value).expanduser()
    if candidate.is_file():
        return ResolvedModel(
            id=candidate.name,
            label=candidate.name,
            path=candidate,
            quant="local",
            context=settings.ctx,
            kind="chat",
        )
    if "/" in value:
        # A Hugging Face repo id is only useful to the transformers backend.
        return ResolvedModel(
            id=value,
            label=value,
            path=None,
            quant="bf16",
            context=settings.ctx,
            kind="chat",
        )
    raise ValueError(
        f"Unknown model '{value}'. Use one of {', '.join(MODELS)} or a path to a .gguf file."
    )


def thinking_supported(engine) -> bool:
    spec = MODELS.get(getattr(engine, "model_id", ""))
    return spec.thinking if spec else True


def list_models(settings: Settings, current: str | None = None) -> list[dict]:
    items = []
    for spec in MODELS.values():
        path = spec_path(settings, spec)
        installed = path.is_file()
        items.append(
            {
                "id": spec.id,
                "label": spec.label,
                "kind": spec.kind,
                "quant": spec.quant,
                "context": spec.context,
                "size_mb": spec.size_mb,
                "installed": installed,
                "size_bytes": path.stat().st_size if installed else 0,
                "current": spec.id == current,
                "thinking": spec.thinking,
            }
        )
    return items


PROGRESS: dict[str, dict] = {}
_TASKS: dict[str, asyncio.Task] = {}


def progress_for(model_id: str) -> dict | None:
    return PROGRESS.get(model_id)


def _new_progress() -> dict:
    return {"status": "downloading", "downloaded": 0, "total": 0, "percent": 0.0, "error": None}


async def download_model(settings: Settings, spec: ModelSpec) -> Path:
    dest = spec_path(settings, spec)
    tmp = dest.with_suffix(dest.suffix + ".part")
    state = PROGRESS.setdefault(spec.id, _new_progress())
    state.update(_new_progress())
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        async with httpx.AsyncClient(follow_redirects=True, timeout=httpx.Timeout(45.0)) as client:
            async with client.stream("GET", spec.url, headers={"Accept-Encoding": "identity"}) as response:
                response.raise_for_status()
                total = int(response.headers.get("content-length") or 0)
                state["total"] = total
                downloaded = 0
                with tmp.open("wb") as handle:
                    async for chunk in response.aiter_bytes(1024 * 1024):
                        handle.write(chunk)
                        downloaded += len(chunk)
                        state["downloaded"] = downloaded
                        if total:
                            state["percent"] = min(99.9, round(downloaded * 100 / total, 1))
        if total and downloaded != total:
            raise ValueError("The model download is incomplete.")
        with tmp.open("rb") as handle:
            if downloaded < 24 or handle.read(4) != b"GGUF":
                raise ValueError("The downloaded file is not a GGUF model.")
        tmp.replace(dest)
        state.update({"status": "installed", "percent": 100.0, "downloaded": downloaded})
        return dest
    except asyncio.CancelledError:
        state.update({"status": "error", "error": "The download was cancelled."})
        raise
    except Exception as exc:
        state.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)


def start_download(settings: Settings, spec: ModelSpec) -> asyncio.Task:
    existing = _TASKS.get(spec.id)
    if existing is not None and not existing.done():
        return existing
    PROGRESS[spec.id] = _new_progress()
    task = asyncio.create_task(download_model(settings, spec))
    _TASKS[spec.id] = task

    def finished(done: asyncio.Task) -> None:
        if _TASKS.get(spec.id) is done:
            _TASKS.pop(spec.id, None)
            if done.cancelled() and PROGRESS[spec.id]["status"] == "downloading":
                PROGRESS[spec.id].update({"status": "error", "error": "The download was cancelled."})
        if not done.cancelled():
            done.exception()  # The progress API already records the error.

    task.add_done_callback(finished)
    return task
