import asyncio
from dataclasses import replace

import httpx
import pytest

from server import models
from server.config import Settings


@pytest.fixture
def download_case(tmp_path, monkeypatch):
    spec = replace(models.MODELS["nomic-embed"], id="download-fixture")
    settings = Settings(models_dir=tmp_path)
    original = httpx.AsyncClient

    def reply(content, length):
        transport = httpx.MockTransport(
            lambda request: httpx.Response(200, headers={"content-length": str(length)}, content=content)
        )
        monkeypatch.setattr(models.httpx, "AsyncClient", lambda **opts: original(transport=transport, **opts))

    yield settings, spec, reply
    models.PROGRESS.pop(spec.id, None)


@pytest.mark.parametrize("content,length", [(b"<!doctype html>not a model", 26), (b"GGUF" + b"0" * 40, 45)])
def test_bad_or_truncated_download_is_not_installed(download_case, content, length):
    settings, spec, reply = download_case
    reply(content, length)
    with pytest.raises(ValueError):
        asyncio.run(models.download_model(settings, spec))
    assert list(settings.models_dir.iterdir()) == []
    assert models.progress_for(spec.id)["status"] == "error"


def test_download_starts_once_and_reports_installed(download_case):
    settings, spec, reply = download_case
    content = b"GGUF" + b"0" * 40
    reply(content, len(content))

    async def exercise():
        task = models.start_download(settings, spec)
        assert models.progress_for(spec.id)["status"] == "downloading"
        assert models.start_download(settings, spec) is task
        assert (await task).read_bytes() == content
        assert models.progress_for(spec.id)["percent"] == 100
        assert not models._TASKS

    asyncio.run(exercise())


def test_cancel_before_start_does_not_leave_downloading_status(download_case):
    settings, spec, _ = download_case

    async def exercise():
        task = models.start_download(settings, spec)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert models.progress_for(spec.id)["status"] == "error"
        assert not models._TASKS

    asyncio.run(exercise())
