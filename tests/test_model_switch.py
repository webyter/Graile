import asyncio

import pytest

import server.llama_server as module
from server.config import Settings
from server.models import MODELS


@pytest.fixture
def engine_pair(tmp_path, monkeypatch):
    ok = tmp_path / MODELS["qwen3-4b-instruct"].filename
    candidate = tmp_path / MODELS["qwen3-1.7b"].filename
    ok.touch()
    candidate.touch()
    started = []
    stopped = []

    class FakeServer:
        def __init__(self, settings, path):
            self.path = path
            self.alive = False

        async def start(self):
            started.append(self.path)
            self.alive = True
            if self.path == candidate and self.path.stat().st_size == 0:
                raise ValueError("fixture model error")

        async def stop(self):
            stopped.append(self.path)
            self.alive = False

    monkeypatch.setattr(module, "LlamaServer", FakeServer)
    return module.LlamaServerEngine(Settings(models_dir=tmp_path)), ok, candidate, started, stopped


def test_failed_model_switch_closes_failed_worker_and_reloads_original(engine_pair):
    engine, ok, candidate, started, stopped = engine_pair

    async def run():
        await engine.load_in_background()
        with pytest.raises(RuntimeError, match="Previous model restored"):
            await engine.switch_model("qwen3-1.7b")
        assert engine.ready and engine.model.path == ok and engine.load_error is None
        assert started == [ok, candidate, ok]
        assert stopped == [ok, candidate]

    asyncio.run(run())


def test_successful_switch_starts_one_worker_and_reactivating_is_noop(engine_pair):
    engine, ok, candidate, started, stopped = engine_pair
    candidate.write_bytes(b"fake model")

    async def run():
        engine.load_in_background()
        current = await engine.switch_model("qwen3-1.7b")
        again = await engine.switch_model("qwen3-1.7b")
        assert current == again and current["status"] == "ready"
        assert started == [ok, candidate] and stopped == [ok]

    asyncio.run(run())
