import asyncio
import json

import httpx
import pytest

from server.agent import stream_agent
from server.engine import GenParams
from server.llama_server import LlamaServer


def _sse(*items):
    return "".join(f"data: {json.dumps(item) if item != '[DONE]' else item}\n\n" for item in items)


def _simulate(monkeypatch, frames):
    original = httpx.AsyncClient
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=frames))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original(transport=transport, **kwargs))
    server = LlamaServer.__new__(LlamaServer)
    server.port = 9999

    async def check():
        return [event async for event in server.chat_stream([], GenParams())]
    return asyncio.run(check())


def test_llama_reports_length_and_does_not_emit_incomplete_calls(monkeypatch):
    events = _simulate(monkeypatch, _sse({"choices":[{"delta":{"content":"partial", "tool_calls":[{
        "index":0, "function":{"name":"calculate", "arguments":"{"},
    }]}}]}, {"choices":[{"finish_reason":"length"}]}, "[DONE]"))
    assert [kind for kind, _ in events] == ["delta", "done"]
    assert events[-1][1]["finish_reason"] == "length"


def test_llama_reports_truncated_transport_as_error_not_completion(monkeypatch):
    events = _simulate(monkeypatch, _sse({"choices":[{"delta":{"content":"partial"}}]}))
    assert [kind for kind, _ in events] == ["delta", "error"]
    assert "closed before" in events[-1][1]["message"]


@pytest.mark.parametrize("reason", ["stop", "length"])
def test_tools_mode_preserves_last_model_stop_reason(reason):
    class Engine:
        async def stream_chat(self, messages, params, cancel=None, tools=None):
            yield "delta", {"text":"reply"}
            yield "done", {"finish_reason":reason}
    async def check():
        events = [event async for event in stream_agent(
            Engine(), [{"role":"user","content":"What is 2+2?"}], GenParams(),
        )]
        assert [kind for kind, _ in events] == ["tool_call", "tool_result", "delta", "done"]
        assert events[-1][1]["finish_reason"] == reason
    asyncio.run(check())
