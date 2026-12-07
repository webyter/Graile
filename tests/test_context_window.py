import asyncio

from fastapi.testclient import TestClient

from server.config import Settings
from server.context import fit_messages, output_limit
from server.main import create_app
from test_api import FakeEngine


class CharacterTokenizer:
    async def tokenize(self, value):
        return len(value)


def test_fit_drops_whole_turns_and_keeps_latest_message():
    system = {"role": "system", "content": "Keep names"}
    old = {"role": "user", "content": "a" * 450}
    old_reply = {"role": "assistant", "content": "b" * 300}
    latest = {"role": "user", "content": "Give the answer."}
    result = asyncio.run(
        fit_messages(CharacterTokenizer(), [system, old, old_reply, latest], 800, 200)
    )
    assert result == [system, latest]


def test_overlong_latest_message_fails_before_generation_with_or_without_tools():
    engine = FakeEngine()
    with TestClient(create_app(engine=engine, settings=Settings(ctx=1024))) as client:
        for tools in (False, True):
            response = client.post(
                "/api/chat",
                json={"messages": [{"role": "user", "content": "あ" * 2000}],
                      "max_new_tokens": 32, "tools": tools},
            )
            assert response.status_code == 422
            assert response.headers["x-graile-error"] == "context-limit"
            assert "Shorten the message" in response.json()["detail"]
    assert engine.received == []


def test_maximum_output_preserves_room_for_prompt():
    assert output_limit(4096) == 3584
    assert output_limit(4096, tools=True) == 3328
    assert output_limit(256) == 1
