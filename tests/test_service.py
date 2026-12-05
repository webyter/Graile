"""The local API: auth, CSRF, memory, retrieval and its error paths.

Nothing is mocked: the app is the real app, the database is a real SQLite
file, and the password is really hashed with Argon2id. Requests go through
FastAPI's TestClient, so routing, dependencies and cookies are exercised too.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from graile.service.app import create_app  # noqa: E402
from graile.service.auth import Credentials, RateLimiter, hash_password  # noqa: E402
from graile.storage import db  # noqa: E402
from graile.storage.store import Store  # noqa: E402

PASSWORD = "correct horse battery"


@pytest.fixture()
def service(tmp_path: Path):
    store = Store(db.connect(tmp_path / "service.db"))
    credentials = Credentials(tmp_path / "service.json")
    credentials.set_password(PASSWORD)
    application = create_app(store=store, require_auth=True, credentials=credentials)
    with TestClient(application) as client:
        yield client, store
    store.close()


def _login(client: TestClient) -> str:
    response = client.post("/api/auth/login", json={"password": PASSWORD})
    assert response.status_code == 200
    return response.json()["csrf"]


def test_password_is_argon2id_and_never_stored_plainly(tmp_path: Path):
    credentials = Credentials(tmp_path / "service.json")
    credentials.set_password(PASSWORD)
    stored = (tmp_path / "service.json").read_text(encoding="utf-8")
    assert "$argon2id$" in stored
    assert PASSWORD not in stored
    assert (tmp_path / "service.json").stat().st_mode & 0o777 == 0o600
    assert credentials.verify(PASSWORD)
    assert not credentials.verify("wrong password")
    assert hash_password(PASSWORD) != hash_password(PASSWORD), "each hash is salted"


def test_health_is_open_and_the_api_is_not(service):
    client, _ = service
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/api/runs").status_code == 401
    assert client.get("/api/system").status_code == 401


def test_login_sets_an_httponly_session_cookie(service):
    client, _ = service
    response = client.post("/api/auth/login", json={"password": PASSWORD})
    assert response.status_code == 200
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    session = client.get("/api/auth/session").json()
    assert session["authenticated"] is True
    assert session["csrf"] == response.json()["csrf"]
    assert client.get("/api/runs").status_code == 200


def test_wrong_password_is_rejected_and_rate_limited(service):
    client, _ = service
    client.app.state.login_limiter = RateLimiter(2, 60.0)
    first = client.post("/api/auth/login", json={"password": "nope"})
    second = client.post("/api/auth/login", json={"password": "nope"})
    third = client.post("/api/auth/login", json={"password": "nope"})
    assert first.status_code == 401 and second.status_code == 401
    assert third.status_code == 429
    assert client.get("/api/auth/session").json()["authenticated"] is False


def test_state_changing_requests_need_the_csrf_header(service):
    client, _ = service
    csrf = _login(client)
    blocked = client.post("/api/memory", json={"text": "remember the river"})
    assert blocked.status_code == 403

    allowed = client.post(
        "/api/memory",
        json={"text": "remember the river", "kind": "note", "importance": 0.7},
        headers={"X-CSRF-Token": csrf},
    )
    assert allowed.status_code == 200
    memory = allowed.json()
    assert memory["text"] == "remember the river"

    listed = client.get("/api/memory").json()
    assert [item["id"] for item in listed] == [memory["id"]]
    recalled = client.get("/api/memory", params={"query": "river"}).json()
    assert recalled and recalled[0]["id"] == memory["id"]

    removed = client.delete(f"/api/memory/{memory['id']}", headers={"X-CSRF-Token": csrf})
    assert removed.status_code == 200
    assert client.get("/api/memory").json() == []


def test_conversations_are_created_and_deleted_over_http(service):
    client, _ = service
    csrf = _login(client)
    created = client.post(
        "/api/conversations", json={"title": "Rivers"}, headers={"X-CSRF-Token": csrf}
    ).json()
    assert client.get(f"/api/conversations/{created['id']}").json()["title"] == "Rivers"
    assert client.get("/api/conversations").json()[0]["id"] == created["id"]
    removed = client.delete(
        f"/api/conversations/{created['id']}", headers={"X-CSRF-Token": csrf}
    )
    assert removed.status_code == 200
    assert client.get(f"/api/conversations/{created['id']}").status_code == 404


def test_chat_ratings_export_matched_preference_pairs(service):
    client, store = service
    csrf = _login(client)
    answers = []
    for answer_text in ("Five.", "Four."):
        conversation = store.create_conversation()
        store.add_message(conversation["id"], "user", "What is two plus two?")
        answers.append((conversation, store.add_message(
            conversation["id"], "assistant", answer_text
        )))
    body = {
        "conversation_id": answers[0][0]["id"],
        "assistant_message_id": answers[0][1]["id"],
        "rating": -1,
    }

    assert client.post("/api/feedback/ratings", json=body).status_code == 403
    saved = client.post(
        "/api/feedback/ratings", json=body, headers={"X-CSRF-Token": csrf}
    )
    assert saved.status_code == 200
    assert client.get("/api/feedback/status").json() == {
        "likes": 0, "unlikes": 1, "pairs_ready": 0
    }
    liked = client.post(
        "/api/feedback/ratings",
        json={
            "conversation_id": answers[1][0]["id"],
            "assistant_message_id": answers[1][1]["id"],
            "rating": 1,
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert liked.status_code == 200
    assert client.get("/api/feedback/status").json() == {
        "likes": 1, "unlikes": 1, "pairs_ready": 1
    }

    exported = client.get("/api/feedback/export")
    assert exported.status_code == 200
    record = json.loads(exported.text)
    assert record["prompt"] == "What is two plus two?"
    assert record["chosen"] == "Four."
    assert record["rejected"] == "Five."
    messages = client.get(f"/api/conversations/{answers[0][0]['id']}").json()["messages"]
    assert messages[-1]["rating"] == -1

    invalid = client.post(
        "/api/feedback/ratings",
        json={**body, "rating": 0},
        headers={"X-CSRF-Token": csrf},
    )
    assert invalid.status_code == 422


def test_knowledge_is_ingested_and_searched_over_http(service, tmp_path: Path):
    client, store = service
    csrf = _login(client)
    notes = tmp_path / "notes.md"
    notes.write_text(
        "# Rivers\n\nThe river was quiet in the morning.\n\n"
        "## Mountains\n\nSnow covers the mountain pass.\n",
        encoding="utf-8",
    )
    ingested = client.post(
        "/api/knowledge/ingest",
        json={"paths": [str(notes)]},
        headers={"X-CSRF-Token": csrf},
    )
    assert ingested.status_code == 200
    assert ingested.json()["stats"]["documents"] == 1

    found = client.get("/api/knowledge/search", params={"q": "mountain pass"}).json()
    assert found and "mountain" in found[0]["text"].lower()

    document_id = store.documents()[0]["id"]
    removed = client.delete(
        f"/api/knowledge/documents/{document_id}", headers={"X-CSRF-Token": csrf}
    )
    assert removed.status_code == 200
    assert client.get("/api/knowledge/search", params={"q": "mountain pass"}).json() == []


def test_chat_without_a_checkpoint_answers_409(service):
    client, _ = service
    csrf = _login(client)
    response = client.post(
        "/api/chat",
        json={"message": "hello", "use_context": False, "run": "no-such-run"},
        headers={"X-CSRF-Token": csrf},
    )
    assert response.status_code == 409
    assert "no training run" in response.json()["detail"]


def test_chat_uses_local_calculator_without_loading_a_model(service, monkeypatch):
    client, store = service
    csrf = _login(client)
    monkeypatch.setattr(
        "graile.service.app._generator_for",
        lambda *args: pytest.fail("arithmetic should not invoke a language model"),
    )

    response = client.post(
        "/api/chat",
        json={"message": "What is 17 plus 26?", "use_context": False},
        headers={"X-CSRF-Token": csrf},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["reply"] == "17 + 26 = 43"
    assert payload["tool"] == {
        "name": "calculator",
        "verified": True,
        "expression": "17 + 26",
    }
    saved = store.conversation(payload["conversation_id"])["messages"][-1]
    assert saved["content"] == payload["reply"]


def test_chat_uses_exact_unit_conversion_without_loading_a_model(service, monkeypatch):
    client, _ = service
    csrf = _login(client)
    monkeypatch.setattr(
        "graile.service.app._generator_for",
        lambda *args: pytest.fail("unit conversion should not invoke a language model"),
    )

    response = client.post(
        "/api/chat",
        json={"message": "Convert 1 mile to km", "use_context": False},
        headers={"X-CSRF-Token": csrf},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["reply"] == "1 mi = 1.609344 km"
    assert payload["tool"] == {
        "name": "unit_conversion",
        "verified": True,
        "expression": "1 mi to km",
    }


def test_chat_uses_deterministic_date_tool_without_loading_a_model(service, monkeypatch):
    client, _ = service
    csrf = _login(client)
    monkeypatch.setattr(
        "graile.service.app._generator_for",
        lambda *args: pytest.fail("date arithmetic should not invoke a language model"),
    )

    response = client.post(
        "/api/chat",
        json={"message": "What day of the week is 2026-12-04?", "use_context": False},
        headers={"X-CSRF-Token": csrf},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["reply"] == "2026-12-04 is a Friday."
    assert payload["tool"] == {
        "name": "date_time",
        "verified": True,
        "expression": "weekday(2026-12-04)",
    }


def test_streamed_calculation_reports_tool_and_result(service, monkeypatch):
    client, _ = service
    csrf = _login(client)
    monkeypatch.setattr(
        "graile.service.app._generator_for",
        lambda *args: pytest.fail("arithmetic should not invoke a language model"),
    )

    response = client.post(
        "/api/chat/stream",
        json={"message": "What is 2 + 2?", "use_context": False},
        headers={"X-CSRF-Token": csrf},
    )

    assert response.status_code == 200
    assert "event: tool" in response.text
    assert "2 + 2 = 4" in response.text
    assert "event: error" not in response.text


def test_streamed_unit_conversion_reports_tool_and_result(service, monkeypatch):
    client, _ = service
    csrf = _login(client)
    monkeypatch.setattr(
        "graile.service.app._generator_for",
        lambda *args: pytest.fail("unit conversion should not invoke a language model"),
    )

    response = client.post(
        "/api/chat/stream",
        json={"message": "Convert 32 F to C", "use_context": False},
        headers={"X-CSRF-Token": csrf},
    )

    assert response.status_code == 200
    assert "event: tool" in response.text
    assert "32 °F = 0 °C" in response.text
    assert "event: error" not in response.text


def test_streamed_reply_includes_its_saved_message_id(service, monkeypatch):
    client, store = service
    csrf = _login(client)

    class Tokenizer:
        def encode(self, text, allow_special=True):
            return [1]

    class Generator:
        tokenizer = Tokenizer()

        def stream(self, prompt, params):
            yield "Five."

    monkeypatch.setattr(
        "graile.service.app._generator_for", lambda app, run: Generator()
    )
    monkeypatch.setattr("graile.service.app._system_with_context", lambda items: "")
    response = client.post(
        "/api/chat/stream",
        json={"message": "What is two plus two?", "use_context": False},
        headers={"X-CSRF-Token": csrf},
    )
    assert response.status_code == 200
    assert "event: error" not in response.text, response.text
    done_event = next(
        block for block in response.text.split("\n\n") if block.startswith("event: done")
    )
    payload = json.loads(next(line[6:] for line in done_event.splitlines() if line.startswith("data:")))
    conversation = store.conversation(payload["conversation_id"])
    assistant = conversation["messages"][-1]
    assert assistant["role"] == "assistant"
    assert payload["assistant_message_id"] == assistant["id"]


def test_system_and_security_report_real_state(service):
    client, _ = service
    _login(client)
    system = client.get("/api/system").json()
    assert system["version"]
    assert system["database"]["counts"]["runs"] >= 0
    assert system["auth"]["password_set"] is True
    security = client.get("/api/security").json()
    assert security["auth_required"] is True
    assert security["login_limit"]["attempts"] >= 1
    assert security["bind"] == "127.0.0.1"
    backup = client.post(
        "/api/maintenance/backup",
        json={},
        headers={"X-CSRF-Token": client.get("/api/auth/session").json()["csrf"]},
    )
    assert backup.status_code == 200
    assert Path(backup.json()["path"]).exists()


def test_security_reports_configured_bind_address(tmp_path: Path):
    store = Store(db.connect(tmp_path / "service.db"))
    credentials = Credentials(tmp_path / "service.json")
    credentials.set_password(PASSWORD)
    application = create_app(
        store=store,
        require_auth=True,
        credentials=credentials,
        bind_address="0.0.0.0",
    )
    with TestClient(application) as client:
        _login(client)
        assert client.get("/api/security").json()["bind"] == "0.0.0.0"
    store.close()


def test_intelligence_history_starts_empty_and_is_in_the_overview(
    service, tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("GRAILE_HOME", str(tmp_path))
    client, _ = service
    _login(client)
    response = client.get("/api/intelligence")
    assert response.status_code == 200
    assert response.json() == {"history": [], "latest": None}
    overview = client.get("/api/overview")
    assert overview.status_code == 200
    assert overview.json()["intelligence"] is None


def test_password_change_invalidates_the_session(service):
    client, _ = service
    csrf = _login(client)
    changed = client.post(
        "/api/auth/password",
        json={"current_password": PASSWORD, "new_password": "a much longer phrase"},
        headers={"X-CSRF-Token": csrf},
    )
    assert changed.status_code == 200
    assert client.get("/api/runs").status_code == 401, "the old session is gone"
    assert client.post("/api/auth/login", json={"password": PASSWORD}).status_code == 401
    assert (
        client.post("/api/auth/login", json={"password": "a much longer phrase"}).status_code
        == 200
    )
