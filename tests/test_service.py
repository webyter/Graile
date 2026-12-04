"""The local API: auth, CSRF, memory, retrieval and its error paths.

Nothing is mocked: the app is the real app, the database is a real SQLite
file, and the password is really hashed with Argon2id. Requests go through
FastAPI's TestClient, so routing, dependencies and cookies are exercised too.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from graile.service.app import create_app  # noqa: E402
from graile.service.auth import Credentials, RateLimiter, hash_password, verify_password  # noqa: E402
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
