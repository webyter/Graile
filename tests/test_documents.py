import pytest
from fastapi.testclient import TestClient

import server.main as api
from server.rag.chunk import chunk_text
from test_api import FakeEngine


def test_large_upload_is_rejected_before_indexing(monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 32)
    indexed = []

    class StubRag:
        def __init__(self, settings):
            pass

        async def add_document(self, name, data):
            indexed.append((name, data))
            return {"name": name}

        async def shutdown(self):
            pass

    monkeypatch.setattr(api, "RagService", StubRag)
    with TestClient(api.create_app(engine=FakeEngine())) as client:
        response = client.post("/api/documents", files={"file": ("x.txt", b"x" * 33)})
        assert response.status_code == 413
        assert indexed == []
        response = client.post("/api/documents", files={"file": ("x.txt", b"x" * 32)})
        assert response.status_code == 200
        assert indexed == [("x.txt", b"x" * 32)]


def test_passages_respect_limit_and_keep_overlap():
    text = "".join(chr(65 + i % 26) for i in range(1000))
    chunks = chunk_text(text, max_chars=800, overlap=120)
    assert chunks == [text[:800], text[680:]]


@pytest.mark.parametrize("max_chars,overlap", [(0, 0), (20, 20), (20, -1)])
def test_invalid_chunk_sizes_are_rejected(max_chars, overlap):
    with pytest.raises(ValueError):
        chunk_text("sample text", max_chars=max_chars, overlap=overlap)


def test_document_selection_filters_before_ranking(tmp_path, monkeypatch):
    from server.config import Settings
    from server.rag.service import RagService
    from test_api import parse_sse

    settings = Settings(data_dir=tmp_path)
    rag = RagService(settings)
    best = [1.0, 0.0]
    for idx in range(5):
        rag.store.add_document(f"unrelated-{idx}", 30, ["Unattached document content"], [best])
    selected = rag.store.add_document("selected.txt", 30, ["The invoice total is forty cedis."], [[0.5, 1.0]])

    async def embed(text, *, kind):
        return [best]

    monkeypatch.setattr(rag.embedder, "embed", embed)
    monkeypatch.setattr(api, "RagService", lambda _: rag)
    engine = FakeEngine()
    with TestClient(api.create_app(engine=engine, settings=settings)) as client:
        response = client.post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "How much?"}], "documents": [selected["id"]]},
        )
        assert response.status_code == 200
        events = parse_sse(response.text)
        assert events[0][0] == "sources"
        assert [s["document_id"] for s in events[0][1]["sources"]] == [selected["id"]]
        context = engine.received[-1][0]["content"]
        assert "forty cedis" in context
        assert "Unattached document" not in context
        response = client.post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "How much?"}], "documents": ["missing-id"]},
        )
        events = parse_sse(response.text)
        assert events[0][0] == "notice"
        assert all(kind != "sources" for kind, _ in events)


def test_failed_document_search_reports_ungrounded_reply(monkeypatch):
    from test_api import parse_sse

    class MissingEmbedding:
        def __init__(self, _):
            pass

        async def search(self, *args, **kwargs):
            raise RuntimeError("embedding model not installed")

        async def shutdown(self):
            pass

    monkeypatch.setattr(api, "RagService", MissingEmbedding)
    with TestClient(api.create_app(engine=FakeEngine())) as client:
        response = client.post(
            "/api/chat", json={"messages": [{"role": "user", "content": "Hello"}], "documents": ["doc"]}
        )
    events = parse_sse(response.text)
    assert events[0] == (
        "notice", {"message": "Document search is unavailable. This reply will not use your attachments."}
    )
    assert events[-1][0] == "done"


def test_chat_does_not_search_with_documents_even_when_web_requested(tmp_path, monkeypatch):
    import server.tools as web_tools
    from server.config import Settings
    from test_api import parse_sse

    searched = []
    async def fake_search(query):
        searched.append(query)
        return {"results": []}

    class EmptyRag:
        def __init__(self, _):
            pass

        async def search(self, *args, **kwargs):
            return []

        async def shutdown(self):
            pass

    monkeypatch.setattr(web_tools, "web_search", fake_search)
    monkeypatch.setattr(api, "RagService", EmptyRag)
    settings = Settings(data_dir=tmp_path, allow_web=True)
    body = {"messages": [{"role": "user", "content": "Search online for Python documentation"}],
            "tools": True, "web": True}
    with TestClient(api.create_app(engine=FakeEngine(), settings=settings)) as client:
        local = client.post("/api/chat", json={**body, "documents": ["attached"]})
        assert local.status_code == 200
        assert [kind for kind, _ in parse_sse(local.text)][0] == "notice"
        assert not searched
        public = client.post("/api/chat", json=body)
        assert public.status_code == 200
        assert searched == ["Python documentation"]
