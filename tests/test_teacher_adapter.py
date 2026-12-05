from urllib.error import URLError

import pytest

from graile.teacher.adapter import TeacherAdapter, TeacherConfig


def test_ollama_adapter_uses_http_response_cache_and_batch(tmp_path, monkeypatch):
    adapter = TeacherAdapter(
        TeacherConfig(
            backend="ollama",
            model_id="qwen-local",
            base_url="http://127.0.0.1:11434",
            retries=0,
        ),
        cache_path=tmp_path / "teacher.sqlite3",
    )
    calls = []

    def post(url, payload, headers, timeout):
        calls.append((url, payload, headers, timeout))
        return {"message": {"content": f"answer:{payload['messages'][-1]['content']}"}}

    monkeypatch.setattr(adapter, "_post_json", post)

    assert adapter.generate_batch(["one", "two"]) == ["answer:one", "answer:two"]
    assert adapter.generate("one") == "answer:one"
    assert len(calls) == 2
    assert calls[0][0] == "http://127.0.0.1:11434/api/chat"
    assert calls[0][1]["model"] == "qwen-local"
    assert adapter.stats() == {"requests": 2, "cache_hits": 1, "generated": 2, "failures": 0}
    adapter.close()


def test_openai_compatible_adapter_uses_configured_api_key_env(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("TEST_TEACHER_KEY", "not-a-real-secret")
    adapter = TeacherAdapter(
        TeacherConfig(
            backend="openai-compatible",
            model_id="local-qwen",
            base_url="http://127.0.0.1:1234/v1",
            api_key_env="TEST_TEACHER_KEY",
            retries=0,
        ),
        cache_path=tmp_path / "teacher.sqlite3",
    )
    requests = []
    monkeypatch.setattr(
        adapter,
        "_post_json",
        lambda url, payload, headers, timeout: (
            requests.append((url, payload, headers))
            or {"choices": [{"message": {"content": "ready"}}]}
        ),
    )

    assert adapter.generate("test", system="system") == "ready"
    assert requests[0][0] == "http://127.0.0.1:1234/v1/chat/completions"
    assert requests[0][2]["Authorization"] == "Bearer not-a-real-secret"
    adapter.close()


def test_llama_cpp_backend_uses_openai_chat_completions(tmp_path, monkeypatch):
    adapter = TeacherAdapter(
        TeacherConfig(
            backend="llama.cpp",
            model_id="qwen-gguf",
            base_url="http://127.0.0.1:8080/v1",
            retries=0,
        ),
        cache_path=tmp_path / "teacher.sqlite3",
    )
    requests = []
    monkeypatch.setattr(
        adapter,
        "_post_json",
        lambda url, payload, headers, timeout: (
            requests.append((url, payload))
            or {"choices": [{"message": {"content": "local response"}}]}
        ),
    )

    assert adapter.generate("test") == "local response"
    assert requests[0][0] == "http://127.0.0.1:8080/v1/chat/completions"
    assert requests[0][1]["model"] == "qwen-gguf"
    adapter.close()


def test_response_cache_isolated_by_endpoint(tmp_path, monkeypatch):
    cache = tmp_path / "teacher.sqlite3"
    first = TeacherAdapter(
        TeacherConfig(
            backend="openai-compatible",
            model_id="same-model",
            base_url="http://127.0.0.1:8001/v1",
            retries=0,
        ),
        cache_path=cache,
    )
    second = TeacherAdapter(
        TeacherConfig(
            backend="openai-compatible",
            model_id="same-model",
            base_url="http://127.0.0.1:8002/v1",
            retries=0,
        ),
        cache_path=cache,
    )
    monkeypatch.setattr(
        first,
        "_post_json",
        lambda *args: {"choices": [{"message": {"content": "first endpoint"}}]},
    )
    monkeypatch.setattr(
        second,
        "_post_json",
        lambda *args: {"choices": [{"message": {"content": "second endpoint"}}]},
    )

    assert first.generate("same prompt") == "first endpoint"
    assert second.generate("same prompt") == "second endpoint"
    first.close()
    second.close()


def test_missing_teacher_key_is_not_retried(tmp_path, monkeypatch):
    monkeypatch.delenv("MISSING_TEACHER_KEY", raising=False)
    adapter = TeacherAdapter(
        TeacherConfig(
            backend="openai-compatible",
            model_id="local-qwen",
            base_url="http://127.0.0.1:1234/v1",
            api_key_env="MISSING_TEACHER_KEY",
            retries=3,
        ),
        cache_path=tmp_path / "teacher.sqlite3",
    )

    with pytest.raises(RuntimeError, match="after 1 attempt"):
        adapter.generate("test")
    assert adapter.stats()["failures"] == 1
    adapter.close()


def test_teacher_retries_transient_failures_and_surfaces_final_error(tmp_path, monkeypatch):
    adapter = TeacherAdapter(
        TeacherConfig(
            backend="ollama",
            model_id="qwen-local",
            base_url="http://127.0.0.1:11434",
            retries=1,
        ),
        cache_path=tmp_path / "teacher.sqlite3",
    )
    attempts = 0

    def fail_once(*args):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise URLError("temporary")
        return {"message": {"content": "recovered"}}

    monkeypatch.setattr(adapter, "_post_json", fail_once)
    monkeypatch.setattr("graile.teacher.adapter.time.sleep", lambda delay: None)

    assert adapter.generate("retry") == "recovered"
    assert attempts == 2

    monkeypatch.setattr(
        adapter, "_post_json", lambda *args: (_ for _ in ()).throw(URLError("offline"))
    )
    with pytest.raises(RuntimeError, match="failed after 2 attempt"):
        adapter.generate("another request")
    adapter.close()


def test_transformers_backend_uses_chat_prompt_and_sampling_options(tmp_path):
    calls = []

    class LocalGenerator:
        def generate(self, prompt, params):
            calls.append((prompt, params))
            return "teacher answer"

    adapter = TeacherAdapter(
        TeacherConfig(backend="transformers", model_id="local/qwen", temperature=0),
        local_generator=LocalGenerator(),
        cache_path=tmp_path / "teacher.sqlite3",
    )

    assert adapter.generate("question", system="teacher system") == "teacher answer"
    assert "<|system|>\nteacher system" in calls[0][0]
    assert "<|user|>\nquestion" in calls[0][0]
    assert calls[0][1].greedy is True
    adapter.close()


def test_teacher_config_requires_model_and_http_url():
    with pytest.raises(ValueError, match="model_id"):
        TeacherConfig(backend="transformers", model_id="")
    with pytest.raises(ValueError, match="base_url"):
        TeacherConfig(backend="ollama", model_id="qwen-local")
