from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import pytest

from graile.inference.chat import format_prompt
from graile.inference.pretrained import graile_prompt_to_messages


def test_pretrained_prompt_adapter_uses_system_and_conversation_history():
    prompt = format_prompt(
        [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there."},
            {"role": "user", "content": "What can you do?"},
        ],
        system="Be concise.",
    )

    assert graile_prompt_to_messages(prompt) == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there."},
        {"role": "user", "content": "What can you do?"},
    ]


def test_pretrained_prompt_adapter_accepts_raw_generation_prompts():
    assert graile_prompt_to_messages("Continue this text") == [
        {"role": "user", "content": "Continue this text"}
    ]


def test_cli_default_selects_student_backend(monkeypatch):
    from graile import cli
    from graile.inference import engine
    from graile.inference.pretrained import PretrainedGenerator
    from graile.training import checkpoint

    model = object()
    tokenizer = object()
    generator = object()
    monkeypatch.delenv("GRAILE_CHAT_BACKEND", raising=False)
    monkeypatch.setattr(
        PretrainedGenerator,
        "from_pretrained",
        lambda: (_ for _ in ()).throw(AssertionError("teacher must not load by default")),
    )
    monkeypatch.setattr(cli, "_resolve_checkpoint", lambda checkpoint, run: Path("student.pt"))
    monkeypatch.setattr(checkpoint, "load_checkpoint", lambda path: {"tokenizer": {}})
    monkeypatch.setattr(checkpoint, "build_model_from_payload", lambda payload: model)
    monkeypatch.setattr(cli, "_checkpoint_tokenizer", lambda payload: tokenizer)
    monkeypatch.setattr(engine, "Generator", lambda *args, **kwargs: generator)

    actual, info, tokenizer, path = cli._load_generator(None, None, None)

    assert actual is generator
    assert info == {"tokenizer": {}}
    assert path == Path("student.pt")


def test_service_default_selects_student_backend(monkeypatch):
    from graile.inference import engine
    from graile.inference.pretrained import PretrainedGenerator
    from graile.service import app as service_app
    from graile.training import checkpoint

    generator = object()
    model = object()
    tokenizer = object()
    state = SimpleNamespace(
        generator=None,
        model_name=None,
        model_path=None,
        model_step=None,
        model_lock=Lock(),
    )
    monkeypatch.delenv("GRAILE_CHAT_BACKEND", raising=False)
    monkeypatch.setattr(
        PretrainedGenerator,
        "from_pretrained",
        lambda: (_ for _ in ()).throw(AssertionError("teacher must not load by default")),
    )
    monkeypatch.setattr(
        service_app,
        "_resolve_generator_checkpoint",
        lambda run: (Path("student.pt"), "student-run"),
    )
    monkeypatch.setattr(checkpoint, "load_checkpoint", lambda path: {"tokenizer": {}, "step": 7})
    monkeypatch.setattr(checkpoint, "build_model_from_payload", lambda payload: model)
    monkeypatch.setattr(checkpoint, "validate_checkpoint_tokenizer", lambda payload, tokenizer: None)
    monkeypatch.setattr(service_app, "_tokenizer_from_payload", lambda payload: (tokenizer, None))
    monkeypatch.setattr(engine, "Generator", lambda *args, **kwargs: generator)

    assert service_app._generator_for(SimpleNamespace(state=state), None) is generator
    assert state.model_name == "student-run"
    assert state.model_step == 7


def test_service_rejects_checkpoint_with_mismatched_tokenizer(monkeypatch):
    from fastapi import HTTPException

    from graile.core.config import ModelConfig
    from graile.service import app as service_app
    from graile.training import checkpoint

    state = SimpleNamespace(
        generator=None,
        model_name=None,
        model_path=None,
        model_step=None,
        model_lock=Lock(),
    )
    payload = {
        "model_config": ModelConfig(vocab_size=300).to_dict(),
        "tokenizer": {"fingerprint": "expected"},
        "step": 7,
    }

    class TokenizerStub:
        vocab_size = 300

        def fingerprint(self):
            return "mismatch"

    monkeypatch.setattr(
        service_app,
        "_resolve_generator_checkpoint",
        lambda run: (Path("student.pt"), "student-run"),
    )
    monkeypatch.setattr(checkpoint, "load_checkpoint", lambda path: payload)
    monkeypatch.setattr(checkpoint, "build_model_from_payload", lambda data: object())
    monkeypatch.setattr(
        service_app, "_tokenizer_from_payload", lambda data: (TokenizerStub(), None)
    )

    with pytest.raises(HTTPException) as error:
        service_app._generator_for(SimpleNamespace(state=state), None)

    assert error.value.status_code == 409
    assert "fingerprint" in error.value.detail
