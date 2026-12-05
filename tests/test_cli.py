"""CLI smoke tests: commands must run, report, and fail loudly when wrong."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from graile.cli import app

runner = CliRunner()


def test_presets_lists_every_size():
    result = runner.invoke(app, ["presets"])
    assert result.exit_code == 0
    for name in ("low", "medium", "high", "max"):
        assert name in result.output
    assert "mini-s" not in result.output
    assert "mini " not in result.output


def test_model_create_and_list():
    result = runner.invoke(app, ["model", "create", "--name", "cli-model", "--preset", "low"])
    assert result.exit_code == 0, result.output
    assert "params" in result.output

    listing = runner.invoke(app, ["model", "list"])
    assert listing.exit_code == 0
    assert "cli-model" in listing.output


def test_model_inspect_preset():
    result = runner.invoke(app, ["model", "inspect", "low"])
    assert result.exit_code == 0
    assert "fingerprint" in result.output


def test_hardware_detect_json():
    result = runner.invoke(app, ["hardware", "detect", "--json"])
    assert result.exit_code == 0
    assert '"os_name"' in result.output
    assert '"logical_cores"' in result.output


def test_dataset_list_shows_sources():
    result = runner.invoke(app, ["dataset", "list"])
    assert result.exit_code == 0
    assert "tinystories-valid" in result.output
    assert "wikipedia-en-shard05" in result.output


def test_unknown_source_fails_cleanly():
    result = runner.invoke(app, ["dataset", "fetch", "does-not-exist", "--confirm"])
    assert result.exit_code != 0
    assert "unknown source" in result.output.lower()


def test_chat_uses_local_unit_conversion_without_model_generation(monkeypatch):
    class NoGeneration:
        def stream(self, *args, **kwargs):
            pytest.fail("unit conversion should not generate model text")

    monkeypatch.setattr(
        "graile.cli._load_generator",
        lambda *args: (NoGeneration(), {}, None, None),
    )
    result = runner.invoke(
        app,
        ["chat", "--no-context"],
        input="Convert 1 mile to km\n/exit\n",
    )

    assert result.exit_code == 0, result.output
    assert "1 mi = 1.609344 km" in result.output


def test_fetch_without_confirm_is_refused():
    result = runner.invoke(app, ["dataset", "fetch", "tinystories-valid"])
    assert result.exit_code != 0
    assert "confirm" in result.output.lower()


def test_tasks_command_writes_report_for_curriculum(tmp_path, monkeypatch):
    report_path = tmp_path / "task-report.json"
    backend_args = []

    def fake_load_generator(*args, **kwargs):
        backend_args.append(kwargs.get("backend"))
        return object(), {}, object(), None

    monkeypatch.setattr("graile.cli._load_generator", fake_load_generator)
    monkeypatch.setattr(
        "graile.evaluation.tasks.evaluate_task_sets",
        lambda *args, **kwargs: [
            {"set": "arithmetic", "tasks": 4, "correct": 1, "accuracy": 0.25, "results": []}
        ],
    )

    result = runner.invoke(
        app,
        ["tasks", "--set", "arithmetic", "--out", str(report_path)],
    )

    assert result.exit_code == 0, result.output
    written = json.loads(report_path.read_text(encoding="utf-8"))
    assert written["reports"][0]["accuracy"] == 0.25
    assert written["task_set"] == "arithmetic"
    assert backend_args == ["graile"]


def test_instruct_refuses_weakness_report_from_a_different_checkpoint(tmp_path):
    checkpoint = tmp_path / "candidate.pt"
    checkpoint.touch()
    report = tmp_path / "stale-report.json"
    report.write_text(
        json.dumps(
            {
                "checkpoint": str(tmp_path / "older.pt"),
                "reports": [{"set": "arithmetic", "accuracy": 0.25}],
            }
        ),
        encoding="utf-8",
    )
    result = runner.invoke(
        app,
        [
            "train",
            "instruct",
            "--data",
            str(tmp_path / "instructions.jsonl"),
            "--checkpoint",
            str(checkpoint),
            "--weakness-report",
            str(report),
        ],
    )
    assert result.exit_code != 0
    assert "different checkpoint" in result.output.lower()


def test_feedback_export_writes_dpo_preference_jsonl(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAILE_HOME", str(tmp_path))
    from graile.storage.store import Store

    with Store() as store:
        rejected = store.create_conversation()
        store.add_message(rejected["id"], "user", "What is two plus two?")
        rejected_answer = store.add_message(rejected["id"], "assistant", "Five.")
        store.rate_response(rejected["id"], rejected_answer["id"], -1)
        chosen = store.create_conversation()
        store.add_message(chosen["id"], "user", "What is two plus two?")
        chosen_answer = store.add_message(chosen["id"], "assistant", "Four.")
        store.rate_response(chosen["id"], chosen_answer["id"], 1)

    output = tmp_path / "preferences.jsonl"
    result = runner.invoke(app, ["feedback", "export", "--out", str(output)])
    assert result.exit_code == 0, result.output
    record = json.loads(output.read_text(encoding="utf-8"))
    assert record["chosen"] == "Four."
    assert record["rejected"] == "Five."
    from graile.training.preference import load_pairs

    assert load_pairs(output)[0]["chosen"] == "Four."


def test_instruct_finetune_inherits_checkpoint_model_and_tokenizer(
    tmp_path, monkeypatch
):
    from graile.core.config import ModelConfig, TrainConfig

    checkpoint = tmp_path / "base.pt"
    checkpoint.write_text("test checkpoint", encoding="utf-8")
    data = tmp_path / "instructions.jsonl"
    data.write_text("", encoding="utf-8")
    weakness = tmp_path / "tasks.json"
    weakness.write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint),
                "reports": [{"set": "arithmetic", "accuracy": 0.0}],
            }
        ),
        encoding="utf-8",
    )
    model_config = ModelConfig(vocab_size=300)
    train_config = TrainConfig(max_steps=100)
    payload = {
        "model_config": model_config.to_dict(),
        "train_config": train_config.to_dict(),
        "tokenizer": {"path": str(tmp_path / "base-tokenizer.json")},
        "step": 25,
    }
    class TokenizerStub:
        vocab_size = 300

    captured = {}

    monkeypatch.setattr(
        "graile.training.checkpoint.load_checkpoint", lambda path: payload
    )
    tokenizer = TokenizerStub()
    monkeypatch.setattr("graile.cli._find_tokenizer", lambda path: tokenizer)
    monkeypatch.setattr(
        "graile.training.supervised.train_instruct",
        lambda **kwargs: captured.update(kwargs) or {"run_dir": "feedback-run"},
    )
    result = runner.invoke(
        app,
        [
            "train",
            "instruct",
            "--data",
            str(data),
            "--checkpoint",
            str(checkpoint),
            "--steps",
            "5",
            "--run-name",
            "feedback-run",
            "--weakness-report",
            str(weakness),
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["model_config"].vocab_size == 300
    assert captured["train_config"].max_steps == 30
    assert captured["tokenizer"] is tokenizer
    assert captured["resume_from"] == checkpoint
    assert captured["category_weights"] == {"mathematics": 2.0}


def test_instruct_help_documents_default_training_budget():
    result = runner.invoke(app, ["train", "instruct", "--help"])

    assert result.exit_code == 0
    assert "5000" in result.output


def test_serve_refuses_a_non_loopback_bind():
    result = runner.invoke(app, ["serve", "--host", "0.0.0.0"])
    assert result.exit_code != 0
    assert "--allow-remote" in result.output.lower()


def test_serve_remote_requires_tls():
    result = runner.invoke(app, ["serve", "--host", "0.0.0.0", "--allow-remote"])
    assert result.exit_code != 0
    assert "requires both --tls-cert and --tls-key" in result.output.lower()


def test_serve_remote_refuses_disabled_auth(tmp_path):
    cert = tmp_path / "cert.pem"
    key = tmp_path / "key.pem"
    cert.write_text("test certificate", encoding="utf-8")
    key.write_text("test key", encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "serve",
            "--host",
            "0.0.0.0",
            "--allow-remote",
            "--tls-cert",
            str(cert),
            "--tls-key",
            str(key),
            "--no-auth",
        ],
    )
    assert result.exit_code != 0
    assert "requires password authentication" in result.output.lower()


def test_serve_without_a_password_refuses_to_start(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAILE_HOME", str(tmp_path))
    result = runner.invoke(app, ["serve"])
    assert result.exit_code != 0
    assert "password" in result.output.lower()


def test_serve_set_password_writes_an_argon2_hash(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAILE_HOME", str(tmp_path))
    result = runner.invoke(
        app,
        ["serve", "--set-password"],
        input="a long enough password\na long enough password\n",
    )
    assert result.exit_code == 0, result.output
    import json

    stored = json.loads(
        (tmp_path / "storage" / "service.json").read_text(encoding="utf-8")
    )
    assert stored["password_hash"].startswith("$argon2id$")
    assert "a long enough password" not in json.dumps(stored)


def test_serve_tls_needs_both_files(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAILE_HOME", str(tmp_path))
    result = runner.invoke(app, ["serve", "--tls-cert", str(tmp_path / "cert.pem")])
    assert result.exit_code != 0
    assert "together" in result.output.lower()


def test_memory_cli_roundtrip():
    added = runner.invoke(
        app,
        ["memory", "add", "The dashboard is served from this machine", "--importance", "0.8"],
    )
    assert added.exit_code == 0, added.output
    found = runner.invoke(app, ["memory", "search", "dashboard"])
    assert found.exit_code == 0
    assert "dashboard" in found.output.lower()


def test_knowledge_cli_indexes_and_searches(tmp_path):
    notes = tmp_path / "notes.md"
    notes.write_text("# Rivers\n\nThe river was quiet in the morning.\n", encoding="utf-8")
    indexed = runner.invoke(app, ["knowledge", "ingest", str(notes)])
    assert indexed.exit_code == 0, indexed.output
    found = runner.invoke(app, ["knowledge", "search", "quiet river"])
    assert found.exit_code == 0
    assert "quiet" in found.output.lower()
