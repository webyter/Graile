"""CLI smoke tests: commands must run, report, and fail loudly when wrong."""

from __future__ import annotations

from typer.testing import CliRunner

from graile.cli import app

runner = CliRunner()


def test_presets_lists_every_size():
    result = runner.invoke(app, ["presets"])
    assert result.exit_code == 0
    for name in ("mini-s", "mini", "medium", "high", "max"):
        assert name in result.output


def test_model_create_and_list():
    result = runner.invoke(app, ["model", "create", "--name", "cli-model", "--preset", "mini-s"])
    assert result.exit_code == 0, result.output
    assert "params" in result.output

    listing = runner.invoke(app, ["model", "list"])
    assert listing.exit_code == 0
    assert "cli-model" in listing.output


def test_model_inspect_preset():
    result = runner.invoke(app, ["model", "inspect", "mini"])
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


def test_fetch_without_confirm_is_refused():
    result = runner.invoke(app, ["dataset", "fetch", "tinystories-valid"])
    assert result.exit_code != 0
    assert "confirm" in result.output.lower()


def test_serve_refuses_a_non_loopback_bind():
    result = runner.invoke(app, ["serve", "--host", "0.0.0.0"])
    assert result.exit_code != 0
    assert "refusing to bind" in result.output.lower()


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
