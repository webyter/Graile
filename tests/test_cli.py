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


def test_serve_reports_it_is_not_available():
    result = runner.invoke(app, ["serve"])
    assert result.exit_code == 2
    assert "not part of this build" in result.output
