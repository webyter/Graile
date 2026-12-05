import json

import pytest
import typer

from graile import cli


def _write_run(checkpoints_dir, name, *, kind, latest="final"):
    run_dir = checkpoints_dir / name
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({"dataset": {"kind": kind}}))
    (run_dir / f"{latest}.pt").touch()
    (run_dir / "latest.json").write_text(json.dumps({"checkpoint": latest}))
    return run_dir


def test_default_checkpoint_requires_explicit_activation(tmp_path, monkeypatch):
    _write_run(tmp_path, "instruction-run", kind="instruction")
    _write_run(tmp_path, "qwen-distill-candidate", kind="instruction")
    _write_run(tmp_path, "continual-candidate", kind="continual")
    monkeypatch.setattr(cli.paths, "checkpoints_dir", lambda: tmp_path)

    with pytest.raises(typer.Exit):
        cli._resolve_checkpoint(None, None)


def test_explicit_active_checkpoint_can_be_continual(tmp_path, monkeypatch):
    promoted = _write_run(tmp_path, "continual-run", kind="continual")
    (promoted / "active.json").write_text(json.dumps({"checkpoint": "final"}))
    monkeypatch.setattr(cli.paths, "checkpoints_dir", lambda: tmp_path)

    assert cli._resolve_checkpoint(None, None) == promoted / "final.pt"


def test_explicit_run_can_select_unpromoted_checkpoint_for_evaluation(tmp_path, monkeypatch):
    candidate = _write_run(tmp_path, "candidate-run", kind="instruction", latest="step-000100")
    monkeypatch.setattr(cli.paths, "checkpoints_dir", lambda: tmp_path)

    assert cli._resolve_checkpoint(None, "candidate-run") == candidate / "step-000100.pt"
