from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "train.sh"


def test_train_help_documents_online_and_offline_modes():
    result = subprocess.run(
        ["bash", str(TRAIN_SCRIPT), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--offline CORPUS_PATH" in result.stdout
    assert "--online SOURCE --confirm" in result.stdout


def test_online_training_requires_download_confirmation():
    result = subprocess.run(
        ["bash", str(TRAIN_SCRIPT), "--online", "tinystories-valid"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "requires --confirm" in result.stderr
