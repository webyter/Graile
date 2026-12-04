"""Testing is the only proof this code works, so the fixtures are real.

Every test runs inside a temporary GRAILE_HOME, uses a tokenizer trained on the
bundled corpus, and builds models with a tiny configuration. Nothing is mocked
beyond the filesystem location.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session", autouse=True)
def graile_home(tmp_path_factory: pytest.TempPathFactory) -> Path:
    home = tmp_path_factory.mktemp("graile_home")
    os.environ["GRAILE_HOME"] = str(home)
    from graile.core import paths

    paths.ensure_dirs()
    return home


@pytest.fixture(scope="session")
def corpus() -> str:
    return (FIXTURES / "seed_corpus.txt").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def tokenizer(corpus: str, graile_home: Path):
    from graile.core.config import TokenizerConfig
    from graile.tokenizer.vocab import Tokenizer

    config = TokenizerConfig(vocab_size=512, min_frequency=1, max_train_bytes=2_000_000)
    tok = Tokenizer.train([corpus], config)
    tok.save(graile_home / "tokenizer.json")
    return tok


@pytest.fixture()
def tiny_config():
    from graile.core.config import ModelConfig

    return ModelConfig(
        name="graile-test",
        vocab_size=512,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=64,
        dropout=0.0,
    )


@pytest.fixture()
def tiny_model(tiny_config):
    from graile.architecture.transformer import GraileLM

    model = GraileLM(tiny_config)
    model.eval()
    return model


@pytest.fixture()
def token_shard(tokenizer, corpus: str, tmp_path: Path):
    """A small tokenised shard, split into train/val files on disk."""
    from graile.datasets.binshard import PackedShard, tokenize_split

    documents = [chunk for chunk in corpus.split("\n\n") if chunk.strip()]
    train_texts = documents[: int(len(documents) * 0.8)]
    val_texts = documents[int(len(documents) * 0.8) :]
    train_meta = tokenize_split(
        tokenizer, train_texts, tmp_path / "fixture.train.bin", split="train", name="fixture.train"
    )
    tokenize_split(
        tokenizer, val_texts, tmp_path / "fixture.val.bin", split="val", name="fixture.val"
    )
    assert train_meta.n_tokens > 64
    return {
        "train": PackedShard(tmp_path / "fixture.train.bin", seq_len=32),
        "val": PackedShard(tmp_path / "fixture.val.bin", seq_len=32),
        "dir": tmp_path,
    }


@pytest.fixture()
def instructions_file() -> Path:
    return FIXTURES / "instructions.jsonl"
