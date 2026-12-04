"""Dataset pipeline: normalisation, filtering, dedupe, splitting, shards."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from graile.datasets.binshard import PackedShard, iter_processed_texts, tokenize_split
from graile.datasets.dedupe import MinHashDeduplicator, exact_hash
from graile.datasets.filters import ContentFilter, detect_language, detect_script, quality_score
from graile.datasets.pipeline import iter_documents, normalize_text
from graile.datasets.prepare import prepare_dataset


def test_normalize_text_preserves_indentation():
    raw = "def f():\r\n    return 1\r\n"
    assert normalize_text(raw) == "def f():\n    return 1"
    assert "\x00" not in normalize_text("bad\x00text")


def test_quality_score_prefers_prose():
    prose = "The river was quiet in the morning, and the road along it was empty. " * 3
    noise = "a1 b2 c3 a1 b2 c3 " * 8
    assert quality_score(prose) > quality_score(noise)


def test_language_detection():
    assert detect_script("Привет мир") == "cyrillic"
    assert detect_script("hello world") == "latin"
    assert detect_language("the quick brown fox and the lazy dog") == "en"
    assert detect_language("Привет мир") == "ru"


def test_default_policy_inspects_nothing():
    """The default policy measures no document and removes none of it."""
    text = "api_key = 'abcdefghijklmnop1234567890'"
    decision = ContentFilter().evaluate(text)
    assert ContentFilter().policy == "none"
    assert decision.keep
    assert decision.flags == {}
    assert decision.quality == 0.0
    assert ContentFilter().evaluate("").keep, "not even an empty document is gated"


def test_open_policy_keeps_content_and_flags_secrets():
    """The opt-in open policy reports what it finds and drops nothing."""
    text = (
        "This paragraph is long enough to pass the length filter and it mentions an API key. "
        "api_key = 'abcdefghijklmnop1234567890'"
    )
    decision = ContentFilter(policy="open").evaluate(text)
    assert decision.keep
    assert decision.flags.get("secrets", 0) >= 1


def test_standard_policy_drops_credentials():
    text = (
        "This paragraph is long enough to pass the length filter and it mentions an API key. "
        "api_key = 'abcdefghijklmnop1234567890'"
    )
    decision = ContentFilter(policy="standard").evaluate(text)
    assert not decision.keep
    assert "credential" in decision.reason


def test_clean_text_is_kept():
    text = (
        "Gradient accumulation lets a small machine train with a large effective batch. "
        "The optimiser step happens once every few micro-batches, which is why the loss "
        "is divided by the accumulation count before the backward pass."
    )
    decision = ContentFilter(policy="open").evaluate(text)
    assert decision.keep
    assert 0.0 < decision.quality <= 1.0


def test_spam_is_rejected_when_the_policy_asks():
    text = "buy now click here limited time offer free crypto 100% guaranteed " * 3
    assert not ContentFilter(policy="standard").evaluate(text).keep
    assert ContentFilter().evaluate(text).keep, "the default policy does not judge the text"


def test_minhash_finds_near_duplicates():
    base = " ".join(f"word{i}" for i in range(200))
    variant = base.replace("word50", "word50x")
    other = " ".join(f"different{i}" for i in range(200))
    dedupe = MinHashDeduplicator(threshold=0.8)
    first, _, _ = dedupe.add(base)
    duplicate, similarity, original = dedupe.add(variant)
    third, _, _ = dedupe.add(other)
    assert first is False
    assert duplicate is True
    assert similarity > 0.8
    assert original == 0
    assert third is False
    assert dedupe.stats()["duplicates"] == 1


def test_exact_hash_is_stable():
    assert exact_hash("abc") == exact_hash("abc")
    assert exact_hash("abc") != exact_hash("abd")


def test_iter_documents_handles_jsonl_and_code(tmp_path: Path):
    jsonl = tmp_path / "rows.jsonl"
    jsonl.write_text('{"text": "hello there"}\n{"text": "second row"}\n', encoding="utf-8")
    docs = list(iter_documents(jsonl))
    assert [doc.text for doc in docs] == ["hello there", "second row"]

    code = tmp_path / "sample.py"
    code.write_text("def f(x):\n    return x\n", encoding="utf-8")
    code_docs = list(iter_documents(code))
    assert code_docs[0].text == "def f(x):\n    return x"


def test_prepare_dataset_writes_separated_splits(tmp_path: Path):
    raw = tmp_path / "raw.txt"
    paragraphs = [
        f"Document {index} discusses subject {index} at length. "
        + " ".join(f"detail{index}word{word}" for word in range(30))
        + " It ends here."
        for index in range(40)
    ]
    raw.write_text("\n\n".join(paragraphs), encoding="utf-8")
    manifest = prepare_dataset(
        "unit-test",
        [raw],
        ratios=(0.7, 0.3, 0.0),
        out_dir=tmp_path / "processed",
        content_filter=ContentFilter(policy="open", min_quality=0.0, min_chars=32),
    )
    assert manifest["kept"] > 10
    assert manifest["split_digests"]["train"]
    train_hashes = {
        json.loads(line)["hash"]
        for line in (tmp_path / "processed" / "train.jsonl").open(encoding="utf-8")
    }
    val_hashes = {
        json.loads(line)["hash"]
        for line in (tmp_path / "processed" / "val.jsonl").open(encoding="utf-8")
    }
    assert train_hashes and val_hashes
    assert not (train_hashes & val_hashes)


def test_duplicate_merging_is_opt_in(tmp_path: Path):
    """Nothing is merged unless asked: the default keeps both copies."""
    raw = tmp_path / "dupes.txt"
    paragraph = "A document that is long enough to be written out unchanged. " * 3
    raw.write_text("\n\n".join([paragraph, paragraph]), encoding="utf-8")
    plain = prepare_dataset(
        "dupes", [raw], ratios=(1.0, 0.0, 0.0), out_dir=tmp_path / "plain"
    )
    merged = prepare_dataset(
        "dupes",
        [raw],
        ratios=(1.0, 0.0, 0.0),
        out_dir=tmp_path / "merged",
        deduplicate=True,
    )
    assert plain["kept"] == 2 and plain["duplicates"] == 0
    assert merged["kept"] == 1 and merged["duplicates"] == 1


def test_tokenize_and_pack(tokenizer, tmp_path: Path):
    texts = ["The quick brown fox jumps over the lazy dog. " * 4] * 6
    meta = tokenize_split(tokenizer, texts, tmp_path / "s.bin", split="train", name="s")
    assert meta.n_tokens > 0
    assert (tmp_path / "s.meta.json").exists()

    shard = PackedShard(tmp_path / "s.bin", seq_len=16)
    x, y = shard.sample_batch(3)
    assert x.shape == (3, 16) and y.shape == (3, 16)
    assert torch_equal(y[:, :-1], x[:, 1:])

    batch_x, batch_y = shard.fixed_batches(2, 2)[0]
    assert batch_x.shape == (2, 16) and batch_y.shape == (2, 16)


def torch_equal(left, right) -> bool:
    import torch

    return bool(torch.equal(left, right))


def test_shard_meta_guards_tokenizer_mismatch(tokenizer, tmp_path: Path):
    tokenize_split(tokenizer, ["some text " * 40], tmp_path / "s.bin", name="s")
    with pytest.raises(ValueError, match="tokenizer"):
        PackedShard(tmp_path / "s.bin", seq_len=8, expect_tokenizer="deadbeef")


def test_shard_state_roundtrip(tokenizer, tmp_path: Path):
    tokenize_split(tokenizer, ["one two three " * 50], tmp_path / "s.bin", name="s")
    shard = PackedShard(tmp_path / "s.bin", seq_len=8, seed=3)
    shard.sample_batch(2)
    state = shard.state_dict()
    other = PackedShard(tmp_path / "s.bin", seq_len=8, seed=99)
    other.load_state_dict(state)
    x1, _ = shard.sample_batch(1)
    x2, _ = other.sample_batch(1)
    assert np.array_equal(x1.numpy(), x2.numpy())


def test_iter_processed_texts(tmp_path: Path):
    path = tmp_path / "train.jsonl"
    path.write_text('{"text": "a"}\n{"text": "b"}\n', encoding="utf-8")
    assert list(iter_processed_texts(path)) == ["a", "b"]
