"""Tokenizer correctness: lossless, reversible, versioned."""

from __future__ import annotations

import pytest

from graile.core.config import SPECIAL_TOKENS, TokenizerConfig
from graile.tokenizer.bpe import pretokenize
from graile.tokenizer.vocab import Tokenizer


SAMPLES = [
    "Hello, world!",
    "def f(x):\n    return x + 1\n",
    "    indented line\n\n\ttabbed line",
    "Motörhead – naïve café ☕ 日本語テキスト",
    "x = [1, 2, 3]  # trailing comment",
    "SELECT * FROM t WHERE a = 'b';",
    "emoji 🙂🙃 and math ∑∞≈",
    "  \n\n   ",
    "A" * 300,
]


def test_pretokenize_is_lossless(corpus: str):
    for text in SAMPLES + [corpus]:
        pieces = pretokenize(text)
        assert "".join(pieces) == text


def test_encode_decode_roundtrip(tokenizer: Tokenizer):
    for text in SAMPLES + ["Graile learns from its own data."]:
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text


def test_byte_fallback_handles_unknown_characters(tokenizer: Tokenizer):
    rare = "ꙮ𝄞𠜎"
    ids = tokenizer.encode(rare)
    assert ids, "byte-level BPE must encode anything"
    assert tokenizer.decode(ids) == rare


def test_whitespace_and_code_survive(tokenizer: Tokenizer):
    code = "def mean(values):\n    return sum(values) / len(values)\n"
    assert tokenizer.decode(tokenizer.encode(code)) == code


def test_special_tokens_roundtrip(tokenizer: Tokenizer):
    text = "<|bos|>hello<|eos|><|user|>hi<|assistant|>"
    ids = tokenizer.encode(text)
    assert tokenizer.special_to_id["<|bos|>"] in ids
    assert tokenizer.decode(ids, skip_special=False) == text
    assert tokenizer.decode(ids, skip_special=True) == "hellohi"


def test_specials_are_plain_text_when_disallowed(tokenizer: Tokenizer):
    ids = tokenizer.encode("<|eos|>", allow_special=False)
    assert tokenizer.eos_id not in ids
    assert tokenizer.decode(ids, skip_special=False) == "<|eos|>"


def test_ids_layout(tokenizer: Tokenizer):
    assert tokenizer.vocab_size == 512
    assert tokenizer.n_merges == 512 - 256 - len(SPECIAL_TOKENS) - 8
    assert tokenizer.bos_id == 256 + tokenizer.n_merges
    assert tokenizer.eos_id == tokenizer.bos_id + 1
    assert tokenizer.pad_id == tokenizer.bos_id + 2
    assert max(tokenizer.special_to_id.values()) < tokenizer.vocab_size


def test_reasoning_control_tokens_are_in_new_tokenizers(tokenizer: Tokenizer):
    assert {
        "<|unk|>",
        "<|reasoning|>",
        "<|answer|>",
        "<|result|>",
        "<|context|>",
        "<|memory|>",
        "<|verify|>",
        "<|correct|>",
    }.issubset(tokenizer.special_to_id)


def test_save_load_preserves_everything(tokenizer: Tokenizer, tmp_path):
    path = tmp_path / "tok.json"
    tokenizer.save(path)
    restored = Tokenizer.load(path)
    assert restored.fingerprint() == tokenizer.fingerprint()
    sample = "The quick brown fox jumps over the lazy dog."
    assert restored.encode(sample) == tokenizer.encode(sample)
    assert restored.decode(tokenizer.encode(sample)) == sample


def test_corrupted_file_is_detected(tokenizer: Tokenizer, tmp_path):
    import json

    path = tmp_path / "tok.json"
    tokenizer.save(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["fingerprint"] = "deadbeefdeadbeef"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="corrupted"):
        Tokenizer.load(path)


def test_batch_encoding_matches_single(tokenizer: Tokenizer):
    texts = SAMPLES[:4]
    batched = tokenizer.encode_batch(texts)
    assert batched == [tokenizer.encode(text) for text in texts]


def test_training_captures_common_patterns(corpus: str):
    config = TokenizerConfig(vocab_size=640, min_frequency=1, max_train_bytes=1_000_000)
    tok = Tokenizer.train([corpus], config)
    text = "the function returns"
    ids = tok.encode(text)
    assert len(ids) < int(len(text) * 0.75), f"BPE barely compressed natural text: {ids}"
    assert tok.decode(ids) == text
    assert len(tok.merges) <= config.num_merges


def test_invalid_ids_raise(tokenizer: Tokenizer):
    with pytest.raises(IndexError):
        tokenizer.decode([tokenizer.vocab_size + 5])


def test_duplicate_merge_rejected():
    with pytest.raises(ValueError):
        Tokenizer([(256, 257), (256, 257)], ["<|bos|>"])



def test_shared_lookup_finds_and_reports_the_tokenizer(
    tokenizer: Tokenizer, tmp_path, monkeypatch
):
    """One lookup for the CLI, the service and the package writer."""
    from graile.core.tokenizer_lookup import find_tokenizer, load_tokenizer

    explicit = tmp_path / "explicit.json"
    tokenizer.save(explicit)
    assert find_tokenizer(explicit) == explicit.resolve()
    assert load_tokenizer(explicit).vocab_size == tokenizer.vocab_size

    monkeypatch.setenv("GRAILE_HOME", str(tmp_path / "empty-home"))
    with pytest.raises(FileNotFoundError, match="no tokenizer.json"):
        find_tokenizer()
