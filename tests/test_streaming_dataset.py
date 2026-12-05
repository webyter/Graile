import json

import torch

from graile.datasets.streaming import JsonlStreamingBatchSource
from graile.tokenizer.vocab import Tokenizer


def _write_jsonl(path):
    with path.open("w", encoding="utf-8") as output:
        for text in ("A small example document.", "Another document for streaming.", "Third sample."):
            output.write(json.dumps({"text": text}) + "\n")


def test_stream_source_builds_batches_without_token_shard(tmp_path):
    dataset = tmp_path / "train.jsonl"
    _write_jsonl(dataset)
    source = JsonlStreamingBatchSource(dataset, Tokenizer([]), seq_len=8, seed=3)

    inputs, targets = source.sample_batch(2)

    assert inputs.shape == targets.shape == (2, 8)
    assert inputs.dtype == targets.dtype == torch.long
    assert source.windows_served == 2


def test_stream_source_resume_restores_random_sampling(tmp_path):
    dataset = tmp_path / "train.jsonl"
    _write_jsonl(dataset)
    tokenizer = Tokenizer([])
    source = JsonlStreamingBatchSource(dataset, tokenizer, seq_len=8, seed=3)
    source.sample_batch(2)
    checkpoint = tmp_path / "source-state.pt"
    torch.save({"state": source.state_dict()}, checkpoint)
    state = torch.load(checkpoint, weights_only=True)["state"]
    expected = source.sample_batch(2)

    resumed = JsonlStreamingBatchSource(dataset, tokenizer, seq_len=8, seed=99)
    resumed.load_state_dict(state)
    actual = resumed.sample_batch(2)

    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])


def test_stream_source_validation_batches_are_repeatable(tmp_path):
    dataset = tmp_path / "val.jsonl"
    _write_jsonl(dataset)
    source = JsonlStreamingBatchSource(dataset, Tokenizer([]), seq_len=8, seed=3)

    first = source.fixed_batches(batch_size=2, n_batches=3)
    second = source.fixed_batches(batch_size=2, n_batches=3)

    assert len(first) == len(second)
    assert all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(first, second))
