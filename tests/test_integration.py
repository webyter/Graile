"""End-to-end integration: data in, trained model out, text generated.

This is the test that proves the milestone: a randomly initialised model is
trained on local data, its validation loss falls, it checkpoints, it resumes,
and it generates text without touching any external model.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from graile.core.config import ModelConfig, TrainConfig
from graile.datasets.binshard import PackedShard, iter_processed_texts, tokenize_split
from graile.datasets.prepare import prepare_dataset
from graile.inference.engine import Generator, SamplingParams
from graile.training.checkpoint import (
    build_model_from_payload,
    latest_checkpoint,
    load_checkpoint,
)
from graile.training.metrics import load_metrics
from graile.training.pretrain import train_pretrain

FIXTURE_CORPUS = Path(__file__).parent / "fixtures" / "seed_corpus.txt"


@pytest.mark.slow
def test_dataset_to_model_to_text(tmp_path: Path, tokenizer):
    prepared = prepare_dataset(
        "e2e",
        [FIXTURE_CORPUS],
        ratios=(0.7, 0.3, 0.0),
        out_dir=tmp_path / "processed",
    )
    assert prepared["kept"] > 5

    tokenized = tmp_path / "tokenized"
    tokenize_split(
        tokenizer,
        iter_processed_texts(tmp_path / "processed" / "train.jsonl"),
        tokenized / "e2e.train.bin",
        split="train",
        name="e2e.train",
    )
    tokenize_split(
        tokenizer,
        iter_processed_texts(tmp_path / "processed" / "val.jsonl"),
        tokenized / "e2e.val.bin",
        split="val",
        name="e2e.val",
    )
    train_shard = PackedShard(tokenized / "e2e.train.bin", seq_len=32, expect_vocab=512)
    val_shard = PackedShard(tokenized / "e2e.val.bin", seq_len=32, expect_vocab=512)

    model_config = ModelConfig(
        name="graile-e2e",
        vocab_size=tokenizer.vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=64,
    )
    train_config = TrainConfig(
        run_name="e2e",
        seq_len=32,
        micro_batch_size=4,
        grad_accum=1,
        max_steps=30,
        lr=5e-3,
        warmup_steps=3,
        eval_interval=10,
        eval_batches=3,
        save_interval=10,
        log_interval=5,
        keep_last_n=2,
        seed=11,
    )

    summary = train_pretrain(
        model_config=model_config,
        train_config=train_config,
        train_source=train_shard,
        val_source=val_shard,
        tokenizer_info=tokenizer.info(),
        dataset_info={"name": "e2e"},
        run_dir=tmp_path / "run",
        device="cpu",
    )
    assert summary["status"] == "completed"
    assert summary["steps"] == 30

    records = load_metrics(tmp_path / "run" / "metrics.jsonl")
    losses = [record["loss"] for record in records if record.get("event") == "step"]
    assert losses[-1] < losses[0], "validation of the whole pipeline: loss must fall"
    evals = [record["val_loss"] for record in records if record.get("event") == "eval"]
    assert evals and all(value > 0 for value in evals)

    checkpoint = latest_checkpoint(tmp_path / "run")
    assert checkpoint is not None

    payload = load_checkpoint(checkpoint)
    assert payload["step"] == 30
    assert payload["tokenizer"]["fingerprint"] == tokenizer.fingerprint()

    model = build_model_from_payload(payload)
    model.eval()
    generator = Generator(model, tokenizer, device="cpu", max_seq_len=64)
    text = generator.generate(
        "The river", SamplingParams(max_new_tokens=16, greedy=True)
    )
    assert isinstance(text, str)
    assert "\ufffd" not in text, "decoding must never emit replacement characters"

    # Resuming must continue from the checkpoint rather than restart.
    resumed_config = TrainConfig.from_dict(payload["train_config"], strict=False)
    resumed_config.max_steps = 40
    resumed = train_pretrain(
        model_config=model_config,
        train_config=resumed_config,
        train_source=train_shard,
        val_source=val_shard,
        tokenizer_info=tokenizer.info(),
        run_dir=tmp_path / "run",
        device="cpu",
        resume_from=checkpoint,
    )
    assert resumed["steps"] == 40
    assert resumed["tokens_this_session"] == 10 * 4 * 32


@pytest.mark.slow
def test_instruction_training_runs(tmp_path: Path, tokenizer, instructions_file: Path):
    from graile.training.supervised import load_examples, train_instruct

    examples = load_examples(instructions_file)
    assert len(examples) >= 5

    model_config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=128,
    )
    train_config = TrainConfig(
        run_name="sft",
        seq_len=128,
        micro_batch_size=2,
        grad_accum=1,
        max_steps=8,
        lr=1e-3,
        warmup_steps=1,
        eval_interval=4,
        eval_batches=2,
        save_interval=4,
        log_interval=2,
        seed=3,
    )
    summary = train_instruct(
        examples_path=instructions_file,
        model_config=model_config,
        train_config=train_config,
        tokenizer=tokenizer,
        run_dir=tmp_path / "sft-run",
        device="cpu",
    )
    assert summary["steps"] == 8
    assert (tmp_path / "sft-run" / "summary.json").exists()
    records = load_metrics(tmp_path / "sft-run" / "metrics.jsonl")
    trained = [record for record in records if record.get("event") == "step"]
    assert trained and all(torch.isfinite(torch.tensor(record["loss"])) for record in trained)


@pytest.mark.slow
def test_weakness_weighted_instruction_training_smoke(tmp_path: Path, tokenizer):
    from graile.training.supervised import train_instruct

    data = tmp_path / "curriculum.jsonl"
    records = []
    for category in ("mathematics", "programming"):
        for index in range(10):
            records.append(
                {
                    "category": category,
                    "messages": [
                        {
                            "role": "user",
                            "content": f"Give a concise {category} example {index}.",
                        },
                        {
                            "role": "assistant",
                            "content": f"This is the {category} answer {index}.",
                        },
                    ],
                    "source": "local-smoke",
                    "license": "test-data",
                }
            )
    data.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    model_config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        d_ff=32,
        max_seq_len=128,
    )
    train_config = TrainConfig(
        run_name="curriculum-smoke",
        seq_len=128,
        micro_batch_size=2,
        grad_accum=1,
        max_steps=2,
        lr=1e-3,
        warmup_steps=1,
        eval_interval=2,
        eval_batches=1,
        save_interval=2,
        log_interval=1,
        seed=5,
    )

    summary = train_instruct(
        examples_path=data,
        model_config=model_config,
        train_config=train_config,
        tokenizer=tokenizer,
        run_dir=tmp_path / "curriculum-run",
        device="cpu",
        category_weights={"mathematics": 2.0, "programming": 1.0},
    )

    assert summary["steps"] == 2
    metadata = json.loads((tmp_path / "curriculum-run" / "run.json").read_text("utf-8"))
    assert metadata["dataset"]["category_weights"] == {
        "mathematics": 2.0,
        "programming": 1.0,
    }


@pytest.mark.slow
def test_student_overfits_instruction_and_learns_end_of_turn(tmp_path: Path, tokenizer):
    from graile.architecture.transformer import GraileLM
    from graile.inference.chat import format_prompt
    from graile.training.pretrain import Trainer
    from graile.training.supervised import SFTBatchSource, load_examples

    torch.manual_seed(7)
    examples_path = tmp_path / "one-example.jsonl"
    examples_path.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "Say hello."},
                    {"role": "assistant", "content": "Hello, Graile."},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    model_config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=128,
        dropout=0.0,
    )
    train_config = TrainConfig(
        run_name="sft-overfit",
        seq_len=128,
        micro_batch_size=1,
        grad_accum=1,
        max_steps=250,
        lr=1e-2,
        min_lr_ratio=0.5,
        warmup_steps=5,
        eval_interval=250,
        eval_batches=1,
        save_interval=250,
        log_interval=250,
        keep_last_n=1,
        weight_decay=0.0,
    )
    trainer = Trainer(
        GraileLM(model_config),
        model_config,
        train_config,
        SFTBatchSource(load_examples(examples_path), tokenizer, seq_len=128, seed=1),
        run_dir=tmp_path / "overfit-run",
        device="cpu",
    )
    summary = trainer.train()
    generator = Generator(trainer.model.eval(), tokenizer, device="cpu", max_seq_len=128)
    response = generator.generate(
        format_prompt("Say hello."),
        SamplingParams(max_new_tokens=16, greedy=True),
    )

    assert summary["final_loss"] < 1e-3
    assert response == "Hello, Graile."


@pytest.mark.slow
def test_export_and_reimport(tmp_path: Path, tokenizer):
    from graile.architecture.transformer import GraileLM
    from graile.training.checkpoint import export_safetensors, model_from_safetensors

    model_config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=64,
    )
    model = GraileLM(model_config).eval()
    path = export_safetensors(model, tmp_path / "m.safetensors", model_config, tokenizer.info())
    restored, info = model_from_safetensors(path)
    assert info["tokenizer"]["vocab_size"] == tokenizer.vocab_size

    x = torch.randint(1, 100, (1, 5))
    with torch.no_grad():
        a, _ = model(x)
        b, _ = restored(x)
    assert torch.allclose(a, b, atol=1e-6)


@pytest.mark.slow
def test_continual_replay_mixes_sources(tmp_path: Path, tokenizer):
    from graile.training.continual import MixedBatchSource, recommended_replay_fraction

    texts_a = ["alpha beta gamma delta " * 30 for _ in range(4)]
    texts_b = ["one two three four " * 30 for _ in range(4)]

    class ListSource:
        def __init__(self, texts):
            self.texts = texts
            self.calls = 0

        def sample_batch(self, batch_size):
            self.calls += 1
            x = torch.randint(0, tokenizer.vocab_size, (batch_size, 8))
            return x, x

        def fixed_batches(self, batch_size, n_batches):
            x = torch.randint(0, tokenizer.vocab_size, (batch_size, 8))
            return [(x, x)] * n_batches

        def state_dict(self):
            return {"calls": self.calls}

        def load_state_dict(self, state):
            self.calls = state.get("calls", 0)

    primary = ListSource(texts_a)
    replay = ListSource(texts_b)
    mixed = MixedBatchSource(primary, replay, replay_fraction=0.5, seed=1)
    x, y = mixed.sample_batch(8)
    assert x.shape == (8, 8) and y.shape == (8, 8)
    assert primary.calls and replay.calls, "both sources must contribute to a 50% mix"
    assert 0.0 < recommended_replay_fraction(1000, 100) < 0.6
    assert 0.0 <= recommended_replay_fraction(0, 100) <= 0.5
