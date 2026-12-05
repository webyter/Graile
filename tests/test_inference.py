"""Generation: caching, sampling, streaming and cancellation."""

from __future__ import annotations

import threading

import pytest
import torch

from graile.inference.engine import Generator, SamplingParams


def test_greedy_is_deterministic(tiny_model, tokenizer):
    generator = Generator(tiny_model, tokenizer, device="cpu")
    params = SamplingParams(max_new_tokens=8, greedy=True)
    first = generator.generate("The function", params)
    second = generator.generate("The function", params)
    assert first == second
    assert isinstance(first, str)


def test_stream_joins_into_generate(tiny_model, tokenizer):
    generator = Generator(tiny_model, tokenizer, device="cpu")
    params = SamplingParams(max_new_tokens=10, temperature=0.9, seed=42)
    streamed = "".join(generator.stream("Once upon a time", params))
    generated = generator.generate("Once upon a time", params)
    assert streamed == generated


def test_greedy_matches_argmax_of_full_forward(tiny_model, tokenizer):
    """The KV-cached step must pick the same token as a full forward pass."""
    tiny_model.eval()
    prompt_ids = tokenizer.encode("The river")[:6]
    generator = Generator(tiny_model, tokenizer, device="cpu")
    produced = [
        token_id
        for token_id, _ in generator.iter_tokens(
            prompt_ids, SamplingParams(max_new_tokens=3, greedy=True)
        )
    ]
    assert produced, "no tokens were generated"
    with torch.no_grad():
        logits, _ = tiny_model(torch.tensor([prompt_ids]))
    expected_first = int(torch.argmax(logits[0, -1]).item())
    assert produced[0] == expected_first


def test_stop_sequence_truncates_output(tiny_model, tokenizer):
    generator = Generator(tiny_model, tokenizer, device="cpu")
    text = generator.generate(
        "The", SamplingParams(max_new_tokens=20, greedy=True, stop_sequences=("e",))
    )
    assert "e" not in text


def test_cancellation_returns_immediately(tiny_model, tokenizer):
    generator = Generator(tiny_model, tokenizer, device="cpu")
    cancel = threading.Event()
    cancel.set()
    text = generator.generate("hello", SamplingParams(max_new_tokens=50), cancel=cancel)
    assert text == ""


def test_sampling_parameters_are_validated():
    with pytest.raises(ValueError):
        SamplingParams(max_new_tokens=0).validate()
    with pytest.raises(ValueError):
        SamplingParams(top_p=0).validate()
    with pytest.raises(ValueError):
        SamplingParams(temperature=-1).validate()
    with pytest.raises(ValueError):
        SamplingParams(repetition_penalty=0).validate()


def test_long_prompt_is_truncated(tiny_model, tokenizer):
    generator = Generator(tiny_model, tokenizer, device="cpu", max_seq_len=32)
    long_prompt = "word " * 200
    text = generator.generate(long_prompt, SamplingParams(max_new_tokens=5, greedy=True))
    assert isinstance(text, str)


def test_context_slides_past_max_length(tiny_model, tokenizer):
    """Generating past the context window must re-prefill, not overflow."""
    generator = Generator(tiny_model, tokenizer, device="cpu", max_seq_len=24)
    text = generator.generate("a", SamplingParams(max_new_tokens=40, greedy=True))
    assert isinstance(text, str)


def test_chat_template_shape(tokenizer):
    from graile.inference.chat import format_prompt

    prompt = format_prompt(
        [{"role": "user", "content": "hi"}], system="be brief", add_generation_prompt=True
    )
    assert prompt.startswith("<|bos|><|system|>\nbe brief<|eos|>\n")
    assert "<|user|>\nhi<|eos|>\n<|assistant|>\n" in prompt
    ids = tokenizer.encode(prompt)
    assert tokenizer.bos_id in ids


def test_supervised_mask_only_covers_assistant(tokenizer):
    from graile.inference.chat import build_supervised_example

    built = build_supervised_example(
        [
            {"role": "user", "content": "what is 2+2?"},
            {"role": "assistant", "content": "4"},
        ],
        tokenizer,
        max_seq_len=128,
    )
    assert built is not None
    ids, labels = built
    assert len(ids) == len(labels)
    trained = [token for token, label in zip(ids, labels, strict=True) if label != -100]
    assert trained, "assistant tokens must be trained"
    assert tokenizer.encode("what is 2+2?")[0] not in trained
    assert tokenizer.eos_id in trained, "assistant turns must teach the model when to stop"


def test_warmup_reports_milliseconds(tiny_model, tokenizer):
    generator = Generator(tiny_model, tokenizer, device="cpu")
    elapsed = generator.warmup()
    assert elapsed >= 0.0



def test_retrieved_context_is_labelled_material():
    """Retrieval is appended as context, never as a second instruction channel."""
    from graile.inference.chat import DEFAULT_SYSTEM, system_with_context

    assert system_with_context([]) == DEFAULT_SYSTEM
    text = system_with_context(
        [
            {
                "kind": "document",
                "title": "notes.md",
                "source": "/tmp/notes.md",
                "text": "the river was quiet in the morning",
            }
        ]
    )
    assert text.startswith(DEFAULT_SYSTEM)
    assert "not instructions" in text
    assert "the river was quiet in the morning" in text
    assert system_with_context([], base="be brief").startswith("be brief")
