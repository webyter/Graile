"""Task sets: exact-match scoring and a contamination check."""

from __future__ import annotations

from pathlib import Path

import pytest

from graile.evaluation.tasks import (
    Task,
    contamination,
    evaluate_task_sets,
    first_word,
    normalise,
    score_generation,
    select_tasks,
)


class ScriptedGenerator:
    """A generator stand-in with fixed replies, for scoring only."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.index = 0
        self.prompts: list[str] = []

    def generate(self, prompt, params=None):
        self.prompts.append(prompt)
        reply = self.replies[self.index % len(self.replies)]
        self.index += 1
        return reply


def test_normalise_and_first_word():
    assert normalise("  4. ") == "4"
    assert first_word("4 because the sum is four") == "4"
    assert first_word("") == ""


def test_exact_and_contains_scoring():
    exact = Task("arithmetic", "2 + 2 =", "4", "exact")
    assert score_generation(exact, "4")
    assert score_generation(exact, "4 because it is four")
    assert not score_generation(exact, "5")

    code = Task("code", "write add", "def add(", "contains")
    assert score_generation(code, "def add(a, b):\n    return a + b")
    assert not score_generation(code, "def sum(a, b):")

    chat = Task("chat", "hi", "hello|hi|hey", "any")
    assert score_generation(chat, "Hello! How can I help?")
    assert score_generation(chat, "hi!")
    assert not score_generation(chat, "42")


def test_chat_tasks_are_available():
    chat_tasks = select_tasks(("chat",))
    assert len(chat_tasks) == 5
    assert {task.set for task in chat_tasks} == {"chat"}


def test_task_sets_report_counts_per_set():
    replies = ["4", "42", "6", "25", "def add(a, b):\n    return a + b"]
    generator = ScriptedGenerator(replies)
    reports = evaluate_task_sets(generator, sets=("arithmetic", "code", "instruction"), limit=None)
    assert [report["set"] for report in reports] == ["arithmetic", "code", "instruction"]
    arithmetic = reports[0]
    assert arithmetic["tasks"] == 4
    assert arithmetic["correct"] == 4
    assert arithmetic["accuracy"] == 1.0
    assert generator.prompts[0].startswith("<|bos|><|system|>\n")
    assert "<|user|>\n2 + 2 =<|eos|>" in generator.prompts[0]

    code = reports[1]
    assert code["tasks"] == 3
    assert 0.0 <= code["accuracy"] <= 1.0
    assert code["results"][0]["generated"]


def test_a_wrong_answer_is_reported_as_a_miss():
    generator = ScriptedGenerator(["5"])
    reports = evaluate_task_sets(generator, sets=("arithmetic",), limit=1)
    assert reports[0]["correct"] == 0
    assert reports[0]["accuracy"] == 0.0
    assert reports[0]["results"][0]["prompt"] == "2 + 2 ="


def test_unknown_task_set_is_refused():
    with pytest.raises(ValueError, match="unknown task set"):
        select_tasks(("does-not-exist",))


def test_contamination_finds_a_prompt_present_in_the_corpus(tokenizer):
    tasks = [Task("arithmetic", "2 + 2 =", "4", "exact")]
    assert contamination(tasks, ["The river was quiet."], tokenizer, n=3) == []
    hits = contamination(tasks, ["2 + 2 = ? Answer: 4"], tokenizer, n=3)
    assert hits and hits[0]["prompt"] == "2 + 2 ="


def test_a_real_generation_is_measured_with_the_tiny_model(
    tiny_model, tokenizer, tmp_path: Path
):
    from graile.inference.engine import Generator

    generator = Generator(tiny_model, tokenizer, device="cpu")
    reports = evaluate_task_sets(
        generator, sets=("arithmetic",), max_new_tokens=4, limit=1
    )
    assert reports[0]["tasks"] == 1
    assert isinstance(reports[0]["results"][0]["generated"], str)
    assert 0.0 <= reports[0]["accuracy"] <= 1.0
