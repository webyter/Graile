"""Fixed task sets, exact-match scoring, and a contamination check.

The task sets are small and fixed on purpose: a score is a count of exact
matches, not a judgement, and it is comparable between checkpoints only because
the prompts and the expected answers never change.

* **arithmetic** - one operation per prompt, one integer answer; scored on the
  first word, so a model that keeps writing after the answer is still correct.
* **code** - a required fragment (``def add(``, a ``for`` loop) rather than an
  execution: generated code is never run in this repository, so the fragment is
  what can honestly be checked.
* **instruction** - a one-word answer with the format stated in the prompt.
* **chat** - a greeting or identity question, scored on any acceptable phrase
  (``hello|hi|hey`` and so on) so a natural reply is not failed for wording.

``contamination`` answers the other question: do these prompts already appear in
the training text? It compares token n-grams of every prompt with every
document, so a prompt that was in the corpus is reported instead of being
counted as a success. The tokenizer is the project's own, so the comparison is
in the same tokens the model was trained on.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Sequence

from graile.inference.chat import format_prompt
from graile.inference.engine import Generator, SamplingParams
from graile.tokenizer.vocab import Tokenizer

CONTAMINATION_TOKENS = 8


@dataclass(frozen=True)
class Task:
    set: str
    prompt: str
    expected: str
    mode: str  # "exact" | "contains"


TASKS: tuple[Task, ...] = (
    Task("chat", "hi", "hello|hi|hey|greetings", "any"),
    Task("chat", "hello", "hello|hi|hey|greetings", "any"),
    Task("chat", "who are you?", "graile|language model|assistant", "any"),
    Task("chat", "how are you?", "good|well|fine|great", "any"),
    Task("chat", "what can you do?", "help|answer|write|explain|assist", "any"),
    Task("arithmetic", "2 + 2 =", "4", "exact"),
    Task("arithmetic", "7 * 6 =", "42", "exact"),
    Task("arithmetic", "15 - 9 =", "6", "exact"),
    Task("arithmetic", "100 / 4 =", "25", "exact"),
    Task("code", "Write a Python function called add that returns a + b:", "def add(", "contains"),
    Task("code", "Write a Python loop over items that prints each one:", "for ", "contains"),
    Task("code", "Write a Python function that returns the length of a list:", "len(", "contains"),
    Task("instruction", "Answer with one word. What colour is a clear daytime sky?", "blue", "contains"),
    Task("instruction", "Answer in one word. What is the opposite of hot?", "cold", "contains"),
)

TASK_SETS = ("chat", "arithmetic", "code", "instruction")


def normalise(text: str) -> str:
    """Casefold, collapse whitespace, and drop surrounding punctuation."""
    lowered = text.strip().casefold()
    collapsed = " ".join(lowered.split())
    return collapsed.strip(" .,!?:;\"'`")


def first_word(text: str) -> str:
    parts = text.strip().split()
    return normalise(parts[0]) if parts else ""


def select_tasks(sets: Sequence[str] | None = None) -> list[Task]:
    """Every task in ``sets`` (all sets when omitted), in declaration order."""
    if not sets:
        return list(TASKS)
    unknown = [name for name in sets if name not in TASK_SETS]
    if unknown:
        raise ValueError(
            f"unknown task set {unknown[0]!r}; expected one of {', '.join(TASK_SETS)}"
        )
    chosen = [task for task in TASKS if task.set in set(sets)]
    if not chosen:
        raise ValueError("no tasks selected")
    return chosen


def score_generation(task: Task, generated: str) -> bool:
    """Exact first-word match, a required fragment, or any acceptable phrase."""
    text = normalise(generated)
    if task.mode == "exact":
        return first_word(generated) == normalise(task.expected)
    if task.mode == "any":
        return any(
            normalise(option) in text
            for option in task.expected.split("|")
            if option.strip()
        )
    return normalise(task.expected) in text


def evaluate_task_sets(
    generator: Generator,
    sets: Sequence[str] | None = None,
    *,
    max_new_tokens: int = 24,
    greedy: bool = True,
    limit: int | None = None,
) -> list[dict[str, object]]:
    """Generate one answer per task and count exact matches, per set."""
    chosen = select_tasks(sets)
    if limit is not None:
        chosen = chosen[: max(1, int(limit))]
    params = SamplingParams(
        max_new_tokens=max(1, int(max_new_tokens)),
        greedy=greedy,
        temperature=0.0 if greedy else 0.8,
    )
    grouped: dict[str, list[dict[str, object]]] = {}
    for task in chosen:
        generated = generator.generate(format_prompt(task.prompt), params)
        grouped.setdefault(task.set, []).append(
            {
                "prompt": task.prompt,
                "expected": task.expected,
                "mode": task.mode,
                "generated": generated,
                "correct": score_generation(task, generated),
            }
        )
    reports: list[dict[str, object]] = []
    for name, results in grouped.items():
        correct = sum(1 for result in results if result["correct"])
        reports.append(
            {
                "set": name,
                "tasks": len(results),
                "correct": correct,
                "accuracy": correct / len(results),
                "results": results,
            }
        )
    return reports


def contamination(
    tasks: Sequence[Task],
    documents: Iterable[str],
    tokenizer: Tokenizer,
    n: int = CONTAMINATION_TOKENS,
) -> list[dict[str, object]]:
    """Report token n-grams shared between a task prompt and a document."""
    if n < 3:
        raise ValueError("n must be at least 3 tokens to be meaningful")
    wanted: dict[tuple[int, ...], str] = {}
    for task in tasks:
        ids = tokenizer.encode(task.prompt, allow_special=False)
        for index in range(max(0, len(ids) - n + 1)):
            wanted.setdefault(tuple(ids[index : index + n]), task.prompt)
    if not wanted:
        return []

    found: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    for document in documents:
        ids = tokenizer.encode(document, allow_special=False)
        digest = hashlib.sha256(document.encode("utf-8", errors="ignore")).hexdigest()[:12]
        for index in range(max(0, len(ids) - n + 1)):
            prompt = wanted.get(tuple(ids[index : index + n]))
            if prompt is None or (prompt, digest) in seen:
                continue
            seen.add((prompt, digest))
            found.append(
                {
                    "prompt": prompt,
                    "document": digest,
                    "tokens": n,
                    "excerpt": " ".join(document.split())[:160],
                }
            )
    return found
