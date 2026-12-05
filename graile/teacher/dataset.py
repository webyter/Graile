"""Resumable generation of instruction data from a configured teacher."""

from __future__ import annotations

import json
import hashlib
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Protocol

from graile.datasets.dedupe import MinHashDeduplicator

_DEFAULT_CATEGORIES = (
    "language",
    "mathematics",
    "logic",
    "programming",
    "general_knowledge",
    "conversation",
    "instruction_following",
    "tool_use",
)
_DIFFICULTIES = ("beginner", "intermediate", "advanced")
_CATEGORY_GUIDANCE = {
    "language": "Ask about vocabulary, grammar, spelling, or sentence construction.",
    "mathematics": "Ask a clear basic math question; give the exact correct answer.",
    "logic": "Ask a short deduction or classification question with enough premises to solve it.",
    "programming": "Ask a basic Python question and include a valid fenced Python code example in the answer.",
    "general_knowledge": "Ask about a stable science, geography, or everyday fact.",
    "conversation": "Create a natural everyday user message and a concise helpful assistant reply.",
    "instruction_following": "Give a clear task with a specific constraint and answer while obeying it.",
    "tool_use": "Show a simple request that needs a calculator, date, or unit tool and give a structured tool instruction.",
}
_SYSTEM = (
    "Create one accurate, concise educational instruction example for a small language "
    "model. Return only a JSON object with string fields question and answer. Do not use "
    "Markdown fences. Ensure the answer directly answers the question."
)


class Teacher(Protocol):
    def generate(self, prompt: str, *, system: str = "") -> str: ...


def _read_record(line: str, line_number: int) -> tuple[dict, str, str, str]:
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid checkpoint JSON on line {line_number}: {exc}") from exc
    if not isinstance(record, dict):
        raise ValueError(f"checkpoint line {line_number} is not a JSON object")
    messages = record.get("messages")
    if not isinstance(messages, list):
        raise ValueError(f"checkpoint line {line_number} has no messages list")
    question = next(
        (
            item.get("content", "").strip()
            for item in messages
            if isinstance(item, dict) and item.get("role") == "user"
        ),
        "",
    )
    answer = next(
        (
            item.get("content", "").strip()
            for item in messages
            if isinstance(item, dict) and item.get("role") == "assistant"
        ),
        "",
    )
    if not question or not answer:
        raise ValueError(f"checkpoint line {line_number} has an empty question or answer")
    return record, f"{question}\n{answer}", question, answer


_JSON_FENCE = re.compile(r"\A```(?:json)?\s*|\s*```\Z", re.IGNORECASE)
_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
_QA_PAIR = re.compile(
    r"(?:^|\n)\s*(?:Q|Question|USER|User)\s*:\s*(?P<question>.+?)\s*\n\s*"
    r"(?:A|Answer|ASSISTANT|Assistant)\s*:\s*(?P<answer>.+)",
    re.DOTALL,
)


def _parse_response(response: str) -> tuple[str, str]:
    """Extract a question/answer pair from a teacher response.

    Small teachers do not always honour "return only JSON": they wrap the
    object in prose or fences, or answer with ``Q: ... / A: ...``. Accepting
    those forms keeps generation resumable instead of aborting the run.
    """
    text = _JSON_FENCE.sub("", response.strip()).strip()
    payload: object = None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        match = _JSON_OBJECT.search(text)
        if match is not None:
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError:
                payload = None
    if isinstance(payload, dict):
        question, answer = payload.get("question"), payload.get("answer")
        if (
            isinstance(question, str)
            and question.strip()
            and isinstance(answer, str)
            and answer.strip()
        ):
            return question.strip(), answer.strip()
    match = _QA_PAIR.search(text)
    if match is not None:
        question = match.group("question").strip().strip("\"'")
        answer = match.group("answer").strip()
        if question and answer:
            return question, answer
    raise ValueError("teacher did not return a JSON object or a Q:/A: pair")


def _passes_quality_gate(
    question: str, answer: str, category: str, difficulty: str
) -> bool:
    from graile.datasets.quality import validate_instruction_jsonl

    record = {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
        "category": category,
        "difficulty": difficulty,
        "source": "teacher-generated",
        "license": "teacher-output",
    }
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".jsonl", delete=False
    ) as handle:
        temporary = Path(handle.name)
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    try:
        report = validate_instruction_jsonl(temporary)
        return report["accepted"] == 1
    finally:
        temporary.unlink(missing_ok=True)


def generate_instruction_dataset(
    teacher: Teacher,
    output: str | Path,
    *,
    count: int,
    categories: tuple[str, ...] = _DEFAULT_CATEGORIES,
    max_attempts_per_example: int = 3,
) -> dict:
    """Generate to a durable partial file, then validate into ``output``.

    ``count`` is the target total number of accepted examples, so interrupted runs
    can be resumed by invoking the command again with the same arguments.
    """
    from graile.datasets.quality import validate_instruction_jsonl

    if count < 1:
        raise ValueError("count must be at least one")
    if not categories or any(not item.strip() for item in categories):
        raise ValueError("at least one non-empty category is required")
    if len(set(categories)) != len(categories):
        raise ValueError("categories must be unique")
    if max_attempts_per_example < 1:
        raise ValueError("max_attempts_per_example must be positive")

    target = Path(output)
    partial = target.with_suffix(target.suffix + ".partial")
    metadata = partial.with_suffix(partial.suffix + ".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not partial.exists():
        raise FileExistsError(f"output already exists: {target}; choose a new path")
    teacher_config = getattr(teacher, "config", None)
    teacher_backend = getattr(teacher_config, "backend", None)
    teacher_model_id = getattr(teacher_config, "model_id", None)
    teacher_revision = getattr(teacher_config, "revision", None)
    expected_metadata = {
        "categories": list(categories),
        "teacher_backend": teacher_backend,
        "teacher_model_id": teacher_model_id,
        "teacher_revision": teacher_revision,
    }
    if metadata.exists():
        saved = json.loads(metadata.read_text(encoding="utf-8"))
        if saved != expected_metadata:
            raise ValueError(
                f"generation checkpoint {metadata} uses different categories or teacher configuration; "
                "choose a new output path"
            )
    else:
        metadata.write_text(json.dumps(expected_metadata, indent=2) + "\n", encoding="utf-8")

    seen = MinHashDeduplicator(threshold=0.95)
    existing = 0
    resumed_rejected = 0
    recent_examples: list[str] = []
    if partial.exists():
        retained: list[str] = []
        with partial.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                record, text, question, answer = _read_record(line, line_number)
                category = str(record.get("category") or "")
                difficulty = str(record.get("difficulty") or "")
                if not _passes_quality_gate(question, answer, category, difficulty):
                    resumed_rejected += 1
                    continue
                duplicate, _, _ = seen.add(text, label=str(line_number))
                if duplicate:
                    resumed_rejected += 1
                    continue
                retained.append(line if line.endswith("\n") else f"{line}\n")
                existing += 1
                recent_examples.append(f"Q: {question} A: {answer}")
        if resumed_rejected:
            temporary: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=partial.parent,
                    prefix=f".{partial.name}.", suffix=".tmp", delete=False
                ) as handle:
                    temporary = Path(handle.name)
                    handle.writelines(retained)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, partial)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)

    generated = 0
    attempts = 0
    parse_rejections = 0
    quality_rejections = 0
    duplicate_rejections = 0
    skipped_examples = 0
    last_rejection = ""
    # A single duplicate must not abort a bulk run: small teachers repeat
    # themselves, and the next variation usually succeeds. The cap keeps a
    # teacher that can never produce a fresh example from looping forever.
    max_total_attempts = max(count * max_attempts_per_example * 4, 20)
    with partial.open("a", encoding="utf-8") as stream:
        while existing < count:
            if attempts >= max_total_attempts:
                raise RuntimeError(
                    f"teacher produced no usable example after {attempts} attempts "
                    f"({last_rejection or 'no usable response'}); "
                    f"partial data is saved at {partial}"
                )
            index = existing
            category = categories[index % len(categories)]
            difficulty = _DIFFICULTIES[(index // len(categories)) % len(_DIFFICULTIES)]
            category_guidance = _CATEGORY_GUIDANCE.get(
                category,
                f"Ask and answer a concise educational question specifically about {category}.",
            )
            prompt = (
                f"Create one {difficulty}-level example. Category: {category}. "
                f"Category requirements: {category_guidance} "
                "Do not switch to arithmetic unless the category is mathematics. "
                "Use a fresh, specific question; avoid common template phrasing. "
                "Return only JSON with exactly the string fields question and answer."
            )
            previous_examples = " | ".join(recent_examples[-6:])
            if previous_examples:
                prompt += f" Do not repeat these prior examples: {previous_examples}"
            accepted = False
            for retry in range(max_attempts_per_example):
                if attempts >= max_total_attempts:
                    break
                variation = attempts
                request = (
                    prompt
                    if variation == 0
                    else f"{prompt} Variation identifier: {variation}."
                )
                response = teacher.generate(request, system=_SYSTEM)
                attempts += 1
                try:
                    question, answer = _parse_response(response)
                except ValueError as exc:
                    parse_rejections += 1
                    last_rejection = str(exc)
                    continue
                if not _passes_quality_gate(question, answer, category, difficulty):
                    quality_rejections += 1
                    last_rejection = "example failed dataset quality validation"
                    continue
                duplicate, _, _ = seen.add(
                    f"{question}\n{answer}", label=f"generated-{index}-{retry}"
                )
                if duplicate:
                    duplicate_rejections += 1
                    last_rejection = "example duplicated existing content"
                    continue
                record = {
                    "messages": [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ],
                    "category": category,
                    "difficulty": difficulty,
                    "source": "teacher-generated",
                    "license": "teacher-output",
                    "teacher_backend": teacher_backend,
                    "teacher_model_id": teacher_model_id,
                    "teacher_revision": teacher_revision,
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                recent_examples.append(f"Q: {question} A: {answer}")
                existing += 1
                generated += 1
                accepted = True
                break
            if not accepted:
                skipped_examples += 1
                recent_examples.append(
                    f"[skipped {category}/{difficulty}: {last_rejection or 'no usable response'}]"
                )

    report = validate_instruction_jsonl(partial, clean_output=target)
    report.update(
        {
            "partial_path": str(partial),
            "requested_total": count,
            "generated_this_run": generated,
            "resumed_rejected": resumed_rejected,
            "teacher_attempts": attempts,
            "parse_rejections": parse_rejections,
            "quality_rejections": quality_rejections,
            "duplicate_rejections": duplicate_rejections,
            "skipped_examples": skipped_examples,
            "teacher_backend": teacher_backend,
            "teacher_model_id": teacher_model_id,
            "teacher_revision": teacher_revision,
        }
    )
    hasher = hashlib.sha256()
    with target.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    report["sha256"] = digest
    manifest_path = target.with_suffix(target.suffix + ".manifest.json")
    manifest = {
        "schema_version": 1,
        "generated_at": time.time(),
        "output": str(target),
        "sha256": digest,
        "teacher": {
            "backend": teacher_backend,
            "model_id": teacher_model_id,
            "revision": teacher_revision,
        },
        "statistics": report,
    }
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, prefix=f".{manifest_path.name}.",
            suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, manifest_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    report["manifest_path"] = str(manifest_path)
    return report
