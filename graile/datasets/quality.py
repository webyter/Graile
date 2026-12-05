"""Validation for instruction and teacher-generated JSONL datasets."""

from __future__ import annotations

import json
import ast
import os
import re
import tempfile
import unicodedata
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

from graile.datasets.dedupe import MinHashDeduplicator

_NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)"
_PERCENTAGE = re.compile(
    rf"^\s*(?:(?:what\s+is|calculate|compute|evaluate)\s+)?"
    rf"({_NUMBER})\s*(?:percent|%)\s+of\s+({_NUMBER})\s*\??\s*$",
    re.IGNORECASE,
)
_ARITHMETIC = re.compile(
    rf"^\s*(?:(?:what\s+is(?:\s+the\s+result\s+of)?|calculate|compute|evaluate)\s+)?"
    rf"({_NUMBER})\s*(plus|minus|multiplied by|times|divided by|[+*/-])\s*"
    rf"({_NUMBER})\s*\??\s*$",
    re.IGNORECASE,
)
_SUM = re.compile(
    rf"^\s*(?:(?:what\s+is\s+)?(?:the\s+)?sum\s+of\s+({_NUMBER})\s+and\s+({_NUMBER}))\s*\??\s*$",
    re.IGNORECASE,
)
_ANSWER_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:\s*/\s*-?\d+(?:\.\d+)?)?")
_WEAK_CREDENTIAL = re.compile(
    r"(?i)\b(?:p@ssw0rd!?|password123!?|123456(?:78)?|qwerty123)\b"
)
_PYTHON_BLOCK = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_INCOMPLETE_ENDING = re.compile(
    r"\b(?:a|an|and|are|as|at|be|because|been|being|but|by|can|could|did|do|does|"
    r"for|from|had|has|have|if|in|into|is|like|may|might|must|nor|of|on|or|"
    r"our|so|such|than|that|the|their|then|there|these|this|those|through|to|"
    r"was|were|when|where|which|while|who|with|would|yet|else|elif|try|except)\s*$",
    re.IGNORECASE,
)
_OPERATORS = {
    "+": lambda left, right: left + right,
    "plus": lambda left, right: left + right,
    "-": lambda left, right: left - right,
    "minus": lambda left, right: left - right,
    "*": lambda left, right: left * right,
    "times": lambda left, right: left * right,
    "multiplied by": lambda left, right: left * right,
    "/": lambda left, right: left / right,
    "divided by": lambda left, right: left / right,
}


def _fraction(value: str) -> Fraction:
    return Fraction(Decimal(value.strip()))


def _arithmetic_result(question: str) -> Fraction | None:
    percentage = _PERCENTAGE.fullmatch(question)
    if percentage is not None:
        percent, value = percentage.groups()
        return _fraction(percent) * _fraction(value) / 100
    match = _ARITHMETIC.fullmatch(question)
    if match is None:
        sum_match = _SUM.fullmatch(question)
        if sum_match is None:
            return None
        left, right = sum_match.groups()
        return _fraction(left) + _fraction(right)
    left, operator, right = match.groups()
    try:
        return _OPERATORS[operator.casefold()](_fraction(left), _fraction(right))
    except ZeroDivisionError:
        return None


def _answer_result(answer: str) -> Fraction | None:
    candidate = answer.rsplit("=", 1)[-1] if "=" in answer else answer
    number_matches = list(_ANSWER_NUMBER.finditer(candidate))
    if not number_matches:
        return None
    if "=" not in answer:
        markers = list(
            re.finditer(r"\b(?:is|are|equals?|costs?|comes to|answer is|result is)\b", candidate, re.I)
        )
        for marker in reversed(markers):
            after_marker = [
                match for match in number_matches if match.start() >= marker.end()
            ]
            if after_marker:
                number_matches = after_marker
                break
    value = number_matches[-1].group(0).replace(" ", "")
    if "/" in value:
        numerator, denominator = value.split("/", 1)
        try:
            return _fraction(numerator) / _fraction(denominator)
        except ZeroDivisionError:
            return None
    return _fraction(value)


def _normalise(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _messages(record: dict[str, Any]) -> tuple[str, str] | None:
    messages = record.get("messages")
    if messages is None and "prompt" in record and "response" in record:
        messages = [
            {"role": "user", "content": record["prompt"]},
            {"role": "assistant", "content": record["response"]},
        ]
    if not isinstance(messages, list):
        return None
    users: list[str] = []
    assistants: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            return None
        role, content = message.get("role"), message.get("content")
        if role not in ("system", "user", "assistant"):
            return None
        if not isinstance(content, str):
            return None
        if role == "user":
            users.append(content.strip())
        elif role == "assistant":
            assistants.append(content.strip())
    question = "\n".join(text for text in users if text)
    answer = "\n".join(text for text in assistants if text)
    if not question or not answer:
        return None
    return question, answer


def validate_instruction_jsonl(
    path: str | Path,
    *,
    near_duplicate_threshold: float = 0.95,
    max_answer_chars: int = 12_000,
    clean_output: str | Path | None = None,
) -> dict[str, Any]:
    """Validate example structure, repetition, duplicates, and simple arithmetic.

    Provenance gaps are reported as warnings rather than invalidating legacy
    datasets. Arithmetic checking is intentionally limited to explicit
    two-operand expressions. Fenced Python is syntax-checked only; code is
    never executed here.
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(target)
    deduplicator = MinHashDeduplicator(threshold=near_duplicate_threshold)
    issues: list[dict[str, Any]] = []
    categories: Counter[str] = Counter()
    difficulties: Counter[str] = Counter()
    accepted_lines: list[str] = []
    rows = accepted = arithmetic_checked = python_syntax_checked = provenance_missing = 0

    def reject(line_number: int, code: str) -> None:
        issues.append({"line": line_number, "code": code})

    with target.open("r", encoding="utf-8", errors="replace") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            rows += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                reject(line_number, "invalid_json")
                continue
            if not isinstance(record, dict):
                reject(line_number, "record_not_object")
                continue
            example = _messages(record)
            if example is None:
                reject(line_number, "invalid_messages")
                continue
            question, answer = example
            row_issues = 0
            if len(answer) > max_answer_chars:
                reject(line_number, "answer_too_long")
                row_issues += 1
            if (
                re.search(r"(?:[=+*/×÷,;:]\s*)$", answer)
                or answer.count("```") % 2 != 0
                or _INCOMPLETE_ENDING.search(answer)
            ):
                reject(line_number, "truncated_answer")
                row_issues += 1
            if _WEAK_CREDENTIAL.search(answer):
                reject(line_number, "weak_credential_example")
                row_issues += 1
            if any(unicodedata.category(char) == "Cc" and char not in "\n\t\r" for char in question + answer):
                reject(line_number, "control_character")
                row_issues += 1
            words = re.findall(r"\w+", answer.casefold())
            if len(words) >= 12 and len(set(words)) / len(words) < 0.3:
                reject(line_number, "repetitive_answer")
                row_issues += 1

            duplicate, similarity, _ = deduplicator.add(
                f"{_normalise(question)}\n{_normalise(answer)}",
                label=str(line_number),
            )
            if duplicate:
                code = "duplicate" if similarity >= 1.0 else "near_duplicate"
                reject(line_number, code)
                row_issues += 1

            expected = _arithmetic_result(question)
            if expected is not None:
                arithmetic_checked += 1
                category_name = str(record.get("category") or "").casefold()
                if category_name and category_name not in (
                    "math",
                    "mathematics",
                    "arithmetic",
                ):
                    reject(line_number, "category_mismatch")
                    row_issues += 1
                observed = _answer_result(answer)
                if observed is None:
                    reject(line_number, "arithmetic_answer_missing")
                    row_issues += 1
                elif observed != expected and abs(float(observed - expected)) > max(
                    1e-9, abs(float(expected)) * 1e-6
                ):
                    reject(line_number, "arithmetic_answer_mismatch")
                    row_issues += 1

            if (
                len(answer) <= max_answer_chars
                and isinstance(record.get("category"), str)
                and record["category"].casefold() in ("code", "programming", "python")
            ):
                code_blocks = _PYTHON_BLOCK.findall(answer)
                for code in code_blocks:
                    python_syntax_checked += 1
                    try:
                        ast.parse(code)
                    except SyntaxError:
                        reject(line_number, "invalid_python_syntax")
                        row_issues += 1

            if not record.get("source") or not record.get("license"):
                provenance_missing += 1
            category = record.get("category")
            difficulty = record.get("difficulty")
            if isinstance(category, str) and category.strip():
                categories[category.strip()] += 1
            if isinstance(difficulty, str) and difficulty.strip():
                difficulties[difficulty.strip()] += 1
            if row_issues == 0:
                accepted += 1
                accepted_lines.append(line if line.endswith("\n") else f"{line}\n")

    cleaned_path: str | None = None
    if clean_output is not None:
        destination = Path(clean_output)
        if destination.resolve() == target.resolve():
            raise ValueError("clean output must not overwrite the source dataset")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as output:
                temporary = Path(output.name)
                output.writelines(accepted_lines)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, destination)
            cleaned_path = str(destination)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    issue_counts = Counter(issue["code"] for issue in issues)
    return {
        "path": str(target),
        "rows": rows,
        "accepted": accepted,
        "rejected": rows - accepted,
        "arithmetic_checked": arithmetic_checked,
        "python_syntax_checked": python_syntax_checked,
        "provenance_missing": provenance_missing,
        "cleaned_path": cleaned_path,
        "category_distribution": dict(sorted(categories.items())),
        "difficulty_distribution": dict(sorted(difficulties.items())),
        "issue_counts": dict(sorted(issue_counts.items())),
        "issues": issues[:100],
        "issues_truncated": max(0, len(issues) - 100),
    }
