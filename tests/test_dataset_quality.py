import json

from graile.datasets.quality import validate_instruction_jsonl


def _write_rows(path, rows):
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def test_instruction_quality_checks_arithmetic_and_provenance(tmp_path):
    path = _write_rows(
        tmp_path / "teacher.jsonl",
        [
            {
                "source": "qwen",
                "license": "teacher-output",
                "category": "math",
                "difficulty": "beginner",
                "messages": [
                    {"role": "user", "content": "What is 2 + 3?"},
                    {"role": "assistant", "content": "2 + 3 = 5."},
                ],
            }
        ],
    )

    report = validate_instruction_jsonl(path)

    assert report["accepted"] == 1
    assert report["arithmetic_checked"] == 1
    assert report["provenance_missing"] == 0
    assert report["category_distribution"] == {"math": 1}


def test_instruction_quality_checks_natural_language_and_percent_answers(tmp_path):
    rows = [
        {
            "messages": [
                {"role": "user", "content": "What is 9 times 8?"},
                {"role": "assistant", "content": "9 times 8 is 72."},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "What is 15 percent of 200?"},
                {"role": "assistant", "content": "15 percent of 200 is 30."},
            ]
        },
    ]
    path = _write_rows(tmp_path / "natural-math.jsonl", rows)

    report = validate_instruction_jsonl(path)

    assert report["accepted"] == 2
    assert report["arithmetic_checked"] == 2


def test_instruction_quality_rejects_bad_math_and_duplicate_rows(tmp_path):
    good = {
        "messages": [
            {"role": "user", "content": "What is 2 + 3?"},
            {"role": "assistant", "content": "2 + 3 = 5."},
        ]
    }
    bad = {
        "messages": [
            {"role": "user", "content": "What is 7 times 6?"},
            {"role": "assistant", "content": "7 times 6 = 40."},
        ]
    }
    path = _write_rows(tmp_path / "bad.jsonl", [good, bad, good])

    clean = tmp_path / "clean.jsonl"
    report = validate_instruction_jsonl(path, clean_output=clean)

    assert report["accepted"] == 1
    assert report["rejected"] == 2
    assert report["issue_counts"]["arithmetic_answer_mismatch"] == 1
    assert report["issue_counts"]["duplicate"] == 1
    assert len(clean.read_text(encoding="utf-8").splitlines()) == 1


def test_instruction_quality_rejects_arithmetic_mislabelled_as_another_category(tmp_path):
    row = {
        "category": "logic",
        "messages": [
            {"role": "user", "content": "What is the result of 2 + 2?"},
            {"role": "assistant", "content": "4"},
        ],
    }
    report = validate_instruction_jsonl(_write_rows(tmp_path / "mislabelled.jsonl", [row]))

    assert report["accepted"] == 0
    assert report["arithmetic_checked"] == 1
    assert report["issue_counts"] == {"category_mismatch": 1}


def test_instruction_quality_never_overwrites_source(tmp_path):
    row = {
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello."},
        ]
    }
    path = _write_rows(tmp_path / "source.jsonl", [row])

    try:
        validate_instruction_jsonl(path, clean_output=path)
    except ValueError as exc:
        assert "must not overwrite" in str(exc)
    else:
        raise AssertionError("source overwrite should be rejected")


def test_instruction_quality_rejects_invalid_json(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text('{"messages": [}\n', encoding="utf-8")

    report = validate_instruction_jsonl(path)

    assert report["rows"] == 1
    assert report["accepted"] == 0
    assert report["issue_counts"] == {"invalid_json": 1}


def test_instruction_quality_rejects_truncated_answer(tmp_path):
    path = _write_rows(
        tmp_path / "truncated.jsonl",
        [
            {
                "messages": [
                    {"role": "user", "content": "What is 15 percent of 200?"},
                    {"role": "assistant", "content": "Multiply 200 by 0.15: 200 ×"},
                ]
            }
        ],
    )

    report = validate_instruction_jsonl(path)

    assert report["accepted"] == 0
    assert report["issue_counts"]["truncated_answer"] == 1
    assert report["issue_counts"]["arithmetic_answer_mismatch"] == 1


def test_instruction_quality_rejects_weak_password_examples(tmp_path):
    path = _write_rows(
        tmp_path / "weak-password.jsonl",
        [
            {
                "messages": [
                    {"role": "user", "content": "Give an example strong password."},
                    {"role": "assistant", "content": "Try P@ssw0rd!"},
                ]
            }
        ],
    )

    report = validate_instruction_jsonl(path)

    assert report["accepted"] == 0
    assert report["issue_counts"]["weak_credential_example"] == 1


def test_programming_quality_syntax_checks_fenced_python_without_executing(tmp_path):
    rows = [
        {
            "category": "programming",
            "messages": [
                {"role": "user", "content": "Show a Python function."},
                {
                    "role": "assistant",
                    "content": "```python\n"
                    "def add(a, b):\n    return a + b\n```\n"
                    "This function returns the sum.",
                },
            ],
        },
        {
            "category": "programming",
            "messages": [
                {"role": "user", "content": "Fix this Python function."},
                {
                    "role": "assistant",
                    "content": "```python\ndef add(a, b)\n    return a + b\n```",
                },
            ],
        },
    ]
    report = validate_instruction_jsonl(_write_rows(tmp_path / "python.jsonl", rows))

    assert report["python_syntax_checked"] == 2
    assert report["accepted"] == 1
    assert report["issue_counts"] == {"invalid_python_syntax": 1}


def test_programming_explanation_without_code_is_valid(tmp_path):
    row = {
        "category": "programming",
        "messages": [
            {"role": "user", "content": "Explain a Python function."},
            {"role": "assistant", "content": "A function is a reusable block of code."},
        ],
    }
    report = validate_instruction_jsonl(_write_rows(tmp_path / "no-code.jsonl", [row]))

    assert report["accepted"] == 1
    assert report["issue_counts"] == {}


def test_quality_rejects_truncated_prose_and_unclosed_code_fences(tmp_path):
    rows = [
        {
            "messages": [
                {"role": "user", "content": "What is climate?"},
                {"role": "assistant", "content": "Climate describes long-term weather, but"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Explain a process."},
                {"role": "assistant", "content": "The process works by using the"},
            ]
        },
        {
            "category": "programming",
            "messages": [
                {"role": "user", "content": "Show a Python function."},
                {"role": "assistant", "content": "```python\ndef add(a, b):\n    return a + b"},
            ],
        },
    ]

    report = validate_instruction_jsonl(_write_rows(tmp_path / "truncated.jsonl", rows))

    assert report["accepted"] == 0
    assert report["issue_counts"] == {"truncated_answer": 3}
