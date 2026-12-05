import json
from types import SimpleNamespace

import pytest

from graile.teacher.dataset import _parse_response, generate_instruction_dataset


class FakeTeacher:
    def __init__(self):
        self.calls = []

    def generate(self, prompt, *, system=""):
        self.calls.append((prompt, system))
        number = len(self.calls)
        return json.dumps(
            {
                "question": f"What is a useful fact number {number}?",
                "answer": f"This is a clear, distinct answer for fact number {number}.",
            }
        )


def test_parse_response_accepts_fenced_json():
    question, answer = _parse_response(
        '```json\n{"question": "What is 2 + 2?", "answer": "4"}\n```'
    )
    assert (question, answer) == ("What is 2 + 2?", "4")


def test_parse_response_accepts_json_wrapped_in_prose():
    question, answer = _parse_response(
        'Here is the example:\n{"question": "Say hi.", "answer": "Hi!"}\nHope that helps.'
    )
    assert (question, answer) == ("Say hi.", "Hi!")


def test_parse_response_accepts_q_a_fallback():
    question, answer = _parse_response(
        'Q: "What is your name?"\nA: I am a local language model.'
    )
    assert (question, answer) == ("What is your name?", "I am a local language model.")


def test_parse_response_rejects_unstructured_text():
    with pytest.raises(ValueError, match="JSON object or a Q:/A: pair"):
        _parse_response("I cannot help with that.")


def test_generation_checkpoints_resumes_and_validates(tmp_path):
    teacher = FakeTeacher()
    output = tmp_path / "generated.jsonl"

    first = generate_instruction_dataset(
        teacher, output, count=2, categories=("language", "logic")
    )
    assert first["accepted"] == 2
    assert first["generated_this_run"] == 2
    assert len(teacher.calls) == 2

    second = generate_instruction_dataset(
        teacher, output, count=3, categories=("language", "logic")
    )
    assert second["accepted"] == 3
    assert second["generated_this_run"] == 1
    assert len(teacher.calls) == 3
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [record["category"] for record in records] == ["language", "logic", "language"]
    assert all(record["license"] == "teacher-output" for record in records)
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["statistics"]["accepted"] == 3
    assert manifest["sha256"] == second["sha256"]


class RepeatingTeacher:
    """Returns a duplicate once, then a fresh example, to exercise retries."""

    def __init__(self):
        self.calls = 0

    def generate(self, prompt, *, system=""):
        self.calls += 1
        if self.calls <= 2:
            return json.dumps({"question": "Name a primary colour.", "answer": "Red."})
        return json.dumps(
            {
                "question": f"Name colour number {self.calls}.",
                "answer": "Blue.",
            }
        )


def test_generation_retries_duplicates_instead_of_aborting(tmp_path):
    teacher = RepeatingTeacher()
    report = generate_instruction_dataset(
        teacher, tmp_path / "retry.jsonl", count=2, categories=("language",)
    )
    assert report["accepted"] == 2
    assert report["duplicate_rejections"] >= 1
    assert teacher.calls >= 3


def test_generation_refuses_resume_with_different_category_schedule(tmp_path):
    teacher = FakeTeacher()
    output = tmp_path / "generated.jsonl"
    generate_instruction_dataset(teacher, output, count=1, categories=("language",))

    with pytest.raises(ValueError, match="different categories"):
        generate_instruction_dataset(teacher, output, count=2, categories=("logic",))


def test_generation_does_not_overwrite_unrelated_existing_output(tmp_path):
    output = tmp_path / "existing.jsonl"
    output.write_text("keep this data\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="output already exists"):
        generate_instruction_dataset(FakeTeacher(), output, count=1)
    assert output.read_text(encoding="utf-8") == "keep this data\n"


def test_generation_checkpoint_cannot_mix_teacher_models(tmp_path):
    teacher = FakeTeacher()
    teacher.config = SimpleNamespace(
        backend="transformers", model_id="teacher-a", revision="rev-a"
    )
    output = tmp_path / "teacher.jsonl"
    generate_instruction_dataset(teacher, output, count=1, categories=("logic",))

    teacher.config = SimpleNamespace(
        backend="transformers", model_id="teacher-b", revision="rev-b"
    )
    with pytest.raises(ValueError, match="teacher configuration"):
        generate_instruction_dataset(teacher, output, count=2, categories=("logic",))


def test_resume_discards_checkpoint_rows_that_fail_quality_validation(tmp_path):
    teacher = FakeTeacher()
    output = tmp_path / "resume.jsonl"
    partial = output.with_suffix(output.suffix + ".partial")
    metadata = partial.with_suffix(partial.suffix + ".json")
    metadata.write_text(
        json.dumps(
            {
                "categories": ["language"],
                "teacher_backend": None,
                "teacher_model_id": None,
                "teacher_revision": None,
            }
        ),
        encoding="utf-8",
    )
    partial.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "What is the result of 2 + 2?"},
                    {"role": "assistant", "content": "4"},
                ],
                "category": "language",
                "difficulty": "beginner",
                "source": "teacher-generated",
                "license": "teacher-output",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    report = generate_instruction_dataset(
        teacher, output, count=1, categories=("language",)
    )

    assert report["resumed_rejected"] == 1
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["messages"][0]["content"] != "What is the result of 2 + 2?"


def test_generation_retries_an_arithmetic_answer_that_fails_verification(tmp_path):
    class ArithmeticTeacher:
        def __init__(self):
            self.calls = 0

        def generate(self, prompt, *, system=""):
            self.calls += 1
            answer = "5" if self.calls == 1 else "4"
            return json.dumps({"question": "What is 2 + 2?", "answer": answer})

    teacher = ArithmeticTeacher()
    report = generate_instruction_dataset(
        teacher,
        tmp_path / "math.jsonl",
        count=1,
        categories=("mathematics",),
    )
    assert report["accepted"] == 1
    assert report["rejected"] == 0
    assert report["teacher_attempts"] == 2


def test_generation_retries_malformed_structured_output(tmp_path):
    class MalformedOnceTeacher:
        def __init__(self):
            self.calls = 0

        def generate(self, prompt, *, system=""):
            self.calls += 1
            if self.calls == 1:
                return "I forgot to return JSON."
            return json.dumps(
                {
                    "question": "What is a concise definition of a noun?",
                    "answer": "A noun names a person, place, thing, or idea.",
                }
            )

    teacher = MalformedOnceTeacher()
    report = generate_instruction_dataset(
        teacher, tmp_path / "malformed.jsonl", count=1, categories=("language",)
    )
    assert report["accepted"] == 1
    assert report["teacher_attempts"] == 2
    assert report["parse_rejections"] == 1
