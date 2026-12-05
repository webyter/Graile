"""Intelligence history: compact records, append, read, and change."""

from __future__ import annotations

from graile.evaluation.history import append_history, change, read_history, summarise


def test_summarise_counts_every_set():
    record = summarise(
        [
            {"set": "chat", "correct": 3, "tasks": 5},
            {"set": "arithmetic", "correct": 1, "tasks": 4},
        ],
        checkpoint="checkpoints/demo/final.pt",
        run="demo",
    )
    assert record["overall"] == {"correct": 4, "tasks": 9, "accuracy": 4 / 9}
    assert record["sets"]["chat"]["accuracy"] == 0.6
    assert record["checkpoint"] == "checkpoints/demo/final.pt"
    assert record["run"] == "demo"


def test_append_and_read_round_trip(tmp_path):
    path = tmp_path / "history.jsonl"
    first = summarise([{"set": "chat", "correct": 1, "tasks": 2}])
    second = summarise([{"set": "chat", "correct": 2, "tasks": 2}])
    append_history(first, path)
    append_history(second, path)
    records = read_history(path)
    assert [item["overall"]["correct"] for item in records] == [1, 2]
    assert change(records) == 0.5


def test_read_history_ignores_a_torn_line(tmp_path):
    path = tmp_path / "history.jsonl"
    append_history(summarise([{"set": "chat", "correct": 1, "tasks": 1}]), path)
    with path.open("a", encoding="utf-8") as stream:
        stream.write('{"incomplete":')
    records = read_history(path)
    assert len(records) == 1


def test_change_needs_two_records():
    assert change([]) is None
    assert change([summarise([{"set": "chat", "correct": 1, "tasks": 1}])]) is None
