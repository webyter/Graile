import asyncio
import pytest

from server.agent import stream_agent
from server.engine import GenParams
from server.main import source_block
from server.models import thinking_supported
from server.tools import route_tool


class ScriptedEngine:
    """Yields a tool call, then a final answer on the follow-up turn."""

    def __init__(self):
        self.calls = []

    async def stream_chat(self, messages, params, cancel=None, tools=None):
        self.calls.append({"messages": messages, "params": params, "tools": tools})
        if len(self.calls) == 1:
            yield "tool_call", {
                "id": "call_1",
                "name": "calculate",
                "arguments": '{"expression": "17*23"}',
            }
        else:
            yield "delta", {"text": "391"}
        yield "done", {
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "seconds": 0.1,
            "tokens_per_second": 100.0,
            "cancelled": False,
        }


def run_agent(engine, messages, params):
    async def collect():
        return [event async for event in stream_agent(engine, messages, params)]

    return asyncio.run(collect())


def test_tool_turn_then_final_answer_without_tools():
    engine = ScriptedEngine()
    messages = [{"role": "user", "content": "Work out my invoice total with the calculate tool."}]
    events = run_agent(engine, messages, GenParams(max_new_tokens=512, temperature=0.7))

    assert [kind for kind, _ in events] == ["tool_call", "tool_result", "delta", "done"]
    assert events[1][1]["result"] == {"result": 391}
    assert events[2][1]["text"] == "391"

    first, second = engine.calls
    assert first["tools"] is not None
    assert first["params"].temperature == 0.0
    assert first["params"].max_new_tokens == 512
    assert second["tools"] is None
    assert second["params"].temperature == 0.7
    assert second["params"].max_new_tokens == 512


def test_tool_call_is_added_to_history():
    engine = ScriptedEngine()
    messages = [{"role": "user", "content": "Work out my invoice total with the calculate tool."}]
    run_agent(engine, messages, GenParams())

    assistant = next(message for message in messages if message["role"] == "assistant")
    tool = next(message for message in messages if message["role"] == "tool")
    assert assistant["tool_calls"][0]["function"]["name"] == "calculate"
    assert tool["tool_call_id"] == "call_1"
    assert tool["content"] == '{"result": 391}'


class FinalOnlyEngine:
    """Answers without tools; used when the router has already run one."""

    def __init__(self):
        self.calls = []

    async def stream_chat(self, messages, params, cancel=None, tools=None):
        self.calls.append(tools)
        yield "delta", {"text": "144"}
        yield "done", {
            "prompt_tokens": 30,
            "completion_tokens": 1,
            "seconds": 0.1,
            "tokens_per_second": 10.0,
            "cancelled": False,
        }


def test_explicit_calculate_request_runs_tool_without_a_model_turn():
    engine = FinalOnlyEngine()
    messages = [{"role": "user", "content": "What is 12*12? Use the calculate tool."}]
    events = run_agent(engine, messages, GenParams())

    assert [kind for kind, _ in events] == ["tool_call", "tool_result", "delta", "done"]
    assert events[1][1]["result"] == {"result": 144}
    assert engine.calls == [None]


def test_route_tool_extracts_expressions_and_time_requests():
    routed = route_tool("What is (17 * 23) / 4? Use the calculate tool.")
    assert routed == {"name": "calculate", "arguments": '{"expression": "(17 * 23) / 4"}'}
    assert route_tool("What is 17*23?")["name"] == "calculate"
    assert route_tool("17*23")["name"] == "calculate"
    assert route_tool("What is 15% of 80? calculate") is None
    assert route_tool("What time is it?") == {"name": "current_time", "arguments": "{}"}
    assert route_tool("search the web for python") is None
    assert route_tool("search the web for python", allow_web=True)["name"] == "web_search"


def test_percentage_question_uses_arithmetic_not_modulo():
    import json
    for query, expression in (
        ("What is 12.5% of 368? Reply with the number only.", "(12.5 * 368) / 100"),
        ("Calculate 7.25 percent of 640.", "(7.25 * 640) / 100"),
    ):
        result = route_tool(query)
        assert result["name"] == "calculate"
        assert json.loads(result["arguments"]) == {"expression": expression}
    assert route_tool("17 % 5")["name"] == "calculate"
    assert route_tool("What is 15% of 80? calculate") is None


def test_calculate_honors_explicit_number_only_without_model():
    class ModelMustNotReformat:
        async def stream_chat(self, *args, **kwargs):
            raise AssertionError("Number-only arithmetic should not be sent to the model")
            yield

    results = (
        ("What is 12.5% of 368? Reply with the number only.", "46"),
        ("What is (83 - 17) * 14 / 7? Reply with the number only.", "132"),
    )
    for query, result in results:
        events = run_agent(ModelMustNotReformat(), [{"role": "user", "content": query}], GenParams())
        assert [kind for kind, _ in events] == ["tool_call", "tool_result", "delta", "done"]
        assert events[2][1]["text"] == result


def test_clock_routes_only_questions_about_now():
    for prompt in ("Today's date?", "What date is it today?", "What is the current time?",
                   "Please tell me the local time.", "Current time in UTC?"):
        assert route_tool(prompt)["name"] == "current_time"
    for prompt in ("On what date did NASA's Artemis II splash down?",
                   "At what time did the match begin?", "What time will the train depart?",
                   "What date should I put on my application?"):
        assert route_tool(prompt) is None


def test_thinking_capability_follows_the_active_model():
    class Engine:
        model_id = "qwen3-4b-instruct"

    assert thinking_supported(Engine()) is False
    Engine.model_id = "qwen3-4b"
    assert thinking_supported(Engine()) is True
    Engine.model_id = "custom/model"
    assert thinking_supported(Engine()) is True


def test_source_block_accepts_retrieval_text():
    block = source_block(
        [{"document": "notes.md", "text": "The codename is hazelnut.", "score": 0.9}]
    )
    assert "notes.md" in block
    assert "The codename is hazelnut." in block


def test_cancelled_tool_model_does_not_start_another_turn():
    class CancelledEngine:
        calls = 0

        async def stream_chat(self, messages, params, cancel=None, tools=None):
            self.calls += 1
            yield "done", {"completion_tokens": 2, "cancelled": True}

    engine = CancelledEngine()
    events = run_agent(engine, [{"role": "user", "content": "Say hello"}], GenParams())
    assert engine.calls == 1
    assert len(events) == 1
    assert events[0][1]["cancelled"] is True
    assert events[0][1]["completion_tokens"] == 2


def test_closing_tool_stream_finalizes_model_in_same_task():
    from contextlib import aclosing

    class CloseTrackedEngine:
        closed = False

        async def stream_chat(self, messages, params, cancel=None, tools=None):
            try:
                yield "delta", {"text": "first"}
            finally:
                self.closed = True

    engine = CloseTrackedEngine()

    async def run():
        messages = [{"role": "user", "content": "Say hello"}]
        async with aclosing(stream_agent(engine, messages, GenParams())) as stream:
            assert await anext(stream) == ("delta", {"text": "first"})
        assert engine.closed

    asyncio.run(run())


def test_bounded_logic_solver_looks_for_counterexamples():
    from server.logic import check_entailment

    def answer(premises, conclusion):
        return check_entailment(f"{premises} Does it follow that {conclusion}? Answer yes or no only.")

    assert answer("All ravens are birds. Some birds cannot fly.", "some ravens cannot fly") is False
    assert answer("All lemons are fruit. No fruit are metals.", "no lemons are metals") is True
    assert answer("All lemons are fruit. No fruit are metals.", "some lemons are fruit") is False
    assert answer("Some wugs are daxes. All daxes are glips.", "some wugs are glips") is True
    assert answer("Some bats can fly. All bats are mammals.", "some mammals cannot fly") is False
    assert answer("No wugs are daxes. Some wugs are daxes.", "some wugs are glips") is None
    assert answer("Some birds fly or swim.", "some birds can fly") is None


def test_bounded_logic_yes_no_answer_does_not_let_model_guess():
    class ModelMustNotGuess:
        async def stream_chat(self, *args, **kwargs):
            raise AssertionError("The well-formed yes/no question is deterministic")
            yield

    events = run_agent(ModelMustNotGuess(), [{"role": "user", "content":
        "All ravens are birds. Some birds cannot fly. Does it follow that some ravens cannot fly? "
        "Answer yes or no only."}], GenParams())
    assert events[-2] == ("delta", {"text": "No"})
    assert events[-1][0] == "done"


def test_json_only_removes_a_valid_outer_fence_but_not_ordinary_code():
    class FencedModel:
        async def stream_chat(self, *args, **kwargs):
            for piece in ['```json\n', '{"items":[1],"count":1}', '\n```']:
                yield "delta", {"text": piece}
            yield "done", {"finish_reason": "stop"}

    for query, correct in (
        ("Output only a JSON object with items and count.", '{"items":[1],"count":1}'),
        ("Show an example JSON code block.", '```json\n{"items":[1],"count":1}\n```'),
    ):
        events = run_agent(FencedModel(), [{"role": "user", "content": query}], GenParams())
        assert "".join(data["text"] for kind, data in events if kind == "delta") == correct


def test_incomplete_or_invalid_fenced_json_stays_visible():
    class BrokenModel:
        def __init__(self, text, finish):
            self.text, self.finish = text, finish

        async def stream_chat(self, *args, **kwargs):
            yield "delta", {"text": self.text}
            yield "done", {"finish_reason": self.finish}

    for text, finish in (('```json\n{"x":NaN}\n```', 'stop'),
                         ('```json\n{"x":1,"x":2}\n```', 'stop'),
                         ('```json\n{"x":1}\n```', 'length')):
        events = run_agent(BrokenModel(text, finish),
                           [{"role": "user", "content": "Return only a JSON object."}], GenParams())
        assert "".join(data["text"] for kind, data in events if kind == "delta") == text


def test_local_calendar_handles_leap_days_and_does_not_assume_business_days():
    from server.tools import date_offset_answer

    for prompt, expected in (
        ("What date is 17 days after February 19, 2028? Reply in YYYY-MM-DD only.", "2028-03-07"),
        ("What date is 1 day before 2024-03-01? Answer in YYYY-MM-DD only.", "2024-02-29"),
        ("What date is 1 day before 2025-03-01? Answer in YYYY-MM-DD only.", "2025-02-28"),
        ("What date is 2 business days after 2024-03-01? Reply in YYYY-MM-DD only.", None),
        ("What date is 2 days after 2025-02-29? Reply in YYYY-MM-DD only.", None),
    ):
        assert date_offset_answer(prompt) == expected


@pytest.mark.parametrize("values, expected", [
    ("NULL, 0, 0, and an empty string", "4, 3, 2"),
    ("4, 4.0, '4', and NULL", "4, 3, 2"),
    ("NULL, NULL, NULL, NULL", "4, 0, 0"),
    ("'long  gap', 'long gap', '', null", "4, 3, 3"),
])
def test_literal_sql_count_variants_handle_null_types_and_order(values, expected):
    from server.structured import sql_count_answer

    prompt = (f"A SQLite table has four values in sample: {values}. What are COUNT(*), "
              "COUNT(sample), and COUNT(DISTINCT sample) in that order? "
              "Reply with three numbers separated by commas.")
    assert sql_count_answer(prompt) == expected
    assert sql_count_answer(prompt.replace("COUNT(sample)", "COUNT(other)")) is None
    assert sql_count_answer(prompt.replace("four values", "five values")) is None
    assert sql_count_answer(prompt.replace("count", "SUM").replace("COUNT", "SUM")) is None


def test_chat_time_shift_uses_user_details_and_handles_ambiguity():
    from server.structured import meeting_time_answer

    def messages(previous, prompt):
        return [{"role": "user", "content": previous},
                {"role": "assistant", "content": "Did you mean 06:59?"},
                {"role": "user", "content": prompt}]

    prompt = "Move it 35 minutes later and keep the code unchanged. Reply as YYYY-MM-DD HH:MM UTC, CODE only."
    assert meeting_time_answer(messages(
        "The design review starts on 2028-02-29 at 23:40 UTC and its code is R7.", prompt
    )) == "2028-03-01 00:15 UTC, R7"
    assert meeting_time_answer(messages(
        "The first review is at 08:30 and the second at 14:20. The code is R7.", prompt
    )) == "Which meeting time and code should I use?"
    assert meeting_time_answer(messages("The review has no set time. Its code is R7.", prompt)) is None
    assert meeting_time_answer(messages(
        "The report is dated 2028-02-29. The review starts at 23:40 UTC and code is R7.", prompt
    )) is None


def test_numeric_followups_use_the_offline_helpers_without_sampled_answers():
    class ModelMustNotGuess:
        async def stream_chat(self, *args, **kwargs):
            raise AssertionError("The supported query has an exact local answer")
            yield

    turns = [
        {"role": "user", "content": "Our fictional briefing starts at 17:55 and code is Q42."},
        {"role": "assistant", "content": "Understood."},
        {"role": "user", "content": "Move it 90 minutes earlier. Reply as HH:MM, CODE only."},
    ]
    events = run_agent(ModelMustNotGuess(), turns, GenParams())
    assert events[-2] == ("delta", {"text": "16:25, Q42"})
    assert events[-1][0] == "done"
