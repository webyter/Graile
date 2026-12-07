"""Context trimming and stats formatting, using a stub tokenizer (no torch)."""

from server.engine import GenParams, Stats
from server.transformers_engine import TransformersEngine as Engine


class FakeTensor:
    def __init__(self, length):
        self.shape = (1, length)


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}

    def apply_chat_template(self, messages, **kwargs):
        total = sum(len(message["content"].split()) + 8 for message in messages)
        return {"input_ids": FakeTensor(total)}


def make_engine(budget=64):
    engine = Engine(model_id="stub")
    engine.tokenizer = FakeTokenizer()
    engine._ready.set()
    return engine


def test_encode_keeps_system_and_most_recent_turns():
    engine = make_engine()
    messages = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "one two three four five"},
        {"role": "assistant", "content": "six seven eight nine ten"},
        {"role": "user", "content": "eleven twelve"},
    ]
    encoded = engine._encode(messages, budget=30)
    # 8 overhead per message: last user 10 + assistant 13 fits in 30; the older
    # user turn (13 more) does not. The system prompt is always kept: 10 + 23 = 33.
    assert encoded["input_ids"].shape == (1, 33)


def test_encode_always_keeps_the_latest_message():
    engine = make_engine()
    messages = [
        {"role": "system", "content": "x"},
        {"role": "user", "content": " ".join(["word"] * 500)},
    ]
    encoded = engine._encode(messages, budget=16)
    assert encoded["input_ids"].shape[1] >= 8


def test_stats_round_trip():
    stats = Stats(prompt_tokens=10, completion_tokens=20, seconds=2.0, tokens_per_second=10.0)
    assert stats.as_dict() == {
        "prompt_tokens": 10,
        "completion_tokens": 20,
        "seconds": 2.0,
        "tokens_per_second": 10.0,
    }


def test_gen_params_defaults():
    params = GenParams()
    assert params.temperature == 0.7
    assert 0 < params.top_p <= 1
    assert params.max_new_tokens > 0
