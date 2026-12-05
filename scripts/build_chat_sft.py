#!/usr/bin/env python3
"""Build a balanced instruction set for chat, arithmetic and code.

The old SFT set was 77k arithmetic drills with one greeting, so the model
answered "hi" with a number. This builder caps arithmetic, keeps the teacher
conversation data, and adds a small curated greeting set so the most common
opening turns are represented many times.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "datasets" / "processed"
OUTPUT = PROCESSED / "chat-sft-v1.jsonl"
MANIFEST = PROCESSED / "chat-sft-v1.manifest.json"

CATEGORY_LIMITS = {
    "mathematics": 250,
    "programming": 350,
    "instruction_following": 300,
    "general_knowledge": 250,
    "language": 180,
    "logic": 150,
}

# Greetings are the behaviour we are fixing, so each unique chat example is
# repeated. Arithmetic previously outnumbered greetings ~77,000:1, which is
# exactly why "hi" produced a number.
CHAT_REPEATS = 4

# Keep these names aligned with the task sets and the weakness-report aliases
# in graile.training.supervised, so category weights actually apply.
CATEGORY_MAP = {
    "conversation": "chat",
    "assistant_identity": "chat",
    "instruction_following": "instruction_following",
    "language": "language",
    "general_knowledge": "general_knowledge",
    "knowledge": "general_knowledge",
    "mathematics": "mathematics",
    "programming": "programming",
    "logic": "logic",
    "reasoning": "logic",
}

# Short, varied openings. The model needs to see "hi" as a conversation turn,
# not as the start of an arithmetic question.
CURATED: list[tuple[str, str]] = [
    ("hi", "Hello! How can I help you today?"),
    ("Hi!", "Hi there! What would you like to do?"),
    ("hello", "Hello! What can I help you with?"),
    ("Hello!", "Hi! How can I assist you today?"),
    ("hey", "Hey! What do you need?"),
    ("hey there", "Hey there! How can I help?"),
    ("hi there", "Hello! How can I help you today?"),
    ("good morning", "Good morning! What can I do for you?"),
    ("good afternoon", "Good afternoon! How can I help?"),
    ("good evening", "Good evening! What can I help you with?"),
    ("how are you?", "I'm doing well, thank you. How can I help?"),
    ("how's it going?", "It's going well. What can I help you with?"),
    ("who are you?", "I'm Graile, a small language model running on your machine."),
    ("what are you?", "I'm Graile, a local language model trained from scratch."),
    ("what is your name?", "My name is Graile. I run locally on your machine."),
    ("where do you run?", "I run locally on this machine. No hosted inference is involved."),
    ("what can you do?", "I can answer questions, help with arithmetic, write short code, and follow simple instructions."),
    ("can you help me?", "Yes. Tell me what you need and I'll do my best."),
    ("are you online?", "No. I run locally and do not need a hosted inference service."),
    ("thanks", "You're welcome!"),
    ("thank you", "You're welcome. Is there anything else I can help with?"),
    ("thanks!", "You're welcome!"),
    ("bye", "Goodbye! Come back anytime."),
    ("goodbye", "Goodbye! Have a good day."),
    ("see you", "See you! Take care."),
    ("yes", "Understood. What would you like to do next?"),
    ("no", "Alright. Let me know if you change your mind."),
    ("ok", "Great. What would you like to do?"),
    ("okay", "Great. What would you like to do?"),
    ("help", "I can help with questions, arithmetic, short code, and simple instructions. What do you need?"),
    ("what is 2 + 2?", "2 + 2 = 4."),
    ("what is 7 * 6?", "7 * 6 = 42."),
    ("what is 15 - 9?", "15 - 9 = 6."),
    ("what is 100 / 4?", "100 / 4 = 25."),
    ("write a python function called add", "def add(a, b):\n    return a + b"),
    ("say hello", "Hello!"),
    ("tell me something", "I am a small local model. I learn from the text you train me on."),
    ("tell me about yourself", "I'm Graile, a small local language model. I can answer simple questions, do basic math, and help with short instructions."),
    ("who made you?", "I was trained locally with Graile, a from-scratch model project on this machine."),
    ("are you an ai?", "Yes. I'm a small AI language model running locally on your machine."),
    ("are you chatgpt?", "No. I'm Graile, a small local model trained from scratch on this machine."),
    ("what can you help me with?", "I can help with simple questions, arithmetic, short explanations, and small code examples."),
    ("what should i ask you?", "You can ask me simple questions, ask for a short explanation, or ask me to write a small bit of code."),
    ("how can you help?", "Tell me what you need. I can try to answer questions, do basic math, or write short code."),
    ("can you write code?", "Yes, I can write small code examples. What do you need?"),
    ("can you do math?", "Yes, I can help with basic arithmetic like addition, subtraction, multiplication, and division."),
    ("what is 2+2?", "2 + 2 = 4."),
    ("what is 2 + 2", "2 + 2 = 4."),
    ("2+2", "2 + 2 = 4."),
    ("2 + 2 =", "4"),
    ("what is 1+1?", "1 + 1 = 2."),
    ("what is 3+5?", "3 + 5 = 8."),
    ("what is 10-3?", "10 - 3 = 7."),
    ("what is 9*9?", "9 * 9 = 81."),
    ("what is 12/3?", "12 / 3 = 4."),
    ("solve 15-9", "15 - 9 = 6."),
    ("solve 7*6", "7 * 6 = 42."),
    ("explain what python is", "Python is a programming language known for readable syntax. People use it for web development, data work, automation, and more."),
    ("what is python?", "Python is a popular programming language used for scripting, web apps, data analysis, and automation."),
    ("explain what python is in one sentence", "Python is a high-level programming language valued for its clear, readable syntax."),
    ("what is machine learning?", "Machine learning is a way for computers to learn patterns from data instead of being programmed with every rule."),
    ("what is a computer?", "A computer is a machine that processes information by following instructions."),
    ("what is the capital of france?", "The capital of France is Paris."),
    ("what is the capital of japan?", "The capital of Japan is Tokyo."),
    ("what color is the sky?", "The sky is usually blue during the day."),
    ("write a short poem", "Code on the screen,\nQuiet, bright, and clean.\nSmall words I say,\nHelp you on your way."),
    ("write a haiku", "Small local model\nLearning words one step at a time\nAnswers from this box"),
    ("write a short poem about coding", "Lines of code at night,\nBugs fade in morning light.\nBuild, test, run again,\nSimple tools for mind and hand."),
    ("tell me a joke", "Why did the computer get cold? It forgot to close its Windows."),
    ("make me smile", "Here's one: I tried to catch fog yesterday. Mist."),
    ("write a python function that adds two numbers", "def add(a, b):\n    return a + b"),
    ("write a python function that returns the length of a list", "def list_length(items):\n    return len(items)"),
    ("write a python loop over items that prints each one", "for item in items:\n    print(item)"),
    ("how do i reverse a list in python?", "You can reverse a list in place with `items.reverse()` or make a reversed copy with `items[::-1]`."),
    ("what is a function in python?", "A function in Python is a reusable block of code defined with `def` that can take inputs and return a result."),
    ("answer with one word. what color is a clear daytime sky?", "Blue."),
    ("answer in one word. what is the opposite of hot?", "Cold."),
    ("what is the opposite of hot?", "The opposite of hot is cold."),
    ("what is the opposite of cold?", "The opposite of cold is hot."),
    ("summarize what you are", "I'm Graile, a small local language model."),
    ("say something helpful", "If you tell me what you're trying to do, I can help break it into simple steps."),
    ("i am sad", "I'm sorry you're feeling sad. If you want, you can tell me what's going on."),
    ("i'm confused", "That's okay. Tell me what part is confusing, and I'll try to explain it simply."),
    ("thank you for your help", "You're welcome. I'm glad to help."),
    ("good job", "Thank you! Let me know if you need anything else."),
    ("what is your purpose?", "My purpose is to help you with simple questions and tasks locally on your machine."),
]


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def _pair(record: dict) -> tuple[str, str] | None:
    messages = record.get("messages")
    if not isinstance(messages, list):
        return None
    user = next(
        (str(m.get("content", "")).strip() for m in messages if isinstance(m, dict) and m.get("role") == "user"),
        "",
    )
    assistant = next(
        (str(m.get("content", "")).strip() for m in messages if isinstance(m, dict) and m.get("role") == "assistant"),
        "",
    )
    if not user or not assistant:
        return None
    return user, assistant


def _key(user: str, assistant: str) -> str:
    return " ".join((user + "\n" + assistant).casefold().split())


def _add(bucket: list[dict], seen: set[str], user: str, assistant: str, category: str, source: str) -> bool:
    key = _key(user, assistant)
    if key in seen:
        return False
    seen.add(key)
    bucket.append(
        {
            "messages": [
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
            "category": category,
            "source": source,
        }
    )
    return True


def main() -> None:
    random.seed(1337)
    seen: set[str] = set()
    records: list[dict] = []
    stats: Counter[str] = Counter()

    # Curated chat openings first: they must survive every cap.
    for user, assistant in CURATED:
        if _add(records, seen, user, assistant, "chat", "curated"):
            stats["chat"] += 1

    chat_files = [
        PROCESSED / "chat-balanced-v1.jsonl",
        # Generation writes the final file only on completion; if a run is
        # interrupted, the fsynced partial still holds usable examples.
        PROCESSED / "chat-balanced-v1.jsonl.partial",
        PROCESSED / "qwen-distill-quality-v2.jsonl",
        PROCESSED / "qwen-distill-validated.jsonl",
    ]
    for path in chat_files:
        for record in _read(path):
            pair = _pair(record)
            if pair is None:
                continue
            category = CATEGORY_MAP.get(str(record.get("category", "")).strip(), "chat")
            if _add(records, seen, pair[0], pair[1], category, str(path.name)):
                stats[category] += 1

    # Arithmetic: sample rather than let 77k drills drown the conversation data.
    arithmetic = _read(PROCESSED / "uploaded-corpus-instruct.jsonl")
    random.shuffle(arithmetic)
    kept = 0
    for record in arithmetic:
        if kept >= CATEGORY_LIMITS["mathematics"]:
            break
        pair = _pair(record)
        if pair is None:
            continue
        if _add(records, seen, pair[0], pair[1], "mathematics", "uploaded-corpus-instruct"):
            kept += 1
            stats["mathematics"] += 1

    for path in (
        PROCESSED / "qwen-math-curriculum-20261204.jsonl",
        PROCESSED / "qwen-distill-quality-v2.jsonl",
    ):
        for record in _read(path):
            pair = _pair(record)
            if pair is None:
                continue
            category = CATEGORY_MAP.get(str(record.get("category", "")).strip(), "chat")
            limit = CATEGORY_LIMITS.get(category)
            if limit is not None and stats[category] >= limit:
                continue
            if _add(records, seen, pair[0], pair[1], category, str(path.name)):
                stats[category] += 1

    # Enforce caps on non-chat categories after merging all sources.
    final: list[dict] = []
    kept_per_category: Counter[str] = Counter()
    for record in records:
        category = record["category"]
        limit = CATEGORY_LIMITS.get(category)
        if limit is not None and kept_per_category[category] >= limit:
            continue
        kept_per_category[category] += 1
        final.append(record)

    # Oversample chat by repetition. Exact repeats are acceptable here: the
    # goal is to make the greeting->greeting mapping frequent enough to beat
    # the arithmetic prior, not to claim 42 unique conversations.
    chat_rows = [record for record in final if record["category"] == "chat"]
    for _ in range(max(0, CHAT_REPEATS - 1)):
        final.extend(chat_rows)
        kept_per_category["chat"] += len(chat_rows)

    random.shuffle(final)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as stream:
        for record in final:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest = {
        "output": str(OUTPUT),
        "examples": len(final),
        "categories": dict(sorted(kept_per_category.items())),
        "sources": ["curated", "chat-balanced-v1", "qwen-distill", "uploaded-corpus-instruct"],
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
