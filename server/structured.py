"""Bounded offline helpers for questions with explicit, checkable inputs."""

from datetime import date, datetime, timedelta
from decimal import Decimal
import re


_SQL_COUNTS = re.compile(
    r"^a SQL(?:ite)? table has (?P<declared>\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten) "
    r"(?:rows|values) in (?P<column>[a-z][a-z0-9_]{0,15}): (?P<values>.+?)\. "
    r"what (?:are|do) (?P<counts>COUNT\([^)]+\)(?:,? (?:and )?COUNT\([^)]+\)){0,2})"
    r"(?: return)?(?: in that order)?\? reply with (?:one|two|three) numbers?(?: separated by commas)?\.$",
    re.I | re.ASCII,
)
_SQL_COUNT_ARGUMENT = re.compile(r"COUNT\(\s*(\*|(?:DISTINCT )?[a-z][a-z0-9_]{0,15})\s*\)", re.I | re.ASCII)
_NUMBER = re.compile(r"[+-]?\d{1,12}(?:\.\d{1,8})?", re.ASCII)
_QUOTED_VALUE = re.compile(r"""(?:"([a-z0-9 _-]{0,25})"|'([a-z0-9 _-]{0,25})')""", re.I | re.ASCII)
_COUNTS = dict(zip("one two three four five six seven eight nine ten".split(), range(1, 11)))


def sql_count_answer(prompt: str) -> str | None:
    """Count a tiny typed literal list; never run any user-supplied SQL."""
    if len(prompt) > 480:
        return None
    match = _SQL_COUNTS.fullmatch(prompt.strip())
    if not match:
        return None
    rows = re.split(r",\s*(?:and )?", match["values"], flags=re.I)
    declared = match["declared"].lower()
    if len(rows) != (_COUNTS.get(declared) if declared.isalpha() else int(declared)) or len(rows) > 30:
        return None
    non_null = []
    for item in rows:
        item = item.strip()
        if item.lower() == "null":
            continue
        if item.lower() in {"an empty string", "empty string"}:
            non_null.append("")
        elif _NUMBER.fullmatch(item):
            non_null.append(Decimal(item))
        elif quoted := _QUOTED_VALUE.fullmatch(item):
            non_null.append(next(group for group in quoted.groups() if group is not None))
        else:
            return None
    column = match["column"].lower()
    args = [m.casefold() for m in _SQL_COUNT_ARGUMENT.findall(match["counts"])]
    if len(args) != match["counts"].count("("):
        return None
    aggregates = {"*": len(rows), column: len(non_null), "distinct " + column: len(set(non_null))}
    if not all(arg in aggregates for arg in args):
        return None
    return ", ".join(str(aggregates[arg]) for arg in args)


_SHIFT = re.compile(
    r"^move it (?P<minutes>\d{1,4}) minutes? (?P<direction>later|earlier)"
    r"(?: and (?:leave|keep) (?:the )?(?:room|code) unchanged)?\. "
    r"reply as (?P<dated>YYYY-MM-DD )?HH:MM(?: (?P<utc>UTC))?, CODE only\.?$", re.I | re.ASCII,
)
_CLOCK = re.compile(r"(?<![\w:])(?P<clock>(?:[01]\d|2[0-3]):[0-5]\d)(?![\w:])", re.ASCII)
_DATE = re.compile(r"\b[0-9]{4}-[0-9]{2}-[0-9]{2}\b", re.ASCII)
_CODE = re.compile(r"\b(?:room )?code(?: +is +|: *)([a-z0-9][a-z0-9_-]{0,15})\b", re.I | re.ASCII)


def meeting_time_answer(messages: list[dict]) -> str | None:
    """Calculate a shift from the immediately previous user turn, without scheduling anything."""
    if len(messages) < 3 or messages[-2].get("role") != "assistant" or messages[-3].get("role") != "user":
        return None
    previous, latest = messages[-3].get("content", ""), messages[-1].get("content", "")
    if len(previous) > 480 or len(latest) > 160:
        return None
    request = _SHIFT.fullmatch(" ".join(latest.split()))
    if not request:
        return None
    clocks, codes, dates = list(_CLOCK.finditer(previous)), _CODE.findall(previous), _DATE.findall(previous)
    if not clocks:
        return None
    if len(clocks) != 1 or len(codes) > 1 or len(dates) > 1:
        return "Which meeting time and code should I use?"
    if len(codes) != 1:
        return None
    clock = clocks[0]
    explicit_utc = bool(re.match(r" UTC\b", previous[clock.end():], re.I | re.ASCII))
    if request["dated"]:
        if not dates or not re.search(re.escape(dates[0]) + r"(?: at|T)? *$",
                                      previous[:clock.start()], flags=re.I | re.ASCII):
            return None
    if request["utc"] and not explicit_utc:
        return None
    try:
        day = date.fromisoformat(dates[0]) if dates else date(2000, 1, 1)
        hour, minute = map(int, clock["clock"].split(":"))
        start = datetime(day.year, day.month, day.day, hour, minute)
        shift = int(request["minutes"]) * (-1 if request["direction"].lower() == "earlier" else 1)
        end = start + timedelta(minutes=shift)
    except (ValueError, OverflowError):
        return None
    if not request["dated"] and end.date() != start.date():
        return "The change crosses midnight. What date should I use?"
    time = end.strftime("%H:%M")
    prefix = f"{end.date().isoformat()} " if request["dated"] else ""
    utc = " UTC" if request["utc"] else ""
    return f"{prefix}{time}{utc}, {codes[0]}"
