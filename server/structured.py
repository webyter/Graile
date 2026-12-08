"""Bounded offline helpers for questions with explicit, checkable inputs."""

from datetime import date, datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP, localcontext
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


_CLOCK_INPUT = r"(?P<start>(?:[01][0-9]|2[0-3]):[0-5][0-9])"
_ELAPSED = (r"(?:(?P<hours>[0-9]{1,4}) hours?(?: and (?P<extra_minutes>[0-9]{1,4}) minutes?)?"
            r"|(?P<minutes>[0-9]{1,4}) minutes?)")
_CLOCK_FORMAT = r"(?:reply|answer)(?: with| as| in)? HH:MM only\.?"
_ELAPSED_CLOCK_PROMPTS = tuple(re.compile(pattern, re.I | re.ASCII) for pattern in (
    rf"add {_ELAPSED} to {_CLOCK_INPUT}\. {_CLOCK_FORMAT}",
    rf"(?:a|an|the) [a-z]+(?: [a-z]+){{0,5}} departs at {_CLOCK_INPUT} and takes {_ELAPSED}\. "
    rf"what time does it arrive(?: on a 24-hour clock)?\? {_CLOCK_FORMAT}",
    rf"(?:a|an|the) [a-z]+(?: [a-z]+){{0,5}} starts at {_CLOCK_INPUT} and lasts {_ELAPSED}\. "
    rf"what time does it end(?: on a 24-hour clock)?\? {_CLOCK_FORMAT}",
))


def elapsed_clock_answer(prompt: str) -> str | None:
    """Compute an undated 24-hour clock time, with no timezone or scheduling."""
    if len(prompt) > 240:
        return None
    question = " ".join(prompt.split())
    for pattern in _ELAPSED_CLOCK_PROMPTS:
        if match := pattern.fullmatch(question):
            hour, minute = map(int, match["start"].split(":"))
            elapsed = 60 * int(match["hours"] or 0) + int(match["extra_minutes"] or match["minutes"] or 0)
            end_hour, end_minute = divmod((60 * hour + minute + elapsed) % (24 * 60), 60)
            return f"{end_hour:02d}:{end_minute:02d}"
    return None


_RATE_OUTCOME = r"(?P<outcome>passed|responded|voted yes)"
_GROUP_RATE = re.compile(
    rf"in group (?P<label>[a-z0-9][a-z0-9_-]{{0,15}}), "
    rf"(?P<hits>[0-9]{{1,9}}) of (?P<size>[0-9]{{1,9}}) {_RATE_OUTCOME}",
    re.I | re.ASCII,
)
_PRECISIONS = ("zero", "one", "two", "three", "four", "five", "six")
_RATE_QUESTION = re.compile(
    rf"what percentage of (?:all people|people across all groups) {_RATE_OUTCOME}\? "
    rf"round to (?P<places>[0-6]|{'|'.join(_PRECISIONS)}) decimals?(?: places?)?\. "
    r"(?:reply|answer) with the number only\.?",
    re.I | re.ASCII,
)


def combined_percent_answer(prompt: str) -> str | None:
    """Pool counts from distinctly labeled groups with the same outcome."""
    if len(prompt) > 520:
        return None
    parts = re.split(r"\. (?=what percentage )", " ".join(prompt.split()), maxsplit=1, flags=re.I | re.ASCII)
    if len(parts) != 2 or not (request := _RATE_QUESTION.fullmatch(parts[1])):
        return None
    facts = parts[0].split(". ", maxsplit=8)
    if not 2 <= len(facts) <= 8:
        return None
    labels = set()
    hits = size = 0
    for fact in facts:
        match = _GROUP_RATE.fullmatch(fact)
        if not match or match["outcome"].lower() != request["outcome"].lower():
            return None
        label = match["label"].lower()
        group_hits, group_size = int(match["hits"]), int(match["size"])
        if label in labels or group_size <= 0 or group_hits > group_size:
            return None
        labels.add(label)
        hits += group_hits
        size += group_size

    digits = request["places"].lower()
    places = int(digits) if digits.isascii() and digits.isdigit() else _PRECISIONS.index(digits)
    scale = 10 ** places
    units, remainder = divmod(100 * hits * scale, size)
    # Round half up from an exact ratio; floats can move a tie across the boundary.
    whole, fraction = divmod(units + (2 * remainder >= size), scale)
    return f"{whole}.{fraction:0{places}d}" if places else str(whole)


_PRICE = r"(?P<price>[0-9]{1,7}(?:\.[0-9]{1,2})?)"
_RATE = r"[0-9]{1,3}(?:\.[0-9]{1,4})?"
_DISCOUNT_TAX = re.compile(
    rf"(?:a|an|the) [a-z]+(?: [a-z]+){{0,4}} costs "
    rf"(?:(?P<currency_symbol>GH₵|\$|£|€|(?:GHS|USD|GBP|EUR) )?{_PRICE}"
    r"(?: (?P<currency_name>cedis?|dollars?|pounds?|euros?))?)\. "
    rf"apply (?:a |an )?(?P<discount>{_RATE})% discount, then (?:add|apply) "
    rf"(?P<tax>{_RATE})% (?:sales tax|tax|VAT) to the discounted price\. "
    r"(?:reply with|answer with|give) the total as a number(?: only|, without a currency symbol)\.?",
    re.I | re.ASCII,
)


def discount_then_tax_answer(prompt: str) -> str | None:
    """Calculate a stated checkout total; round once at the end to cents."""
    if len(prompt) > 260:
        return None
    match = _DISCOUNT_TAX.fullmatch(" ".join(prompt.split()))
    if not match or bool(match["currency_symbol"]) == bool(match["currency_name"]):
        return None
    with localcontext() as ctx:
        ctx.prec = 40
        price, discount, tax = (Decimal(match[k]) for k in ("price", "discount", "tax"))
        if discount > 100:
            return None
        total = price * (1 - discount / 100) * (1 + tax / 100)
        return str(total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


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
