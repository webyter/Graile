"""Bounded deterministic date arithmetic and local clock queries."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta


class DateTimeToolError(ValueError):
    """A recognized date/time request could not be evaluated."""


@dataclass(frozen=True)
class DateTimeResult:
    expression: str
    answer: str


_ISO_DATE = r"\d{4}-\d{2}-\d{2}"
_WEEKDAY = re.compile(
    rf"^\s*(?:what day of the week is|day of week for)\s+({_ISO_DATE})\s*\??\s*$",
    re.IGNORECASE,
)
_DIFFERENCE = re.compile(
    rf"^\s*(?:how many days between|days between)\s+({_ISO_DATE})\s+and\s+({_ISO_DATE})\s*\??\s*$",
    re.IGNORECASE,
)
_ADD_DAYS = re.compile(
    rf"^\s*(?:what date is|date)\s+({_ISO_DATE})\s+(plus|minus)\s+(\d{{1,6}})\s+(days?|weeks?)\s*\??\s*$",
    re.IGNORECASE,
)
_LOCAL_TIME = re.compile(
    r"^\s*(?:what time is it|what is the local time)\s*\??\s*$",
    re.IGNORECASE,
)
_MAX_DATE_DELTA_DAYS = 365_000
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise DateTimeToolError(f"invalid ISO date: {value}") from exc


def try_datetime_prompt(prompt: str) -> DateTimeResult | None:
    """Handle a small explicit date grammar and local time request."""
    match = _WEEKDAY.fullmatch(prompt)
    if match is not None:
        value = _parse_date(match.group(1))
        weekday = _WEEKDAYS[value.weekday()]
        return DateTimeResult(
            expression=f"weekday({value.isoformat()})",
            answer=f"{value.isoformat()} is a {weekday}.",
        )

    match = _DIFFERENCE.fullmatch(prompt)
    if match is not None:
        start, end = (_parse_date(value) for value in match.groups())
        days = abs((end - start).days)
        return DateTimeResult(
            expression=f"days_between({start.isoformat()}, {end.isoformat()})",
            answer=f"There are {days} days between {start.isoformat()} and {end.isoformat()}.",
        )

    match = _ADD_DAYS.fullmatch(prompt)
    if match is not None:
        date_text, direction, amount_text, unit = match.groups()
        amount = int(amount_text)
        delta_days = amount * (7 if unit.casefold().startswith("week") else 1)
        if delta_days > _MAX_DATE_DELTA_DAYS:
            raise DateTimeToolError("date offset is too large")
        if direction.casefold() == "minus":
            delta_days *= -1
        start = _parse_date(date_text)
        try:
            result = start + timedelta(days=delta_days)
        except OverflowError as exc:
            raise DateTimeToolError("date offset is out of range") from exc
        return DateTimeResult(
            expression=f"{start.isoformat()} {direction.casefold()} {amount} {unit.casefold()}",
            answer=result.isoformat(),
        )

    if _LOCAL_TIME.fullmatch(prompt):
        current = datetime.now().astimezone()
        return DateTimeResult(
            expression="local_time()",
            answer=f"Local date and time: {current.isoformat(timespec='seconds')}.",
        )
    return None
