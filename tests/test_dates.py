import pytest

from graile.tools.dates import DateTimeToolError, try_datetime_prompt


def test_iso_date_weekday_is_deterministic():
    result = try_datetime_prompt("What day of the week is 2026-12-04?")
    assert result is not None
    assert result.answer == "2026-12-04 is a Friday."


def test_date_difference_is_absolute_and_inclusive_of_leap_day():
    result = try_datetime_prompt("How many days between 2024-02-28 and 2024-03-01?")
    reverse = try_datetime_prompt("Days between 2024-03-01 and 2024-02-28")
    assert result is not None and reverse is not None
    assert result.answer == "There are 2 days between 2024-02-28 and 2024-03-01."
    assert reverse.answer == "There are 2 days between 2024-03-01 and 2024-02-28."


def test_date_addition_supports_days_and_weeks():
    days = try_datetime_prompt("What date is 2024-02-28 plus 2 days?")
    weeks = try_datetime_prompt("Date 2026-12-04 minus 1 week")
    assert days is not None and days.answer == "2024-03-01"
    assert weeks is not None and weeks.answer == "2026-11-27"


def test_invalid_dates_and_unbounded_offsets_are_rejected():
    with pytest.raises(DateTimeToolError, match="invalid ISO date"):
        try_datetime_prompt("What day of the week is 2026-02-30?")
    with pytest.raises(DateTimeToolError, match="too large"):
        try_datetime_prompt("Date 2026-01-01 plus 999999 weeks")


def test_local_time_includes_timezone_offset():
    result = try_datetime_prompt("What time is it?")
    assert result is not None
    assert result.expression == "local_time()"
    assert "Local date and time:" in result.answer
    assert result.answer[-7] in ("+", "-")


def test_unrecognized_request_is_not_routed():
    assert try_datetime_prompt("When was the first moon landing?") is None
