from fractions import Fraction

import pytest

from graile.tools.units import (
    UnitConversionError,
    try_convert_prompt,
)


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("Convert 2 km to meters", "2 km = 2000 m"),
        ("What is 1 mile in km?", "1 mi = 1.609344 km"),
        ("How many minutes in 2 hours?", "2 h = 120 min"),
        ("Convert 32 F to C", "32 °F = 0 °C"),
        ("Convert 100 celsius to kelvin", "100 °C = 373.15 K"),
    ],
)
def test_common_unit_conversions(prompt, expected):
    conversion = try_convert_prompt(prompt)
    assert conversion is not None
    assert conversion.answer == expected


def test_conversion_keeps_exact_rational_result():
    conversion = try_convert_prompt("Convert 1 lb to ounces")
    assert conversion is not None
    assert conversion.result == Fraction(16)


def test_small_conversions_do_not_round_down_to_zero():
    conversion = try_convert_prompt("Convert 0.000000000001 seconds to days")
    assert conversion is not None
    assert conversion.result > 0
    assert not conversion.answer.endswith("= 0 day")


def test_conversion_refuses_unknown_or_incompatible_units():
    with pytest.raises(UnitConversionError, match="unsupported unit"):
        try_convert_prompt("Convert 1 widget to meters")
    with pytest.raises(UnitConversionError, match="cannot convert"):
        try_convert_prompt("Convert 1 kg to seconds")


def test_temperature_below_absolute_zero_is_refused():
    with pytest.raises(UnitConversionError, match="absolute zero"):
        try_convert_prompt("Convert -300 celsius to kelvin")


def test_unrelated_prompt_is_not_routed():
    assert try_convert_prompt("What is your name?") is None
