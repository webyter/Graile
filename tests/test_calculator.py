from fractions import Fraction

import pytest

from graile.tools.calculator import (
    CalculatorError,
    calculate_expression,
    try_calculate_prompt,
)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 2", Fraction(4)),
        ("(3 + 5) * 2", Fraction(16)),
        ("15 / 4", Fraction(15, 4)),
        ("15 % 4", Fraction(3)),
        ("2^3", Fraction(8)),
        ("-1.5 + 2", Fraction(1, 2)),
    ],
)
def test_safe_arithmetic(expression, expected):
    assert calculate_expression(expression) == expected


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("What is 9 times 8?", "9 * 8 = 72"),
        ("Compute 15 percent of 200", "15% of 200 = 30"),
        ("2 + 2 =", "2 + 2 = 4"),
    ],
)
def test_prompt_router_handles_simple_calculations(prompt, expected):
    calculation = try_calculate_prompt(prompt)
    assert calculation is not None
    assert calculation.answer == expected


def test_non_arithmetic_prompt_is_not_routed():
    assert try_calculate_prompt("What is your name?") is None


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('true')",
        "2 ** 100",
        "1 / 0",
        "True + 1",
    ],
)
def test_unsafe_or_unbounded_expressions_are_refused(expression):
    with pytest.raises(CalculatorError):
        calculate_expression(expression)
