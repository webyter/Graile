"""Bounded exact arithmetic without evaluating arbitrary Python."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

_NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)"
_PERCENT_OF = re.compile(rf"^({_NUMBER})\s*(?:percent|%)\s+of\s+({_NUMBER})$", re.I)
_PREFIX = re.compile(r"^(?:what is|calculate|compute|evaluate)\s+", re.I)
_ALLOWED_EXPRESSION = re.compile(r"^[0-9\s()+\-*/%.^]+$")
_WORD_OPERATORS = (
    (re.compile(r"\bmultiplied by\b", re.I), "*"),
    (re.compile(r"\bdivided by\b", re.I), "/"),
    (re.compile(r"\bplus\b", re.I), "+"),
    (re.compile(r"\bminus\b", re.I), "-"),
    (re.compile(r"\btimes\b", re.I), "*"),
)
_MAX_EXPRESSION_CHARS = 256
_MAX_AST_NODES = 64
_MAX_INTEGER_BITS = 4096
_MAX_EXPONENT = 12


class CalculatorError(ValueError):
    """The requested arithmetic could not be evaluated safely."""


@dataclass(frozen=True)
class Calculation:
    expression: str
    result: Fraction

    @property
    def answer(self) -> str:
        value = self.result
        rendered = str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
        return f"{self.expression} = {rendered}"


def _checked(value: Fraction) -> Fraction:
    if value.numerator.bit_length() > _MAX_INTEGER_BITS:
        raise CalculatorError("result is too large")
    if value.denominator.bit_length() > _MAX_INTEGER_BITS:
        raise CalculatorError("result precision is too large")
    return value


def _evaluate(node: ast.AST, depth: int = 0) -> Fraction:
    if depth > _MAX_AST_NODES:
        raise CalculatorError("expression is too deeply nested")
    if isinstance(node, ast.Constant) and not isinstance(node.value, bool):
        if isinstance(node.value, int):
            return _checked(Fraction(node.value))
        if isinstance(node.value, float):
            try:
                return _checked(Fraction(Decimal(str(node.value))))
            except (ValueError, OverflowError) as exc:
                raise CalculatorError("invalid numeric literal") from exc
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand, depth + 1)
        return _checked(value if isinstance(node.op, ast.UAdd) else -value)
    if not isinstance(node, ast.BinOp):
        raise CalculatorError("only arithmetic expressions are allowed")

    left = _evaluate(node.left, depth + 1)
    right = _evaluate(node.right, depth + 1)
    try:
        if isinstance(node.op, ast.Add):
            result = left + right
        elif isinstance(node.op, ast.Sub):
            result = left - right
        elif isinstance(node.op, ast.Mult):
            result = left * right
        elif isinstance(node.op, ast.Div):
            result = left / right
        elif isinstance(node.op, ast.FloorDiv):
            result = Fraction(left // right)
        elif isinstance(node.op, ast.Mod):
            result = left % right
        elif isinstance(node.op, ast.Pow):
            if right.denominator != 1 or abs(right.numerator) > _MAX_EXPONENT:
                raise CalculatorError(f"exponent must be an integer between {-_MAX_EXPONENT} and {_MAX_EXPONENT}")
            result = left**right.numerator
        else:
            raise CalculatorError("unsupported arithmetic operator")
    except ZeroDivisionError as exc:
        raise CalculatorError("division by zero") from exc
    return _checked(result)


def calculate_expression(expression: str) -> Fraction:
    """Evaluate bounded integer/decimal arithmetic with a strict AST allowlist."""
    if len(expression) > _MAX_EXPRESSION_CHARS:
        raise CalculatorError("expression is too long")
    try:
        tree = ast.parse(expression.replace("^", "**"), mode="eval")
    except SyntaxError as exc:
        raise CalculatorError("invalid arithmetic expression") from exc
    if sum(1 for _ in ast.walk(tree)) > _MAX_AST_NODES:
        raise CalculatorError("expression contains too many operations")
    return _evaluate(tree.body)


def try_calculate_prompt(prompt: str) -> Calculation | None:
    """Recognize simple arithmetic questions; return ``None`` for other tasks."""
    text = prompt.strip().rstrip("?").strip()
    text = _PREFIX.sub("", text, count=1)

    percentage = _PERCENT_OF.fullmatch(text)
    if percentage:
        percent, value = percentage.groups()
        expression = f"{percent}% of {value}"
        result = calculate_expression(f"({percent} / 100) * ({value})")
        return Calculation(expression, result)

    expression = text
    for pattern, replacement in _WORD_OPERATORS:
        expression = pattern.sub(replacement, expression)
    expression = expression.rstrip("=").strip()
    if not any(char.isdigit() for char in expression):
        return None
    if not _ALLOWED_EXPRESSION.fullmatch(expression):
        return None
    normalized = expression.replace("^", "**")
    return Calculation(normalized, calculate_expression(normalized))
