"""Deterministic, bounded conversions for common everyday units."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction


class UnitConversionError(ValueError):
    """A recognized conversion request could not be evaluated."""


@dataclass(frozen=True)
class Unit:
    dimension: str
    symbol: str
    scale: Fraction
    offset: Fraction = Fraction(0)


@dataclass(frozen=True)
class Conversion:
    value: Fraction
    source: Unit
    target: Unit

    @property
    def expression(self) -> str:
        return f"{_format_fraction(self.value)} {self.source.symbol} to {self.target.symbol}"

    @property
    def answer(self) -> str:
        base_value = self.value * self.source.scale + self.source.offset
        result = (base_value - self.target.offset) / self.target.scale
        return f"{_format_fraction(self.value)} {self.source.symbol} = {_format_fraction(result)} {self.target.symbol}"

    @property
    def result(self) -> Fraction:
        base_value = self.value * self.source.scale + self.source.offset
        return (base_value - self.target.offset) / self.target.scale


_UNITS: dict[str, Unit] = {}


def _register(unit: Unit, *names: str) -> None:
    for name in names:
        _UNITS[name.casefold()] = unit


_register(Unit("length", "m", Fraction(1)), "m", "meter", "meters", "metre", "metres")
_register(Unit("length", "km", Fraction(1000)), "km", "kilometer", "kilometers", "kilometre", "kilometres")
_register(Unit("length", "cm", Fraction(1, 100)), "cm", "centimeter", "centimeters", "centimetre", "centimetres")
_register(Unit("length", "mm", Fraction(1, 1000)), "mm", "millimeter", "millimeters", "millimetre", "millimetres")
_register(Unit("length", "mi", Fraction(1609344, 1000)), "mi", "mile", "miles")
_register(Unit("length", "ft", Fraction(3048, 10000)), "ft", "foot", "feet")
_register(Unit("length", "in", Fraction(254, 10000)), "in", "inch", "inches")
_register(Unit("mass", "kg", Fraction(1)), "kg", "kilogram", "kilograms")
_register(Unit("mass", "g", Fraction(1, 1000)), "g", "gram", "grams")
_register(Unit("mass", "lb", Fraction(45359237, 100000000)), "lb", "lbs", "pound", "pounds")
_register(Unit("mass", "oz", Fraction(45359237, 1600000000)), "oz", "ounce", "ounces")
_register(Unit("time", "s", Fraction(1)), "s", "sec", "second", "seconds")
_register(Unit("time", "min", Fraction(60)), "min", "minute", "minutes")
_register(Unit("time", "h", Fraction(3600)), "h", "hr", "hour", "hours")
_register(Unit("time", "day", Fraction(86400)), "d", "day", "days")
_register(Unit("volume", "L", Fraction(1)), "l", "liter", "liters", "litre", "litres")
_register(Unit("volume", "mL", Fraction(1, 1000)), "ml", "milliliter", "milliliters", "millilitre", "millilitres")
_register(Unit("temperature", "°C", Fraction(1)), "c", "°c", "celsius")
_register(
    Unit("temperature", "°F", Fraction(5, 9), Fraction(-160, 9)),
    "f",
    "°f",
    "fahrenheit",
)
_register(
    Unit("temperature", "K", Fraction(1), Fraction(-27315, 100)),
    "k",
    "kelvin",
)

_REQUEST = re.compile(
    r"^\s*(?:(?:convert|what is)\s+)?"
    r"([+-]?(?:\d{1,24}(?:\.\d{0,18})?|\.\d{1,18}))\s*"
    r"([a-zA-Z°]+)\s+(?:to|in)\s+([a-zA-Z°]+)\s*[?.!]*\s*$",
    re.IGNORECASE,
)
_HOW_MANY = re.compile(
    r"^\s*how many\s+([a-zA-Z°]+)\s+(?:are\s+)?in\s+"
    r"([+-]?(?:\d{1,24}(?:\.\d{0,18})?|\.\d{1,18}))\s*"
    r"([a-zA-Z°]+)\s*[?.!]*\s*$",
    re.IGNORECASE,
)


def _format_fraction(value: Fraction) -> str:
    with localcontext() as context:
        context.prec = 50
        decimal = Decimal(value.numerator) / Decimal(value.denominator)
        if decimal == decimal.to_integral_value():
            return str(decimal.quantize(Decimal(1)))
        return format(decimal, ".12g")


def try_convert_prompt(prompt: str) -> Conversion | None:
    """Recognize common single-value conversions; return ``None`` otherwise."""
    match = _REQUEST.fullmatch(prompt)
    if match is not None:
        number, source_name, target_name = match.groups()
    else:
        inverse = _HOW_MANY.fullmatch(prompt)
        if inverse is None:
            return None
        target_name, number, source_name = inverse.groups()
    source = _UNITS.get(source_name.casefold())
    target = _UNITS.get(target_name.casefold())
    if source is None or target is None:
        raise UnitConversionError(f"unsupported unit: {source_name if source is None else target_name}")
    if source.dimension != target.dimension:
        raise UnitConversionError(
            f"cannot convert {source.dimension} to {target.dimension}"
        )
    value = Fraction(Decimal(number))
    if source.dimension == "temperature":
        absolute_zero = value * source.scale + source.offset
        if absolute_zero < 0:
            raise UnitConversionError("temperature is below absolute zero")
    return Conversion(value, source, target)
