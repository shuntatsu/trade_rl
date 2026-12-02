"""Bounded native exact financial values and canonical state decoding."""

from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Any

from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.artifacts.hashing import content_digest

ZERO = Fraction(0)
ONE = Fraction(1)
_MAX_FRACTION_BITS = 4096
_MAX_FRACTION_TEXT = 2500
_MAX_ROSTER = 1024
_SYMBOL = re.compile(r"[A-Z0-9][A-Z0-9._-]{0,63}\Z")


def amount(
    value: Fraction, field: str, *, nonnegative: bool = False, positive: bool = False
) -> Fraction:
    """Keep exact inputs exact; refuse lossy or unbounded account state."""
    if type(value) is not Fraction:
        raise ValueError(f"{field} must be an exact Fraction")
    if (
        max(value.numerator.bit_length(), value.denominator.bit_length())
        > _MAX_FRACTION_BITS
    ):
        raise ValueError(f"{field} exceeds exact arithmetic bound")
    if (nonnegative and value < 0) or (positive and value <= 0):
        raise ValueError(f"{field} has invalid sign")
    try:
        projected = float(value)
    except OverflowError as error:
        raise ValueError(f"{field} cannot be represented") from error
    if not math.isfinite(projected) or (value != 0 and projected == 0):
        raise ValueError(f"{field} cannot be represented")
    return value


def fraction(value: object, field: str) -> Fraction:
    if type(value) is not str or len(value) > _MAX_FRACTION_TEXT:
        raise ValueError(f"{field} must be a bounded canonical rational string")
    try:
        parsed = Fraction(value)
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError(f"{field} is invalid") from error
    if str(parsed) != value:
        raise ValueError(f"{field} is not canonical")
    return amount(parsed, field)


def symbol(value: object) -> str:
    if type(value) is not str or _SYMBOL.fullmatch(value) is None:
        raise ValueError("asset/symbol must be a bounded native identifier")
    return value


def revision(value: object) -> int:
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("revision must be a bounded nonnegative native integer")
    return value


def record(value: object, keys: set[str], *, field: str) -> dict[str, Any]:
    if (
        type(value) is not dict
        or any(type(key) is not str for key in value)
        or set(value) != keys
    ):
        raise ValueError(f"{field} field closure mismatch")
    return value


def rows(value: object, *, field: str, empty: bool = False) -> list[object]:
    if type(value) is not list or not (0 if empty else 1) <= len(value) <= _MAX_ROSTER:
        raise ValueError(f"{field} must be a bounded native list")
    return value


def roster(
    value: tuple[Any, ...], cls: type[Any], *, field: str, empty: bool = False
) -> None:
    if (
        type(value) is not tuple
        or not (0 if empty else 1) <= len(value) <= _MAX_ROSTER
        or any(type(item) is not cls for item in value)
    ):
        raise ValueError(f"{field} must be a bounded native tuple")


def require_payload(actual: object, supplied: object, expected_digest: str) -> None:
    """Round-trip exact content, not merely a digest of unchecked input."""
    if type(expected_digest) is not str or content_digest(actual) != expected_digest:
        raise ValueError("account snapshot digest mismatch")
    if canonical_json_bytes(actual) != canonical_json_bytes(supplied):
        raise ValueError("account snapshot differs from canonical state")
