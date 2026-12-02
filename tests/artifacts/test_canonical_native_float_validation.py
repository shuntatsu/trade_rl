"""Exact native float admission must preserve the canonical JSON contract."""

from __future__ import annotations

import builtins
import json
import math
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from trade_rl.artifacts import canonical


def _float_from_bits(bits: int) -> float:
    return struct.unpack(">d", bits.to_bytes(8, "big"))[0]


_FLOAT_BITS = (
    0,
    0x8000000000000000,
    1,
    0x8000000000000001,
    0x000FFFFFFFFFFFFF,
    0x0010000000000000,
    0x3FF0000000000000,
    0xBFF0000000000000,
    0x7FEFFFFFFFFFFFFF,
    0xFFEFFFFFFFFFFFFF,
    0x7FF0000000000000,
    0xFFF0000000000000,
    0x7FF8000000000001,
    0xFFF8000000000001,
    0x7FF0000000000001,
)


@pytest.mark.parametrize("bits", _FLOAT_BITS)
def test_native_float_skips_abstract_type_dispatch(
    monkeypatch: pytest.MonkeyPatch, bits: int
) -> None:
    value = _float_from_bits(bits)

    def checked_isinstance(obj: object, cls: object) -> bool:
        if type(obj) is float:
            pytest.fail("native float used generic scalar admission")
        return builtins.isinstance(obj, cls)  # type: ignore[arg-type]

    monkeypatch.setattr(canonical, "isinstance", checked_isinstance, raising=False)
    if math.isfinite(value):
        assert canonical.to_json_value(value) is value
    else:
        with pytest.raises(ValueError, match="^canonical JSON floats must be finite$"):
            canonical.to_json_value(value)


@pytest.mark.parametrize("bits", _FLOAT_BITS)
def test_nested_float_bytes_and_nonfinite_diagnostics(bits: int) -> None:
    value = _float_from_bits(bits)
    payload = {"z": [value, {"inner": value}], "a": "日本語"}
    if math.isfinite(value):
        expected = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        assert canonical.canonical_json_bytes(payload) == expected
        frozen = canonical.freeze_json_value(payload)
        assert isinstance(frozen, Mapping)
        assert struct.pack(">d", frozen["z"][0]) == struct.pack(">d", value)
    else:
        for convert in (canonical.to_json_value, canonical.canonical_json_bytes):
            with pytest.raises(
                ValueError, match="^canonical JSON floats must be finite$"
            ):
                convert(payload)


class _FloatSubclass(float):
    pass


class _PlainEnum(Enum):
    VALUE = 0.25


@dataclass
class _Payload:
    value: float


@pytest.mark.parametrize(
    ("value", "expected"),
    (
        (_FloatSubclass(-0.0), b"-0.0"),
        (np.float64(0.25), b"0.25"),
        (True, b"true"),
        (2, b"2"),
        (None, b"null"),
        (_PlainEnum.VALUE, b"0.25"),
        (_Payload(0.25), b'{"value":0.25}'),
        (datetime(2026, 1, 1, tzinfo=UTC), b'"2026-01-01T00:00:00Z"'),
        (Path("a/b"), b'"a/b"'),
        (MappingProxyType({"x": (0.25, -0.0)}), b'{"x":[0.25,-0.0]}'),
    ),
)
def test_foreign_and_other_supported_values_retain_bytes(
    value: object, expected: bytes
) -> None:
    assert canonical.canonical_json_bytes(value) == expected


@pytest.mark.parametrize(
    "value",
    (np.float32(0.25), Fraction(1, 4), b"bytes", complex(1)),
)
def test_unsupported_values_retain_diagnostic(value: object) -> None:
    with pytest.raises(
        TypeError, match=f"^unsupported canonical JSON value: {type(value).__name__}$"
    ):
        canonical.to_json_value(value)


def test_float_subclass_still_uses_generic_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def record(obj: object, cls: object) -> bool:
        calls.append((obj, cls))
        return builtins.isinstance(obj, cls)  # type: ignore[arg-type]

    monkeypatch.setattr(canonical, "isinstance", record, raising=False)
    value = _FloatSubclass(0.25)
    assert canonical.to_json_value(value) is value
    assert any(obj is value and cls is float for obj, cls in calls)
