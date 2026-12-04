"""Frozen JSON numeric leaves must not retain mutable subclass state."""

import struct
from enum import IntEnum
from hashlib import sha256

import numpy as np
import pytest

from trade_rl.artifacts.canonical import (
    canonical_json_bytes,
    freeze_json_value,
    to_json_value,
)
from trade_rl.artifacts.hashing import content_digest


class MutableInt(int):
    def __new__(cls, value):
        item = super().__new__(cls, value)
        item.shadow = value
        return item

    def __eq__(self, other):
        return self.shadow == other

    def __ne__(self, other):
        return self.shadow != other

    def __int__(self):
        raise AssertionError("subclass int hook")

    def __index__(self):
        raise AssertionError("subclass index hook")


class MutableFloat(float):
    def __new__(cls, value):
        item = super().__new__(cls, value)
        item.shadow = value
        return item

    def __eq__(self, other):
        return self.shadow == other

    def __ne__(self, other):
        return self.shadow != other

    def __float__(self):
        raise AssertionError("subclass float hook")


class WireInt(IntEnum):
    VALUE = 7


@pytest.mark.parametrize(
    "factory,wire,expected",
    [
        (MutableInt, 7, b"7"),
        (MutableFloat, 0.25, b"0.25"),
    ],
)
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("strict_text", [False, True])
def test_generic_freeze_detaches_numeric_alias(
    factory, wire, expected, nested, strict_text
):
    alias = factory(wire)
    source = {"x": [alias]} if nested else alias
    frozen = freeze_json_value(source, require_native_text=strict_text)
    leaf = frozen["x"][0] if nested else frozen
    encoded = b'{"x":[' + expected + b"]}" if nested else expected
    alias.shadow = "changed"
    assert type(leaf) is type(wire)
    assert leaf == wire
    assert canonical_json_bytes(frozen) == encoded
    assert content_digest(frozen) == sha256(encoded).hexdigest()
    assert to_json_value(alias) is alias


@pytest.mark.parametrize(
    "value,expected,wire",
    [
        (MutableFloat(-0.0), -0.0, b"-0.0"),
        (MutableFloat(5e-324), 5e-324, b"5e-324"),
        (
            MutableFloat(1.7976931348623157e308),
            1.7976931348623157e308,
            b"1.7976931348623157e+308",
        ),
        (np.float64(0.25), 0.25, b"0.25"),
        (WireInt.VALUE, 7, b"7"),
        (MutableInt(-7), -7, b"-7"),
        (MutableInt(2**80), 2**80, b"1208925819614629174706176"),
    ],
)
def test_detached_numeric_wire_and_binary_value(value, expected, wire):
    frozen = freeze_json_value(value)
    assert type(frozen) is type(expected)
    if type(expected) is float:
        assert struct.pack(">d", frozen) == struct.pack(">d", expected)
    else:
        assert frozen == expected
    assert canonical_json_bytes(value) == wire
    assert canonical_json_bytes(frozen) == wire
    assert content_digest(frozen) == sha256(wire).hexdigest()


@pytest.mark.parametrize(
    "value,wire",
    [
        (True, b"true"),
        (False, b"false"),
        (-7, b"-7"),
        (2**80, b"1208925819614629174706176"),
        (-0.0, b"-0.0"),
    ],
)
def test_strict_numeric_mode_preserves_native_wire(value, wire):
    frozen = freeze_json_value(value, require_native_numbers=True)
    assert type(frozen) is type(value)
    assert canonical_json_bytes(frozen) == wire
    assert content_digest(frozen) == sha256(wire).hexdigest()


@pytest.mark.parametrize("value", [np.int64(7), np.float32(0.25)])
def test_unsupported_numpy_scalar_types_are_not_promoted(value):
    for strict in (False, True):
        with pytest.raises(TypeError, match="unsupported canonical JSON value"):
            freeze_json_value(value, require_native_numbers=strict)


@pytest.mark.parametrize(
    "value", [MutableInt(7), MutableFloat(0.25), WireInt.VALUE, np.float64(0.25)]
)
def test_strict_numeric_freeze_refuses_alias(value):
    for source in (value, {"nested": (value,)}):
        with pytest.raises(ValueError, match="native numbers"):
            freeze_json_value(source, require_native_numbers=True)


@pytest.mark.parametrize(
    "value", [MutableFloat(float("inf")), MutableFloat(float("nan"))]
)
def test_freeze_does_not_accept_nonfinite_subclass(value):
    with pytest.raises(ValueError, match="finite"):
        freeze_json_value(value)
