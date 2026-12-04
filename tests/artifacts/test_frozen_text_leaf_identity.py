"""Frozen JSON text leaves must not retain mutable subclass state."""

from enum import StrEnum
from hashlib import sha256

import pytest

from trade_rl.artifacts.canonical import (
    canonical_json_bytes,
    freeze_json_value,
    to_json_value,
)
from trade_rl.artifacts.hashing import content_digest


class MutableText(str):
    def __new__(cls, value: str):
        instance = super().__new__(cls, value)
        instance.shadow = value
        return instance

    def __eq__(self, other):
        return self.shadow == other

    def __str__(self):
        raise AssertionError("subclass conversion must not run")


class WireText(StrEnum):
    VALUE = "wire"


@pytest.mark.parametrize("nested", [False, True])
def test_frozen_text_detaches_subclass_state(nested):
    alias = MutableText("wire")
    source = {"x": [alias]} if nested else {"x": alias}
    expected = b'{"x":["wire"]}' if nested else b'{"x":"wire"}'
    frozen = freeze_json_value(source)
    leaf = frozen["x"][0] if nested else frozen["x"]
    assert canonical_json_bytes(frozen) == expected
    alias.shadow = "changed"
    assert leaf == "wire"
    assert type(leaf) is str
    assert content_digest(frozen) == sha256(expected).hexdigest()
    # Generic conversion still preserves the pre-existing scalar-subclass API.
    assert to_json_value(alias) is alias


@pytest.mark.parametrize("value", ["wire", WireText.VALUE])
def test_frozen_text_ordinary_wire_bytes(value):
    frozen = freeze_json_value({"x": value})
    assert type(frozen["x"]) is str
    assert frozen["x"] == "wire"
    assert canonical_json_bytes(frozen) == b'{"x":"wire"}'


def test_frozen_text_root_and_key_detachment():
    alias = MutableText("wire")
    frozen = freeze_json_value(alias)
    alias.shadow = "changed"
    assert type(frozen) is str
    assert frozen == "wire"
    assert canonical_json_bytes(frozen) == b'"wire"'
    keyed = freeze_json_value({WireText.VALUE: "value"})
    assert type(next(iter(keyed))) is str
    assert canonical_json_bytes(keyed) == b'{"wire":"value"}'


@pytest.mark.parametrize("value", [MutableText("wire"), WireText.VALUE])
def test_strict_freeze_rejects_root_and_nested_text_without_promotion(value):
    for source in (value, {"x": [value]}, {"x": (value,)}):
        with pytest.raises(ValueError, match="native strings"):
            freeze_json_value(source, require_native_text=True)
    assert to_json_value(value) is value


def test_strict_freeze_rejects_text_alias_keys_and_accepts_native_wire():
    class Alias(str):
        pass

    for key in (Alias("key"), WireText.VALUE):
        for source in ({key: "value"}, {"nested": {key: "value"}}):
            with pytest.raises(ValueError, match="native strings"):
                freeze_json_value(source, require_native_text=True)
    source = {"nested": {"key": ["日本語", "wire", -0.0, None]}}
    expected = canonical_json_bytes(source)
    frozen = freeze_json_value(source, require_native_text=True)
    assert canonical_json_bytes(frozen) == expected
    assert canonical_json_bytes(frozen) == canonical_json_bytes(
        freeze_json_value(source)
    )


def test_generic_freeze_detaches_mutable_text_key():
    class HashableText(MutableText):
        __hash__ = str.__hash__

    alias = HashableText("wire")
    frozen = freeze_json_value({alias: "value"})
    alias.shadow = "changed"
    assert type(next(iter(frozen))) is str
    assert frozen["wire"] == "value"
    assert canonical_json_bytes(frozen) == b'{"wire":"value"}'


def test_strict_text_mode_allows_detached_numeric_wire_values():
    class IntAlias(int):
        pass

    class FloatAlias(float):
        pass

    integer = IntAlias(7)
    number = FloatAlias(0.25)
    source = (integer, number, True, None)
    frozen = freeze_json_value(source, require_native_text=True)
    # Strict text mode does not reject numeric aliases, but generic freezing
    # must detach their mutable subclass state to the exact native wire values.
    assert type(frozen[0]) is int and frozen[0] == 7
    assert type(frozen[1]) is float and frozen[1] == 0.25
    assert to_json_value(integer) is integer
    assert to_json_value(number) is number
    assert frozen[2] is True
    assert frozen[3] is None
    assert canonical_json_bytes(frozen) == b"[7,0.25,true,null]"
