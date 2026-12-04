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
