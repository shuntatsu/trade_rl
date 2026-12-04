"""Reject ambiguous producer-side mapping members before hashing or freezing."""

from collections.abc import Mapping
from hashlib import sha256

import pytest

from trade_rl.artifacts.canonical import (
    canonical_json_bytes,
    freeze_json_value,
    to_json_value,
)
from trade_rl.artifacts.hashing import content_digest


class RepeatedMembers(dict):
    def items(self):
        return [("same", 1), ("same", 2)]


@pytest.mark.parametrize(
    "convert", [to_json_value, canonical_json_bytes, freeze_json_value, content_digest]
)
@pytest.mark.parametrize("nested", [False, True])
def test_repeated_mapping_members_are_rejected(convert, nested):
    mapping = RepeatedMembers()
    value = {"nested": [mapping]} if nested else mapping
    with pytest.raises(ValueError, match="duplicate JSON member"):
        convert(value)


class UniqueMembers(dict):
    def items(self):
        return [("z", [1]), ("a", "text")]


def test_unique_mapping_preserves_wire_identity():
    value = UniqueMembers()
    expected = b'{"a":"text","z":[1]}'
    assert canonical_json_bytes(value) == expected
    assert content_digest(value) == sha256(expected).hexdigest()
    assert canonical_json_bytes(freeze_json_value(value)) == expected


class GenericMembers(Mapping):
    def __init__(self, entries):
        self.entries = entries

    def __getitem__(self, key):
        return dict(self.entries)[key]

    def __iter__(self):
        return iter(dict(self.entries))

    def __len__(self):
        return len(dict(self.entries))

    def items(self):
        return self.entries


@pytest.mark.parametrize(
    "convert", [to_json_value, canonical_json_bytes, freeze_json_value, content_digest]
)
@pytest.mark.parametrize("nested", [False, True])
def test_generic_mapping_duplicate_members_are_rejected(convert, nested):
    value = GenericMembers([("same", 1), ("same", 2)])
    with pytest.raises(ValueError, match="duplicate JSON member"):
        convert({"nested": [value]} if nested else value)


def test_generic_unique_mapping_preserves_wire_identity():
    value = GenericMembers([("z", [1]), ("a", "text")])
    expected = b'{"a":"text","z":[1]}'
    assert canonical_json_bytes(value) == expected
    assert content_digest(value) == sha256(expected).hexdigest()
    assert canonical_json_bytes(freeze_json_value(value)) == expected


class WireAlias(str):
    def __hash__(self):
        return hash("same") ^ 1

    def __eq__(self, other):
        return False

    def __str__(self):
        return "not-the-wire-name"


@pytest.mark.parametrize(
    "convert", [to_json_value, canonical_json_bytes, freeze_json_value, content_digest]
)
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("generic", [False, True])
def test_string_subclass_wire_alias_rejected(convert, nested, generic):
    entries = [("same", 1), (WireAlias("same"), 2)]
    mapping = GenericMembers(entries) if generic else dict(entries)
    value = {"nested": [mapping]} if nested else mapping
    with pytest.raises(ValueError, match="duplicate JSON member"):
        convert(value)


class WireOrder(str):
    def __lt__(self, other):
        raise AssertionError("custom ordering must not run")

    def __str__(self):
        raise AssertionError("custom conversion must not run")


def test_string_subclass_unique_names_are_canonical():
    value = GenericMembers([(WireOrder("z"), 2), (WireOrder("a"), 1)])
    expected = b'{"a":1,"z":2}'
    converted = to_json_value(value)
    assert isinstance(converted, dict)
    assert all(type(key) is str for key in converted)
    assert canonical_json_bytes(value) == expected
    assert content_digest(value) == sha256(expected).hexdigest()
    assert canonical_json_bytes(freeze_json_value(value)) == expected
