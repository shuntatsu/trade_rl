"""Reject ambiguous producer-side mapping members before hashing or freezing."""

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
