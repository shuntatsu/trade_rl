"""Exact scalar type admission must not invoke metaclass equality."""

from hashlib import sha256

import numpy as np
import pytest

from tests.evaluation.test_candidate_coverage_roster import (
    _direct_native_candidate_parts,
)
from trade_rl.artifacts.canonical import canonical_json_bytes, freeze_json_value
from trade_rl.artifacts.hashing import content_digest
from trade_rl.evaluation.runs.artifact import LoadedCandidateRun


class _NativeLike(type):
    def __eq__(self, other):
        # A genuine subclass can lie about the identity of its class.
        return (
            other is self
            or other is str
            or other is int
            or other is float
            or other is bool
        )

    __hash__ = type.__hash__


def _alias(base, wire):
    class Alias(base, metaclass=_NativeLike):
        def __new__(cls):
            obj = base.__new__(cls, wire)
            obj.claim = "WRONG"
            return obj

        def __eq__(self, other):
            return self.claim == other

        def __ne__(self, other):
            return self.claim != other

        __hash__ = base.__hash__

    return Alias()


_SCALARS = [
    (str, "wire", b'"wire"'),
    (int, 7, b"7"),
    (float, 0.25, b"0.25"),
]


@pytest.mark.parametrize("base,wire,encoded", _SCALARS)
def test_generic_freeze_detaches_metaclass_alias(base, wire, encoded):
    alias = _alias(base, wire)
    assert issubclass(type(alias), base)
    assert type(alias) is not base
    frozen = freeze_json_value({"nested": [alias]})
    leaf = frozen["nested"][0]
    alias.claim = "SYNTH"
    assert type(leaf) is base
    assert leaf == wire
    expected = b'{"nested":[' + encoded + b"]}"
    assert canonical_json_bytes(frozen) == expected
    assert content_digest(frozen) == sha256(expected).hexdigest()


@pytest.mark.parametrize("base,wire,encoded", _SCALARS)
@pytest.mark.parametrize("nested", [False, True])
def test_strict_freeze_rejects_metaclass_alias(base, wire, encoded, nested):
    alias = _alias(base, wire)
    value = {"nested": [alias]} if nested else alias
    options = (
        {"require_native_text": True}
        if base is str
        else {"require_native_numbers": True}
    )
    with pytest.raises(ValueError, match="native (strings|numbers)"):
        freeze_json_value(value, **options)


@pytest.mark.parametrize("base,wire,encoded", _SCALARS)
@pytest.mark.parametrize("location", ["row-symbol", "provenance"])
def test_candidate_owner_rejects_metaclass_alias(
    tmp_path, base, wire, encoded, location
):
    summary = _direct_native_candidate_parts()
    returns = {"k": np.array([0.0])}
    provenance = {"source": {"name": "wire"}}
    native = LoadedCandidateRun(
        root=tmp_path, summary=summary, returns=returns, provenance=provenance
    )
    assert native.has_verified_full_evaluation_coverage
    digest = native.artifact_digest

    alias = _alias(base, wire)
    if location == "row-symbol":
        summary["by_symbol"][0]["symbol"] = alias
    else:
        provenance["source"]["name"] = alias

    with pytest.raises(ValueError, match="native (strings|numbers)"):
        LoadedCandidateRun(
            root=tmp_path, summary=summary, returns=returns, provenance=provenance
        )

    alias.claim = "SYNTH"
    assert native.has_verified_full_evaluation_coverage
    assert native.artifact_digest == digest
