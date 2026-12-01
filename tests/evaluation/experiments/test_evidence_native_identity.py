"""Fabricated input oracles for the EvidenceSet identity boundary."""

from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256

import pytest

from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError
from trade_rl.evaluation.experiments.evidence import EvidenceSet


def _digest(body: dict[str, object]) -> str:
    return sha256(
        json.dumps(
            body, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def _evidence() -> EvidenceSet:
    body: dict[str, object] = {
        "schema_version": "controlled_evidence_set_v1",
        "semantic_config_digest": "a" * 64,
        "ppo_seeds": [1, 2],
        "run_digests": [
            {"ppo_seed": 1, "artifact_digest": "b" * 64},
            {"ppo_seed": 2, "artifact_digest": "c" * 64},
        ],
        "research_context_digest": "d" * 64,
    }
    return EvidenceSet(
        fingerprint=_digest(body),
        semantic_config_digest="a" * 64,
        ppo_seeds=(1, 2),
        run_digests=((1, "b" * 64), (2, "c" * 64)),
        research_context_digest="d" * 64,
    )


class _EqualAlias(str):
    def __eq__(self, other: object) -> bool:
        return True

    __hash__ = str.__hash__

    def __ne__(self, other: object) -> bool:
        return False


class _MustNotCompare(str):
    def __ne__(self, other: object) -> bool:
        raise AssertionError("compared before native type validation")


@pytest.mark.parametrize(
    "field",
    (
        "fingerprint",
        "semantic_config_digest",
        "research_context_digest",
        "schema_version",
    ),
)
@pytest.mark.parametrize("alias_type", (_EqualAlias, _MustNotCompare))
def test_evidence_rejects_non_native_identity_fields(field, alias_type) -> None:
    evidence = _evidence()
    value = getattr(evidence, field)
    # The lying comparator can also hide a wrong fingerprint or schema tag.
    if alias_type is _EqualAlias and field == "fingerprint":
        value = "e" * 64
    elif alias_type is _EqualAlias and field in (
        "semantic_config_digest",
        "research_context_digest",
    ):
        value = "f" * 64
    elif alias_type is _EqualAlias and field == "schema_version":
        value = "unsupported_evidence_schema"
    with pytest.raises(
        ArtifactIntegrityError, match=f"^{field} must be a native string$"
    ):
        replace(evidence, **{field: alias_type(value)})


def test_native_identity_payload_and_independent_digest_remain_unchanged() -> None:
    evidence = _evidence()
    payload = evidence.to_payload()
    assert json.loads(json.dumps(payload)) == payload
    for field in (
        "fingerprint",
        "semantic_config_digest",
        "research_context_digest",
        "schema_version",
    ):
        assert type(payload[field]) is str
    assert type(payload["ppo_seeds"]) is list
    assert all(type(seed) is int for seed in payload["ppo_seeds"])
    assert type(payload["run_digests"]) is list
    for row in payload["run_digests"]:
        assert type(row) is dict
        assert type(row["ppo_seed"]) is int
        assert type(row["artifact_digest"]) is str
    assert payload.pop("fingerprint") == _digest(payload)


class _NoIdentityOperation(str):
    def __eq__(self, other: object) -> bool:
        raise AssertionError("equality before native type validation")

    def __ne__(self, other: object) -> bool:
        raise AssertionError("inequality before native type validation")

    def __hash__(self) -> int:
        raise AssertionError("hash before native type validation")


@pytest.mark.parametrize(
    "field",
    (
        "fingerprint",
        "semantic_config_digest",
        "research_context_digest",
        "schema_version",
    ),
)
@pytest.mark.parametrize("value", (_NoIdentityOperation("e" * 64), None, b"x", 1))
def test_identity_guard_precedes_operations(field, value) -> None:
    with pytest.raises(
        ArtifactIntegrityError, match=f"^{field} must be a native string$"
    ):
        replace(_evidence(), **{field: value})


class _SeedAlias(int):
    pass


class _SeedTrap(int):
    def __eq__(self, other: object) -> bool:
        raise AssertionError("seed compared before native type validation")

    def __ne__(self, other: object) -> bool:
        raise AssertionError("seed compared before native type validation")

    def __lt__(self, other: object) -> bool:
        raise AssertionError("seed compared before native type validation")

    def __le__(self, other: object) -> bool:
        raise AssertionError("seed compared before native type validation")

    def __gt__(self, other: object) -> bool:
        raise AssertionError("seed compared before native type validation")

    def __ge__(self, other: object) -> bool:
        raise AssertionError("seed compared before native type validation")

    def __hash__(self) -> int:
        raise AssertionError("seed hashed before native type validation")

    def __bool__(self) -> bool:
        raise AssertionError("seed truthiness before native type validation")

    def __index__(self) -> int:
        raise AssertionError("seed indexed before native type validation")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("ppo_seeds", (True, 2), "native integer tuple"),
        ("ppo_seeds", (_SeedAlias(1), 2), "native integer tuple"),
        ("ppo_seeds", (_SeedTrap(1), 2), "native integer tuple"),
        ("ppo_seeds", (1, _SeedTrap(2)), "native integer tuple"),
        (
            "run_digests",
            ((_SeedTrap(1), "b" * 64), (2, "c" * 64)),
            "immutable integer/string pairs",
        ),
        (
            "run_digests",
            ((1, "b" * 64), (_SeedTrap(2), "c" * 64)),
            "immutable integer/string pairs",
        ),
        (
            "run_digests",
            ((1, _NoIdentityOperation("b" * 64)), (2, "c" * 64)),
            "immutable integer/string pairs",
        ),
        (
            "run_digests",
            ((1, "b" * 64), (2, _NoIdentityOperation("c" * 64))),
            "immutable integer/string pairs",
        ),
        (
            "run_digests",
            ((_SeedAlias(1), "b" * 64), (2, "c" * 64)),
            "immutable integer/string pairs",
        ),
        (
            "run_digests",
            ((1, _EqualAlias("b" * 64)), (2, "c" * 64)),
            "immutable integer/string pairs",
        ),
    ),
)
def test_nested_native_identity_controls(field, value, message) -> None:
    with pytest.raises(ArtifactIntegrityError, match=message):
        replace(_evidence(), **{field: value})
