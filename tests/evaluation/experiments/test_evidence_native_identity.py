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
    elif alias_type is _EqualAlias and field == "schema_version":
        value = "unsupported_evidence_schema"
    with pytest.raises(ArtifactIntegrityError, match=field):
        replace(evidence, **{field: alias_type(value)})


def test_native_identity_payload_and_independent_digest_remain_unchanged() -> None:
    evidence = _evidence()
    payload = evidence.to_payload()
    assert payload.pop("fingerprint") == _digest(payload)
    assert json.loads(json.dumps(payload)) == payload
