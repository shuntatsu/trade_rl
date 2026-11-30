"""Native schema identity at the research context boundary (synthetic only)."""

from __future__ import annotations

import hashlib
import json

import pytest

from trade_rl.evaluation.experiments.contracts.research import StudyResearchContext
from trade_rl.evaluation.experiments.errors import ContractViolationError

_SCHEMA = "study_research_context_v1"


class _SchemaAlias(str):
    def __ne__(self, other: object) -> bool:
        return False


@pytest.mark.parametrize(
    "schema", [_SchemaAlias("unknown_schema"), _SchemaAlias(_SCHEMA)]
)
@pytest.mark.parametrize("reader", [False, True])
def test_context_rejects_non_native_schema(schema: str, reader: bool) -> None:
    with pytest.raises(
        ContractViolationError, match="unsupported research context schema_version"
    ):
        if reader:
            StudyResearchContext.from_payload(
                {
                    "schema_version": schema,
                    "parent_context_digests": [],
                    "consumed_evidence": [],
                }
            )
        else:
            StudyResearchContext((), (), schema_version=schema)


def test_context_native_schema_bytes_and_identity() -> None:
    payload = {
        "schema_version": _SCHEMA,
        "parent_context_digests": ["a" * 64],
        "consumed_evidence": [],
    }
    expected = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    context = StudyResearchContext(("a" * 64,), ())
    assert type(context.schema_version) is str
    assert context.to_payload() == payload
    assert context.digest == hashlib.sha256(expected).hexdigest()
    assert StudyResearchContext.from_payload(json.loads(expected)) == context
    with pytest.raises(
        ContractViolationError, match="unsupported research context schema_version"
    ):
        StudyResearchContext((), (), schema_version="unknown_schema")


class _HashAlias(str):
    def __hash__(self) -> int:
        return 1


@pytest.mark.parametrize("reader", [False, True])
@pytest.mark.parametrize(
    "parents",
    [(_SchemaAlias("a" * 64),), ("a" * 64, _HashAlias("a" * 64))],
)
def test_context_rejects_non_native_parent_digest(
    parents: tuple[str, ...], reader: bool
) -> None:
    with pytest.raises(ContractViolationError, match="parent_context_digests"):
        if reader:
            StudyResearchContext.from_payload(
                {
                    "schema_version": _SCHEMA,
                    "parent_context_digests": list(parents),
                    "consumed_evidence": [],
                }
            )
        else:
            StudyResearchContext(parents, ())


@pytest.mark.parametrize("reader", [False, True])
@pytest.mark.parametrize("alias", [_SchemaAlias("a" * 64), _HashAlias("a" * 64)])
def test_consumed_evidence_rejects_non_native_digest(alias: str, reader: bool) -> None:
    from trade_rl.evaluation.experiments.contracts.research import (
        ConsumedEvidence,
        EvidenceKind,
        EvidenceUse,
    )

    start = "2020-01-01T00:00:00.000000000"
    stop = "2020-01-02T00:00:00.000000000"
    with pytest.raises(ContractViolationError, match="evidence_digest"):
        if reader:
            ConsumedEvidence.from_payload(
                {
                    "evidence_kind": "EVIDENCE_SET",
                    "evidence_digest": alias,
                    "development_start": start,
                    "development_stop_exclusive": stop,
                    "uses": ["MODEL_SELECTION"],
                }
            )
        else:
            ConsumedEvidence(
                EvidenceKind.EVIDENCE_SET,
                alias,
                start,
                stop,
                (EvidenceUse.MODEL_SELECTION,),
            )


def test_context_native_nonempty_lineage_oracle() -> None:
    from trade_rl.evaluation.experiments.contracts.research import (
        ConsumedEvidence,
        EvidenceKind,
        EvidenceUse,
    )

    start = "2020-01-01T00:00:00.000000000"
    stop = "2020-01-02T00:00:00.000000000"
    evidence = ConsumedEvidence(
        EvidenceKind.EVIDENCE_SET,
        "c" * 64,
        start,
        stop,
        (EvidenceUse.MODEL_SELECTION,),
    )
    context = StudyResearchContext(("b" * 64, "a" * 64), (evidence,))
    payload = {
        "schema_version": _SCHEMA,
        "parent_context_digests": ["a" * 64, "b" * 64],
        "consumed_evidence": [
            {
                "evidence_kind": "EVIDENCE_SET",
                "evidence_digest": "c" * 64,
                "development_start": start,
                "development_stop_exclusive": stop,
                "uses": ["MODEL_SELECTION"],
            }
        ],
    }
    expected = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    assert context.to_payload() == payload
    assert context.digest == hashlib.sha256(expected.encode()).hexdigest()
    restored = StudyResearchContext.from_payload(json.loads(expected))
    assert restored == context
    assert type(restored.schema_version) is str
    assert all(type(item) is str for item in restored.parent_context_digests)
    assert type(restored.consumed_evidence[0].evidence_digest) is str
    with pytest.raises(ContractViolationError, match="unique values"):
        StudyResearchContext(("a" * 64, "a" * 64), ())
