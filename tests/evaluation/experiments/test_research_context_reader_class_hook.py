"""Synthetic reader failures must not execute foreign class hooks."""

from __future__ import annotations

import hashlib
import json

import pytest

from trade_rl.evaluation.experiments.contracts.research import (
    ConsumedEvidence,
    StudyResearchContext,
)
from trade_rl.evaluation.experiments.errors import ContractViolationError


def _evidence() -> dict[str, object]:
    return {
        "evidence_kind": "EVIDENCE_SET",
        "evidence_digest": "a" * 64,
        "development_start": "2020-01-01T00:00:00.000000000",
        "development_stop_exclusive": "2020-01-02T00:00:00.000000000",
        "uses": ["MODEL_SELECTION"],
    }


def _context() -> dict[str, object]:
    return {
        "schema_version": "study_research_context_v1",
        "parent_context_digests": ["b" * 64],
        "consumed_evidence": [_evidence()],
    }


@pytest.mark.parametrize(
    "field",
    [
        "evidence_digest",
        "development_start",
        "development_stop_exclusive",
        "schema_version",
        "parent_context_digests",
    ],
)
@pytest.mark.parametrize("raises", [False, True])
def test_reader_never_invokes_foreign_class_hook(field: str, raises: bool) -> None:
    calls = []

    class Foreign:
        @property
        def __class__(self) -> type[str]:
            calls.append("called")
            if raises:
                raise RuntimeError("foreign class hook")
            return str

    with pytest.raises(ContractViolationError, match=field):
        if field in {"schema_version", "parent_context_digests"}:
            payload = _context()
            payload[field] = (
                [Foreign()] if field == "parent_context_digests" else Foreign()
            )
            StudyResearchContext.from_payload(payload)
        else:
            payload = _evidence()
            payload[field] = Foreign()
            ConsumedEvidence.from_payload(payload)
    assert calls == []


def test_native_lineage_wire_identity() -> None:
    payload = _context()
    wire = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    restored = StudyResearchContext.from_payload(json.loads(wire))
    assert restored.to_payload() == payload
    assert restored.digest == hashlib.sha256(wire.encode()).hexdigest()
    assert ConsumedEvidence.from_payload(_evidence()).to_payload() == _evidence()
