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


@pytest.mark.parametrize(
    ("reader", "field", "as_element", "match"),
    [
        ("context", None, False, "research_context"),
        ("evidence", None, False, "consumed evidence"),
        ("evidence", "evidence_kind", False, "evidence_kind"),
        ("evidence", "uses", False, "uses"),
        ("evidence", "uses", True, "uses"),
        ("context", "parent_context_digests", False, "parent_context_digests"),
        ("context", "consumed_evidence", False, "consumed_evidence"),
        ("context", "consumed_evidence", True, "consumed evidence"),
    ],
)
def test_other_reader_boundaries_do_not_invoke_class_hook(
    reader: str, field: str | None, as_element: bool, match: str
) -> None:
    calls = []

    class Foreign:
        @property
        def __class__(self) -> type[object]:
            calls.append("called")
            raise RuntimeError("foreign class hook")

    decode = (
        StudyResearchContext.from_payload
        if reader == "context"
        else ConsumedEvidence.from_payload
    )
    payload = _context() if reader == "context" else _evidence()
    with pytest.raises(ContractViolationError, match=match):
        if field is None:
            decode(Foreign())
        else:
            payload[field] = [Foreign()] if as_element else Foreign()
            decode(payload)
    assert calls == []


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
@pytest.mark.parametrize("hook", [False, True])
def test_reader_rejects_string_subclass(field: str, hook: bool) -> None:
    calls = []

    class Alias(str):
        pass

    class HookAlias(str):
        @property
        def __class__(self) -> type[str]:
            calls.append("called")
            raise RuntimeError("foreign class hook")

    subclass = HookAlias if hook else Alias
    with pytest.raises(ContractViolationError, match=field):
        if field in {"schema_version", "parent_context_digests"}:
            payload = _context()
            payload[field] = (
                [subclass("b" * 64)]
                if field == "parent_context_digests"
                else subclass("study_research_context_v1")
            )
            StudyResearchContext.from_payload(payload)
        else:
            payload = _evidence()
            payload[field] = subclass(str(payload[field]))
            ConsumedEvidence.from_payload(payload)
    assert calls == []


def test_payload_text_rejects_subclass_at_reader_boundary() -> None:
    from trade_rl.evaluation.experiments.contracts.research import _payload_text

    class Alias(str):
        pass

    with pytest.raises(ContractViolationError, match="evidence_digest"):
        _payload_text(Alias("a" * 64), field="evidence_digest")
    assert _payload_text("a" * 64, field="evidence_digest") == "a" * 64
