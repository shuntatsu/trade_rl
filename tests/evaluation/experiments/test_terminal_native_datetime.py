"""Synthetic terminal artifact timestamp admission and canonical identity."""

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from hashlib import sha256

import pytest

from tests.evaluation.experiments.test_contract_native_rosters import _freeze
from trade_rl.evaluation.experiments.contracts import (
    ExperimentDecision,
    ExperimentDecisionKind,
    ExperimentFailure,
)
from trade_rl.evaluation.experiments.errors import ContractViolationError


class _SubstitutedTime(datetime):
    def astimezone(self, tz=None):
        return datetime(2024, 1, 1, tzinfo=UTC)


class _ClassTrap:
    @property
    def __class__(self):
        raise AssertionError("class hook before timestamp admission")


def _terminal(owner):
    when = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    if owner == "decision":
        return (
            ExperimentDecision(
                study_digest="a" * 64,
                experiment_digest="b" * 64,
                verification_digest="c" * 64,
                comparison_digest="d" * 64,
                decision=ExperimentDecisionKind.KEEP_BASELINE,
                rationale="synthetic",
                decided_by="test",
                decided_at=when,
            ),
            "decided_at",
        )
    if owner == "failure":
        return (
            ExperimentFailure(
                study_digest="a" * 64,
                experiment_digest="b" * 64,
                reason="synthetic",
                recorded_by="test",
                recorded_at=when,
            ),
            "recorded_at",
        )
    return _freeze(("b" * 64,)), "frozen_at"


@pytest.mark.parametrize("owner", ["decision", "failure", "freeze"])
@pytest.mark.parametrize("kind", ["substitution", "class_hook"])
def test_rejects_non_native_timestamp_before_hooks(owner, kind):
    artifact, field = _terminal(owner)
    value = (
        _SubstitutedTime(2026, 1, 2, tzinfo=UTC)
        if kind == "substitution"
        else _ClassTrap()
    )
    with pytest.raises(ContractViolationError, match=field):
        replace(artifact, **{field: value})


@pytest.mark.parametrize("owner", ["decision", "failure", "freeze"])
def test_native_offset_and_identity(owner):
    artifact, field = _terminal(owner)
    value = datetime(2026, 1, 2, 12, 4, 5, 123456, tzinfo=timezone(timedelta(hours=9)))
    updated = replace(artifact, **{field: value})
    expected = updated.to_payload()
    expected[field] = "2026-01-02T03:04:05.123456Z"
    encoded = json.dumps(
        expected,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    assert updated.digest == sha256(encoded).hexdigest()
    assert getattr(updated, field) is value
    with pytest.raises(ContractViolationError, match=field):
        replace(artifact, **{field: value.replace(tzinfo=None)})


@pytest.mark.parametrize("owner", ["decision", "failure", "freeze"])
@pytest.mark.parametrize(
    "wire", ["0001-01-01T00:00:00+01:00", "9999-12-31T23:59:59-01:00"]
)
def test_terminal_rejects_unrepresentable_utc_before_digest(owner, wire):
    artifact, field = _terminal(owner)
    value = datetime.fromisoformat(wire)
    with pytest.raises(ContractViolationError, match=field):
        replace(artifact, **{field: value})


@pytest.mark.parametrize("owner", ["decision", "failure", "freeze"])
@pytest.mark.parametrize(
    "wire", ["0001-01-01T00:00:00+01:00", "9999-12-31T23:59:59-01:00"]
)
def test_terminal_reader_rejects_unrepresentable_utc(owner, wire):
    from trade_rl.evaluation.experiments import codec
    from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError

    artifact, field = _terminal(owner)
    payload = artifact.to_payload()
    payload[field] = wire
    reader = {
        "decision": codec._decision_from_payload,
        "failure": codec._failure_from_payload,
        "freeze": codec._freeze_from_payload,
    }[owner]
    with pytest.raises(ArtifactIntegrityError) as caught:
        reader(payload)
    assert isinstance(caught.value.__cause__, ContractViolationError)
    assert field in str(caught.value.__cause__)


@pytest.mark.parametrize("owner", ["decision", "failure", "freeze"])
@pytest.mark.parametrize(
    ("wire", "utc_wire"),
    [
        ("0001-01-01T01:00:00+01:00", "0001-01-01T00:00:00Z"),
        ("9999-12-31T22:59:59.999999-01:00", "9999-12-31T23:59:59.999999Z"),
    ],
)
def test_terminal_accepts_representable_utc_boundaries(owner, wire, utc_wire):
    artifact, field = _terminal(owner)
    value = datetime.fromisoformat(wire)
    updated = replace(artifact, **{field: value})
    expected = updated.to_payload()
    expected[field] = utc_wire
    encoded = json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()
    assert updated.digest == sha256(encoded).hexdigest()
    assert getattr(updated, field) is value
