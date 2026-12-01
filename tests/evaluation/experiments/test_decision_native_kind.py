"""Decision identity must not depend on mutable enum impersonators."""

import hashlib
import json
from datetime import UTC, datetime
from typing import cast

import pytest

from trade_rl.evaluation.experiments.contracts.decision import (
    ExperimentDecision,
    ExperimentDecisionKind,
)
from trade_rl.evaluation.experiments.errors import ContractViolationError


class _Impersonator:
    value = "KEEP_BASELINE"

    @property
    def __class__(self):
        return ExperimentDecisionKind


class _ClassTrap:
    @property
    def __class__(self):
        raise AssertionError("foreign class hook executed")


def _decision(kind: object) -> ExperimentDecision:
    return ExperimentDecision(
        study_digest="a" * 64,
        experiment_digest="b" * 64,
        verification_digest="c" * 64,
        comparison_digest="d" * 64,
        decision=cast(ExperimentDecisionKind, kind),
        rationale="synthetic audit",
        decided_by="tester",
        decided_at=datetime(2026, 9, 9, tzinfo=UTC),
    )


@pytest.mark.parametrize("case", ["proxy", "trap", "string"])
def test_reject_non_native_decision_kind(case: str) -> None:
    kind = {"proxy": _Impersonator(), "trap": _ClassTrap(), "string": "KEEP_BASELINE"}[
        case
    ]
    with pytest.raises(ContractViolationError, match="decision is unsupported"):
        _decision(kind)


@pytest.mark.parametrize("kind", list(ExperimentDecisionKind))
def test_native_decision_kind_preserves_payload(kind: ExperimentDecisionKind) -> None:
    record = _decision(kind)
    assert record.decision is kind
    assert record.to_payload()["decision"] == kind.value

    expected = {
        "schema_version": "controlled_experiment_decision_v1",
        "study_digest": "a" * 64,
        "experiment_digest": "b" * 64,
        "verification_digest": "c" * 64,
        "comparison_digest": "d" * 64,
        "decision": kind.value,
        "rationale": "synthetic audit",
        "decided_by": "tester",
        "decided_at": "2026-09-09T00:00:00Z",
    }
    encoded = json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()
    assert record.digest == hashlib.sha256(encoded).hexdigest()
