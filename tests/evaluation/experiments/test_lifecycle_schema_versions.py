"""Lifecycle identities must reject unsupported wire schemas, not reinterpret them."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests.evaluation.experiments.test_workflow import _with_baseline
from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.artifacts.hashing import content_digest
from trade_rl.evaluation.experiments import freeze_study, inspect_study
from trade_rl.evaluation.experiments.codec import (
    _candidate_config_payload,
    _decision_from_payload,
    _definition_from_payload,
    _failure_from_payload,
    _freeze_from_payload,
    _verification_from_payload,
)
from trade_rl.evaluation.experiments.contracts.decision import (
    ExperimentDecision,
    ExperimentDecisionKind,
)
from trade_rl.evaluation.experiments.contracts.experiment import (
    ControlledFactor,
    ExperimentDefinition,
    ExperimentFailure,
)
from trade_rl.evaluation.experiments.contracts.study import StudyFreeze, StudyOutcome
from trade_rl.evaluation.experiments.delta import (
    ControlledVerification,
    ControlledVerificationStatus,
)
from trade_rl.evaluation.experiments.errors import (
    ArtifactIntegrityError,
    ContractViolationError,
)

from .test_contracts import resolved_config


def _records():
    config = resolved_config()
    now = datetime(2026, 9, 9, tzinfo=UTC)
    definition = ExperimentDefinition(
        study_digest="a" * 64,
        sequence=1,
        hypothesis="test",
        baseline_evidence_digest="b" * 64,
        factor=ControlledFactor.FEATURE_SET,
        candidate_requested_config_digest=content_digest(
            _candidate_config_payload(
                config, resolved_schema_version=config.schema_version
            )
        ),
        candidate_config=config,
    )
    verification = ControlledVerification(
        study_digest=definition.study_digest,
        experiment_digest=definition.digest,
        baseline_evidence_digest=definition.baseline_evidence_digest,
        candidate_evidence_digest="c" * 64,
        factor=definition.factor,
        status=ControlledVerificationStatus.CONTROLLED,
        changed_paths=(("feature_names",),),
        violations=(),
    )
    decision = ExperimentDecision(
        study_digest=definition.study_digest,
        experiment_digest=definition.digest,
        verification_digest=verification.digest,
        comparison_digest="d" * 64,
        decision=ExperimentDecisionKind.ACCEPT_CANDIDATE,
        rationale="test",
        decided_by="tester",
        decided_at=now,
    )
    failure = ExperimentFailure(
        study_digest=definition.study_digest,
        experiment_digest=definition.digest,
        reason="test",
        recorded_by="tester",
        recorded_at=now,
    )
    freeze = StudyFreeze(
        study_digest=definition.study_digest,
        experiment_decision_digests=(decision.digest,),
        outcome=StudyOutcome.WINNER,
        selected_evidence_digest=verification.candidate_evidence_digest,
        selected_strategy="ridge24",
        rationale="test",
        frozen_by="tester",
        frozen_at=now,
    )
    return (
        (definition, _definition_from_payload, ContractViolationError),
        (verification, _verification_from_payload, ArtifactIntegrityError),
        (decision, _decision_from_payload, ContractViolationError),
        (failure, _failure_from_payload, ContractViolationError),
        (freeze, _freeze_from_payload, ContractViolationError),
    )


@pytest.mark.parametrize(
    "record,reader,error",
    _records(),
    ids=("definition", "verification", "decision", "failure", "freeze"),
)
def test_lifecycle_schema_unknown_rejected_by_constructor(record, reader, error):
    with pytest.raises(error, match="schema"):
        replace(
            record, schema_version=record.schema_version.removesuffix("v1") + "v999"
        )


@pytest.mark.parametrize(
    "record,reader,error",
    _records(),
    ids=("definition", "verification", "decision", "failure", "freeze"),
)
def test_lifecycle_schema_unknown_rejected_by_reader(record, reader, error):
    payload = json.loads(canonical_json_bytes(record.to_payload()))
    payload["schema_version"] = record.schema_version.removesuffix("v1") + "v999"
    with pytest.raises(ArtifactIntegrityError, match="schema|violates"):
        reader(payload)


@pytest.mark.parametrize(
    "record,reader,error",
    _records(),
    ids=("definition", "verification", "decision", "failure", "freeze"),
)
def test_lifecycle_schema_v1_preserves_canonical_identity(record, reader, error):
    payload = canonical_json_bytes(record.to_payload())
    decoded = reader(json.loads(payload))
    assert canonical_json_bytes(decoded.to_payload()) == payload
    assert decoded.digest == record.digest


@pytest.mark.parametrize(
    "record,reader,error",
    _records(),
    ids=("definition", "verification", "decision", "failure", "freeze"),
)
def test_lifecycle_schema_requires_native_string(record, reader, error):
    class SchemaAlias(str):
        pass

    with pytest.raises(error, match="schema"):
        replace(record, schema_version=SchemaAlias(record.schema_version))


def test_public_inspection_rejects_unknown_freeze_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _, _ = _with_baseline(tmp_path, monkeypatch)
    frozen = freeze_study(
        root,
        outcome=StudyOutcome.NO_WINNER,
        rationale="synthetic inspection test",
        frozen_by="tester",
        frozen_at=datetime(2026, 9, 9, tzinfo=UTC),
    )
    assert inspect_study(root).freeze == frozen
    path = root / "freeze.json"
    payload = json.loads(path.read_bytes())
    payload["schema_version"] = "controlled_study_freeze_v999"
    path.write_bytes(canonical_json_bytes(payload))
    with pytest.raises(
        ArtifactIntegrityError, match="freeze.json violates StudyFreeze contract"
    ):
        inspect_study(root)
