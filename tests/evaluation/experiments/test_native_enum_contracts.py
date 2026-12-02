"""Reject mutable enum impersonators before immutable M2 contract admission."""

from dataclasses import replace
from datetime import UTC, datetime
from enum import StrEnum

import pytest

from tests.evaluation.experiments.bootstrap.test_config import _valid_payload, _write
from tests.evaluation.experiments.test_contracts import resolved_config, study_plan
from tests.evaluation.experiments.test_study_native_baseline import _definition
from trade_rl.evaluation.experiments.bootstrap.config import (
    load_canonical_m2_bootstrap_config,
)
from trade_rl.evaluation.experiments.contracts.experiment import ControlledFactor
from trade_rl.evaluation.experiments.contracts.study import StudyFreeze, StudyOutcome
from trade_rl.evaluation.experiments.delta import (
    ControlledVerification,
    ControlledVerificationStatus,
)
from trade_rl.evaluation.experiments.errors import (
    ArtifactIntegrityError,
    ContractViolationError,
)


class _EnumAlias:
    def __init__(self, member):
        self.enum = type(member)
        self.value = member.value

    @property
    def __class__(self):
        return self.enum


class _ClassTrap:
    @property
    def __class__(self):
        raise AssertionError("class hook before exact enum admission")


class _RosterTrap(tuple):
    def __iter__(self):
        raise AssertionError("iteration before native roster admission")


def _freeze(outcome):
    return StudyFreeze(
        study_digest="a" * 64,
        experiment_decision_digests=("b" * 64,),
        outcome=outcome,
        selected_evidence_digest=None,
        selected_strategy=None,
        rationale="synthetic",
        frozen_by="test",
        frozen_at=datetime(2026, 9, 9, tzinfo=UTC),
    )


def _verification(
    *,
    factor=ControlledFactor.FEATURE_SET,
    status=ControlledVerificationStatus.CONTROLLED,
):
    # The status-impersonation case intentionally carries an invalid delta:
    # a genuine CONTROLLED value cannot carry this payload.
    invalid = (
        type(status) is not ControlledVerificationStatus
        or status is ControlledVerificationStatus.INVALID
    )
    return ControlledVerification(
        study_digest="a" * 64,
        experiment_digest="b" * 64,
        baseline_evidence_digest="c" * 64,
        candidate_evidence_digest="d" * 64,
        factor=factor,
        status=status,
        changed_paths=() if invalid else (("feature_names",),),
        violations=("synthetic invalid",) if invalid else (),
    )


@pytest.mark.parametrize(
    "owner, member, message, error_type",
    [
        (
            "definition",
            ControlledFactor.FEATURE_SET,
            "factor is unsupported",
            ContractViolationError,
        ),
        (
            "study",
            ControlledFactor.FEATURE_SET,
            "allowed_factors contains an unsupported value",
            ContractViolationError,
        ),
        (
            "freeze",
            StudyOutcome.WINNER,
            "outcome is unsupported",
            ContractViolationError,
        ),
        (
            "verification-factor",
            ControlledFactor.FEATURE_SET,
            "verification factor is unsupported",
            ArtifactIntegrityError,
        ),
        (
            "verification-status",
            ControlledVerificationStatus.CONTROLLED,
            "verification status is unsupported",
            ArtifactIntegrityError,
        ),
        (
            "bootstrap",
            ControlledFactor.FEATURE_SET,
            "allowed_factors must contain ControlledFactor values",
            ValueError,
        ),
    ],
)
@pytest.mark.parametrize("kind", ["alias", "trap", "foreign", "none"])
def test_native_enum_admission(tmp_path, owner, member, message, error_type, kind):
    value = {
        "alias": lambda: _EnumAlias(member),
        "trap": _ClassTrap,
        "foreign": lambda: StrEnum("ForeignKind", {"SAME": member.value}).SAME,
        "none": lambda: None,
    }[kind]()
    with pytest.raises(error_type, match=f"^{message}$"):
        if owner == "definition":
            replace(_definition(resolved_config()), factor=value)
        elif owner == "study":
            study_plan(allowed_factors=(value,))
        elif owner == "freeze":
            _freeze(value)
        elif owner == "verification-factor":
            _verification(factor=value)
        elif owner == "verification-status":
            _verification(status=value)
        else:
            config = load_canonical_m2_bootstrap_config(
                _write(tmp_path, _valid_payload())
            )
            replace(config, allowed_factors=(value,))


def test_bootstrap_requires_native_allowed_factor_roster(tmp_path):
    config = load_canonical_m2_bootstrap_config(_write(tmp_path, _valid_payload()))
    roster = _RosterTrap((ControlledFactor.FEATURE_SET,))
    with pytest.raises(ValueError, match="^allowed_factors must be a non-empty tuple$"):
        replace(config, allowed_factors=roster)


def test_native_enum_payload_controls(tmp_path):
    import hashlib

    from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads

    config = load_canonical_m2_bootstrap_config(_write(tmp_path, _valid_payload()))
    definition = _definition(resolved_config())
    study = study_plan()
    freeze = _freeze(StudyOutcome.NO_WINNER)
    controlled = _verification()
    invalid = _verification(status=ControlledVerificationStatus.INVALID)
    assert definition.to_payload()["factor"] == "FEATURE_SET"
    assert study.to_payload()["allowed_factors"] == ["FEATURE_SET"]
    assert config.to_payload()["allowed_factors"] == [
        "FEATURE_SET",
        "FORECAST_THRESHOLDS",
    ]
    assert freeze.to_payload()["outcome"] == "NO_WINNER"
    assert controlled.to_payload()["status"] == "CONTROLLED"
    assert invalid.to_payload()["status"] == "INVALID"
    for artifact in (config, definition, study, freeze, controlled, invalid):
        encoded = canonical_json_bytes(artifact.to_payload())
        assert hashlib.sha256(encoded).hexdigest() == artifact.digest
        assert isinstance(strict_json_loads(encoded.decode()), dict)
