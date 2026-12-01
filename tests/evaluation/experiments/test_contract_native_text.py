"""Synthetic immutable text contract counterexamples."""

import json
from dataclasses import replace
from datetime import UTC, datetime
from enum import StrEnum
from hashlib import sha256

import pytest

from tests.evaluation.experiments.test_contract_native_rosters import _freeze
from tests.evaluation.experiments.test_contracts import resolved_config, study_plan
from trade_rl.evaluation.experiments.contracts._common import (
    contract_sha256,
    contract_text,
)
from trade_rl.evaluation.experiments.contracts.experiment import ControlledFactor
from trade_rl.evaluation.experiments.contracts.research import StudyResearchContext
from trade_rl.evaluation.experiments.contracts.study import (
    PPO_HOLDING_DURATION_RISK_CONFIG,
    PPO_HOLDING_DURATION_SELECTION_RULE,
    PPO_SHARED_CASH_HOLDING_DURATION_SELECTION_RULE,
    StudyProtocol,
)
from trade_rl.evaluation.experiments.errors import ContractViolationError
from trade_rl.strategies.rl.intent import (
    PPO_OBSERVATION_SCHEMA,
    PPO_OBSERVATION_SCHEMA_V3,
)


class _TrueEmpty(str):
    def __bool__(self):
        return True


class _ComparisonTrap(str):
    def __eq__(self, other):
        raise AssertionError("comparison before native text check")

    def __hash__(self):
        raise AssertionError("hash before native text check")


class _TruthTrap(str):
    def __bool__(self):
        raise AssertionError("truth before native text check")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("research_question", _TrueEmpty("")),
        ("research_question", _TruthTrap("question")),
        ("schema_version", _ComparisonTrap("controlled_study_plan_v1")),
        ("symbols", (_ComparisonTrap("BTCUSDT"), "ETHUSDT")),
        ("dataset_id", _ComparisonTrap("a" * 64)),
        ("dataset_artifact_digest", _ComparisonTrap("b" * 64)),
        ("implementation_digest", _ComparisonTrap("c" * 64)),
        ("runtime_environment_digest", _ComparisonTrap("d" * 64)),
    ],
)
def test_study_rejects_non_native_text(field, value):
    with pytest.raises(ContractViolationError, match=field):
        study_plan(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("signal_name", _TrueEmpty("")),
        ("feature_names", (_ComparisonTrap("signal"), "volatility")),
        ("fit_symbol_names", (_ComparisonTrap("BTCUSDT"), "ETHUSDT")),
    ],
)
def test_run_rejects_non_native_text(field, value):
    with pytest.raises(ContractViolationError, match=field):
        replace(resolved_config(), **{field: value})


def test_native_text_identity_unchanged():
    plan = study_plan()
    assert plan.symbols == ("BTCUSDT", "ETHUSDT")
    assert plan.dataset_id == "a" * 64
    encoded = json.dumps(
        plan.to_payload(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    assert plan.digest == sha256(encoded).hexdigest()


@pytest.mark.parametrize(
    "value", ["", "a" * 63, "A" * 64, "g" * 64, "a" * 64 + "\n", None]
)
def test_native_digest_format_still_enforced(value):
    with pytest.raises(ContractViolationError, match="dataset_id"):
        study_plan(dataset_id=value)


def test_freeze_digest_roster_rejects_non_native_before_hash():
    with pytest.raises(ContractViolationError, match="experiment_decision_digests"):
        _freeze((_ComparisonTrap("b" * 64),))


def test_empty_native_text_still_rejected():
    with pytest.raises(ContractViolationError, match="research_question"):
        study_plan(research_question="")


@pytest.mark.parametrize("validator", [contract_text, contract_sha256])
@pytest.mark.parametrize(
    "value",
    [
        _TrueEmpty(""),
        _TruthTrap("a" * 64),
        _ComparisonTrap("a" * 64),
        3,
        True,
        b"a",
        [],
        None,
    ],
)
def test_direct_native_text_guards_reject_before_hooks(validator, value):
    with pytest.raises(ContractViolationError, match="field_name"):
        validator(value, field="field_name")


@pytest.mark.parametrize(
    ("factory", "expected"),
    [
        (
            study_plan,
            "6dbc0dfad6f9c4b2ed5d4fd98e74e2f93a50aaef9905b51e5c731c81534eeb2d",
        ),
        (
            resolved_config,
            "3693e51b9416b73f7fa2f3346c0ad38c0ba4579b3ac5f579ec816d1da930601a",
        ),
        (
            lambda: _freeze(("b" * 64,)),
            "924afe422517f4264dec9c08db5170615d6bd5862fabf1d837ffba6a207ec538",
        ),
    ],
)
def test_baseline_pinned_canonical_digest(factory, expected):
    def encode_datetime(value):
        assert type(value) is datetime
        return value.astimezone(UTC).isoformat().removesuffix("+00:00") + "Z"

    artifact = factory()
    encoded = json.dumps(
        artifact.to_payload(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=encode_datetime,
    ).encode("utf-8")
    assert sha256(encoded).hexdigest() == expected
    assert artifact.digest == expected


@pytest.mark.parametrize(
    "field",
    [
        "dataset_id",
        "dataset_artifact_digest",
        "implementation_digest",
        "runtime_environment_digest",
    ],
)
def test_study_digest_rejects_truth_hook(field):
    with pytest.raises(ContractViolationError, match=field):
        study_plan(**{field: _TruthTrap("a" * 64)})


@pytest.mark.parametrize(
    "field",
    [
        "signal_name",
        "fit_cutoff",
        "evaluation_start",
        "evaluation_stop_exclusive",
        "execution_overlay",
    ],
)
def test_run_scalar_text_rejects_truth_hook(field):
    cfg = resolved_config()
    with pytest.raises(ContractViolationError, match=field):
        replace(cfg, **{field: _TruthTrap(getattr(cfg, field))})


@pytest.mark.parametrize("field", ["study_digest", "rationale", "frozen_by"])
def test_freeze_scalar_text_rejects_truth_hook(field):
    freeze = _freeze(("b" * 64,))
    with pytest.raises(ContractViolationError, match=field):
        replace(freeze, **{field: _TruthTrap(getattr(freeze, field))})


class _InequalityTrap(str):
    def __ne__(self, other):
        raise AssertionError("inequality before native text check")


class _FalseInequality(str):
    def __ne__(self, other):
        return False


class _LayoutAlias(StrEnum):
    SEQUENTIAL = "sequential"


class _PlainAlias(str):
    pass


@pytest.mark.parametrize("version", range(1, 8))
@pytest.mark.parametrize(
    "layout",
    [
        _InequalityTrap("sequential"),
        _FalseInequality("forbidden"),
        _LayoutAlias.SEQUENTIAL,
    ],
)
def test_run_training_layout_rejects_non_native_before_comparison(version, layout):
    fields = {"schema_version": f"resolved_run_config_v{version}"}
    if version >= 2:
        fields["ppo_observation_schema"] = PPO_OBSERVATION_SCHEMA
    with pytest.raises(ContractViolationError, match="ppo_training_layout"):
        replace(resolved_config(), ppo_training_layout=layout, **fields)


_FINAL_START = "2026-03-01T00:00:00.000000000"
_FINAL_STOP = "2026-04-01T00:00:00.000000000"


def _versioned_study(version):
    # Construct only synthetic metadata, never a Dataset or candidate.
    fields = {"schema_version": f"controlled_study_plan_v{version}"}
    if version in (2, 3, 5, 6):
        fields.update(
            final_evaluation_start=_FINAL_START,
            final_evaluation_stop_exclusive=_FINAL_STOP,
        )
    if version in (3, 5, 6):
        fields["research_context"] = StudyResearchContext(
            parent_context_digests=(), consumed_evidence=()
        )
    if version in (4, 5, 6):
        fields.update(
            baseline_config=replace(
                resolved_config(),
                schema_version="resolved_run_config_v7",
                ppo_observation_schema=PPO_OBSERVATION_SCHEMA_V3,
                ppo_settle_terminal_position=True,
                pretrade_risk_config=PPO_HOLDING_DURATION_RISK_CONFIG,
            ),
            ppo_seeds=(2, 5, 9, 13, 17),
            allowed_factors=(ControlledFactor.PPO_MINIMUM_HOLD,),
            max_experiments=4,
            protocol=(
                StudyProtocol.PPO_SHARED_CASH_HOLDING_DURATION
                if version == 6
                else StudyProtocol.PPO_HOLDING_DURATION
            ),
            research_question=(
                PPO_SHARED_CASH_HOLDING_DURATION_SELECTION_RULE
                if version == 6
                else PPO_HOLDING_DURATION_SELECTION_RULE
            ),
        )
    return study_plan(**fields)


@pytest.mark.parametrize("version", [2, 3, 5, 6])
@pytest.mark.parametrize(
    "field", ["final_evaluation_start", "final_evaluation_stop_exclusive"]
)
@pytest.mark.parametrize(
    "alias", [_TruthTrap, _InequalityTrap, _PlainAlias, _ComparisonTrap]
)
def test_final_timestamp_text_rejects_non_native_before_hooks(version, field, alias):
    plan = _versioned_study(version)
    value = alias(getattr(plan, field))
    with pytest.raises(ContractViolationError, match=field):
        replace(plan, **{field: value})


@pytest.mark.parametrize("version", [1, 4])
@pytest.mark.parametrize(
    "field,value",
    [
        ("final_evaluation_start", _FINAL_START),
        ("final_evaluation_stop_exclusive", _FINAL_STOP),
    ],
)
@pytest.mark.parametrize("alias", [_TruthTrap, _ComparisonTrap, _InequalityTrap])
def test_forbidden_final_window_rejected_without_text_hooks(
    version, field, value, alias
):
    plan = _versioned_study(version)
    with pytest.raises(ContractViolationError, match="forbids final evaluation"):
        replace(plan, **{field: alias(value)})


@pytest.mark.parametrize("version", range(1, 7))
def test_native_final_window_schema_control(version):
    plan = _versioned_study(version)
    payload = plan.to_payload()
    if version in (2, 3, 5, 6):
        assert type(plan.final_evaluation_start) is str
        assert type(plan.final_evaluation_stop_exclusive) is str
        assert payload["final_evaluation_start"] == _FINAL_START
        assert payload["final_evaluation_stop_exclusive"] == _FINAL_STOP
    else:
        assert plan.final_evaluation_start is None
        assert plan.final_evaluation_stop_exclusive is None
    assert (
        plan.digest
        == sha256(
            json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
    )


@pytest.mark.parametrize("version", range(1, 8))
def test_native_training_layout_preserves_legacy_and_current_schema(version):
    fields = {"schema_version": f"resolved_run_config_v{version}"}
    if version >= 2:
        fields["ppo_observation_schema"] = PPO_OBSERVATION_SCHEMA
    config = replace(resolved_config(), ppo_training_layout="sequential", **fields)
    assert type(config.ppo_training_layout) is str
    payload = config.to_payload()
    if version <= 2:
        assert "ppo_training_layout" not in payload
    else:
        assert payload["ppo_training_layout"] == "sequential"
    raw = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    assert config.digest == sha256(raw).hexdigest()
