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
from trade_rl.evaluation.experiments.errors import ContractViolationError
from trade_rl.strategies.rl.intent import PPO_OBSERVATION_SCHEMA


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


@pytest.mark.parametrize(
    "field", ["final_evaluation_start", "final_evaluation_stop_exclusive"]
)
@pytest.mark.parametrize("alias", [_TruthTrap, _InequalityTrap, _PlainAlias])
def test_final_timestamp_text_rejects_non_native_before_hooks(field, alias):
    fields = {
        "schema_version": "controlled_study_plan_v2",
        "final_evaluation_start": "2026-03-01T00:00:00.000000000",
        "final_evaluation_stop_exclusive": "2026-04-01T00:00:00.000000000",
    }
    value = alias(fields[field])
    with pytest.raises(ContractViolationError, match=field):
        study_plan(**{**fields, field: value})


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
