"""Synthetic immutable text contract counterexamples."""

import json
from dataclasses import replace
from hashlib import sha256

import pytest

from tests.evaluation.experiments.test_contract_native_rosters import _freeze
from tests.evaluation.experiments.test_contracts import resolved_config, study_plan
from trade_rl.evaluation.experiments.errors import ContractViolationError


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
