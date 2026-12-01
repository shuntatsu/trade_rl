"""Independent wire identity oracle for the public delta verifier."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from tests.evaluation.experiments.test_delta import (
    _definition,
    _loaded_evidence,
    _plan,
    _resolved,
)
from trade_rl.evaluation.experiments.contracts import ControlledFactor
from trade_rl.evaluation.experiments.delta import (
    ControlledVerificationStatus,
    verify_controlled_delta,
)


@pytest.mark.parametrize("field", ["rule_exit_threshold", "forecast_exit_threshold"])
@pytest.mark.parametrize(
    "actual", [0.0, -0.0], ids=["actual-positive", "actual-negative"]
)
@pytest.mark.parametrize(
    "declared_value", [0.0, -0.0], ids=["declared-positive", "declared-negative"]
)
def test_definition_binding_distinguishes_signed_zero(
    field: str, actual: float, declared_value: float
) -> None:
    base = _resolved()
    plan = _plan(base)
    baseline = _loaded_evidence(base, plan)
    candidate = replace(base, **{field: actual})
    declared = replace(base, **{field: declared_value})
    factor = (
        ControlledFactor.RULE_THRESHOLDS
        if field == "rule_exit_threshold"
        else ControlledFactor.FORECAST_THRESHOLDS
    )
    definition = _definition(
        plan=plan, baseline=baseline, factor=factor, candidate=declared
    )
    evidence = _loaded_evidence(candidate, plan)
    expected = json.dumps(declared_value)
    observed = json.dumps(actual)
    assert actual == 0.0
    verification = verify_controlled_delta(
        plan=plan, definition=definition, baseline=baseline, candidate=evidence
    )
    assert verification.changed_paths == ((field,),)
    if observed == expected:
        assert verification.status is ControlledVerificationStatus.CONTROLLED
        assert verification.violations == ()
    else:
        assert verification.status is ControlledVerificationStatus.INVALID
        assert verification.violations == (
            "candidate evidence does not match the frozen definition",
        )


@pytest.mark.parametrize(
    "field, actual, declared",
    [
        ("max_turnover", 0, 0.0),
        ("max_turnover", 0.0, -0.0),
        ("fail_closed_tolerance", 0, 0.0),
        ("fail_closed_tolerance", -0.0, 0.0),
    ],
)
def test_definition_binding_preserves_nested_numeric_identity(field, actual, declared):
    original = _resolved()
    risk = original.pretrade_risk_config
    assert risk is not None
    base = replace(original, pretrade_risk_config=replace(risk, **{field: actual}))
    plan = _plan(base)
    baseline = _loaded_evidence(base, plan)
    actual_candidate = replace(base, rule_entry_threshold=0.2)
    expected_candidate = replace(
        actual_candidate, pretrade_risk_config=replace(risk, **{field: declared})
    )
    evidence = _loaded_evidence(actual_candidate, plan)
    factor = ControlledFactor.RULE_THRESHOLDS
    control = _definition(
        plan=plan, baseline=baseline, factor=factor, candidate=actual_candidate
    )
    assert (
        verify_controlled_delta(
            plan=plan, definition=control, baseline=baseline, candidate=evidence
        ).status
        is ControlledVerificationStatus.CONTROLLED
    )
    definition = _definition(
        plan=plan, baseline=baseline, factor=factor, candidate=expected_candidate
    )
    assert json.dumps(actual) != json.dumps(declared)
    result = verify_controlled_delta(
        plan=plan, definition=definition, baseline=baseline, candidate=evidence
    )
    assert result.status is ControlledVerificationStatus.INVALID
    assert (
        "candidate evidence does not match the frozen definition" in result.violations
    )
