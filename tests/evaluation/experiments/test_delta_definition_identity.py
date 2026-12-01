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
