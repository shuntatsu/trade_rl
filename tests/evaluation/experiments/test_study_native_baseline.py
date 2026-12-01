from dataclasses import fields

import pytest

from tests.evaluation.experiments.test_contracts import resolved_config, study_plan
from trade_rl.evaluation.experiments.contracts.run import ResolvedRunConfig
from trade_rl.evaluation.experiments.errors import ContractViolationError


class _RewrittenBaseline(ResolvedRunConfig):
    def to_payload(self) -> dict[str, object]:
        payload = super().to_payload()
        payload["ppo_seed"] = 999
        return payload


def test_study_rejects_baseline_with_overridden_serialization() -> None:
    baseline = resolved_config()
    rewritten = _RewrittenBaseline(
        **{f.name: getattr(baseline, f.name) for f in fields(baseline)}
    )
    assert rewritten.ppo_seed == 2
    assert rewritten.to_payload()["ppo_seed"] == 999
    with pytest.raises(ContractViolationError, match="baseline_config"):
        study_plan(baseline_config=rewritten)


def test_study_keeps_native_baseline_payload() -> None:
    baseline = resolved_config()
    plan = study_plan(baseline_config=baseline)
    assert plan.to_payload()["baseline_config"] == baseline.to_payload()
    assert plan.baseline_config is baseline
