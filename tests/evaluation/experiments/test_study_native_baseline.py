from dataclasses import fields

import pytest

from tests.evaluation.experiments.test_contracts import resolved_config, study_plan
from trade_rl.evaluation.experiments.contracts.experiment import (
    ControlledFactor,
    ExperimentDefinition,
)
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


def _definition(config):
    return ExperimentDefinition(
        study_digest="a" * 64,
        sequence=1,
        hypothesis="Synthetic nested identity control",
        baseline_evidence_digest="b" * 64,
        factor=ControlledFactor.FEATURE_SET,
        candidate_requested_config_digest="c" * 64,
        candidate_config=config,
    )


class _ClassTrap:
    @property
    def __class__(self):
        raise AssertionError("class hook before exact Run admission")


class _ClassAlias:
    @property
    def __class__(self):
        return ResolvedRunConfig

    def __getattr__(self, name):
        raise AssertionError("field access before exact Run admission")


@pytest.mark.parametrize("owner", ["study", "experiment"])
@pytest.mark.parametrize("kind", ["alias", "trap"])
def test_nested_run_rejects_class_hooks(owner, kind):
    value = _ClassAlias() if kind == "alias" else _ClassTrap()
    with pytest.raises(
        ContractViolationError,
        match="baseline_config" if owner == "study" else "candidate_config",
    ):
        if owner == "study":
            study_plan(baseline_config=value)
        else:
            _definition(value)


def test_experiment_rejects_candidate_with_overridden_serialization():
    native = resolved_config()
    rewritten = _RewrittenBaseline(
        **{f.name: getattr(native, f.name) for f in fields(native)}
    )
    assert rewritten.ppo_seed == 2
    assert rewritten.to_payload()["ppo_seed"] == 999
    with pytest.raises(ContractViolationError, match="candidate_config"):
        _definition(rewritten)


def test_experiment_keeps_native_candidate_payload():
    native = resolved_config()
    definition = _definition(native)
    assert definition.candidate_config is native
    assert definition.to_payload()["candidate_config"] == native.to_payload()
