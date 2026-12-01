"""Synthetic checks for the holding Study research-question admission boundary."""

import json
from pathlib import Path

import pytest

from tests.evaluation.experiments.test_evidence import _dataset
from tests.evaluation.experiments.test_ppo_holding_protocol import (
    _holding_config,
    _holding_final_window,
)
from trade_rl.data import publish_market_dataset_artifact
from trade_rl.evaluation.experiments import (
    ContractViolationError,
    ControlledFactor,
    create_study,
)


class _QuestionAlias(str):
    def strip(self, chars=None):
        return "Substituted question"


class _ClassHook:
    @property
    def __class__(self):
        raise RuntimeError("foreign class hook")


@pytest.mark.parametrize(
    "protocol", ["ppo_holding_duration_v1", "ppo_shared_cash_holding_duration_v2"]
)
@pytest.mark.parametrize("kind", ["alias", "class-hook", "blank"])
def test_holding_study_rejects_foreign_question(tmp_path: Path, protocol, kind):
    dataset_root = tmp_path / "dataset"
    publish_market_dataset_artifact(dataset_root, _dataset())
    question = {
        "alias": _QuestionAlias("Original question"),
        "class-hook": _ClassHook(),
        "blank": "  ",
    }[kind]
    root = tmp_path / "study"
    with pytest.raises(ContractViolationError, match="research_question is required"):
        create_study(
            root,
            dataset_root=dataset_root,
            research_question=question,
            baseline_config=_holding_config(),
            ppo_seeds=(2, 5, 9, 13, 17),
            allowed_factors=(ControlledFactor.PPO_MINIMUM_HOLD,),
            max_experiments=4,
            n_bootstrap=32,
            bootstrap_seed=17,
            protocol=protocol,
            **_holding_final_window(),
        )
    assert not (root / "plan.json").exists()


@pytest.mark.parametrize(
    "protocol", ["ppo_holding_duration_v1", "ppo_shared_cash_holding_duration_v2"]
)
@pytest.mark.parametrize("already_suffixed", [False, True])
def test_native_question_preserves_selection_rule(
    tmp_path: Path, protocol, already_suffixed
):
    from trade_rl.evaluation.experiments.contracts.study import (
        PPO_HOLDING_DURATION_SELECTION_RULE,
        PPO_SHARED_CASH_HOLDING_DURATION_SELECTION_RULE,
    )

    rule = (
        PPO_SHARED_CASH_HOLDING_DURATION_SELECTION_RULE
        if protocol == "ppo_shared_cash_holding_duration_v2"
        else PPO_HOLDING_DURATION_SELECTION_RULE
    )
    expected = f"Original question\n\n{rule}"
    question = f"  {expected if already_suffixed else 'Original question'}  "
    dataset_root = tmp_path / "dataset"
    publish_market_dataset_artifact(dataset_root, _dataset())
    snapshot = create_study(
        tmp_path / "study",
        dataset_root=dataset_root,
        research_question=question,
        baseline_config=_holding_config(),
        ppo_seeds=(2, 5, 9, 13, 17),
        allowed_factors=(ControlledFactor.PPO_MINIMUM_HOLD,),
        max_experiments=4,
        n_bootstrap=32,
        bootstrap_seed=17,
        protocol=protocol,
        **_holding_final_window(),
    )
    assert type(snapshot.plan.research_question) is str
    assert snapshot.plan.research_question == expected
    persisted = json.loads(
        (tmp_path / "study" / "plan.json").read_text(encoding="utf-8")
    )
    assert persisted["research_question"] == expected
    from trade_rl.evaluation.experiments import inspect_study

    reconstructed = inspect_study(tmp_path / "study").plan
    assert reconstructed.research_question == expected
    assert reconstructed.digest == snapshot.plan.digest


@pytest.mark.parametrize("kind", ["alias", "class-hook", "empty"])
def test_direct_study_plan_rejects_foreign_or_empty_question(kind):
    from tests.evaluation.experiments.test_contracts import study_plan

    question = {
        "alias": _QuestionAlias("Original question"),
        "class-hook": _ClassHook(),
        "empty": "",
    }[kind]
    with pytest.raises(ContractViolationError, match="research_question"):
        study_plan(research_question=question)
