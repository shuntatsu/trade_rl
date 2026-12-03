"""Published dynamic lending and actual synthetic PPO replay."""

from dataclasses import replace
from fractions import Fraction as F

import numpy as np
import pytest

from tests.evaluation.test_credit_dataset_binding import _rebind
from tests.simulation.test_credit_dynamic_borrowing import _dynamic, _terms
from tests.simulation.test_credit_event import DAY, _state
from tests.strategies.rl.test_credit_bundle import _config as _training
from tests.strategies.rl.test_credit_features import _data
from tests.strategies.rl.test_credit_gym import _grid, _risk_config
from trade_rl.data import publish_market_dataset_artifact
from trade_rl.evaluation.credit_dataset import (
    build_published_credit_gym,
    credit_tape_provenance,
)
from trade_rl.evaluation.runs.credit_published import PublishedCreditInputs
from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape


def _publish(root, *, shift=0, wrong_mask=False):
    ds, old, _, _ = _data(shift=shift)
    state = _state(_dynamic())
    policy = state.policy
    limits = state.account.credit.policy
    tape = CreditEventTape(
        tuple(
            replace(
                e,
                dataset_id=state.account.dataset_id,
                policy_digest=policy.digest,
                next_annual_rates=(F(0),) * 3,
                borrowing=_terms(
                    e.index,
                    caps=(1000, 3 if e.index == 1 else 10, 20),
                    buy=(e.index != 1, True),
                    sell=(e.index != 1, True),
                ),
            )
            for e in old.events
        )
    )
    mask = np.asarray(
        [e.borrowing.sell_borrow_allowed for e in tape.events], dtype=bool
    )
    if wrong_mask:
        mask[1, 0] = True
    ds = replace(
        ds,
        identity_payload_json=None,
        borrow_rate=np.zeros((4, 2)),
        borrow_available=mask,
    )
    ds = ds.with_content_identity(credit_tape_provenance(tape, policy))
    tape, policy = _rebind(tape, policy, ds.dataset_id)
    artifact = publish_market_dataset_artifact(root, ds)
    return PublishedCreditInputs(
        artifact.root, artifact.artifact_digest, tape, tape.digest, policy
    ), limits


def test_dynamic_published_mask_and_exact_tape_pin(tmp_path):
    from trade_rl.evaluation.runs.credit_published import build_published_credit_env

    inp, limits = _publish(tmp_path / "good")
    env = build_published_credit_env(
        inp, limits=limits, config=_risk_config(), exposure_grid=_grid()
    )
    env.reset()
    obs, _, _, _, info = env.step([1, 0])
    assert env.observation_space.contains(obs)
    assert env.state.account.credit.account.balance("AAA").debt == 0
    assert env.state.account.credit.borrowing == inp.tape.events[1].borrowing
    assert (
        info["step_receipt"]["transitions"][0]["event"]["fills"][0]["outcome"]
        == "unaffordable"
    )
    wrong, limits2 = _publish(tmp_path / "wrong", wrong_mask=True)
    with pytest.raises(ValueError, match="borrowing direction"):
        build_published_credit_env(
            wrong, limits=limits2, config=_risk_config(), exposure_grid=_grid()
        )
    # Recompute the outer tape pin, but leave the independent Dataset preimage unchanged.
    event = inp.tape.events[1]
    altered = CreditEventTape(
        (
            inp.tape.events[0],
            replace(
                event,
                borrowing=replace(
                    event.borrowing, max_debt_units=(F(1000), F(9), F(20))
                ),
            ),
            *inp.tape.events[2:],
        )
    )
    with pytest.raises(ValueError, match="provenance"):
        build_published_credit_gym(
            dataset_artifact_root=inp.dataset_artifact_root,
            expected_dataset_artifact_digest=inp.expected_dataset_artifact_digest,
            tape_payload=altered.payload(),
            expected_tape_digest=altered.digest,
            policy=inp.policy,
            limits=limits,
            config=_risk_config(),
            exposure_grid=_grid(),
        )


def test_real_dynamic_credit_published_ppo_bundle_and_replay(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.evaluation.runs import build_candidate_run_provenance
    from trade_rl.evaluation.runs.credit_published import (
        CreditComparisonPlan,
        fit_published_credit_ppo,
        run_published_credit_comparison,
    )

    train, limits = _publish(tmp_path / "train")
    later, _ = _publish(tmp_path / "later", shift=10 * DAY)
    root = tmp_path / "bundle"
    config = _risk_config()
    grid = _grid()
    fit = fit_published_credit_ppo(
        root,
        train,
        limits=limits,
        config=config,
        exposure_grid=grid,
        training_config=_training(),
        use_fitted_features=True,
    )
    assert fit.actor_steps == 8 and fit.completed_episodes == 4
    prov = build_candidate_run_provenance(research_context_digest="9" * 64)
    plan = CreditComparisonPlan(
        train,
        later,
        limits,
        config,
        grid,
        fit.manifest_digest,
        "9" * 64,
        prov["implementation_digest"],
        prov["runtime_environment_digest"],
        _training(),
        True,
    )
    result = run_published_credit_comparison(
        plan, bundle_root=root, expected_plan_digest=plan.digest
    )
    assert result.baseline.total_reward == 0 and result.candidate.comparable
    assert result.candidate.manifest_digest == fit.manifest_digest
    assert result.baseline.environment_digest == result.candidate.environment_digest
    assert (
        run_published_credit_comparison(
            plan, bundle_root=root, expected_plan_digest=plan.digest
        ).digest
        == result.digest
    )
