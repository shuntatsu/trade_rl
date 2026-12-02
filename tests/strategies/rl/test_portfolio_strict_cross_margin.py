"""Joint PPO's explicit numeric targets use the same strict margin ledger."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from tests.strategies.rl.test_portfolio_env import _dataset, _env, _risk
from tests.strategies.rl.test_portfolio_native_fixed_carry import (
    _dataset as native_dataset,
)
from tests.strategies.rl.test_portfolio_native_fixed_carry import (
    _environment,
)
from trade_rl.simulation import ExecutionCostConfig
from trade_rl.strategies.rl.portfolio_env import (
    ACTION_HOLD,
    ACTION_LONG,
    ACTION_SHORT,
    SharedPortfolioGymEnv,
)
from trade_rl.strategies.rl.portfolio_transform import (
    PortfolioObservationTransform,
    fit_portfolio_observation_transform,
)


def _cost():
    return replace(
        ExecutionCostConfig.zero(),
        margin_mode="cross_strict",
        max_leverage=2.0,
        maintenance_margin_rate=0.1,
        fee_rate=0.001,
        partial_fill_carry=False,
    )


@pytest.mark.parametrize("native", [False, True])
def test_joint_leveraged_action_reward_hold_and_terminal_settlement(native):
    cost = _cost()
    risk = replace(_risk(), max_gross=2.0, max_abs_weight=1.2)
    if native:
        data = native_dataset(funding=False)
        base = _environment(data, cost=cost)
        env = SharedPortfolioGymEnv(
            data,
            start_index=0,
            stop_index=5,
            bound=base.bound,
            target_abs_weights=(0.8, 0.8),
            execution_cost=cost,
            risk_config=risk,
            native_fixed_linear_carry=True,
        )
    else:
        data = _dataset(symbols=("AAA", "BBB"))
        env = _env(
            data, execution_cost=cost, risk_config=risk, target_abs_weights=(0.8, 0.8)
        )
    transform = fit_portfolio_observation_transform(env)
    assert (
        PortfolioObservationTransform.from_payload(
            transform.to_payload(), expected_digest=transform.digest
        )
        == transform
    )
    env.reset(seed=42)
    _, reward, done, truncated, _ = env.step(np.array([ACTION_LONG, ACTION_SHORT]))
    assert not done and not truncated and env._session is not None
    expected = (Fraction(4), Fraction(-2)) if native else (Fraction(8), Fraction(-8))
    assert env._session.book.exact_quantities == expected
    assert env._session.book.margin_used == 800.0
    assert env._session.book.portfolio_value == pytest.approx(998.4)
    assert reward == pytest.approx(-0.0016)
    rewards = [reward]
    while not done:
        _, reward, done, truncated, info = env.step(
            np.array([ACTION_HOLD, ACTION_HOLD])
        )
        rewards.append(reward)
        if not done:
            assert env._session.book.exact_quantities == expected
    assert not truncated and info["settlement_complete"]
    assert env._session.book.exact_quantities == (0, 0)
    assert env._session.book.portfolio_value == pytest.approx(996.8)
    assert sum(rewards) == pytest.approx(-0.0032)
