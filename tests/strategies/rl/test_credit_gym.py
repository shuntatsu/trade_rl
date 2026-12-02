"""Synthetic credit Gym contracts against the sole exact credit session."""

from dataclasses import replace
from fractions import Fraction as F

import numpy as np
import pytest

from tests.simulation.test_credit_target_session import _config, _session, _tape
from trade_rl.risk.pretrade import PreTradeRiskConfig
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid


def _risk_config(**kw):
    return _config(
        **(
            {
                "risk_config": PreTradeRiskConfig(
                    max_gross=1.0,
                    max_abs_weight=0.5,
                    max_turnover=None,
                    drawdown_start=1.0,
                    drawdown_stop=1.0,
                ),
                "price_buffer_rate": F(1, 5),
            }
            | kw
        )
    )


def _grid():
    return ExposureActionGrid(
        ("AAA", "BBB"), ((-0.5, 0.0, 0.5), (-0.5, -0.25, 0.0, 0.25, 0.5))
    )


def _env(tape=None, policy=None, limits=None, config=None, grid=None, **kw):
    from trade_rl.strategies.rl.credit_env import CreditPortfolioGymEnv

    if tape is None:
        tape, policy, limits = _tape()
    return CreditPortfolioGymEnv(
        tape,
        policy,
        limits,
        expected_tape_digest=tape.digest,
        expected_policy_digest=policy.digest,
        config=config or _risk_config(),
        exposure_grid=grid or _grid(),
        **kw,
    )


def test_credit_gym_matches_exact_session_receipts_and_equity():
    tape, policy, limits = _tape(prices=(100, 100, 110, 110, 110))
    config = _risk_config()
    env = _env(tape, policy, limits, config)
    direct = _session(tape, policy, limits, config)
    obs, info = env.reset(seed=1)
    assert info["environment_digest"] == env.environment_digest
    np.testing.assert_array_equal(env.action_space.nvec, [4, 6])
    assert env.observation_space.contains(obs)
    total = F(0)
    for codes, targets in [
        ([3, 2], (0.5, -0.25)),
        ([0, 0], (None, None)),
        ([0, 0], (None, None)),
    ]:
        step = direct.step_weights(targets)
        obs, reward, done, truncated, info = env.step(codes)
        assert env.state.digest == direct.state.digest
        assert step.payload() == info["step_receipt"]
        assert step.digest == info["step_digest"]
        assert float(step.reward) == reward and not truncated
        assert env.observation_space.contains(obs)
        total += step.reward
    assert done and info["settlement_complete"]
    assert total == (env.state.account.credit.account.equity_quote - 1000) / 1000


def test_observation_and_intents_are_causal_and_reset_is_exact():
    a, p, limits = _tape(prices=(100, 100, 110, 110, 110))
    b, p2, l2 = _tape(prices=(100, 100, 150, 150, 150))
    x, y = _env(a, p, limits), _env(b, p2, l2)
    obs, _ = x.reset()
    other, _ = y.reset()
    np.testing.assert_array_equal(obs, other)
    initial = x.state.digest
    obs1, r1, _, _, i1 = x.step([3, 0])
    obs2, r2, _, _, i2 = y.step([3, 0])
    np.testing.assert_array_equal(obs1, obs2)
    assert r1 == r2
    assert (
        i1["step_receipt"]["transitions"][0]["submitted_orders"]
        == i2["step_receipt"]["transitions"][0]["submitted_orders"]
    )
    assert x.environment_digest != y.environment_digest
    reset, _ = x.reset(seed=99)
    assert x.state.digest == initial
    np.testing.assert_array_equal(reset, obs)


def test_observations_include_debt_interest_and_prior_observed_rates():
    from trade_rl.strategies.rl.credit_env import ACCOUNT_FIELDS, ASSET_FIELDS

    tape, policy, limits = _tape(rates=(F(1, 10), F(365, 100), F(0)))
    env = _env(tape, policy, limits)
    env.reset()
    obs, _, _, _, _ = env.step([1, 0])
    a = dict(zip(ASSET_FIELDS, obs[: len(ASSET_FIELDS)], strict=True))
    assert a["principal_units"] == 5
    assert a["interest_units"] == 0
    assert a["next_annual_borrow_rate"] == pytest.approx(3.65)
    obs, _, _, _, _ = env.step([0, 0])
    a = dict(zip(ASSET_FIELDS, obs[: len(ASSET_FIELDS)], strict=True))
    account = dict(zip(ACCOUNT_FIELDS, obs[2 * len(ASSET_FIELDS) :], strict=True))
    assert a["interest_units"] == pytest.approx(0.05)
    assert a["remaining_debt_limit_units"] == pytest.approx(4.95)
    assert account["quote_next_annual_borrow_rate"] == pytest.approx(0.1)
    assert account["equity_per_capital"] == pytest.approx(0.995)


def test_incomplete_settlement_is_a_poisoned_learning_endpoint():
    from trade_rl.strategies.rl.credit_env import IncompleteCreditSettlement

    tape, policy, limits = _tape(terminal_capacity=F(0))
    env = _env(tape, policy, limits)
    env.reset()
    env.step([3, 0])
    env.step([0, 0])
    with pytest.raises(IncompleteCreditSettlement) as err:
        env.step([0, 0])
    assert err.value.result.after.digest == env.state.digest
    assert not err.value.result.objective_endpoint_valid
    assert env.state.account.credit.account.balance("AAA").free == 5
    with pytest.raises(RuntimeError):
        env.step([0, 0])


def test_context_and_action_space_fail_closed_before_transition():
    tape, policy, limits = _tape()
    with pytest.raises(ValueError):
        _env(tape, policy, limits, _config())
    with pytest.raises(ValueError):
        _env(
            tape,
            policy,
            limits,
            grid=ExposureActionGrid(("BBB", "AAA"), ((-0.5, 0.0, 0.5),) * 2),
        )
    with pytest.raises(ValueError):
        _env(
            tape,
            policy,
            limits,
            grid=ExposureActionGrid(("AAA", "BBB"), ((-1.0, 0.0, 0.5),) * 2),
        )
    env = _env()
    with pytest.raises(RuntimeError):
        env.step([0, 0])
    env.reset()
    initial = env.state.digest
    for action in ([0.0, 0], [True, 0], [-1, 0], [4, 0], [0], [0, 0, 0]):
        with pytest.raises((TypeError, ValueError)):
            env.step(action)
        assert env.state.digest == initial
    env._config = replace(env._config, allow_borrow=False)
    with pytest.raises(ValueError, match="context"):
        env.step([0, 0])
    assert env.state.digest == initial
    env = _env()
    env.reset()
    env.action_space.nvec[0] += 1
    with pytest.raises(ValueError, match="space"):
        env.step([0, 0])


def test_real_sb3_ppo_learning_and_checkpoint_smoke(tmp_path):
    pytest.importorskip("torch")
    sb3 = pytest.importorskip("stable_baselines3")
    from gymnasium.utils.env_checker import check_env

    tape, policy, limits = _tape(count=8)
    env = _env(tape, policy, limits, _risk_config(terminal_reserve_events=2))
    check_env(env, skip_render_check=True)
    model = sb3.PPO(
        "MlpPolicy",
        env,
        n_steps=8,
        batch_size=4,
        n_epochs=1,
        seed=7,
        device="cpu",
        verbose=0,
    )
    before = {
        name: value.detach().clone() for name, value in model.policy.named_parameters()
    }
    model.learn(total_timesteps=16)
    assert model.num_timesteps == 16
    assert any(
        not value.detach().equal(before[name])
        for name, value in model.policy.named_parameters()
    )
    path = tmp_path / "synthetic-credit-ppo"
    model.save(path)
    # Self-created synthetic checkpoint only; not an authenticated bundle.
    loaded = sb3.PPO.load(path, device="cpu")
    from trade_rl.strategies.rl.credit_replay import replay_credit_actor

    a = replay_credit_actor(
        env, lambda obs: model.predict(obs, deterministic=True)[0], require_settled=True
    )
    b = replay_credit_actor(
        env,
        lambda obs: loaded.predict(obs, deterministic=True)[0],
        require_settled=True,
    )
    assert a.digest == b.digest and a.comparable
    assert len(a.actions) == 5


def test_fresh_actor_replay_keeps_exact_receipts_and_invalid_terminal():
    from trade_rl.strategies.rl.credit_env import IncompleteCreditSettlement
    from trade_rl.strategies.rl.credit_replay import replay_credit_actor

    tape, policy, limits = _tape()
    env = _env(tape, policy, limits)
    env.reset()
    before = env.state.digest

    def actor():
        actions = iter(([3, 0], [0, 0], [0, 0]))
        return lambda obs: next(actions)

    result = replay_credit_actor(env, actor())
    twin = replay_credit_actor(env, actor())
    assert result.digest == twin.digest
    assert result.payload() == twin.payload()
    assert result.total_reward == 0 and result.comparable
    assert env.state.digest == before
    tape, policy, limits = _tape(terminal_capacity=F(0))
    env = _env(tape, policy, limits)
    result = replay_credit_actor(env, actor())
    assert not result.comparable and not result.settlement_complete
    assert result.end_index == tape.events[-1].index
    assert (
        result.terminal_state_payload["account"]["credit"]["account"]["balances"][1][
            "free"
        ]
        == "5"
    )
    with pytest.raises(IncompleteCreditSettlement):
        replay_credit_actor(env, actor(), require_settled=True)


def test_observation_numeric_failure_after_commit_poisoned():
    from tests.simulation.test_credit_event import _row
    from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape

    tape, policy, limits = _tape()
    events = list(tape.events)
    # Finite for the exact ledger, outside float32; no trade needed.
    events[1] = replace(
        events[1], rows=(_row("AAA", 100, capacity=F(10**40)), events[1].rows[1])
    )
    env = _env(CreditEventTape(tuple(events)), policy, limits)
    env.reset()
    with pytest.raises(ValueError, match="representable"):
        env.step([0, 0])
    assert env.state.account.mark_index == 1
    with pytest.raises(RuntimeError, match="reset"):
        env.step([0, 0])


@pytest.mark.parametrize("aaa", range(4))
@pytest.mark.parametrize("bbb", range(6))
def test_every_heterogeneous_action_maps_to_native_weight_targets(aaa, bbb):
    tape, policy, limits = _tape()
    config = _risk_config()
    env = _env(tape, policy, limits, config)
    direct = _session(tape, policy, limits, config)
    env.reset()
    grid = _grid()
    expected = tuple(
        None if code == 0 else levels[code - 1]
        for levels, code in zip(grid.signed_targets, (aaa, bbb), strict=True)
    )
    result = direct.step_weights(expected)
    _, reward, _, _, info = env.step(np.array([aaa, bbb], dtype=np.int64))
    assert info["step_digest"] == result.digest
    assert reward == float(result.reward)


def test_quote_borrow_interest_and_headroom_are_observed_not_synthesized():
    from trade_rl.strategies.rl.credit_env import ACCOUNT_FIELDS, ASSET_FIELDS

    tape, policy, limits = _tape(rates=(F(365, 100), F(0), F(0)))
    config = _risk_config(
        price_buffer_rate=F(0),
        risk_config=PreTradeRiskConfig(
            max_gross=1.5,
            max_abs_weight=1.5,
            max_turnover=None,
            drawdown_start=1.0,
            drawdown_stop=1.0,
        ),
    )
    grid = ExposureActionGrid(("AAA", "BBB"), ((-1.5, 0.0, 1.5), (-0.5, 0.0, 0.5)))
    env = _env(tape, policy, limits, config, grid)
    env.reset()
    obs, _, _, _, _ = env.step([3, 0])
    row = dict(zip(ACCOUNT_FIELDS, obs[2 * len(ASSET_FIELDS) :], strict=True))
    assert row["quote_principal_per_capital"] == 0.5
    assert row["quote_free_per_capital"] == 0.0
    assert row["quote_remaining_debt_limit_per_capital"] == 0.5
    obs, _, _, _, _ = env.step([0, 0])
    row = dict(zip(ACCOUNT_FIELDS, obs[2 * len(ASSET_FIELDS) :], strict=True))
    assert row["quote_interest_per_capital"] == pytest.approx(0.005)
    assert row["aggregate_debt_headroom_per_capital"] == pytest.approx(0.49)
    assert row["equity_per_capital"] == pytest.approx(0.995)
    _, _, done, _, info = env.step(env.flat_action)
    assert done and info["settlement_complete"]
    assert env.state.account.credit.account.balance("USDT").debt == 0


def test_flat_actor_is_exact_cash_baseline_and_replay_rejects_nonboolean_policy():
    from trade_rl.strategies.rl.credit_replay import replay_credit_actor

    env = _env()
    result = replay_credit_actor(env, lambda obs: env.flat_action)
    assert result.comparable and result.total_reward == 0
    assert result.final_equity_quote == env.initial_quote
    assert result.actions == (env.flat_action,) * 3
    with pytest.raises(ValueError):
        replay_credit_actor(env, lambda obs: env.flat_action, require_settled=1)
