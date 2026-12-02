"""Synthetic product-wallet PPO contracts: exact accounting, risk and causality."""

from dataclasses import replace
from fractions import Fraction as F

import numpy as np
import pytest

from tests.simulation.test_hyperliquid_event import MS, _market, _row
from tests.simulation.test_hyperliquid_local_account import HOUR, _state
from trade_rl.risk.pretrade import PreTradeRiskConfig
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid


def _tape(*, prices=(1000, 1000, 1100, 1100), capacities=None, fee=F(1, 1000)):
    from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape

    s = _state(leverage=5, timestamp=HOUR - MS)
    capacities = capacities or (F(10),) * len(prices)
    events = tuple(
        _market(
            s,
            stamp=HOUR + (i - 1) * MS,
            index=i,
            rows=(_row(mark=F(p), capacity=c, fee=fee),),
        )
        for i, (p, c) in enumerate(zip(prices, capacities, strict=True))
    )
    return HyperliquidEventTape(events), s.hyperliquid_rules


def _config(*, risk=None, reserve=1):
    from trade_rl.simulation.stateful.hyperliquid_session import (
        HyperliquidSessionConfig,
    )

    return HyperliquidSessionConfig(
        initial_wallet=F(1000),
        selected_leverages=(5,),
        risk_config=risk
        or PreTradeRiskConfig(
            max_gross=2.0,
            max_abs_weight=2.0,
            max_turnover=None,
            drawdown_start=1.0,
            drawdown_stop=1.0,
        ),
        price_buffer_rate=F(1, 100),
        fee_rate_ceiling=F(1, 1000),
        terminal_reserve_events=reserve,
    )


def _env(tape=None, rules=None, config=None, grid=None):
    from trade_rl.strategies.rl.hyperliquid_env import HyperliquidPortfolioGymEnv

    if tape is None:
        tape, rules = _tape()
    return HyperliquidPortfolioGymEnv(
        tape,
        rules,
        expected_tape_digest=tape.digest,
        config=config or _config(),
        exposure_grid=grid or ExposureActionGrid(("BTC",), ((-1.0, 0.0, 1.0),)),
    )


def test_wallet_session_and_gym_use_identical_transition():
    from trade_rl.simulation.stateful.hyperliquid_session import (
        HyperliquidPortfolioSession,
    )

    tape, rules = _tape()
    config = _config()
    direct = HyperliquidPortfolioSession(
        tape, rules, config=config, expected_tape_digest=tape.digest
    )
    env = _env(tape, rules, config)
    obs, info = env.reset()
    assert env.observation_space.contains(obs)
    assert info["tape_digest"] == tape.digest
    a = direct.step((1.0,))
    obs, r, done, truncated, info = env.step([3])
    # 1 BTC, actual fee 1, funding 900 * .001; real wallet not sale proceeds.
    assert r == pytest.approx(-0.0019)
    assert direct.account.account.wallet_quote == F(9981, 10)
    assert env.account == direct.account
    assert info["step_digest"] == a.digest
    assert not done and not truncated
    assert env.observation_space.contains(obs)
    b = direct.step((None,))
    obs, r, done, truncated, info = env.step([0])
    assert info["step_digest"] == b.digest
    assert done and not truncated
    assert info["settlement_complete"] and info["objective_endpoint_valid"]
    assert env.account == direct.account
    assert env.account.account.positions[0].quantity == 0
    assert env.account.account.wallet_quote == F(1097)
    assert r == pytest.approx(0.0989)
    assert a.reward + b.reward == F(97, 1000)


def test_hold_keeps_exact_quantity_until_terminal():
    from trade_rl.simulation.stateful.hyperliquid_session import (
        HyperliquidPortfolioSession,
    )

    tape, rules = _tape(prices=(1000, 1000, 1100, 1200, 1200))
    s = HyperliquidPortfolioSession(
        tape, rules, config=_config(), expected_tape_digest=tape.digest
    )
    s.step((1.0,))
    p = s.account.account.positions[0]
    second = s.step((None,))
    assert s.account.account.positions[0].quantity == p.quantity == 1
    assert not second.transitions[0].event.fills
    assert second.transitions[0].effective_holds == (0,)


def test_terminal_residual_aborts_learning_without_fabricating_fill():
    from trade_rl.strategies.rl.hyperliquid_env import IncompleteHyperliquidSettlement

    tape, rules = _tape(capacities=(F(10), F(10), F(10), F(0)))
    env = _env(tape, rules)
    env.reset()
    env.step([3])
    with pytest.raises(IncompleteHyperliquidSettlement) as err:
        env.step([0])
    assert err.value.result.after.account.positions[0].quantity == 1
    assert not err.value.result.objective_endpoint_valid
    assert env.account.account.wallet_quote == F(9981, 10)
    with pytest.raises(RuntimeError):
        env.step([0])


def test_same_prefix_observation_and_orders_do_not_use_future_prices():
    tape, rules = _tape(prices=(1000, 1000, 1100, 1100))
    other, _ = _tape(prices=(1000, 1000, 2500, 2600))
    left, right = _env(tape, rules), _env(other, rules)
    x, _ = left.reset()
    y, _ = right.reset()
    np.testing.assert_array_equal(x, y)
    x, r1, _, _, i1 = left.step([3])
    y, r2, _, _, i2 = right.step([3])
    np.testing.assert_array_equal(x, y)
    assert r1 == r2
    # The context identity differs, but order quantities and economics cannot.
    assert left.account.account == right.account.account
    assert (
        i1["event_receipts"][0]["fills"][0]["quantity"]
        == i2["event_receipts"][0]["fills"][0]["quantity"]
    )
    assert left.environment_digest != right.environment_digest


def test_actual_fill_risk_refuses_fee_or_price_gap_exposure():
    tape, rules = _tape(prices=(1000, 1500, 1500), fee=F(0))
    risk = PreTradeRiskConfig(
        max_gross=1.0,
        max_abs_weight=1.0,
        max_turnover=None,
        drawdown_start=1.0,
        drawdown_stop=1.0,
    )
    env = _env(tape, rules, _config(risk=risk))
    env.reset()
    _, r, done, _, info = env.step([3])
    assert done and r == 0
    assert info["event_receipts"][0]["fills"][0]["outcome"] == "hard_risk"
    assert env.account.account.positions[0].quantity == 0


def test_invalid_tape_pin_gap_and_policy_mismatch_refused():
    from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
    from trade_rl.simulation.stateful.hyperliquid_session import (
        HyperliquidPortfolioSession,
    )

    tape, rules = _tape()
    assert (
        HyperliquidEventTape.from_payload(tape.payload(), expected_digest=tape.digest)
        == tape
    )
    with pytest.raises(ValueError, match="digest"):
        HyperliquidEventTape.from_payload(tape.payload(), expected_digest="f" * 64)
    with pytest.raises(ValueError, match="digest"):
        HyperliquidPortfolioSession(
            tape, rules, config=_config(), expected_tape_digest="f" * 64
        )
    with pytest.raises(ValueError):
        HyperliquidEventTape((tape.events[0], tape.events[2], tape.events[3]))
    with pytest.raises(ValueError):
        _env(tape, rules, grid=ExposureActionGrid(("ETH",), ((-1.0, 0.0, 1.0),)))
    with pytest.raises(ValueError):
        _env(tape, rules, config=replace(_config(), terminal_reserve_events=3))
    with pytest.raises(ValueError):
        _env(tape, rules, config=replace(_config(), selected_leverages=(11,)))


def test_real_ppo_rollout_checkpoint_and_gym_checker(tmp_path):
    gym = pytest.importorskip("gymnasium")
    pytest.importorskip("torch")
    sb3 = pytest.importorskip("stable_baselines3")
    from gymnasium.utils.env_checker import check_env

    # Software-only synthetic smoke; deliberately no real/unused market data.
    tape, rules = _tape(prices=(1000,) * 8, fee=F(0))
    env = _env(tape, rules)
    assert isinstance(env, gym.Env)
    check_env(env, skip_render_check=True)
    model = sb3.PPO(
        "MlpPolicy",
        env,
        n_steps=8,
        batch_size=4,
        n_epochs=1,
        seed=4,
        device="cpu",
        verbose=0,
    )
    model.learn(total_timesteps=16)
    path = tmp_path / "synthetic-product-ppo"
    model.save(path)
    loaded = sb3.PPO.load(path, device="cpu")
    observation, _ = env.reset()
    while True:
        action, _ = loaded.predict(observation, deterministic=True)
        observation, _, done, truncated, info = env.step(action)
        if done or truncated:
            assert done and not truncated and info["settlement_complete"]
            break


def test_pin_must_be_native_digest_not_equivalence_proxy():
    from trade_rl.simulation.stateful.hyperliquid_session import (
        HyperliquidPortfolioSession,
    )

    class FakePin:
        def __eq__(self, other):
            return True

    tape, rules = _tape()
    with pytest.raises(ValueError, match="digest"):
        HyperliquidPortfolioSession(
            tape, rules, config=_config(), expected_tape_digest=FakePin()
        )


def test_fill_risk_receipt_requires_same_limits_and_preserves_no_fill():
    from tests.simulation.test_product_accounts import _intent
    from trade_rl.simulation.product_accounts.event import (
        HyperliquidFillLimits,
        verify_hyperliquid_event_receipt,
    )

    s = _state(leverage=5, timestamp=HOUR - MS)
    s = s.reserve(_intent(s, 1), price_ceiling=F(1000), fee_rate_ceiling=F(1, 1000))
    event = _market(s)
    from trade_rl.simulation.product_accounts.event import advance_hyperliquid_event

    limits = HyperliquidFillLimits(F(1), F(1))
    result = advance_hyperliquid_event(
        s, event, expected_event_digest=event.digest, fill_limits=limits
    )
    assert result.fills[0].outcome == "hard_risk"
    assert result.fills[0].quantity == result.after.account.fees_quote == 0
    assert result.remaining_capacity == (F(10),)
    assert (
        verify_hyperliquid_event_receipt(
            s,
            event,
            result.payload(),
            expected_event_digest=event.digest,
            expected_digest=result.digest,
            fill_limits=limits,
        )
        == result
    )
    for altered in (None, HyperliquidFillLimits(F(2), F(2))):
        with pytest.raises(ValueError):
            verify_hyperliquid_event_receipt(
                s,
                event,
                result.payload(),
                expected_event_digest=event.digest,
                expected_digest=result.digest,
                fill_limits=altered,
            )


def test_hold_is_overridden_by_existing_hard_risk_after_price_drift():
    from trade_rl.simulation.stateful.hyperliquid_session import (
        HyperliquidPortfolioSession,
    )

    tape, rules = _tape(prices=(1000, 1000, 500, 500, 500, 500), fee=F(0))
    s = HyperliquidPortfolioSession(
        tape, rules, config=_config(), expected_tape_digest=tape.digest
    )
    s.step((1.5,))
    s.step((None,))
    assert s.account.account.positions[0].quantity == F(3, 2)
    r = s.step((None,))
    assert r.transitions[0].effective_holds == ()
    assert (
        "max_gross" in r.transitions[0].risk_reasons
        or "max_abs_weight" in r.transitions[0].risk_reasons
    )
    assert 0 < s.account.account.positions[0].quantity < F(3, 2)
    assert r.transitions[0].event.fills[0].quantity < 0


def test_negative_flat_wallet_terminates_without_flooring_reward():
    tape, rules = _tape(prices=(1000, 1000, 400, 400, 400), fee=F(0))
    env = _env(tape, rules, grid=ExposureActionGrid(("BTC",), ((-2.0, 0.0, 2.0),)))
    env.reset()
    _, r1, done, _, _ = env.step([3])
    assert not done
    _, r2, done, truncated, info = env.step([0])
    assert done and not truncated
    assert info["settlement_complete"]
    assert env.account.account.positions[0].quantity == 0
    assert env.account.account.wallet_quote == F(-1009, 5)
    assert r1 + r2 == pytest.approx(-1.2018)


def test_initial_hour_is_funded_once_and_reset_is_deterministic():
    from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape

    tape, rules = _tape(prices=(1000, 1000, 1000, 1000, 1000), fee=F(0))
    tape = HyperliquidEventTape(tape.events[1:])
    env = _env(tape, rules)
    a, _ = env.reset()
    before = env.account.digest
    assert env.account.funded_symbols == ("BTC",)
    assert env.account.account.funding_pnl_quote == 0
    with pytest.raises((TypeError, ValueError)):
        env.step([3.0])
    assert env.account.digest == before
    env.step([3])
    assert env.account.account.funding_pnl_quote == 0
    b, _ = env.reset()
    np.testing.assert_array_equal(a, b)
    assert env.account.digest == before


def test_two_symbols_share_risk_and_heterogeneous_action_counts():
    from tests.simulation.test_hyperliquid_local_account import DATASET, _local_rules
    from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
    from trade_rl.simulation.product_accounts.futures import (
        FuturesAccount,
        LinearContract,
    )
    from trade_rl.simulation.product_accounts.reservation import FuturesMarginAccount

    rules = _local_rules(symbols=("BTC", "ETH"))
    wallet = FuturesAccount.open(
        "USDC",
        F(1000),
        (
            LinearContract("BTC", F(1), F(5), F(5), F(1, 80)),
            LinearContract("ETH", F(1), F(5), F(5), F(1, 40)),
        ),
        (F(1000), F(200)),
    )
    s = FuturesMarginAccount.open(
        wallet, dataset_id=DATASET, hyperliquid_rules=rules, mark_time_ns=HOUR + MS
    )
    rows = (
        _row(capacity=F(10), fee=F(0)),
        _row(symbol="ETH", mark=F(200), capacity=F(10), fee=F(0)),
    )
    tape = HyperliquidEventTape(
        tuple(
            _market(s, stamp=HOUR + (i + 1) * MS, index=i, rows=rows) for i in range(4)
        )
    )
    config = replace(
        _config(
            risk=PreTradeRiskConfig(
                max_gross=1.5,
                max_abs_weight=1.0,
                max_turnover=None,
                drawdown_start=1.0,
                drawdown_stop=1.0,
            )
        ),
        selected_leverages=(5, 5),
    )
    grid = ExposureActionGrid(
        ("BTC", "ETH"), ((-1.0, 0.0, 1.0), (-1.0, -0.5, 0.0, 0.5, 1.0))
    )
    env = _env(tape, rules, config, grid)
    env.reset()
    np.testing.assert_array_equal(env.action_space.nvec, [4, 6])
    _, reward, done, _, info = env.step([3, 5])
    assert not done and reward == 0
    assert tuple(p.quantity for p in env.account.account.positions) == (
        F(3, 4),
        F(15, 4),
    )
    assert env.account.margin.gross_notional_quote == 1500
    assert info["step_receipt"]["transitions"][0]["approved_weights"] == [0.75, 0.75]
    _, _, done, _, info = env.step([0, 0])
    assert done and info["settlement_complete"]
    assert all(not p.quantity for p in env.account.account.positions)


def test_terminal_reserve_retries_partial_close_using_later_capacity():
    tape, rules = _tape(
        prices=(1000,) * 5, capacities=(F(10), F(10), F(10), F(2, 5), F(3, 5)), fee=F(0)
    )
    env = _env(tape, rules, _config(reserve=2))
    env.reset()
    env.step([3])
    _, r, done, _, info = env.step([0])
    assert done and r == 0
    transitions = info["step_receipt"]["transitions"]
    assert [t["kind"] for t in transitions] == [
        "actor_action",
        "terminal_settlement",
        "terminal_settlement",
    ]
    assert transitions[1]["event_receipt"]["fills"][0]["quantity"] == "-2/5"
    assert transitions[2]["event_receipt"]["fills"][0]["quantity"] == "-3/5"
    assert env.account.account.positions[0].quantity == 0
