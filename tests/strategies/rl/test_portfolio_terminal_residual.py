"""An unsettled terminal residual is never rewarded at a free mark."""

from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from tests.strategies.rl.test_portfolio_env import _dataset as _portfolio_dataset
from tests.strategies.rl.test_portfolio_env import _env as _portfolio_env
from tests.strategies.rl.test_portfolio_native_fixed import (
    _environment,
    _native_dataset,
)
from trade_rl.simulation import ExecutionCostConfig, MarketExecutor
from trade_rl.simulation.accounting import BookState
from trade_rl.simulation.terminal_residual import terminal_residual_exit_cost
from trade_rl.strategies.rl.portfolio_env import (
    ACTION_FLAT,
    ACTION_HOLD,
    ACTION_LONG,
)


def _thin_dataset(units_per_bar: float = 2.0):
    base = _native_dataset(7)
    volume = base.volume.copy()
    volume[:, 0] = units_per_bar  # causal capacity: two units per completed bar
    return replace(
        base, volume=volume, identity_payload_json=None
    ).with_content_identity({"fixture": "thin-terminal-capacity"})


def _valuation_executor(units_per_bar: float = 2.0, **cost_changes) -> MarketExecutor:
    return MarketExecutor(
        _thin_dataset(units_per_bar),
        replace(ExecutionCostConfig.zero(), allow_short=False, **cost_changes),
    )


def _run(env, codes):
    env.reset()
    rewards: list[float] = []
    info: dict[str, object] = {}
    done = truncated = False
    for code in codes:
        _, reward, done, truncated, info = env.step(
            np.asarray([code, ACTION_FLAT], dtype=np.int64)
        )
        rewards.append(reward)
        if done:
            break
    return rewards, done, truncated, info


def test_unsettled_terminal_residual_pays_modelled_exit_cost() -> None:
    env = _environment(_thin_dataset(), weights=(0.5, 0.0))
    rewards, done, truncated, info = _run(
        env, (ACTION_LONG, ACTION_LONG, ACTION_LONG, ACTION_HOLD)
    )

    assert done and not truncated
    assert info["settlement_complete"] is False
    assert info["objective_endpoint_valid"] is False
    state = info["terminal_state"]
    assert isinstance(state, dict)
    assert state["settlement_status"] == "unsettled_residual"
    assert env._session is not None
    book = env._session.book
    residual = float(book.exact_quantities[0])
    assert residual > 0.0
    # The free-mark reward would telescope to the marked book value.
    free_mark_total = (book.portfolio_value - env.initial_capital) / env.initial_capital
    exit_cost = float(state["terminal_residual_exit_cost"])
    # At least the one percent taker fee on the marked residual notional.
    assert exit_cost >= residual * 100.0 * 0.01 - 1e-9
    assert info["terminal_residual_exit_cost"] == exit_cost
    residual_payload = state["terminal_residual"]
    assert isinstance(residual_payload, dict)
    assert residual_payload["symbols"][0]["method"] == "modelled_taker_exit"
    assert state["settled_portfolio_value"] == pytest.approx(
        book.portfolio_value - exit_cost
    )
    assert sum(rewards) == pytest.approx(
        (book.portfolio_value - exit_cost - env.initial_capital) / env.initial_capital
    )
    assert sum(rewards) <= free_mark_total - 0.0029
    assert info["decision_trace"]["account_delta"]["equity_after"] == pytest.approx(
        book.portfolio_value
    )


def test_zero_capacity_terminal_residual_is_written_off() -> None:
    volume = np.full((6, 1), 1_000_000.0)
    volume[4, 0] = 0.0  # no completed-bar capacity for the final settlement
    env = _portfolio_env(_portfolio_dataset(volume=volume), target_abs_weights=(0.5,))
    env.reset()
    rewards: list[float] = []
    info: dict[str, object] = {}
    for code in (ACTION_LONG, ACTION_HOLD, ACTION_HOLD, ACTION_HOLD):
        _, reward, done, _, info = env.step(np.asarray([code], dtype=np.int64))
        rewards.append(reward)
        if done:
            break
    assert done
    assert info["settlement_complete"] is False
    state = info["terminal_state"]
    assert isinstance(state, dict)
    assert env._session is not None
    book = env._session.book
    assert state["settlement_status"] == "unsettled_residual"
    symbol = state["terminal_residual"]["symbols"][0]
    assert symbol["method"] == "write_off"
    assert symbol["participation"] is None
    assert symbol["exit_cost"] == pytest.approx(abs(float(book.position_values[0])))
    assert sum(rewards) == pytest.approx(
        (book.portfolio_value - symbol["exit_cost"] - env.initial_capital)
        / env.initial_capital
    )


def test_fully_settled_terminal_reward_is_unchanged() -> None:
    env = _environment(_native_dataset(7), weights=(0.2, 0.2))
    env.reset()
    rewards = []
    info: dict[str, object] = {}
    for i in range(4):
        codes = (ACTION_LONG, ACTION_FLAT) if i == 0 else (ACTION_HOLD, ACTION_HOLD)
        _, reward, done, _, info = env.step(np.asarray(codes, dtype=np.int64))
        rewards.append(reward)
    assert done and info["settlement_complete"] is True
    state = info["terminal_state"]
    assert isinstance(state, dict)
    assert state["settlement_status"] == "complete"
    assert state["terminal_residual_exit_cost"] == 0.0
    assert state["terminal_residual"]["symbols"] == []
    assert info["terminal_residual_exit_cost"] == 0.0
    assert sum(rewards) == pytest.approx(-4 / 1000)


def _book(quantity: float, *, mark: float = 100.0) -> BookState:
    book = BookState.zero(
        2,
        1_000.0,
        np.asarray([mark, mark]),
        contract_multipliers=np.ones(2),
    )
    book.execute(
        fill_prices=np.asarray([mark, mark]),
        target_quantities=np.asarray([quantity, 0.0]),
        cost_amount=0.0,
        turnover=0.0,
    )
    return book


def test_exit_cost_formula_matches_executor_taker_rates() -> None:
    # Stochastic slippage is not supported by native fixed execution.
    dataset = _portfolio_dataset(symbols=("AAA", "BBB"), volume=np.full((6, 2), 4.0))
    cost = replace(
        ExecutionCostConfig.zero(),
        fee_rate=0.001,
        taker_fee_rate=0.0004,
        spread_rate=0.0002,
        impact_rate=0.01,
        slippage_std=0.001,
    )
    book = _book(3.0)
    valued = terminal_residual_exit_cost(
        MarketExecutor(dataset, cost), book, row_index=5
    )
    assert valued.has_residual
    (symbol,) = valued.symbols
    assert symbol.exact_quantity == str(Fraction(3))
    participation = 300.0 / 400.0
    expected_rate = (
        0.001
        + 0.0004
        + 0.0002
        + 0.01 * math.sqrt(participation)
        + 0.001 * math.sqrt(2.0 / math.pi)
    )
    assert symbol.participation == pytest.approx(participation)
    assert symbol.unit_cost == pytest.approx(expected_rate)
    assert valued.total_exit_cost == pytest.approx(300.0 * expected_rate)


def test_flat_book_has_zero_residual_cost() -> None:
    valued = terminal_residual_exit_cost(_valuation_executor(), _book(0.0), row_index=5)
    assert not valued.has_residual
    assert valued.total_exit_cost == 0.0
    assert valued.payload()["symbols"] == []


def test_zero_capacity_residual_is_written_off() -> None:
    valued = terminal_residual_exit_cost(
        _valuation_executor(0.0), _book(2.0), row_index=5
    )
    (symbol,) = valued.symbols
    assert symbol.method == "write_off"
    assert symbol.participation is None
    assert valued.total_exit_cost == pytest.approx(200.0)


@pytest.mark.parametrize(
    ("units_per_bar", "cost_changes"),
    [
        (4.0, {"minimum_notional": 300.0}),
        (4.0, {"lot_size": 3.0}),
        (0.5, {"lot_size": 1.0}),
        (0.5, {"minimum_notional": 100.0}),
    ],
)
def test_no_admissible_residual_exit_is_written_off(units_per_bar, cost_changes):
    executor = _valuation_executor(units_per_bar, **cost_changes)
    book = _book(2.0)
    valued = terminal_residual_exit_cost(executor, book, row_index=5)
    (symbol,) = valued.symbols
    assert symbol.method == "write_off"
    assert symbol.participation is None
    assert valued.total_exit_cost == pytest.approx(200.0)
    assert book.exact_quantities == (Fraction(2), Fraction(0))
    assert book.portfolio_value == pytest.approx(1000.0)


def test_residual_exit_admitted_at_exact_minimum_notional() -> None:
    executor = _valuation_executor(1.0, minimum_notional=100.0, lot_size=1.0)
    valued = terminal_residual_exit_cost(executor, _book(2.0), row_index=5)
    (symbol,) = valued.symbols
    assert symbol.method == "modelled_taker_exit"
    assert symbol.participation == pytest.approx(2.0)
    assert valued.total_exit_cost == 0.0


def test_terminal_minimum_notional_change_cannot_reward_a_free_mark() -> None:
    minimum = np.zeros((6, 1))
    minimum[5, 0] = 300.0
    dataset = replace(_portfolio_dataset(), minimum_notional=minimum)
    env = _portfolio_env(dataset, target_abs_weights=(0.2,))
    env.reset()
    rewards = []
    for code in (ACTION_LONG, ACTION_HOLD, ACTION_HOLD, ACTION_HOLD):
        _, reward, done, _, info = env.step(np.asarray([code], dtype=np.int64))
        rewards.append(reward)
        if done:
            break
    assert done
    assert info["settlement_complete"] is False
    state = info["terminal_state"]
    assert isinstance(state, dict)
    assert state["settlement_status"] == "unsettled_residual"
    assert state["terminal_residual_exit_cost"] == pytest.approx(200.0)
    assert sum(rewards) == pytest.approx(-0.2)


@pytest.mark.parametrize(
    ("price", "volume", "changes"),
    [
        (1e-200, 1e200, {"impact_rate": 1e200}),
        (1e-100, 1e100, {"impact_rate": 1e-300}),
        (100.0, 1000.0, {"fee_rate": 1e-200, "multiplier": 1e-200}),
        (1e-200, 1e100, {"fee_rate": 1e-200}),
        (100.0, 1000.0, {"fee_rate": 1e308, "multiplier": 1e308}),
    ],
)
def test_unrepresentable_terminal_residual_cost_fails_closed(price, volume, changes):
    from trade_rl.data.contracts import VolumeUnit

    dataset = replace(
        _portfolio_dataset(
            close=np.full((6, 1), price), volume=np.full((6, 1), volume)
        ),
        volume_units=(VolumeUnit.QUOTE_NOTIONAL,),
    )
    book = BookState(
        quantities=np.ones(1),
        cash=1000.0 - price,
        mark_prices=np.array([price]),
        peak_value=1000.0,
    )
    executor = MarketExecutor(dataset, replace(ExecutionCostConfig.zero(), **changes))
    before = book.portfolio_value
    with pytest.raises(
        ValueError, match="terminal residual .*cost|terminal residual .*participation"
    ):
        terminal_residual_exit_cost(executor, book, row_index=5)
    assert book.exact_quantities == (Fraction(1),)
    assert book.portfolio_value == before

    control = terminal_residual_exit_cost(
        MarketExecutor(dataset, ExecutionCostConfig.zero()), book, row_index=5
    )
    assert control.total_exit_cost == 0.0
    assert control.symbols[0].method == "modelled_taker_exit"


def test_representable_subnormal_terminal_residual_cost_is_not_erased() -> None:
    from trade_rl.data.contracts import VolumeUnit

    price = 1e-120
    dataset = replace(
        _portfolio_dataset(
            close=np.full((6, 1), price), volume=np.full((6, 1), 1e100)
        ),
        volume_units=(VolumeUnit.QUOTE_NOTIONAL,),
    )
    book = BookState(
        quantities=np.ones(1),
        cash=1000.0 - price,
        mark_prices=np.array([price]),
        peak_value=1000.0,
    )
    executor = MarketExecutor(
        dataset, replace(ExecutionCostConfig.zero(), fee_rate=1e-200)
    )
    valued = terminal_residual_exit_cost(executor, book, row_index=5)
    assert valued.total_exit_cost == 1e-320
    assert valued.symbols[0].method == "modelled_taker_exit"
