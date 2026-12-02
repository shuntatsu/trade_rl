"""Exact synthetic bracket and execution oracles; no venue/economic experiment."""

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from tests.simulation.test_stateful_execution import _intent, _market, _zero_book
from tests.simulation.test_strict_cross_margin import _cost, _flat_market
from trade_rl.simulation import MarketExecutor, runtime_execution_policy_digest
from trade_rl.simulation.margin import CrossMarginPolicy
from trade_rl.simulation.orders.model import OrderBookState, TimeInForce


def _bracket(upper, initial, maintenance):
    from trade_rl.simulation.margin import MarginBracket

    return MarginBracket(upper, initial, maintenance)


def _symbol(symbol, long, short):
    from trade_rl.simulation.margin import SymbolMarginBrackets

    return SymbolMarginBrackets(symbol, long, short)


def _schedule(dataset, *, rows=None, **changes):
    from trade_rl.simulation.margin import FixedMarginSchedule

    first = int(dataset.timestamps[0].astype(np.int64))
    last = int(dataset.timestamps[-1].astype(np.int64))
    fields = {
        "dataset_id": dataset.dataset_id,
        "quote_currency": "USDT",
        "source_sha256": "a" * 64,
        "known_at_ns": first,
        "effective_from_ns": first,
        "valid_until_ns": last + 1,
        "symbols": rows
        if rows is not None
        else tuple(
            _symbol(
                name,
                (_bracket(1000.0, 0.5, 0.125), _bracket(None, 1.0, 0.25)),
                (_bracket(None, 0.5, 0.125),),
            )
            for name in dataset.symbols
        ),
    }
    return FixedMarginSchedule(**(fields | changes))


def test_two_symbols_and_sides_sum_progressive_margin_exactly():
    dataset = _market()
    rows = (
        _symbol(
            "A",
            (_bracket(1000, 0.25, 0.0625), _bracket(None, 0.5, 0.125)),
            (_bracket(None, 0.5, 0.25),),
        ),
        _symbol(
            "B",
            (_bracket(None, 0.25, 0.125),),
            (_bracket(500, 0.5, 0.25), _bracket(None, 1.0, 0.5)),
        ),
    )
    schedule = _schedule(dataset, rows=rows)
    policy = CrossMarginPolicy(4.0, 0.1, 1.0, schedule=schedule)
    snap = policy.assess(cash=1000.0, position_values=np.array([1500.0, -750.0]))
    # Independent rational marginal-band arithmetic; no rates copied from output.
    assert snap.initial_requirement == float(
        1000 * Fraction(1, 4) + 500 * Fraction(1, 2) + 500 * Fraction(1, 2) + 250
    )
    assert snap.maintenance_requirement == float(
        1000 * Fraction(1, 16)
        + 500 * Fraction(1, 8)
        + 500 * Fraction(1, 4)
        + 250 * Fraction(1, 2)
    )
    assert snap.collateral_equity == 1750.0
    assert snap.initial_sufficient
    reverse = policy.assess(cash=1000.0, position_values=np.array([-1500.0, 750.0]))
    assert reverse.initial_requirement == 937.5
    assert reverse.maintenance_requirement == 468.75


@pytest.mark.parametrize("notional", [999.0, 1000.0, 1001.0])
def test_bracket_boundary_is_continuous(notional):
    schedule = _schedule(_market())
    snap = CrossMarginPolicy(2.0, 0.1, 1.0, schedule=schedule).assess(
        cash=2000.0, position_values=np.array([notional])
    )
    assert snap.initial_requirement == min(notional, 1000.0) / 2 + max(
        notional - 1000.0, 0.0
    )
    assert (
        snap.maintenance_requirement
        == min(notional, 1000.0) / 8 + max(notional - 1000.0, 0.0) / 4
    )


@pytest.mark.parametrize("side,accepted", [(1, False), (-1, True)])
def test_native_order_admission_uses_symbol_side_brackets(side, accepted):
    data = _flat_market()
    cost = _cost()
    schedule = _schedule(data)
    executor = MarketExecutor(data, cost, margin_schedule=schedule)
    result = executor.execute_orders(
        _zero_book(data),
        OrderBookState.empty(),
        (_intent(executor, side * 16.0, time_in_force=TimeInForce.IOC),),
        start_index=0,
        bars=1,
    )
    assert (result.fill_count > 0) is accepted
    assert result.book.exact_quantities == (
        (Fraction(side * 16),) if accepted else (Fraction(0),)
    )
    assert result.book.portfolio_value == 1000.0
    assert not result.book.insolvent
    if accepted:
        assert result.book.margin_used == 800.0
        assert result.book.maintenance_requirement == 200.0
    else:
        assert any(
            e.reason == "insufficient_initial_margin" for e in result.order_events
        )


@pytest.mark.parametrize(
    "field",
    ["dataset_id", "known_at_ns", "effective_from_ns", "valid_until_ns", "symbols"],
)
def test_executor_refuses_missing_or_future_schedule_before_execution(field):
    dataset = _flat_market()
    first = int(dataset.timestamps[0].astype(np.int64))
    last = int(dataset.timestamps[-1].astype(np.int64))
    replacement = {
        "dataset_id": "b" * 64,
        "known_at_ns": first + 1,
        "effective_from_ns": first + 1,
        "valid_until_ns": last,
        "symbols": (
            _symbol(
                "OTHER", (_bracket(None, 0.5, 0.125),), (_bracket(None, 0.5, 0.125),)
            ),
        ),
    }[field]
    schedule = _schedule(dataset, **{field: replacement})
    with pytest.raises(ValueError, match="margin schedule"):
        MarketExecutor(dataset, _cost(), margin_schedule=schedule)


def test_digest_binds_schedule_and_preserves_legacy_default():
    dataset = _flat_market()
    cost = _cost()
    schedule = _schedule(dataset)
    original = MarketExecutor(dataset, cost).execution_policy_digest
    first = MarketExecutor(
        dataset, cost, margin_schedule=schedule
    ).execution_policy_digest
    other = replace(schedule, source_sha256="c" * 64)
    assert first != original
    assert (
        MarketExecutor(dataset, cost, margin_schedule=other).execution_policy_digest
        != first
    )
    assert first == runtime_execution_policy_digest(
        cost, funding_price_rate_present=False, margin_schedule_digest=schedule.digest
    )
    assert original == runtime_execution_policy_digest(
        cost, funding_price_rate_present=False
    )
    with pytest.raises(ValueError, match="cross_strict"):
        MarketExecutor(
            dataset, replace(cost, margin_mode="cross"), margin_schedule=schedule
        )


@pytest.mark.parametrize(
    "upper,initial,maintenance",
    [(0, 0.5, 0.1), (1000, 0, 0.1), (None, 0.2, 0.3), (None, 0.5, float("nan"))],
)
def test_invalid_bracket_refused(upper, initial, maintenance):
    with pytest.raises(ValueError, match="margin bracket"):
        _bracket(upper, initial, maintenance)


def test_schedule_requires_continuous_increasing_brackets_and_conservative_slopes():
    dataset = _flat_market()
    with pytest.raises(ValueError, match="margin bracket"):
        _symbol(
            "S0",
            (_bracket(None, 0.5, 0.1), _bracket(None, 0.6, 0.2)),
            (_bracket(None, 0.5, 0.1),),
        )
    with pytest.raises(ValueError, match="margin bracket"):
        _symbol(
            "S0",
            (_bracket(1000, 0.5, 0.1), _bracket(2000, 0.6, 0.2)),
            (_bracket(None, 0.5, 0.1),),
        )
    with pytest.raises(ValueError, match="margin bracket"):
        _symbol(
            "S0",
            (_bracket(1000, 0.5, 0.2), _bracket(None, 0.4, 0.1)),
            (_bracket(None, 0.5, 0.1),),
        )
    with pytest.raises(ValueError, match="margin schedule.*leverage"):
        CrossMarginPolicy(
            2.0,
            0.1,
            1.0,
            schedule=_schedule(
                dataset,
                rows=(
                    _symbol(
                        "S0", (_bracket(None, 0.25, 0.1),), (_bracket(None, 0.25, 0.1),)
                    ),
                ),
            ),
        )
    with pytest.raises(ValueError, match="margin schedule.*haircut"):
        CrossMarginPolicy(
            2.0,
            0.1,
            0.2,
            schedule=_schedule(
                dataset,
                rows=(
                    _symbol(
                        "S0", (_bracket(None, 0.5, 0.25),), (_bracket(None, 0.5, 0.25),)
                    ),
                ),
            ),
        )


def test_uniform_existing_contract_control():
    snap = CrossMarginPolicy(2.0, 0.125, 1.0).assess(
        cash=1000.0, position_values=np.array([400.0, -200.0])
    )
    assert snap.initial_requirement == 300.0
    assert snap.maintenance_requirement == 75.0


def test_actual_fee_refuses_fill_at_progressive_initial_boundary():
    data = _flat_market()
    executor = MarketExecutor(
        data, _cost(fee_rate=0.001), margin_schedule=_schedule(data)
    )
    result = executor.execute_orders(
        _zero_book(data),
        OrderBookState.empty(),
        (_intent(executor, 15.0, time_in_force=TimeInForce.IOC),),
        start_index=0,
        bars=1,
    )
    assert result.book.exact_quantities == (0,)
    assert result.book.portfolio_value == 1000.0
    assert result.interval_cost == 0.0 and result.fill_count == 0
    assert any(e.reason == "insufficient_initial_margin" for e in result.order_events)


def test_progressive_maintenance_drives_actual_intrabar_settlement():
    data = _flat_market()
    high = data.high.copy()
    high[1, 0] = 140.0
    data = replace(data, high=high)
    # Initial short notional 1500: 750 required; adverse 2100: 400 equity.
    # Maintenance = 1000/8 + 1100/4 = 400, exact equality is a breach.
    rows = (
        _symbol(
            "S0",
            (_bracket(None, 0.5, 0.125),),
            (_bracket(1000, 0.5, 0.125), _bracket(None, 0.5, 0.25)),
        ),
    )
    executor = MarketExecutor(data, _cost(), margin_schedule=_schedule(data, rows=rows))
    result = executor.execute_orders(
        _zero_book(data),
        OrderBookState.empty(),
        (_intent(executor, -15.0),),
        start_index=0,
        bars=1,
    )
    assert result.termination_reason == "margin_call"
    assert result.book.exact_quantities == (0,)
    assert result.book.portfolio_value == 400.0


@pytest.mark.parametrize("side, expected", [(1, 0), (-1, -16)])
def test_shared_portfolio_replay_uses_tiered_native_identity(side, expected):
    from trade_rl.evaluation.replay import run_shared_portfolio_replay
    from trade_rl.strategies.portfolio import PortfolioTargetProposal

    data = _flat_market()
    schedule = _schedule(data)
    cost = _cost()

    class Policy:
        def decide_portfolio(self, snapshot):
            if snapshot.index == 0:
                return PortfolioTargetProposal((side * 1.6,))
            return PortfolioTargetProposal(
                snapshot.account.weights, hold_current_quantity_symbols=(0,)
            )

    result = run_shared_portfolio_replay(
        data,
        Policy(),
        start_index=0,
        stop_index=5,
        initial_capital=1000.0,
        execution_cost=cost,
        margin_schedule=schedule,
        settle_terminal_position=True,
        capture_ledger_evidence=True,
    )
    assert result.ledger_evidence is not None
    evidence = result.ledger_evidence.intervals
    assert (
        evidence.execution_policy_digest
        == MarketExecutor(data, cost, margin_schedule=schedule).execution_policy_digest
    )
    assert tuple(Fraction(q) for q in evidence.intervals[0].exact_quantities_after) == (
        expected,
    )
    assert result.book.exact_quantities == (0,)
    assert result.book.portfolio_value == 1000.0


def test_schedule_rejects_wrong_vector_and_duplicate_symbols():
    dataset = _flat_market()
    schedule = _schedule(dataset)
    with pytest.raises(ValueError, match="complete ordered position vector"):
        CrossMarginPolicy(2.0, 0.1, 1.0, schedule=schedule).assess(
            cash=1000.0, position_values=np.array([100.0, 200.0])
        )
    with pytest.raises(ValueError, match="duplicates"):
        replace(schedule, symbols=schedule.symbols * 2)
    with pytest.raises(ValueError, match="quote currency"):
        replace(schedule, quote_currency="")


def test_changed_executor_cost_cannot_silently_drop_schedule():
    dataset = _flat_market()
    schedule = _schedule(dataset)
    executor = MarketExecutor(dataset, _cost(), margin_schedule=schedule)
    original_digest = executor.execution_policy_digest
    executor.cost = replace(executor.cost, margin_mode="cross")
    with pytest.raises(ValueError, match="cross_strict"):
        _ = executor.execution_policy_digest
    with pytest.raises(ValueError, match="cross_strict"):
        executor.margin_snapshot(_zero_book(dataset))
    executor.cost = _cost()
    assert executor.execution_policy_digest == original_digest


def test_shared_directional_replay_binds_tiered_margin_identity():
    from trade_rl.evaluation.replay import run_shared_cash_replay
    from trade_rl.strategies.controls import ConstantIntentStrategy
    from trade_rl.strategies.position_intent import PositionIntent

    dataset = _flat_market()
    schedule = _schedule(dataset)
    cost = _cost()
    result = run_shared_cash_replay(
        dataset,
        (ConstantIntentStrategy(PositionIntent.LONG),),
        start_index=0,
        stop_index=5,
        gross_budget=0.8,
        initial_capital=1000.0,
        execution_cost=cost,
        margin_schedule=schedule,
        settle_terminal_position=True,
        capture_ledger_evidence=True,
    )
    assert result.ledger_evidence is not None
    assert (
        result.ledger_evidence.execution_policy_digest
        == MarketExecutor(
            dataset, cost, margin_schedule=schedule
        ).execution_policy_digest
    )
    assert result.book.exact_quantities == (0,)
    assert result.book.portfolio_value == 1000.0
