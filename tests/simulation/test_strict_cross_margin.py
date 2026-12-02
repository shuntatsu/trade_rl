"""Independent margin, fill and native replay oracles for the opt-in model."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from tests.evaluation.test_native_fixed_linear_carry import _dataset, _run, _values
from tests.simulation.test_stateful_execution import _intent, _market, _zero_book
from trade_rl.risk.pretrade import PreTradeRisk
from trade_rl.simulation import (
    BookState,
    ExecutionCostConfig,
    MarketExecutor,
    runtime_execution_policy_digest,
)
from trade_rl.simulation.margin import CrossMarginPolicy, InitialMarginAdmissionError
from trade_rl.simulation.orders.model import OrderBookState, TimeInForce
from trade_rl.strategies.portfolio import PortfolioTargetProposal


def _cost(**changes):
    return replace(
        ExecutionCostConfig.zero(),
        **(
            {
                "margin_mode": "cross_strict",
                "max_leverage": 2.0,
                "maintenance_margin_rate": 0.1,
                "partial_fill_carry": False,
                "max_participation_rate": 1.0,
            }
            | changes
        ),
    )


def _flat_market():
    marks = np.full((6, 1), 100.0)
    return _market(
        open=marks.copy(),
        high=marks.copy(),
        low=marks.copy(),
        close=marks.copy(),
        volume=np.full((6, 1), 1_000_000.0),
    )


def test_exact_margin_snapshot():
    p = CrossMarginPolicy(
        max_leverage=4.0, maintenance_margin_rate=0.125, collateral_haircut=0.75
    )
    # Cash 900, long 400 and short -200 => collateral 1000.
    s = p.assess(cash=900.0, position_values=np.array([400.0, -200.0]))
    assert s.gross_notional == 600.0
    assert s.collateral_equity == 1000.0
    assert s.initial_requirement == 150.0
    assert s.maintenance_requirement == 75.0
    assert s.available_initial_margin == 850.0
    assert s.initial_deficit == 0.0
    assert not s.maintenance_breached


@pytest.mark.parametrize("side", [1, -1])
def test_fee_at_cap_refuses_actual_fill_without_cost_or_capacity(side):
    data = _flat_market()
    executor = MarketExecutor(data, _cost(fee_rate=0.001))
    book = _zero_book(data)
    result = executor.execute_orders(
        book,
        OrderBookState.empty(),
        (_intent(executor, side * 20.0, time_in_force=TimeInForce.IOC),),
        start_index=0,
        bars=1,
    )
    assert result.book.exact_quantities == (Fraction(0),)
    assert result.book.cash == 1000.0
    assert (
        result.interval_cost == 0
        and result.fill_count == 0
        and result.filled_notional == 0
    )
    assert any(
        e.event_type == "no_fill" and e.reason == "insufficient_initial_margin"
        for e in result.order_events
    )
    assert book.cash == 1000.0 and book.exact_quantities == (0,)


@pytest.mark.parametrize("side", [1, -1])
def test_below_cap_fills_with_exact_fee_and_margin(side):
    data = _flat_market()
    executor = MarketExecutor(data, _cost(fee_rate=0.001))
    result = executor.execute_orders(
        _zero_book(data),
        OrderBookState.empty(),
        (_intent(executor, side * 19.0),),
        start_index=0,
        bars=1,
    )
    assert result.book.exact_quantities == (Fraction(side * 19),)
    assert result.book.portfolio_value == pytest.approx(998.1)
    assert result.book.margin_used == 950.0
    assert result.interval_cost == pytest.approx(1.9)
    state = executor.margin_snapshot(result.book)
    assert state.available_initial_margin == pytest.approx(48.1)


@pytest.mark.parametrize("side", [1, -1])
def test_haircut_is_used_for_opening_admission(side):
    data = _flat_market()
    executor = MarketExecutor(data, _cost(collateral_haircut=0.5))
    # 15 long costs 1500, leaves synthetic cash -500; collateral 250.
    # 15 short leaves cash 2500 and liability 1500; collateral 1000.
    result = executor.execute_orders(
        _zero_book(data),
        OrderBookState.empty(),
        (_intent(executor, side * 15.0, time_in_force=TimeInForce.IOC),),
        start_index=0,
        bars=1,
    )
    assert result.book.exact_quantities == ((0,) if side > 0 else (Fraction(-15),))
    assert result.book.portfolio_value == 1000.0


@pytest.mark.parametrize("side", [1, -1])
def test_exact_close_while_over_initial_cap_remains_available(side):
    data = _flat_market()
    executor = MarketExecutor(data, _cost(fee_rate=0.001))
    book = BookState(
        quantities=np.array([side * 25.0]),
        cash=1000.0 - side * 2500.0,
        mark_prices=np.array([100.0]),
        peak_value=1000.0,
    )
    result = executor.execute_interval(book, np.array([0.0]), start_index=0, bars=1)
    assert result.book.exact_quantities == (0,)
    assert result.book.portfolio_value == pytest.approx(997.5)
    assert not result.book.insolvent


def test_actual_price_not_open_controls_admission():
    from trade_rl.simulation.orders.model import OrderType

    data = _flat_market()
    high = data.high.copy()
    high[1, 0] = 120.0
    data = replace(data, high=high)
    executor = MarketExecutor(data, _cost())
    # Processing open $100 admits 19 units; stop triggers at $120.
    # The actual marked $2280 position requires $1140 collateral.
    result = executor.execute_orders(
        _zero_book(data),
        OrderBookState.empty(),
        (
            _intent(
                executor,
                19.0,
                order_type=OrderType.STOP_MARKET,
                stop_price=120.0,
                time_in_force=TimeInForce.IOC,
            ),
        ),
        start_index=0,
        bars=1,
    )
    assert result.book.exact_quantities == (0,)
    assert result.filled_notional == 0
    assert any(e.reason == "insufficient_initial_margin" for e in result.order_events)


def test_fee_check_is_atomic_at_book_boundary():
    book = BookState.zero(1, 1000.0, np.array([100.0]))
    with pytest.raises(InitialMarginAdmissionError):
        book.execute_fill(
            symbol_index=0,
            quantity=20.0,
            fill_prices=np.array([100.0]),
            cost_amount=2.0,
            turnover=2.0,
            margin_policy=CrossMarginPolicy(2.0, 0.1, 1.0),
        )
    assert book.exact_quantities == (0,)
    assert book.cash == 1000.0 and book.total_cost == 0.0 and book.fill_count == 0


@pytest.mark.parametrize("sign", [1, -1])
def test_native_fixed_carry_leveraged_replay_uses_same_engine(sign):
    values = _values()
    values["funding_rate"][:] = 0.0
    values["funding_price_rate"][:] = 0.0
    values["borrow_rate"][:] = 0.0
    data = _dataset(values)

    class Policy:
        def decide_portfolio(self, snapshot):
            if snapshot.index == 0:
                return PortfolioTargetProposal((sign * 1.5,))
            return PortfolioTargetProposal(
                snapshot.account.weights, hold_current_quantity_symbols=(0,)
            )

    cost = _cost(fee_rate=0.001)
    result = _run(data, Policy(), execution_cost=cost)
    assert result.ledger_evidence is not None
    rows = result.ledger_evidence.intervals.intervals
    assert rows[0].exact_quantities_after == (str(Fraction(sign * 15, 2)),)
    assert result.book.exact_quantities == (0,)
    assert result.book.portfolio_value == pytest.approx(997.0)
    executor = MarketExecutor(data, cost, native_fixed_linear_carry=True)
    assert executor.execution_policy_digest == runtime_execution_policy_digest(
        cost, funding_price_rate_present=True, native_fixed_linear_carry=True
    )
    assert (
        cost.execution_policy_digest
        != replace(cost, margin_mode="cross").execution_policy_digest
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"max_leverage": 11.0},
        {"max_leverage": True},
        {"maintenance_margin_rate": 0.6},
    ],
)
def test_strict_config_rejects_invalid_margin_envelope(changes):
    with pytest.raises(ValueError):
        _cost(**changes)


def test_default_risk_legacy_and_explicit_leveraged_mode():
    assert PreTradeRisk.default_for_execution(max_leverage=5.0).config.max_gross == 1.0
    assert (
        PreTradeRisk.default_for_execution(
            max_leverage=5.0, allow_leverage=True
        ).config.max_gross
        == 5.0
    )
    with pytest.raises(ValueError):
        PreTradeRisk.default_for_execution(max_leverage=11.0, allow_leverage=True)


@pytest.mark.parametrize("side", [1, -1])
def test_intrabar_maintenance_uses_adverse_extreme_even_after_close_recovery(side):
    data = _flat_market()
    low = data.low.copy()
    high = data.high.copy()
    if side > 0:
        low[1, 0] = 60.0
    else:
        high[1, 0] = 140.0
    data = replace(data, low=low, high=high)
    executor = MarketExecutor(data, _cost(maintenance_margin_rate=0.25))
    result = executor.execute_orders(
        _zero_book(data),
        OrderBookState.empty(),
        (_intent(executor, side * 20.0),),
        start_index=0,
        bars=1,
    )
    assert result.termination_reason == "margin_call"
    assert result.book.exact_quantities == (0,)
    assert result.book.portfolio_value == 200.0


def test_maintenance_at_exact_boundary_terminates_without_epsilon():
    p = CrossMarginPolicy(2.0, 0.25, 1.0)
    book = BookState(
        quantities=np.array([-20.0]),
        cash=2500.0,
        mark_prices=np.array([100.0]),
        peak_value=500.0,
    )
    snap = book.apply_cross_margin(p)
    assert snap.collateral_equity == snap.maintenance_requirement == 500.0
    assert snap.maintenance_breached
    assert book.termination_reason.value == "margin_call"


def test_margin_snapshot_rejects_unrepresentable_total_before_state_update():
    p = CrossMarginPolicy(2.0, 0.1, 1.0)
    book = BookState(
        quantities=np.array([1e308, -1e308]),
        cash=1000.0,
        mark_prices=np.ones(2),
        peak_value=1000.0,
    )
    book.margin_used = 17.0
    book.maintenance_requirement = 11.0
    with pytest.raises(ValueError, match="gross notional"):
        book.apply_cross_margin(p)
    assert book.margin_used == 17.0 and book.maintenance_requirement == 11.0
    assert book.cash == 1000.0


def test_reversal_is_not_reduction_at_fill_boundary():
    p = CrossMarginPolicy(2.0, 0.1, 1.0)
    book = BookState(
        quantities=np.array([30.0]),
        cash=-2000.0,
        mark_prices=np.array([100.0]),
        peak_value=1000.0,
    )
    with pytest.raises(InitialMarginAdmissionError):
        book.execute_fill(
            symbol_index=0,
            quantity=-55.0,
            fill_prices=np.array([100.0]),
            cost_amount=0.0,
            turnover=5.5,
            margin_policy=p,
        )
    assert book.exact_quantities == (Fraction(30),)
    assert book.cash == -2000.0


def test_strict_spot_and_cross_margin_cannot_be_combined():
    cost = _cost(allow_short=False, max_leverage=1.0)
    with pytest.raises(ValueError):
        MarketExecutor(_flat_market(), cost, strict_spot_cash=True)
    with pytest.raises(ValueError):
        runtime_execution_policy_digest(
            cost, funding_price_rate_present=False, strict_spot_cash=True
        )


@pytest.mark.parametrize("kind", ["month", "session"])
@pytest.mark.parametrize("side", [1, -1])
def test_month_and_session_leveraged_signed_carry(kind, side):
    if kind == "month":
        from tests.evaluation.test_native_month_linear_carry import (
            _dataset as dataset_factory,
        )
        from tests.evaluation.test_native_month_linear_carry import (
            _month_values as values_factory,
        )
        from tests.evaluation.test_native_month_linear_carry import (
            _run as run,
        )
    else:
        from tests.evaluation.test_session_linear_carry import (
            _dataset as dataset_factory,
        )
        from tests.evaluation.test_session_linear_carry import (
            _run as run,
        )
        from tests.evaluation.test_session_linear_carry import (
            _session_values as values_factory,
        )
    values = values_factory()
    values["funding_rate"][:] = 0.0
    values["funding_price_rate"][:] = 0.0
    values["borrow_rate"][:] = 0.0
    data = dataset_factory(values)

    class Policy:
        def decide_portfolio(self, snapshot):
            if snapshot.index == 0:
                return PortfolioTargetProposal((side * 1.5,))
            return PortfolioTargetProposal(
                snapshot.account.weights, hold_current_quantity_symbols=(0,)
            )

    result = run(data, Policy(), execution_cost=_cost(fee_rate=0.001))
    assert result.book.exact_quantities == (0,)
    assert result.book.portfolio_value == pytest.approx(997.0)
    assert result.ledger_evidence is not None
    assert result.ledger_evidence.intervals.intervals[0].exact_quantities_after == (
        str(Fraction(side * 15, 2)),
    )


def test_cross_symbol_gross_is_not_net_margin_and_no_unfilled_proceeds():
    from tests.evaluation.test_clocked_native_linear_carry import _fixture
    from trade_rl.evaluation.clocked_native_replay import (
        run_clocked_native_portfolio_replay,
    )

    data, group, decision, stop = _fixture()

    class Policy:
        def decide_portfolio(self, snapshot):
            return PortfolioTargetProposal((0.75, -0.75))

    cost = _cost(fee_rate=0.001)
    result = run_clocked_native_portfolio_replay(
        data,
        Policy(),
        decision_group=group,
        start_index=decision - 3,
        stop_index=stop,
        initial_capital=1000.0,
        execution_cost=cost,
        execution_mode="linear_carry",
        capture_ledger_evidence=True,
    )
    assert result.replay.ledger_evidence is not None
    rows = result.replay.ledger_evidence.intervals.intervals
    entry = next(row for row in rows if row.next_index == decision + 1)
    assert tuple(Fraction(q) for q in entry.exact_quantities_after) == (
        Fraction(15, 4),
        Fraction(-15, 16),
    )
    assert entry.interval_cost == pytest.approx(1.5)
    assert result.replay.book.exact_quantities == (0, 0)
    with pytest.raises(ValueError):
        run_clocked_native_portfolio_replay(
            data,
            Policy(),
            decision_group=group,
            start_index=decision - 3,
            stop_index=stop,
            initial_capital=1000.0,
            execution_cost=cost,
            execution_mode="linear_carry",
            continue_pending_orders=True,
        )


def test_pure_cross_margin_multi_symbol_uses_gross_not_net():
    p = CrossMarginPolicy(2.0, 0.1, 1.0)
    state = p.assess(cash=1000.0, position_values=np.array([1500.0, -1500.0]))
    assert state.collateral_equity == 1000.0
    assert state.gross_notional == 3000.0
    assert state.initial_requirement == 1500.0
    assert state.initial_deficit == 500.0
    assert not state.initial_sufficient
