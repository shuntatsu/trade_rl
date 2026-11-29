"""Intrabar maintenance-margin breaches and costed forced liquidation.

Hand-computed literal values use exact decimal ``Fraction`` arithmetic. The
canonical executor works in binary64, so comparisons allow a 1e-9 currency
tolerance against the exact expectation.
"""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from trade_rl.data.market import MarketDataset
from trade_rl.simulation.accounting import BookState, EconomicTerminationReason
from trade_rl.simulation.execution import ExecutionCostConfig, MarketExecutor
from trade_rl.simulation.orders.model import OrderBookState
from trade_rl.simulation.targets.execution import execute_target_statefully

_EPSILON = Fraction(1, 10**9)
# Taker-side forced close: fee_rate + full spread (taker venue fee is zero here).
_FEE = Fraction("0.001")
_SPREAD = Fraction("0.0005")
_UNIT_COST = _FEE + _SPREAD


def _close(actual: float, expected: Fraction) -> bool:
    return abs(Fraction(actual) - expected) <= _EPSILON


def _dataset(
    *,
    open_: list[float],
    high: list[float],
    low: list[float],
    close: list[float],
    funding: list[float] | None = None,
    volume: float = 1e12,
) -> MarketDataset:
    """Three bars; rows 0 and 1 sit at 100 and row 2 is the tested bar."""

    n_symbols = len(open_)
    flat = np.full((3, n_symbols), 100.0)
    o, h, lo, c = flat.copy(), flat.copy(), flat.copy(), flat.copy()
    o[2], h[2], lo[2], c[2] = open_, high, low, close
    funding_rate = np.zeros((3, n_symbols))
    if funding is not None:
        funding_rate[2] = funding
    symbols = tuple(f"S{index}USDT" for index in range(n_symbols))
    return MarketDataset(
        dataset_id="d" * 64,
        symbols=symbols,
        timestamps=np.datetime64("2026-01-01", "ns")
        + np.arange(3) * np.timedelta64(1, "h"),
        features=np.zeros((3, n_symbols, 1), dtype=np.float32),
        global_features=np.zeros((3, 1), dtype=np.float32),
        open=o,
        high=h,
        low=lo,
        close=c,
        volume=np.full((3, n_symbols), volume),
        funding_rate=funding_rate,
        tradable=np.ones((3, n_symbols), dtype=np.bool_),
        feature_available=np.ones((3, n_symbols, 1), dtype=np.bool_),
        feature_names=("ret",),
        global_feature_names=("regime",),
        periods_per_year=8_760,
        mark_price=c.copy(),
        index_price=c.copy(),
    )


def _cost(**overrides: object) -> ExecutionCostConfig:
    base = replace(
        ExecutionCostConfig.zero(),
        fee_rate=float(_FEE),
        spread_rate=float(_SPREAD),
        allow_short=True,
        max_leverage=1.0,
        maintenance_margin_rate=0.25,
    )
    return replace(base, **overrides)


def _book(quantities: list[float], cash: float) -> BookState:
    marks = np.full(len(quantities), 100.0)
    value = cash + float(np.dot(quantities, marks))
    return BookState(
        quantities=np.array(quantities, dtype=np.float64),
        cash=cash,
        mark_prices=marks,
        peak_value=value,
        contract_multipliers=np.ones(len(quantities)),
    )


def _hold(executor: MarketExecutor, book: BookState):
    return executor.execute_orders(
        book, OrderBookState.empty(), (), start_index=1, bars=1
    )


def test_witness_short_entry_then_intrabar_high_breach_liquidates_costed() -> None:
    """Witness w06: short 10 @ 100, intrabar high 170, close 110."""

    dataset = _dataset(open_=[100.0], high=[170.0], low=[100.0], close=[110.0])
    executor = MarketExecutor(dataset, _cost())
    start = BookState.zero(1, 1000.0, np.array([100.0]))
    # Bar 1 sits flat at 100, so the entry fills at 100 (row 1 open).
    entry = execute_target_statefully(
        executor,
        start,
        OrderBookState.empty(),
        np.array([-1.0]),
        start_index=0,
        bars=1,
        target_identity="witness-short-entry",
    )
    assert entry.book.exact_quantities == (Fraction(-10),)
    entry_cost = 1000 * _UNIT_COST
    assert _close(entry.book.cash, 2000 - entry_cost)

    held = _hold(executor, entry.book)
    book = held.book
    # Equity at the high: 1998.5 - 1700 = 298.5 < 0.25 * 1700 = 425.
    assert book.termination_reason is EconomicTerminationReason.MARGIN_CALL
    assert book.exact_quantities == (Fraction(0),)
    liquidation_cost = 1700 * _UNIT_COST  # 2.55, not zero
    assert _close(held.interval_cost, liquidation_cost)
    assert _close(book.total_cost, entry_cost + liquidation_cost)
    assert _close(book.cash, 2000 - entry_cost - 1700 - liquidation_cost)
    assert _close(book.portfolio_value, Fraction("295.95"))
    assert _close(float(held.cost_by_symbol[0]), liquidation_cost)


def test_short_breach_at_intrabar_high_liquidates_at_high() -> None:
    executor = MarketExecutor(
        _dataset(open_=[100.0], high=[170.0], low=[100.0], close=[110.0]), _cost()
    )
    result = _hold(executor, _book([-10.0], 2000.0))
    book = result.book
    assert book.insolvent
    assert book.termination_reason is EconomicTerminationReason.MARGIN_CALL
    assert book.exact_quantities == (Fraction(0),)
    # 2000 - 10 * 170 - 1700 * 0.0015 = 297.45.
    assert _close(book.cash, Fraction("297.45"))
    assert _close(book.total_cost, Fraction("2.55"))
    assert _close(result.interval_cost, Fraction("2.55"))
    # Price path P&L is reported separately from the liquidation cost.
    assert result.interval_gross_return == pytest.approx(-0.7)


def test_long_breach_at_intrabar_low_liquidates_at_low() -> None:
    # Long 10 with cash -600: equity at the low 70 is 100 < 0.25 * 700 = 175.
    # The close 95 alone (equity 350 vs 237.5) would not breach.
    executor = MarketExecutor(
        _dataset(open_=[100.0], high=[100.0], low=[70.0], close=[95.0]), _cost()
    )
    result = _hold(executor, _book([10.0], -600.0))
    book = result.book
    assert book.termination_reason is EconomicTerminationReason.MARGIN_CALL
    assert book.exact_quantities == (Fraction(0),)
    # -600 + 10 * 70 - 700 * 0.0015 = 98.95.
    assert _close(book.cash, Fraction("98.95"))
    assert _close(book.total_cost, Fraction("1.05"))


@pytest.mark.parametrize("high", [155.0, 160.0])
def test_adverse_extreme_within_maintenance_does_not_liquidate(high: float) -> None:
    # Break-even is 2000 / (10 * 1.25) = 160: equity 400 == requirement 400.
    executor = MarketExecutor(
        _dataset(open_=[100.0], high=[high], low=[100.0], close=[110.0]), _cost()
    )
    result = _hold(executor, _book([-10.0], 2000.0))
    book = result.book
    assert not book.insolvent
    assert book.termination_reason is None
    assert book.exact_quantities == (Fraction(-10),)
    assert book.cash == 2000.0
    assert book.total_cost == 0.0
    assert result.interval_cost == 0.0
    assert _close(book.portfolio_value, Fraction(900))


def test_unlevered_long_spot_does_not_liquidate_on_intrabar_crash() -> None:
    executor = MarketExecutor(
        _dataset(open_=[100.0], high=[100.0], low=[1.0], close=[100.0]), _cost()
    )
    result = _hold(executor, _book([10.0], 0.0))
    assert not result.book.insolvent
    assert result.book.exact_quantities == (Fraction(10),)
    assert result.book.total_cost == 0.0


def test_close_only_breach_from_funding_still_liquidates_at_mark() -> None:
    # High 155 is within maintenance (surplus 62.5); close/mark 150 leaves a
    # 125 surplus, then a -10% funding payment of 150 breaches at the close.
    executor = MarketExecutor(
        _dataset(
            open_=[100.0],
            high=[155.0],
            low=[100.0],
            close=[150.0],
            funding=[-0.1],
        ),
        _cost(),
    )
    result = _hold(executor, _book([-10.0], 2000.0))
    book = result.book
    assert book.termination_reason is EconomicTerminationReason.MARGIN_CALL
    assert book.exact_quantities == (Fraction(0),)
    assert _close(result.interval_funding, Fraction(-150))
    # 2000 - 150 funding - 10 * 150 - 1500 * 0.0015 = 347.75.
    assert _close(book.cash, Fraction("347.75"))
    assert _close(book.total_cost, Fraction("2.25"))


def test_gap_through_maintenance_at_open_liquidates_at_open() -> None:
    executor = MarketExecutor(
        _dataset(open_=[170.0], high=[175.0], low=[168.0], close=[172.0]), _cost()
    )
    result = _hold(executor, _book([-10.0], 2000.0))
    book = result.book
    assert book.termination_reason is EconomicTerminationReason.MARGIN_CALL
    assert book.exact_quantities == (Fraction(0),)
    # Liquidated at the gap open 170, not at the later high 175.
    assert _close(book.cash, Fraction("297.45"))
    assert _close(book.total_cost, Fraction("2.55"))


def test_shared_margin_uses_joint_adverse_extremes() -> None:
    # Long A and short B. Separately each extreme is within maintenance:
    # A at 80 alone: 800 vs 450; B at 130 alone: 700 vs 575. Jointly:
    # 1000 + 800 - 1300 = 500 < 0.25 * (800 + 1300) = 525.
    executor = MarketExecutor(
        _dataset(
            open_=[100.0, 100.0],
            high=[130.0, 130.0],
            low=[80.0, 70.0],
            close=[100.0, 100.0],
        ),
        _cost(),
    )
    result = _hold(executor, _book([10.0, -10.0], 1000.0))
    book = result.book
    assert book.termination_reason is EconomicTerminationReason.MARGIN_CALL
    assert book.exact_quantities == (Fraction(0), Fraction(0))
    # Liquidated at A's low 80 and B's high 130: 500 - 2100 * 0.0015 = 496.85.
    assert _close(book.cash, Fraction("496.85"))
    assert _close(float(result.cost_by_symbol[0]), Fraction("1.2"))
    assert _close(float(result.cost_by_symbol[1]), Fraction("1.95"))


def test_liquidation_impact_uses_existing_capacity_reference() -> None:
    # Previous-bar capacity: close 100 * volume 272 = 27,200 quote notional.
    # Liquidation notional 1700 -> quote participation 1/16 (native 10/272 is
    # smaller), so impact = 0.01 * sqrt(1/16) = 0.0025.
    executor = MarketExecutor(
        _dataset(open_=[100.0], high=[170.0], low=[100.0], close=[110.0], volume=272.0),
        _cost(impact_rate=0.01),
    )
    result = _hold(executor, _book([-10.0], 2000.0))
    unit = _UNIT_COST + Fraction("0.0025")
    assert _close(result.book.total_cost, 1700 * unit)
    assert _close(result.book.cash, 2000 - 1700 - 1700 * unit)


@pytest.mark.parametrize(
    "mode, cash, charged",
    [("floor_zero", Fraction(0), Fraction(0)), ("retain_debt", None, None)],
)
def test_intrabar_wipeout_is_insolvency_with_declared_valuation(
    mode: str, cash: Fraction | None, charged: Fraction | None
) -> None:
    executor = MarketExecutor(
        _dataset(open_=[100.0], high=[250.0], low=[100.0], close=[110.0]),
        _cost(),
        insolvency_valuation=mode,
    )
    result = _hold(executor, _book([-10.0], 2000.0))
    book = result.book
    assert book.termination_reason is EconomicTerminationReason.INSOLVENCY
    assert book.exact_quantities == (Fraction(0),)
    liquidation_cost = 2500 * _UNIT_COST  # 3.75
    if mode == "retain_debt":
        # Debt keeps the full forced-close cost: 2000 - 2500 - 3.75.
        assert _close(book.cash, Fraction("-503.75"))
        assert _close(book.total_cost, liquidation_cost)
    else:
        assert cash is not None and charged is not None
        # floor_zero cannot charge a cost against nonpositive equity.
        assert _close(book.cash, cash)
        assert _close(book.total_cost, charged)


@pytest.mark.parametrize("mode", ["floor_zero", "retain_debt"])
def test_zero_cost_tick_rounded_close_liquidation_reconciles_return(mode: str) -> None:
    dataset = _dataset(
        open_=[100.0],
        high=[155.0],
        low=[100.0],
        close=[153.0],
        funding=[-0.1],
    )
    executor = MarketExecutor(
        dataset,
        _cost(fee_rate=0.0, spread_rate=0.0, tick_size=5.0),
        insolvency_valuation=mode,
    )
    result = _hold(executor, _book([-10.0], 2000.0))

    # The short survives the intrabar high. Funding then debits 153 and
    # breaches maintenance at mark 153. The forced buy rounds to 155.
    assert result.book.termination_reason is EconomicTerminationReason.MARGIN_CALL
    assert result.book.exact_quantities == (Fraction(0),)
    assert result.interval_cost == 0.0
    assert result.interval_funding == pytest.approx(-153.0)
    assert result.book.cash == pytest.approx(297.0)
    expected = float(Fraction(297, 1000) - 1)
    assert result.interval_net_return == pytest.approx(expected)
    assert result.book.returns_history[-1] == pytest.approx(expected)


def test_liquidation_rejects_underflowed_nonzero_impact_participation() -> None:
    from trade_rl.data.contracts import VolumeUnit

    dataset = replace(
        _dataset(
            open_=[100.0],
            high=[100.0],
            low=[100.0],
            close=[100.0],
            volume=1e200,
        ),
        volume_units=(VolumeUnit.QUOTE_NOTIONAL,),
    )
    quantities = np.array([1e-202])
    notionals = np.array([1e-200])
    executor = MarketExecutor(dataset, _cost(impact_rate=1e200))

    with pytest.raises(ValueError, match="nonzero execution cost rate"):
        executor._liquidation_participation(quantities, notionals, market_index=2)

    # A zero configured impact must still admit the same finite inputs.
    control = MarketExecutor(dataset, _cost(impact_rate=0.0))
    assert control._liquidation_participation(
        quantities, notionals, market_index=2
    ).tolist() == [0.0]
