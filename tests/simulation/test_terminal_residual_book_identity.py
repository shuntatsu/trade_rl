"""Terminal residual valuation must use the same market/account dimensions."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from trade_rl.data.market import MarketDataset
from trade_rl.simulation.accounting import BookState
from trade_rl.simulation.execution import ExecutionCostConfig, MarketExecutor
from trade_rl.simulation.orders.model import (
    OrderBookState,
    OrderIntent,
    OrderType,
    TimeInForce,
)
from trade_rl.simulation.terminal_residual import terminal_residual_exit_cost


def _executor() -> MarketExecutor:
    shape = (4, 2)
    prices = np.full(shape, 100.0)
    dataset = MarketDataset(
        dataset_id="d" * 64,
        symbols=("AAA", "BBB"),
        timestamps=np.datetime64("2024-01-01", "ns")
        + np.arange(4) * np.timedelta64(1, "h"),
        features=np.zeros((*shape, 1), dtype=np.float32),
        global_features=np.zeros((4, 1), dtype=np.float32),
        open=prices,
        high=prices + 1,
        low=prices - 1,
        close=prices,
        volume=np.full(shape, 100.0),
        funding_rate=np.zeros(shape),
        tradable=np.ones(shape, dtype=bool),
        feature_available=np.ones((*shape, 1), dtype=bool),
        feature_names=("ret",),
        global_feature_names=("regime",),
        periods_per_year=8760,
        contract_multipliers=np.array([2.0, 3.0]),
    ).with_content_identity({"fixture": "terminal-residual-book-identity"})
    return MarketExecutor(dataset, replace(ExecutionCostConfig.zero(), fee_rate=0.01))


def _book(quantities: tuple[float, ...], multipliers: tuple[float, ...]) -> BookState:
    marks = np.full(len(quantities), 100.0)
    q = np.asarray(quantities)
    m = np.asarray(multipliers)
    return BookState(
        quantities=q,
        cash=1000.0 - float(np.sum(q * marks * m)),
        mark_prices=marks,
        peak_value=1000.0,
        contract_multipliers=m,
    )


@pytest.mark.parametrize(
    ("quantities", "multipliers"),
    [
        ((1.0,), (2.0,)),
        ((0.0,), (2.0,)),
        ((0.0, 0.0, 0.0), (2.0, 3.0, 1.0)),
        ((1.0, 0.0), (1.0, 3.0)),
        ((0.0, -1.0), (2.0, 1.0)),
        ((0.0, 0.0), (3.0, 2.0)),
    ],
)
def test_mismatched_account_is_rejected(
    quantities: tuple[float, ...], multipliers: tuple[float, ...]
) -> None:
    book = _book(quantities, multipliers)
    before = book.clone()
    with pytest.raises(ValueError, match="market symbols|contract[_ ]multipliers"):
        terminal_residual_exit_cost(_executor(), book, row_index=3)
    assert book.exact_quantities == before.exact_quantities
    assert book.cash == before.cash
    np.testing.assert_array_equal(book.mark_prices, before.mark_prices)


def test_matched_account_uses_both_contract_multipliers() -> None:
    book = _book((1.0, -1.0), (2.0, 3.0))
    report = terminal_residual_exit_cost(_executor(), book, row_index=3)
    assert [symbol.notional for symbol in report.symbols] == [200.0, 300.0]
    assert report.total_exit_cost == pytest.approx(5.0)
    assert book.portfolio_value == 1000.0


def _close_first_intent(executor: MarketExecutor) -> OrderIntent:
    return OrderIntent.create(
        dataset_id=executor.dataset.dataset_id,
        target_identity="close-first",
        execution_policy_digest=executor.execution_policy_digest,
        symbol_index=0,
        requested_quantity=-1.0,
        order_type=OrderType.MARKET,
        time_in_force=TimeInForce.GTC,
        limit_price=None,
        stop_price=None,
        submit_index=0,
        eligible_index=1,
        expiry_index=None,
        submission_reference_price=100.0,
        decision_equity=1000.0,
    )


@pytest.mark.parametrize("multipliers", [(1.0, 3.0), (2.0, 1.0)])
def test_direct_orders_reject_incompatible_book(
    multipliers: tuple[float, float],
) -> None:
    executor = _executor()
    book = _book((1.0, -1.0), multipliers)
    with pytest.raises(ValueError, match="contract multipliers"):
        executor.execute_orders(
            book,
            OrderBookState.empty(),
            (_close_first_intent(executor),),
            start_index=0,
            bars=1,
        )
    assert book.portfolio_value == 1000.0
    assert tuple(book.quantities) == (1.0, -1.0)


@pytest.mark.parametrize("multipliers", [(1.0, 3.0), (2.0, 1.0)])
def test_direct_liquidation_rejects_incompatible_book(
    multipliers: tuple[float, float],
) -> None:
    executor = _executor()
    book = _book((1.0, -1.0), multipliers)
    with pytest.raises(ValueError, match="contract multipliers"):
        executor.liquidate_at_close(book, index=1)
    assert book.portfolio_value == 1000.0
    assert tuple(book.quantities) == (1.0, -1.0)


def test_direct_orders_preserve_matched_signed_cost() -> None:
    executor = _executor()
    book = _book((1.0, -1.0), (2.0, 3.0))
    result = executor.execute_orders(
        book,
        OrderBookState.empty(),
        (_close_first_intent(executor),),
        start_index=0,
        bars=1,
    )
    # Independently: close a 1-unit long at 100 with multiplier 2 and 1% fee.
    assert result.filled_notional == pytest.approx(200.0)
    assert result.interval_cost == pytest.approx(2.0)
    assert result.book.portfolio_value == pytest.approx(998.0)
    assert tuple(result.book.quantities) == (0.0, -1.0)
    assert book.portfolio_value == 1000.0
    assert tuple(book.quantities) == (1.0, -1.0)


def test_direct_liquidation_preserves_matched_signed_cost() -> None:
    book = _book((1.0, -1.0), (2.0, 3.0))
    result = _executor().liquidate_at_close(book, index=1)
    # Independently: (200 long + 300 short gross notional) * 1% = 5.
    assert result.interval_cost == pytest.approx(5.0)
    assert result.book.portfolio_value == pytest.approx(995.0)
    assert tuple(result.book.quantities) == (0.0, 0.0)
    assert book.portfolio_value == 1000.0
    assert tuple(book.quantities) == (1.0, -1.0)
