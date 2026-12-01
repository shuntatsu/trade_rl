"""Terminal residual valuation must use the same market/account dimensions."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, replace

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


def _executor(
    *,
    symbol_prices: tuple[float, float] = (100.0, 100.0),
    multipliers: tuple[float, float] = (2.0, 3.0),
) -> MarketExecutor:
    shape = (4, 2)
    prices = np.tile(symbol_prices, (shape[0], 1))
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
        contract_multipliers=np.array(multipliers),
    ).with_content_identity({"fixture": "terminal-residual-book-identity"})
    return MarketExecutor(dataset, replace(ExecutionCostConfig.zero(), fee_rate=0.01))


def _book(
    quantities: tuple[float, ...],
    multipliers: tuple[float, ...],
    *,
    symbol_prices: tuple[float, ...] | None = None,
) -> BookState:
    marks = (
        np.full(len(quantities), 100.0)
        if symbol_prices is None
        else np.asarray(symbol_prices)
    )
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


def _assert_book_unchanged(book: BookState, before: BookState) -> None:
    # Inspect every dataclass field, including exact inventory and all diagnostics,
    # without calling clone()/exact_quantities (which may normalize mutable state).
    for field in fields(BookState):
        actual = getattr(book, field.name)
        expected = getattr(before, field.name)
        if isinstance(expected, np.ndarray):
            np.testing.assert_array_equal(
                actual, expected, err_msg=field.name, strict=True
            )
        else:
            assert actual == expected, field.name


def _assert_market_book_rejected(
    book: BookState,
    boundary: str,
    diagnostic: str,
    *,
    market_multipliers: tuple[float, float] = (2.0, 3.0),
) -> None:
    before = deepcopy(book)
    executor = _executor(multipliers=market_multipliers)
    orders = OrderBookState.empty()
    with pytest.raises(ValueError, match=diagnostic):
        if boundary == "orders":
            executor.execute_orders(
                book, orders, (_close_first_intent(executor),), start_index=0, bars=1
            )
        elif boundary == "target":
            executor.execute_interval(book, np.zeros(2), start_index=0, bars=1)
        elif boundary == "liquidation":
            executor.liquidate_at_close(book, index=1)
        elif boundary == "residual":
            terminal_residual_exit_cost(executor, book, row_index=3)
        else:
            raise AssertionError(f"unknown test boundary: {boundary}")
    _assert_book_unchanged(book, before)
    assert not orders.active_orders
    assert not tuple(orders.terminal_orders)


@pytest.mark.parametrize("boundary", ["orders", "target", "liquidation", "residual"])
@pytest.mark.parametrize(
    ("quantities", "multipliers", "diagnostic"),
    [
        ((1.0,), (2.0,), "market symbols"),
        ((0.0,), (2.0,), "market symbols"),
        ((0.0, 0.0, 0.0), (2.0, 3.0, 1.0), "market symbols"),
        ((1.0, -1.0), (2.0, 1.0), "contract multipliers"),
        ((0.0, 0.0), (3.0, 2.0), "contract multipliers"),
    ],
)
def test_invalid_market_book_leaves_all_state_unchanged(
    boundary: str,
    quantities: tuple[float, ...],
    multipliers: tuple[float, ...],
    diagnostic: str,
) -> None:
    book = _book(quantities, multipliers)
    _assert_market_book_rejected(book, boundary, diagnostic)


def _assert_float64_vector(actual: np.ndarray, expected: list[float]) -> None:
    assert isinstance(actual, np.ndarray)
    assert actual.dtype == np.float64
    assert actual.shape == (len(expected),)
    np.testing.assert_allclose(actual, np.array(expected, dtype=np.float64))


def test_second_symbol_short_close_uses_its_own_multiplier() -> None:
    executor = _executor(symbol_prices=(100.0, 80.0))
    book = _book((2.0, -3.0), (2.0, 3.0), symbol_prices=(100.0, 80.0))
    before = deepcopy(book)
    intent = OrderIntent.create(
        dataset_id=executor.dataset.dataset_id,
        target_identity="close-second-short",
        execution_policy_digest=executor.execution_policy_digest,
        symbol_index=1,
        requested_quantity=3.0,
        order_type=OrderType.MARKET,
        time_in_force=TimeInForce.GTC,
        limit_price=None,
        stop_price=None,
        submit_index=0,
        eligible_index=1,
        expiry_index=None,
        submission_reference_price=80.0,
        decision_equity=1000.0,
    )
    result = executor.execute_orders(
        book, OrderBookState.empty(), (intent,), start_index=0, bars=1
    )
    # Independent: close 3 short contracts at 80 * 3, fee 7.2;
    # initial cash 1320 minus 720 and 7.2 leaves 592.8 plus 400 long.
    _assert_float64_vector(result.filled_notional_by_symbol, [0.0, 720.0])
    _assert_float64_vector(result.cost_by_symbol, [0.0, 7.2])
    assert result.interval_cost == pytest.approx(7.2)
    assert result.book.cash == pytest.approx(592.8)
    assert result.book.portfolio_value == pytest.approx(992.8)
    assert tuple(result.book.quantities) == (2.0, 0.0)
    _assert_float64_vector(result.book.quantities, [2.0, 0.0])
    _assert_float64_vector(result.book.mark_prices, [100.0, 80.0])
    assert result.book.contract_multipliers is not None
    _assert_float64_vector(result.book.contract_multipliers, [2.0, 3.0])
    _assert_book_unchanged(book, before)


def test_asymmetric_liquidation_checks_per_symbol_cost_and_cash() -> None:
    executor = _executor(symbol_prices=(100.0, 80.0))
    book = _book((2.0, -3.0), (2.0, 3.0), symbol_prices=(100.0, 80.0))
    before = deepcopy(book)
    result = executor.liquidate_at_close(book, index=1)
    # Independent gross notionals are 2*100*2=400 and 3*80*3=720.
    # 1320 + 400 - 720 - 4 - 7.2 = 988.8, all positions closed.
    _assert_float64_vector(result.filled_notional_by_symbol, [400.0, 720.0])
    _assert_float64_vector(result.cost_by_symbol, [4.0, 7.2])
    assert result.interval_cost == pytest.approx(11.2)
    assert result.book.cash == pytest.approx(988.8)
    assert result.book.portfolio_value == pytest.approx(988.8)
    assert tuple(result.book.quantities) == (0.0, 0.0)
    _assert_float64_vector(result.book.quantities, [0.0, 0.0])
    _assert_float64_vector(result.book.mark_prices, [100.0, 80.0])
    assert result.book.contract_multipliers is not None
    _assert_float64_vector(result.book.contract_multipliers, [2.0, 3.0])
    _assert_book_unchanged(book, before)


@pytest.mark.parametrize("boundary", ["orders", "target", "liquidation", "residual"])
@pytest.mark.parametrize("multipliers", [(1.0, 1.0), (2.0, 3.0)])
def test_missing_multiplier_after_book_construction_fails_closed(
    boundary: str, multipliers: tuple[float, float]
) -> None:
    book = _book((1.0, -1.0), multipliers)
    # None at initialization means unit multipliers; after initialization, it
    # represents poisoned public state and must not silently default again.
    book.contract_multipliers = None
    _assert_market_book_rejected(
        book, boundary, "contract multipliers", market_multipliers=multipliers
    )


def test_explicit_unit_multiplier_is_valid():
    executor = _executor(multipliers=(1.0, 1.0))
    book = _book((1.0, -1.0), (1.0, 1.0))
    before = deepcopy(book)
    report = terminal_residual_exit_cost(executor, book, row_index=3)
    assert [symbol.notional for symbol in report.symbols] == [100.0, 100.0]
    assert report.total_exit_cost == pytest.approx(2.0)
    _assert_book_unchanged(book, before)
