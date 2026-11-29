from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from trade_rl.data.contracts import VolumeUnit
from trade_rl.data.market import MarketDataset
from trade_rl.simulation import MarketExecutor
from trade_rl.simulation.accounting import BookState, EconomicTerminationReason
from trade_rl.simulation.execution import ExecutionCostConfig
from trade_rl.simulation.orders.model import (
    OrderBookState,
    OrderIntent,
    OrderStatus,
    OrderType,
    PendingOrder,
    TimeInForce,
)
from trade_rl.simulation.quantities import exact_quantity
from trade_rl.simulation.stateful.bar_lifecycle import StatefulBarContext
from trade_rl.simulation.stateful.order_transitions import (
    StatefulOrderTransitionProcessor,
    _AdmissionBookProjection,
)
from trade_rl.simulation.stateful.runtime import StatefulExecutionRuntime
from trade_rl.simulation.stateful.symbol_fills import StatefulSymbolFillProcessor
from trade_rl.simulation.targets.execution import execute_target_statefully


def _market(**overrides: object) -> MarketDataset:
    n_bars = 6
    shape = (n_bars, 1)
    close = np.full(shape, 100.0)
    values: dict[str, object] = {
        "dataset_id": "d" * 64,
        "symbols": ("S0",),
        "timestamps": np.datetime64("2026-01-01", "ns")
        + np.arange(n_bars) * np.timedelta64(1, "h"),
        "features": np.zeros((n_bars, 1, 1), dtype=np.float32),
        "global_features": np.zeros((n_bars, 1), dtype=np.float32),
        "open": close.copy(),
        "high": close + 10.0,
        "low": close - 10.0,
        "close": close.copy(),
        "volume": np.full(shape, 1_000.0),
        "funding_rate": np.zeros(shape),
        "tradable": np.ones(shape, dtype=np.bool_),
        "feature_available": np.ones((n_bars, 1, 1), dtype=np.bool_),
        "feature_names": ("ret",),
        "global_feature_names": ("regime",),
        "periods_per_year": 8_760,
    }
    values.update(overrides)
    return MarketDataset(**values)


def _executor(
    dataset: MarketDataset,
    **config_overrides: object,
) -> MarketExecutor:
    config = replace(
        ExecutionCostConfig.zero(),
        path_mode="conservative",
        processing_bar_volume_capacity=True,
        partial_fill_carry=True,
        **config_overrides,
    )
    return MarketExecutor(dataset, config)


def _intent(
    executor: MarketExecutor,
    quantity: float,
    *,
    order_type: OrderType = OrderType.MARKET,
    limit_price: float | None = None,
    stop_price: float | None = None,
    submit_index: int = 0,
    eligible_index: int = 1,
    expiry_index: int | None = None,
    time_in_force: TimeInForce = TimeInForce.GTC,
    target_identity: str = "target-1",
    submission_reference_price: float = 100.0,
) -> OrderIntent:
    return OrderIntent.create(
        dataset_id=executor.dataset.dataset_id,
        target_identity=target_identity,
        execution_policy_digest=executor.execution_policy_digest,
        symbol_index=0,
        requested_quantity=quantity,
        order_type=order_type,
        time_in_force=time_in_force,
        limit_price=limit_price,
        stop_price=stop_price,
        submit_index=submit_index,
        eligible_index=eligible_index,
        expiry_index=expiry_index,
        submission_reference_price=submission_reference_price,
        decision_equity=1_000.0,
    )


def _zero_book(dataset: MarketDataset) -> BookState:
    return BookState.zero(
        1,
        1_000.0,
        dataset.close[0],
        dataset.resolved_array("contract_multipliers"),
    )


def test_unmarketable_limit_open_projection_underflow_rejects_before_order_state() -> (
    None
):
    """An eligible event must not precede an unbookable open-mark reservation."""
    tiny_price = 1e-200
    prices = np.full((6, 1), tiny_price)
    dataset = _market(
        open=prices.copy(),
        high=prices.copy(),
        low=prices.copy(),
        close=prices.copy(),
        contract_multipliers=np.array([tiny_price]),
    )
    executor = _executor(dataset)
    book = BookState.zero(1, 1_000.0, np.array([tiny_price]), np.array([tiny_price]))
    runtime = StatefulExecutionRuntime.create(executor, book, OrderBookState.empty())
    runtime.submit_intents(
        (_intent(executor, -1.0, order_type=OrderType.LIMIT, limit_price=1e200),)
    )
    runtime.initialize_metrics()
    context = SimpleNamespace(
        processing_index=1,
        open_prices=np.array([tiny_price]),
        tick_size=np.zeros(1),
        lot_size=np.zeros(1),
        minimum_notional=np.zeros(1),
    )
    with np.errstate(over="raise", under="raise", invalid="raise"):
        accepted = StatefulOrderTransitionProcessor(executor).prepare_orders(
            runtime, context
        )
    assert accepted == []
    assert [(event.event_type, event.reason) for event in runtime.events] == [
        ("submitted", None),
        ("rejected", "unrepresentable_notional"),
    ]
    assert runtime.rejected_count == 1
    assert runtime.book.quantities.tolist() == [0.0]
    assert runtime.book.cash == 1_000.0
    assert runtime.fill_count == 0
    assert book.quantities.tolist() == [0.0]


@pytest.mark.parametrize("quantity", [-1.0, 1.0])
@pytest.mark.parametrize("time_in_force", [TimeInForce.GTC, TimeInForce.IOC])
def test_unrepresentable_order_is_rejected_at_stateful_admission(
    quantity: float, time_in_force: TimeInForce
) -> None:
    """An order rejected at admission must not reach capacity or fill accounting."""
    tiny_price = 1e-200
    prices = np.full((6, 1), tiny_price)
    dataset = _market(
        open=prices.copy(),
        high=prices.copy(),
        low=prices.copy(),
        close=prices.copy(),
        volume=np.full((6, 1), 100.0),
        volume_units=(VolumeUnit.QUOTE_NOTIONAL,),
        contract_multipliers=np.array([1e-200]),
    )
    executor = _executor(dataset, max_participation_rate=1.0)
    intent = _intent(executor, quantity, time_in_force=time_in_force)

    result = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )

    assert [event.event_type for event in result.order_events] == [
        "submitted",
        "rejected",
    ]
    assert result.order_events[-1].reason == "unrepresentable_notional"
    assert result.rejected_count == 1
    assert result.fill_count == 0
    assert result.capacity_evidence == ()
    assert result.order_book.active_orders == ()
    terminal = result.order_book.terminal_orders
    assert len(terminal) == 1
    assert terminal[0].status is OrderStatus.REJECTED
    assert terminal[0].terminal_reason == "unrepresentable_notional"
    assert result.book.quantities.tolist() == [0.0]
    assert result.book.cash == 1_000.0


@pytest.mark.parametrize("signed_quantity", [-1.0, 1.0])
def test_projected_admission_economics_ignore_strict_underflow_for_subnormal(
    signed_quantity: float,
) -> None:
    """Accepted subnormal values must not crash risk projection before fill."""
    price = 1e-160
    multiplier = 5e-164
    book = BookState.zero(1, 1_000.0, np.array([price]), np.array([multiplier]))
    with np.errstate(over="raise", under="raise", invalid="raise"):
        projected = _AdmissionBookProjection.from_book(
            book, mark_prices=np.array([price])
        )
        projected.apply_admitted_order(
            symbol_index=0, quantity=signed_quantity, price=price
        )
        assert projected.portfolio_value == 1_000.0
    assert projected.quantities.tolist() == [signed_quantity]
    assert projected.cash == 1_000.0


@pytest.mark.parametrize("signed_quantity", [-1.0, 1.0])
def test_projected_existing_subnormal_book_evaluates_under_strict_numpy(
    signed_quantity: float,
) -> None:
    book = BookState(
        quantities=np.array([signed_quantity]),
        cash=1_000.0,
        mark_prices=np.array([1e-160]),
        peak_value=1_000.0,
        contract_multipliers=np.array([5e-164]),
    )
    with np.errstate(over="raise", under="raise", invalid="raise"):
        projected = _AdmissionBookProjection.from_book(
            book, mark_prices=np.array([1e-160])
        )
        assert projected.portfolio_value == 1_000.0
    assert projected.quantities.tolist() == [signed_quantity]


@pytest.mark.parametrize("price,multiplier", [(1e-200, 1e-200), (1e308, 1e308)])
def test_projected_unrepresentable_order_does_not_mutate_projection(
    price: float, multiplier: float
) -> None:
    """A failed proposed order must not reserve phantom inventory or cash."""
    book = BookState.zero(1, 1_000.0, np.array([price]), np.array([multiplier]))
    projected = _AdmissionBookProjection.from_book(book, mark_prices=np.array([price]))
    before = (
        projected.quantities.copy(),
        projected.cash,
        projected.portfolio_value,
        projected.insolvent,
    )
    with pytest.raises(ValueError, match="non-finite|nonzero position value"):
        projected.apply_admitted_order(symbol_index=0, quantity=1.0, price=price)
    np.testing.assert_array_equal(projected.quantities, before[0])
    assert projected.cash == before[1]
    assert projected.portfolio_value == before[2]
    assert projected.insolvent == before[3]
    assert book.quantities.tolist() == [0.0]


@pytest.mark.parametrize("numpy_input", ["quantity", "price"])
def test_projected_numpy_scalar_overflow_is_rejected_atomically_under_strict_numpy(
    numpy_input: str,
) -> None:
    """Raw NumPy scalar overflow cannot escape admission as FloatingPointError."""
    book = BookState.zero(1, 1_000.0, np.array([1e308]), np.array([1e308]))
    projected = _AdmissionBookProjection.from_book(book, mark_prices=np.array([1e308]))
    previous = (projected.quantities.copy(), projected.cash, projected.insolvent)
    quantity = np.float64(1.0) if numpy_input == "quantity" else 1.0
    price = np.float64(1e308) if numpy_input == "price" else 1e308
    with np.errstate(over="raise", under="raise", invalid="raise"):
        with pytest.raises(ValueError, match="non-finite|overflow"):
            projected.apply_admitted_order(
                symbol_index=0, quantity=quantity, price=price
            )
    np.testing.assert_array_equal(projected.quantities, previous[0])
    assert projected.cash == previous[1]
    assert projected.insolvent == previous[2]


@pytest.mark.parametrize("numpy_input", ["quantity", "price"])
def test_projected_numpy_scalar_representable_subnormal_stays_valid_under_strict_numpy(
    numpy_input: str,
) -> None:
    """Numerical error normalization must not reject a nonzero valid subnormal."""
    mark = 1e-160
    multiplier = 5e-164
    book = BookState.zero(1, 1_000.0, np.array([mark]), np.array([multiplier]))
    projected = _AdmissionBookProjection.from_book(book, mark_prices=np.array([mark]))
    quantity = np.float64(1.0) if numpy_input == "quantity" else 1.0
    price = np.float64(mark) if numpy_input == "price" else mark
    with np.errstate(over="raise", under="raise", invalid="raise"):
        projected.apply_admitted_order(symbol_index=0, quantity=quantity, price=price)
        assert projected.portfolio_value == 1_000.0
    assert projected.quantities.tolist() == [1.0]
    assert projected.cash == 1_000.0


def test_existing_projection_exposure_cannot_underflow_at_processing_open() -> None:
    """A bookable prior mark must not become phantom zero risk at new open."""
    book = BookState(
        quantities=np.array([1.0]),
        cash=1_000.0,
        mark_prices=np.array([1.0]),
        peak_value=1_000.0,
        contract_multipliers=np.array([1e-200]),
    )
    with pytest.raises(ValueError, match="nonzero position value"):
        _AdmissionBookProjection.from_book(book, mark_prices=np.array([1e-200]))
    assert book.quantities.tolist() == [1.0]
    assert book.cash == 1_000.0


@pytest.mark.parametrize("signed_position", [-1.0, 1.0])
@pytest.mark.parametrize("signed_order", [-1.0, 1.0])
def test_stateful_existing_subnormal_exposure_admission_under_strict_numpy(
    signed_position: float, signed_order: float
) -> None:
    """Existing valid tiny positions cannot crash the gross exposure guard."""
    price = 1e-160
    multiplier = 5e-164
    prices = np.full((6, 1), price)
    dataset = _market(
        open=prices.copy(),
        high=prices.copy(),
        low=prices.copy(),
        close=prices.copy(),
        volume=np.full((6, 1), 100.0),
        volume_units=(VolumeUnit.QUOTE_NOTIONAL,),
        contract_multipliers=np.array([multiplier]),
    )
    executor = _executor(dataset, max_participation_rate=1.0)
    book = BookState(
        quantities=np.array([signed_position]),
        cash=1_000.0,
        mark_prices=np.array([price]),
        peak_value=1_000.0,
        contract_multipliers=np.array([multiplier]),
    )
    # Set up the real stateful runtime before entering strict NumPy mode:
    # BookState cloning is a separate accounting contract covered in #1144.
    runtime = StatefulExecutionRuntime.create(executor, book, OrderBookState.empty())
    runtime.submit_intents((_intent(executor, signed_order),))
    runtime.initialize_metrics()
    context = SimpleNamespace(
        processing_index=1,
        open_prices=np.array([price]),
        tick_size=np.zeros(1),
        lot_size=np.zeros(1),
        minimum_notional=np.zeros(1),
    )
    with np.errstate(over="raise", under="raise", invalid="raise"):
        accepted = StatefulOrderTransitionProcessor(executor).prepare_orders(
            runtime, context
        )
    assert len(accepted) == 1
    assert accepted[0].status is OrderStatus.ELIGIBLE
    assert accepted[0].remaining_quantity == signed_order
    assert [event.event_type for event in runtime.events] == [
        "submitted",
        "eligible",
    ]
    # Admission only reserves the internal risk projection; no real fill yet.
    assert runtime.book.quantities.tolist() == [signed_position]
    assert runtime.book.cash == 1_000.0
    assert runtime.fill_count == 0
    assert book.quantities.tolist() == [signed_position]
    assert book.cash == 1_000.0


@pytest.mark.parametrize(
    "signed_position,signed_order",
    [
        (np.nextafter(0.0, 1.0), -0.1),
        (-np.nextafter(0.0, 1.0), 0.1),
        (1.0, -0.5),
        (-1.0, 0.5),
    ],
)
def test_stateful_opposite_signed_admission_never_multiplies_tiny_position(
    signed_position: float, signed_order: float
) -> None:
    """An eligible order must emit its event under strict NumPy, even for dust."""
    price = 1e308
    prices = np.full((6, 1), price)
    dataset = _market(
        open=prices.copy(),
        high=prices.copy(),
        low=prices.copy(),
        close=prices.copy(),
        contract_multipliers=np.ones(1),
    )
    executor = _executor(dataset, max_leverage=1.0)
    initial_cash = 5e307 if signed_position == 1.0 else 1.6e308
    book = BookState(
        quantities=np.array([signed_position]),
        cash=initial_cash,
        mark_prices=np.array([price]),
        peak_value=1.6e308,
        contract_multipliers=np.ones(1),
    )
    runtime = StatefulExecutionRuntime.create(executor, book, OrderBookState.empty())
    runtime.submit_intents(
        (_intent(executor, signed_order, submission_reference_price=price),)
    )
    runtime.initialize_metrics()
    context = SimpleNamespace(
        processing_index=1,
        open_prices=np.array([price]),
        tick_size=np.zeros(1),
        lot_size=np.zeros(1),
        minimum_notional=np.zeros(1),
    )

    with np.errstate(over="raise", under="raise", invalid="raise"):
        accepted = StatefulOrderTransitionProcessor(executor).prepare_orders(
            runtime, context
        )

    assert len(accepted) == 1
    assert accepted[0].status is OrderStatus.ELIGIBLE
    assert [(event.event_type, event.reason) for event in runtime.events] == [
        ("submitted", None),
        ("eligible", None),
    ]
    assert runtime.book.quantities[0] == signed_position
    assert runtime.book.cash == initial_cash
    assert runtime.fill_count == 0
    assert runtime.rejected_count == 0


@pytest.mark.parametrize("capacity_volume,expected_ratio", [(0.0, 0.0), (1.0, 1.0)])
def test_tiny_nonzero_stateful_request_has_real_fill_ratio(
    capacity_volume: float, expected_ratio: float
) -> None:
    """A tiny real order is not the identity/no-request case."""
    price = 0.1
    prices = np.full((6, 1), price)
    dataset = _market(
        open=prices.copy(),
        high=prices.copy(),
        low=prices.copy(),
        close=prices.copy(),
        volume=np.full((6, 1), capacity_volume),
    )
    executor = _executor(dataset, max_participation_rate=1.0)
    intent = OrderIntent.create(
        dataset_id=dataset.dataset_id,
        target_identity="tiny-fill-ratio",
        execution_policy_digest=executor.execution_policy_digest,
        symbol_index=0,
        requested_quantity=2e-12,
        order_type=OrderType.MARKET,
        time_in_force=TimeInForce.GTC,
        limit_price=None,
        stop_price=None,
        submit_index=0,
        eligible_index=1,
        expiry_index=None,
        submission_reference_price=price,
        decision_equity=1_000.0,
    )
    result = executor.execute_orders(
        BookState.zero(1, 1_000.0, np.array([price])),
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )
    assert result.requested_notional == pytest.approx(2e-13)
    assert result.requested_notional > 0.0
    assert result.fill_ratio == expected_ratio
    if expected_ratio == 0.0:
        assert result.fill_count == 0
        assert result.filled_notional == 0.0
        assert result.unfilled_turnover == result.requested_turnover
    else:
        assert result.fill_count == 1
        assert result.filled_notional > 0.0
        assert result.unfilled_turnover == 0.0


def test_unrepresentable_requested_reference_notional_fails_before_execution() -> None:
    current_price = 1.0
    prices = np.full((6, 1), current_price)
    dataset = _market(
        open=prices.copy(),
        high=prices.copy(),
        low=prices.copy(),
        close=prices.copy(),
        volume=np.zeros((6, 1)),
        contract_multipliers=np.array([1e-200]),
    )
    executor = _executor(dataset, max_participation_rate=1.0)
    intent = OrderIntent.create(
        dataset_id=dataset.dataset_id,
        target_identity="requested-reference-underflow",
        execution_policy_digest=executor.execution_policy_digest,
        symbol_index=0,
        requested_quantity=1.0,
        order_type=OrderType.MARKET,
        time_in_force=TimeInForce.GTC,
        limit_price=None,
        stop_price=None,
        submit_index=0,
        eligible_index=1,
        expiry_index=None,
        submission_reference_price=1e-200,
        decision_equity=1_000.0,
    )
    book = BookState.zero(1, 1_000.0, np.array([current_price]), np.array([1e-200]))
    with pytest.raises(ValueError, match="requested reference notional"):
        executor.execute_orders(
            book, OrderBookState.empty(), (intent,), start_index=0, bars=1
        )
    assert book.quantities.tolist() == [0.0]
    assert book.cash == 1_000.0
    assert book.fill_count == 0


def test_unrepresentable_filled_reference_notional_fails_before_book_fill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current_price = 1e200
    prices = np.full((6, 1), current_price)
    dataset = _market(
        open=prices.copy(),
        high=prices.copy(),
        low=prices.copy(),
        close=prices.copy(),
        volume=np.full((6, 1), 1e-10),
        volume_units=(VolumeUnit.CONTRACTS,),
        contract_multipliers=np.array([1e-200]),
    )
    executor = _executor(dataset, max_participation_rate=1.0)
    intent = OrderIntent.create(
        dataset_id=dataset.dataset_id,
        target_identity="filled-reference-underflow",
        execution_policy_digest=executor.execution_policy_digest,
        symbol_index=0,
        requested_quantity=1e100,
        order_type=OrderType.MARKET,
        time_in_force=TimeInForce.GTC,
        limit_price=None,
        stop_price=None,
        submit_index=0,
        eligible_index=1,
        expiry_index=None,
        submission_reference_price=1e-200,
        decision_equity=1e200,
    )
    book = BookState.zero(1, 1e200, np.array([current_price]), np.array([1e-200]))
    calls = 0
    original = BookState.execute_fill

    def observed_execute_fill(self: BookState, **kwargs: object) -> None:
        nonlocal calls
        calls += 1
        original(self, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(BookState, "execute_fill", observed_execute_fill)
    with pytest.raises(ValueError, match="filled reference notional"):
        executor.execute_orders(
            book, OrderBookState.empty(), (intent,), start_index=0, bars=1
        )
    assert calls == 0
    assert book.quantities.tolist() == [0.0]
    assert book.cash == 1e200
    assert book.fill_count == 0


def test_empty_accepted_orders_do_not_scan_dataset_symbols(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _market()
    executor = _executor(dataset)
    runtime = SimpleNamespace(executor=executor)
    context = SimpleNamespace(processing_index=0)

    def fail_if_symbol_count_is_read(_dataset: MarketDataset) -> int:
        pytest.fail("an empty accepted-order list must skip symbol scanning")

    monkeypatch.setattr(
        MarketDataset,
        "n_symbols",
        property(fail_if_symbol_count_is_read),
    )

    attempted = StatefulSymbolFillProcessor(executor).process_symbols(
        runtime,
        context,
        [],
    )

    assert attempted == set()


def test_empty_order_bar_skips_admission_projection_but_still_marks_book(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    close = np.full((6, 1), 100.0)
    close[1, 0] = 110.0
    dataset = _market(close=close)
    executor = _executor(dataset)
    book = BookState(
        quantities=np.array([1.0]),
        cash=900.0,
        mark_prices=dataset.close[0],
        peak_value=1_000.0,
        contract_multipliers=dataset.resolved_array("contract_multipliers"),
    )

    def fail_if_projection_is_built(
        cls: type[_AdmissionBookProjection],
        book: BookState,
        *,
        mark_prices: np.ndarray,
    ) -> _AdmissionBookProjection:
        del cls, book, mark_prices
        pytest.fail("an empty order book must not build an admission projection")

    def fail_if_exact_quantities_are_read(book: BookState) -> tuple[object, ...]:
        del book
        pytest.fail("a solvent book with no orders needs no exact-quantity rebase")

    monkeypatch.setattr(
        _AdmissionBookProjection,
        "from_book",
        classmethod(fail_if_projection_is_built),
    )
    monkeypatch.setattr(
        BookState,
        "exact_quantities",
        property(fail_if_exact_quantities_are_read),
    )
    result = executor.execute_orders(
        book,
        OrderBookState.empty(),
        (),
        start_index=0,
        bars=1,
    )

    assert result.next_index == 1
    assert result.book.portfolio_value == pytest.approx(1_010.0)
    assert result.order_events == ()


def test_empty_orders_reconcile_exact_quantities_for_insolvent_book(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _market()
    executor = _executor(dataset)
    book = BookState.from_weights(
        weights=np.array([0.5]),
        capital=1_000.0,
        prices=dataset.close[0],
        max_gross=1.0,
        contract_multipliers=dataset.resolved_array("contract_multipliers"),
    )
    runtime = StatefulExecutionRuntime.create(
        executor,
        book,
        OrderBookState.empty(),
    )
    runtime.book.terminate(EconomicTerminationReason.MARGIN_CALL)
    runtime.book.quantities[0] = 0.0
    exact_reads: list[tuple[BookState, tuple[Fraction, ...]]] = []
    original_exact_quantities = BookState.exact_quantities.fget
    assert original_exact_quantities is not None

    def capture_exact_quantities(book: BookState) -> tuple[Fraction, ...]:
        quantities = original_exact_quantities(book)
        exact_reads.append((book, quantities))
        return quantities

    monkeypatch.setattr(
        BookState,
        "exact_quantities",
        property(capture_exact_quantities),
    )

    accepted = StatefulOrderTransitionProcessor(executor).prepare_orders(
        runtime,
        SimpleNamespace(processing_index=1),
    )

    assert accepted == []
    assert len(exact_reads) == 1
    reconciled_book, quantities = exact_reads[0]
    assert reconciled_book is runtime.book
    assert quantities == (Fraction(0),)


def test_interleaved_symbol_orders_keep_processing_order_and_fill_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prices = np.array([100.0, 200.0, 50.0])
    n_bars = 3
    shape = (n_bars, len(prices))
    market_prices = np.tile(prices, (n_bars, 1))
    dataset = MarketDataset(
        dataset_id="b" * 64,
        symbols=("S0", "S1", "S2"),
        timestamps=np.datetime64("2026-01-01", "ns")
        + np.arange(n_bars) * np.timedelta64(1, "h"),
        features=np.zeros((*shape, 1), dtype=np.float32),
        global_features=np.zeros((n_bars, 1), dtype=np.float32),
        open=market_prices,
        high=market_prices,
        low=market_prices,
        close=market_prices,
        volume=np.full(shape, 1_000_000.0),
        funding_rate=np.zeros(shape),
        tradable=np.ones(shape, dtype=np.bool_),
        feature_available=np.ones((*shape, 1), dtype=np.bool_),
        feature_names=("ret",),
        global_feature_names=("regime",),
        periods_per_year=8_760,
    )
    executor = _executor(dataset, max_leverage=1.0)
    specifications = (
        ("symbol-2-first", 2, 2.0),
        ("symbol-0", 0, 1.0),
        ("symbol-2-second", 2, 1.0),
        ("symbol-1", 1, 1.0),
    )
    intents = tuple(
        OrderIntent.create(
            dataset_id=dataset.dataset_id,
            target_identity=target_identity,
            execution_policy_digest=executor.execution_policy_digest,
            symbol_index=symbol_index,
            requested_quantity=quantity,
            order_type=OrderType.STOP_MARKET,
            time_in_force=TimeInForce.GTC,
            limit_price=None,
            stop_price=float(prices[symbol_index]),
            submit_index=0,
            eligible_index=1,
            expiry_index=None,
            submission_reference_price=float(prices[symbol_index]),
            decision_equity=1_000.0,
        )
        for target_identity, symbol_index, quantity in specifications
    )
    accepted_order_ids = tuple(intent.order_id for intent in intents)
    original_prepare_orders = StatefulOrderTransitionProcessor.prepare_orders

    def prepare_in_interleaved_order(
        processor: StatefulOrderTransitionProcessor,
        runtime: StatefulExecutionRuntime,
        context: StatefulBarContext,
    ) -> list[PendingOrder]:
        accepted = original_prepare_orders(processor, runtime, context)
        accepted_by_id = {order.order_id: order for order in accepted}
        assert set(accepted_by_id) == set(accepted_order_ids)
        return [accepted_by_id[order_id] for order_id in accepted_order_ids]

    monkeypatch.setattr(
        StatefulOrderTransitionProcessor,
        "prepare_orders",
        prepare_in_interleaved_order,
    )
    result = executor.execute_orders(
        BookState.zero(
            len(prices),
            1_000.0,
            dataset.close[0],
            dataset.resolved_array("contract_multipliers"),
        ),
        OrderBookState.empty(),
        intents,
        start_index=0,
        bars=1,
    )

    triggered_order_ids = tuple(
        event.order_id
        for event in result.order_events
        if event.event_type == "triggered"
    )
    assert triggered_order_ids == (
        accepted_order_ids[1],
        accepted_order_ids[3],
        accepted_order_ids[0],
        accepted_order_ids[2],
    )
    filled_events = [
        event for event in result.order_events if event.event_type == "filled"
    ]
    assert {event.order_id for event in filled_events} == set(accepted_order_ids)
    assert {event.order_id: event.filled_quantity for event in filled_events} == {
        intent.order_id: intent.requested_quantity for intent in intents
    }
    assert result.book.exact_quantities == (Fraction(1), Fraction(1), Fraction(3))
    assert result.book.cash == pytest.approx(550.0)
    assert result.book.portfolio_value == pytest.approx(1_000.0)
    assert result.filled_notional == pytest.approx(450.0)
    assert result.completed_fill_count == 4
    assert len(result.capacity_evidence) == 3


def test_identity_split_row_skips_book_split_and_preserves_fill_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _market()
    executor = _executor(dataset, max_participation_rate=1.0)
    intent = _intent(executor, 1.0)
    split_calls: list[np.ndarray] = []
    original_apply_split = BookState.apply_split

    def record_split(book: BookState, split_factor: np.ndarray) -> None:
        split_calls.append(np.asarray(split_factor).copy())
        original_apply_split(book, split_factor)

    monkeypatch.setattr(BookState, "apply_split", record_split)

    result = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )

    assert split_calls == []
    assert [event.event_type for event in result.order_events] == [
        "submitted",
        "eligible",
        "filled",
    ]
    assert result.book.quantities.tolist() == pytest.approx([1.0])
    assert result.book.portfolio_value == pytest.approx(1_000.0)


def test_non_identity_split_still_applies_exact_book_adjustment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prices = np.full((6, 1), 100.0)
    prices[1:, 0] = 50.0
    split_factor = np.ones((6, 1), dtype=np.float64)
    split_factor[1, 0] = 2.0
    dataset = _market(
        open=prices,
        high=prices,
        low=prices,
        close=prices,
        split_factor=split_factor,
    )
    executor = _executor(dataset)
    book = BookState.from_weights(
        weights=np.asarray([0.5]),
        capital=1_000.0,
        prices=dataset.close[0],
        contract_multipliers=dataset.resolved_array("contract_multipliers"),
    )
    split_calls: list[np.ndarray] = []
    original_apply_split = BookState.apply_split

    def record_split(current: BookState, value: np.ndarray) -> None:
        split_calls.append(np.asarray(value).copy())
        original_apply_split(current, value)

    monkeypatch.setattr(BookState, "apply_split", record_split)

    result = executor.execute_orders(
        book,
        OrderBookState.empty(),
        (),
        start_index=0,
        bars=1,
    )

    assert len(split_calls) == 1
    np.testing.assert_array_equal(split_calls[0], np.asarray([2.0]))
    assert result.order_events == ()
    assert result.book.exact_quantities == (Fraction(10),)
    assert result.book.quantities.tolist() == pytest.approx([10.0])
    assert result.book.mark_prices.tolist() == pytest.approx([50.0])
    assert result.book.portfolio_value == pytest.approx(1_000.0)


@pytest.mark.parametrize(
    ("factor", "order_is_cancelled"),
    (
        pytest.param(np.nextafter(1.0, 2.0), False, id="below-cancel-tolerance"),
        pytest.param(1.0 + 2e-12, True, id="above-cancel-tolerance"),
    ),
)
def test_nonidentity_split_keeps_exact_adjustment_and_cancel_tolerance(
    monkeypatch: pytest.MonkeyPatch,
    factor: float,
    order_is_cancelled: bool,
) -> None:
    prices = np.full((6, 1), 100.0)
    prices[1:, 0] = 100.0 / factor
    split_factor = np.ones((6, 1), dtype=np.float64)
    split_factor[1, 0] = factor
    dataset = _market(
        open=prices,
        high=prices,
        low=prices,
        close=prices,
        split_factor=split_factor,
    )
    executor = _executor(dataset)
    book = BookState.from_weights(
        weights=np.asarray([0.5]),
        capital=1_000.0,
        prices=dataset.close[0],
        contract_multipliers=dataset.resolved_array("contract_multipliers"),
    )
    intent = _intent(
        executor,
        1.0,
        order_type=OrderType.LIMIT,
        limit_price=80.0,
    )
    split_calls: list[np.ndarray] = []
    original_apply_split = BookState.apply_split

    def record_split(current: BookState, value: np.ndarray) -> None:
        split_calls.append(np.asarray(value).copy())
        original_apply_split(current, value)

    monkeypatch.setattr(BookState, "apply_split", record_split)

    result = executor.execute_orders(
        book,
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )

    assert len(split_calls) == 1
    assert result.book.exact_quantities == (Fraction(5) * exact_quantity(factor),)
    assert result.book.mark_prices.tolist() == pytest.approx(prices[1].tolist())
    assert result.book.portfolio_value == pytest.approx(1_000.0)
    if order_is_cancelled:
        assert result.order_book.active_orders == ()
        assert (
            result.order_book.terminal_orders[-1].terminal_reason
            == "split_adjustment_required"
        )
    else:
        assert len(result.order_book.active_orders) == 1
        assert result.order_book.active_orders[0].remaining_quantity == pytest.approx(
            1.0
        )


def test_partial_limit_fill_carries_to_next_processing_bar() -> None:
    volume = np.full((6, 1), 1_000.0)
    volume[1:3, 0] = 8.0
    dataset = _market(volume=volume)
    executor = _executor(dataset, max_participation_rate=1.0, lot_size=1.0)
    intent = _intent(
        executor,
        3.0,
        order_type=OrderType.LIMIT,
        limit_price=99.0,
    )

    first = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )
    assert first.order_book.active_orders[0].status is OrderStatus.PARTIALLY_FILLED
    assert first.order_book.active_orders[0].remaining_quantity == pytest.approx(1.0)

    second = executor.execute_orders(
        first.book,
        first.order_book,
        (),
        start_index=1,
        bars=1,
    )
    assert second.order_book.active_orders == ()
    assert second.order_book.terminal_orders[-1].status is OrderStatus.FILLED
    assert second.book.quantities[0] == pytest.approx(3.0)


def test_later_symbol_fill_preserves_prior_symbol_fill_mark_for_margin() -> None:
    n_bars = 4
    shape = (n_bars, 2)
    open_price = np.full(shape, 100.0)
    high = open_price.copy()
    high[1:, 0] = 120.0
    low = open_price.copy()
    low[1:, 1] = 90.0
    close = open_price.copy()
    close[1:, 0] = 120.0
    dataset = MarketDataset(
        dataset_id="a" * 64,
        symbols=("STOP", "MARKET"),
        timestamps=np.datetime64("2026-01-01", "ns")
        + np.arange(n_bars) * np.timedelta64(1, "h"),
        features=np.zeros((n_bars, 2, 1), dtype=np.float32),
        global_features=np.zeros((n_bars, 1), dtype=np.float32),
        open=open_price,
        high=high,
        low=low,
        close=close,
        volume=np.full(shape, 1_000_000.0),
        funding_rate=np.zeros(shape),
        tradable=np.ones(shape, dtype=np.bool_),
        feature_available=np.ones((n_bars, 2, 1), dtype=np.bool_),
        feature_names=("ret",),
        global_feature_names=("regime",),
        periods_per_year=8_760,
    )
    executor = MarketExecutor(
        dataset,
        replace(
            ExecutionCostConfig.zero(),
            max_participation_rate=1.0,
            max_leverage=3.0,
            maintenance_margin_rate=0.56,
            path_mode="conservative",
            processing_bar_volume_capacity=True,
            partial_fill_carry=True,
            trigger_volume_fractions=(1.0, 1.0, 1.0, 1.0),
        ),
    )
    stop = OrderIntent.create(
        dataset_id=dataset.dataset_id,
        target_identity="stop-entry",
        execution_policy_digest=executor.execution_policy_digest,
        symbol_index=0,
        requested_quantity=10.0,
        order_type=OrderType.STOP_MARKET,
        time_in_force=TimeInForce.GTC,
        limit_price=None,
        stop_price=110.0,
        submit_index=0,
        eligible_index=1,
        expiry_index=None,
        submission_reference_price=100.0,
        decision_equity=1_000.0,
    )
    market = OrderIntent.create(
        dataset_id=dataset.dataset_id,
        target_identity="market-entry",
        execution_policy_digest=executor.execution_policy_digest,
        symbol_index=1,
        requested_quantity=5.0,
        order_type=OrderType.MARKET,
        time_in_force=TimeInForce.GTC,
        limit_price=None,
        stop_price=None,
        submit_index=0,
        eligible_index=1,
        expiry_index=None,
        submission_reference_price=100.0,
        decision_equity=1_000.0,
    )

    result = executor.execute_orders(
        BookState.zero(
            2,
            1_000.0,
            dataset.close[0],
            dataset.resolved_array("contract_multipliers"),
        ),
        OrderBookState.empty(),
        (stop, market),
        start_index=0,
        bars=1,
    )

    # After the later MARKET fill the STOP symbol keeps its 120 fill mark:
    # equity 1000 >= 0.56 * 1700, so the fill-time check must not liquidate.
    # (Valuing it at the open 100 would breach and force-close at [100, 100],
    # leaving cash 800.) The post-fill book then breaches at its adverse
    # intrabar lows [100, 90]: -700 + 1000 + 450 = 750 < 0.56 * 1450, and the
    # zero-cost forced close fills at those lows.
    assert result.fill_count == 2
    np.testing.assert_allclose(result.book.quantities, [0.0, 0.0])
    assert result.book.cash == pytest.approx(750.0)
    assert result.book.portfolio_value == pytest.approx(750.0)
    assert result.termination_reason == "margin_call"


def test_processing_bar_volume_not_preceding_bar_controls_capacity() -> None:
    volume = np.full((6, 1), 1_000.0)
    volume[0, 0] = 100.0
    volume[1, 0] = 1.0
    dataset = _market(volume=volume)
    executor = _executor(dataset, max_participation_rate=1.0)

    result = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (_intent(executor, 10.0),),
        start_index=0,
        bars=1,
    )

    assert result.book.quantities[0] == pytest.approx(1.0)
    assert result.order_book.active_orders[0].remaining_quantity == pytest.approx(9.0)
    assert result.capacity_evidence[0].processing_volume == pytest.approx(1.0)


def test_valid_sell_limit_is_not_rejected_by_lower_open_notional() -> None:
    shape = (6, 1)
    open_price = np.full(shape, 90.0)
    high = np.full(shape, 110.0)
    low = np.full(shape, 90.0)
    close = np.full(shape, 90.0)
    minimum = np.full(shape, 100.0)
    dataset = _market(
        open=open_price,
        high=high,
        low=low,
        close=close,
        minimum_notional=minimum,
    )
    executor = _executor(dataset, max_participation_rate=1.0)
    intent = OrderIntent.create(
        dataset_id=dataset.dataset_id,
        target_identity="sell-limit",
        execution_policy_digest=executor.execution_policy_digest,
        symbol_index=0,
        requested_quantity=-1.0,
        order_type=OrderType.LIMIT,
        time_in_force=TimeInForce.GTC,
        limit_price=110.0,
        stop_price=None,
        submit_index=0,
        eligible_index=1,
        expiry_index=None,
        submission_reference_price=90.0,
        decision_equity=1_000.0,
    )
    book = BookState(
        quantities=np.array([1.0]),
        cash=910.0,
        mark_prices=np.array([90.0]),
        peak_value=1_000.0,
        contract_multipliers=np.array([1.0]),
    )

    result = executor.execute_orders(
        book,
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )

    assert result.book.quantities[0] == pytest.approx(0.0)
    filled = [event for event in result.order_events if event.event_type == "filled"]
    assert len(filled) == 1
    assert filled[0].execution_price == pytest.approx(110.0)
    assert all(
        event.reason != "below_minimum_notional"
        for event in result.order_events
        if event.event_type in {"rejected", "no_fill"}
    )


def test_marketable_sell_limit_uses_open_for_minimum_notional() -> None:
    shape = (6, 1)
    open_price = np.full(shape, 120.0)
    high = np.full(shape, 120.0)
    low = np.full(shape, 100.0)
    close = np.full(shape, 120.0)
    minimum = np.full(shape, 115.0)
    dataset = _market(
        open=open_price,
        high=high,
        low=low,
        close=close,
        minimum_notional=minimum,
    )
    executor = _executor(dataset, max_participation_rate=1.0)
    intent = OrderIntent.create(
        dataset_id=dataset.dataset_id,
        target_identity="marketable-sell-limit",
        execution_policy_digest=executor.execution_policy_digest,
        symbol_index=0,
        requested_quantity=-1.0,
        order_type=OrderType.LIMIT,
        time_in_force=TimeInForce.GTC,
        limit_price=110.0,
        stop_price=None,
        submit_index=0,
        eligible_index=1,
        expiry_index=None,
        submission_reference_price=120.0,
        decision_equity=1_000.0,
    )
    book = BookState(
        quantities=np.array([1.0]),
        cash=880.0,
        mark_prices=np.array([120.0]),
        peak_value=1_000.0,
        contract_multipliers=np.array([1.0]),
    )

    result = executor.execute_orders(
        book,
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )

    assert result.book.quantities[0] == pytest.approx(0.0)
    filled = [event for event in result.order_events if event.event_type == "filled"]
    assert len(filled) == 1
    assert filled[0].execution_price == pytest.approx(120.0)
    assert all(
        event.reason != "below_minimum_notional"
        for event in result.order_events
        if event.event_type in {"rejected", "no_fill"}
    )


def test_newly_eligible_marketable_limit_uses_taker_costs() -> None:
    shape = (6, 1)
    open_price = np.full(shape, 100.0)
    dataset = _market(
        open=open_price,
        high=np.full(shape, 110.0),
        low=np.full(shape, 90.0),
        close=open_price.copy(),
    )
    executor = _executor(
        dataset,
        max_participation_rate=1.0,
        maker_fee_rate=0.001,
        taker_fee_rate=0.003,
        spread_rate=0.002,
    )
    intent = _intent(
        executor,
        1.0,
        order_type=OrderType.LIMIT,
        limit_price=110.0,
    )

    result = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )

    filled = [event for event in result.order_events if event.event_type == "filled"]
    assert len(filled) == 1
    assert filled[0].trigger_segment == "open"
    assert filled[0].execution_price == pytest.approx(100.0)
    assert result.filled_notional == pytest.approx(100.0)
    assert result.interval_cost == pytest.approx(0.5)


def test_newly_eligible_resting_limit_touch_uses_maker_costs() -> None:
    shape = (6, 1)
    open_price = np.full(shape, 101.0)
    dataset = _market(
        open=open_price,
        high=np.full(shape, 101.0),
        low=np.full(shape, 99.0),
        close=np.full(shape, 100.0),
    )
    executor = _executor(
        dataset,
        max_participation_rate=1.0,
        maker_fee_rate=0.001,
        taker_fee_rate=0.003,
        spread_rate=0.002,
    )
    intent = _intent(
        executor,
        1.0,
        order_type=OrderType.LIMIT,
        limit_price=100.0,
    )

    result = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )

    filled = [event for event in result.order_events if event.event_type == "filled"]
    assert len(filled) == 1
    assert filled[0].trigger_segment != "open"
    assert filled[0].execution_price == pytest.approx(100.0)
    assert result.filled_notional == pytest.approx(100.0)
    assert result.interval_cost == pytest.approx(0.2)


def test_carried_resting_limit_remains_maker_when_next_open_crosses() -> None:
    shape = (6, 1)
    open_price = np.full(shape, 101.0)
    open_price[2, 0] = 99.0
    high = np.full(shape, 101.0)
    low = np.full(shape, 101.0)
    low[2, 0] = 99.0
    close = np.full(shape, 101.0)
    close[2, 0] = 100.0
    dataset = _market(
        open=open_price,
        high=high,
        low=low,
        close=close,
    )
    executor = _executor(
        dataset,
        max_participation_rate=1.0,
        maker_fee_rate=0.001,
        taker_fee_rate=0.003,
        spread_rate=0.002,
    )
    intent = _intent(
        executor,
        1.0,
        order_type=OrderType.LIMIT,
        limit_price=100.0,
    )

    first = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )
    assert first.book.quantities[0] == pytest.approx(0.0)
    assert first.order_book.active_orders

    second = executor.execute_orders(
        first.book,
        first.order_book,
        (),
        start_index=1,
        bars=1,
    )

    filled = [event for event in second.order_events if event.event_type == "filled"]
    assert len(filled) == 1
    assert filled[0].trigger_segment == "open"
    assert filled[0].execution_price == pytest.approx(99.0)
    assert second.filled_notional == pytest.approx(99.0)
    assert second.interval_cost == pytest.approx(0.198)


def test_off_tick_buy_limit_is_rejected_before_trigger_rounding() -> None:
    shape = (6, 1)
    open_price = np.full(shape, 101.0)
    high = np.full(shape, 101.0)
    low = np.full(shape, 100.0)
    close = np.full(shape, 100.0)
    tick = np.full(shape, 0.5)
    dataset = _market(
        open=open_price,
        high=high,
        low=low,
        close=close,
        tick_size=tick,
    )
    executor = _executor(dataset, max_participation_rate=1.0)
    intent = _intent(
        executor,
        1.0,
        order_type=OrderType.LIMIT,
        limit_price=100.26,
    )

    result = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )

    assert result.book.quantities[0] == pytest.approx(0.0)
    assert not any(
        event.event_type in {"filled", "partial_fill"} for event in result.order_events
    )
    rejected = [
        event for event in result.order_events if event.event_type == "rejected"
    ]
    assert len(rejected) == 1
    assert rejected[0].reason == "price_not_on_tick"


def test_generated_bound_is_revalidated_against_eligible_tick_grid() -> None:
    shape = (6, 1)
    tick = np.full(shape, 0.5)
    tick[1, 0] = 2.0
    low = np.full(shape, 98.0)
    dataset = _market(
        tick_size=tick,
        low=low,
    )
    executor = _executor(
        dataset,
        max_participation_rate=1.0,
        order_type="limit",
        limit_offset_rate=0.007,
        order_latency_bars=1,
    )

    result = execute_target_statefully(
        executor,
        _zero_book(dataset),
        OrderBookState.empty(),
        np.array([0.5]),
        start_index=0,
        bars=1,
        target_identity="tick-rule-change",
    )

    assert result.book.quantities[0] == pytest.approx(0.0)
    assert result.order_book.active_orders == ()
    assert result.order_book.terminal_orders[-1].intent.limit_price == pytest.approx(
        99.0
    )
    rejected = [
        event for event in result.order_events if event.event_type == "rejected"
    ]
    assert len(rejected) == 1
    assert rejected[0].reason == "price_not_on_tick"


def test_latency_waits_until_eligible_processing_bar() -> None:
    dataset = _market()
    executor = _executor(dataset, max_participation_rate=1.0)
    intent = _intent(executor, 1.0, eligible_index=2)

    first = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )
    assert first.book.quantities[0] == 0.0
    assert first.order_book.active_orders[0].status is OrderStatus.LATENCY_WAIT

    second = executor.execute_orders(
        first.book,
        first.order_book,
        (),
        start_index=1,
        bars=1,
    )
    assert second.book.quantities[0] == pytest.approx(1.0)
    assert second.order_book.active_orders == ()


def test_ioc_remainder_expires_after_first_eligible_attempt() -> None:
    high = np.full((6, 1), 101.0)
    low = np.full((6, 1), 100.0)
    dataset = _market(high=high, low=low)
    executor = _executor(dataset, max_participation_rate=1.0)
    intent = _intent(
        executor,
        1.0,
        order_type=OrderType.LIMIT,
        limit_price=99.0,
        time_in_force=TimeInForce.IOC,
    )

    result = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )

    assert result.book.quantities[0] == 0.0
    assert result.order_book.active_orders == ()
    assert result.order_book.terminal_orders[-1].status is OrderStatus.EXPIRED
    assert result.order_book.terminal_orders[-1].terminal_reason == "ioc_remainder"


def test_day_order_expires_after_expiry_bar() -> None:
    high = np.full((6, 1), 101.0)
    low = np.full((6, 1), 100.0)
    dataset = _market(high=high, low=low)
    executor = _executor(dataset, max_participation_rate=1.0)
    intent = _intent(
        executor,
        1.0,
        order_type=OrderType.LIMIT,
        limit_price=99.0,
        time_in_force=TimeInForce.DAY,
        expiry_index=1,
    )

    first = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )
    assert first.order_book.active_orders

    second = executor.execute_orders(
        first.book,
        first.order_book,
        (),
        start_index=1,
        bars=1,
    )
    assert second.order_book.active_orders == ()
    assert (
        second.order_book.terminal_orders[-1].terminal_reason == "time_in_force_expired"
    )


def test_triggered_stop_persists_and_executes_as_market_next_bar() -> None:
    open_prices = np.full((6, 1), 100.0)
    open_prices[2, 0] = 90.0
    high = np.full((6, 1), 110.0)
    low = np.full((6, 1), 95.0)
    low[2, 0] = 85.0
    volume = np.full((6, 1), 1_000.0)
    volume[1, 0] = 1.0
    dataset = _market(open=open_prices, high=high, low=low, volume=volume)
    executor = _executor(dataset, max_participation_rate=1.0)
    intent = _intent(
        executor,
        2.0,
        order_type=OrderType.STOP_MARKET,
        stop_price=105.0,
    )

    first = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )
    pending = first.order_book.active_orders[0]
    assert pending.status is OrderStatus.PARTIALLY_FILLED
    assert pending.trigger_index == 1

    second = executor.execute_orders(
        first.book,
        first.order_book,
        (),
        start_index=1,
        bars=1,
    )
    assert second.order_book.active_orders == ()
    assert second.book.quantities[0] == pytest.approx(2.0)
    assert any(event.trigger_segment == "open" for event in second.order_events)


def test_multiple_orders_share_one_symbol_capacity_pool() -> None:
    volume = np.full((6, 1), 1_000.0)
    volume[1, 0] = 5.0
    dataset = _market(volume=volume)
    executor = _executor(dataset, max_participation_rate=1.0)
    intents = (
        _intent(executor, 3.0, target_identity="a"),
        _intent(executor, 3.0, target_identity="b"),
    )

    result = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        intents,
        start_index=0,
        bars=1,
    )

    assert result.book.quantities[0] == pytest.approx(5.0)
    assert result.filled_notional == pytest.approx(500.0)
    assert result.capacity_evidence[0].consumed_capacity_notional == pytest.approx(
        500.0
    )


@pytest.mark.parametrize(
    ("volume_unit", "multiplier", "expected_quantity", "expected_notional"),
    [
        (VolumeUnit.BASE_ASSET, 1.0, 10.0, 900.0),
        (VolumeUnit.CONTRACTS, 2.0, 10.0, 1_800.0),
        (VolumeUnit.QUOTE_NOTIONAL, 1.0, 1_000.0 / 90.0, 1_000.0),
    ],
)
def test_capacity_respects_native_volume_unit_when_fill_price_differs_from_open(
    volume_unit: VolumeUnit,
    multiplier: float,
    expected_quantity: float,
    expected_notional: float,
) -> None:
    shape = (6, 1)
    open_price = np.full(shape, 100.0)
    high = np.full(shape, 100.0)
    low = np.full(shape, 90.0)
    close = np.full(shape, 100.0)
    volume = np.full(shape, 1_000.0)
    volume[1, 0] = 10.0 if volume_unit is not VolumeUnit.QUOTE_NOTIONAL else 1_000.0
    dataset = _market(
        open=open_price,
        high=high,
        low=low,
        close=close,
        volume=volume,
        volume_units=(volume_unit,),
        contract_multipliers=np.array([multiplier]),
    )
    executor = _executor(
        dataset,
        max_participation_rate=1.0,
        max_leverage=5.0,
        trigger_volume_fractions=(1.0, 1.0, 1.0, 1.0),
    )
    intent = _intent(
        executor,
        20.0,
        order_type=OrderType.LIMIT,
        limit_price=90.0,
    )

    result = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )

    assert result.book.quantities[0] == pytest.approx(expected_quantity)
    assert result.filled_notional == pytest.approx(expected_notional)
    assert result.capacity_evidence[0].processing_volume == pytest.approx(volume[1, 0])
    assert result.capacity_evidence[0].market_notional == pytest.approx(
        1_000.0 if volume_unit is not VolumeUnit.CONTRACTS else 2_000.0
    )
    assert result.max_participation == pytest.approx(1.0)
    assert result.participation_by_symbol.tolist() == pytest.approx([1.0])


@pytest.mark.parametrize(
    ("volume_unit", "processing_volume", "expected_quantity", "expected_notional"),
    [
        (VolumeUnit.BASE_ASSET, 10.0, 5.0, 450.0),
        (VolumeUnit.QUOTE_NOTIONAL, 1_000.0, 500.0 / 90.0, 500.0),
    ],
)
def test_trigger_segment_fraction_constrains_stateful_volume_capacity(
    volume_unit: VolumeUnit,
    processing_volume: float,
    expected_quantity: float,
    expected_notional: float,
) -> None:
    shape = (6, 1)
    open_price = np.full(shape, 100.0)
    high = np.full(shape, 100.0)
    low = np.full(shape, 90.0)
    close = np.full(shape, 100.0)
    volume = np.full(shape, 1_000.0)
    volume[1, 0] = processing_volume
    dataset = _market(
        open=open_price,
        high=high,
        low=low,
        close=close,
        volume=volume,
        volume_units=(volume_unit,),
    )
    executor = _executor(
        dataset,
        max_participation_rate=1.0,
        max_leverage=5.0,
        trigger_volume_fractions=(1.0, 0.5, 0.25, 0.0),
    )
    intent = _intent(
        executor,
        -20.0,
        order_type=OrderType.STOP_MARKET,
        stop_price=95.0,
    )

    result = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )

    filled = [
        event
        for event in result.order_events
        if event.event_type in {"filled", "partial_fill"}
    ]
    assert len(filled) == 1
    assert filled[0].trigger_segment == "first_extreme"
    assert filled[0].execution_price == pytest.approx(90.0)
    assert filled[0].available_volume_fraction == pytest.approx(0.5)
    assert result.book.quantities[0] == pytest.approx(-expected_quantity)
    assert result.filled_notional == pytest.approx(expected_notional)
    assert result.max_participation == pytest.approx(0.5)
    assert result.participation_by_symbol.tolist() == pytest.approx([0.5])


def test_quote_notional_volume_is_not_multiplied_by_price_again() -> None:
    volume = np.full((6, 1), 1_000.0)
    volume[1, 0] = 100.0
    dataset = _market(
        volume=volume,
        volume_units=(VolumeUnit.QUOTE_NOTIONAL,),
    )
    executor = _executor(dataset, max_participation_rate=1.0)

    result = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (_intent(executor, 10.0),),
        start_index=0,
        bars=1,
    )

    assert result.book.quantities[0] == pytest.approx(1.0)
    assert result.capacity_evidence[0].market_notional == pytest.approx(100.0)


@pytest.mark.parametrize("time_in_force", [TimeInForce.GTC, TimeInForce.IOC])
def test_triggered_stop_zero_notional_fill_preserves_state_and_lifecycle(
    time_in_force: TimeInForce,
) -> None:
    """The allocator handles an unbookable intrabar stop fill after valid admission."""
    opens = np.full((6, 1), 100.0)
    lows = opens.copy()
    lows[1, 0] = 1e-200
    dataset = _market(
        open=opens,
        high=opens.copy(),
        low=lows,
        close=opens.copy(),
        volume=np.full((6, 1), 100.0),
        volume_units=(VolumeUnit.QUOTE_NOTIONAL,),
        contract_multipliers=np.array([1e-200]),
    )
    executor = _executor(dataset, max_participation_rate=1.0)
    intent = _intent(
        executor,
        -1.0,
        order_type=OrderType.STOP_MARKET,
        stop_price=1e-200,
        time_in_force=time_in_force,
    )
    first = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )
    expected_events = ["submitted", "eligible", "triggered", "no_fill"]
    if time_in_force is TimeInForce.IOC:
        expected_events.append("expired")
    assert [event.event_type for event in first.order_events] == expected_events
    assert next(e for e in first.order_events if e.event_type == "no_fill").reason == (
        "unrepresentable_notional"
    )
    assert first.fill_count == 0
    assert first.book.quantities.tolist() == [0.0]
    assert first.book.cash == 1_000.0
    assert len(first.capacity_evidence) == 1
    capacity = first.capacity_evidence[0]
    assert capacity.initial_capacity_notional == 100.0
    assert capacity.consumed_capacity_notional == 0.0
    assert capacity.remaining_capacity_notional == 100.0

    if time_in_force is TimeInForce.IOC:
        assert first.order_book.active_orders == ()
        assert first.order_book.terminal_orders[-1].status is OrderStatus.EXPIRED
        assert first.order_book.terminal_orders[-1].terminal_reason == "ioc_remainder"
    else:
        assert len(first.order_book.active_orders) == 1
        pending = first.order_book.active_orders[0]
        assert pending.status is OrderStatus.TRIGGERED
        assert pending.remaining_quantity == -1.0
        # A GTC triggered stop remains active and fills at a later valid price.
        second = executor.execute_orders(
            first.book,
            first.order_book,
            (),
            start_index=1,
            bars=1,
        )
        assert [event.event_type for event in second.order_events] == ["filled"]
        assert second.book.quantities.tolist() == [-1.0]
        assert second.order_book.active_orders == ()
        assert second.order_book.terminal_orders[-1].status is OrderStatus.FILLED


def test_same_inputs_replay_order_events_and_accounting_identically() -> None:
    volume = np.full((6, 1), 2.0)
    dataset = _market(volume=volume)

    def run_once():
        executor = _executor(dataset, max_participation_rate=1.0)
        return executor.execute_orders(
            _zero_book(dataset),
            OrderBookState.empty(),
            (_intent(executor, 3.0),),
            start_index=0,
            bars=2,
        )

    first = run_once()
    second = run_once()

    np.testing.assert_allclose(first.book.quantities, second.book.quantities)
    assert first.book.portfolio_value == pytest.approx(second.book.portfolio_value)
    assert [event.canonical_payload() for event in first.order_events] == [
        event.canonical_payload() for event in second.order_events
    ]


def test_stateful_result_reports_symbol_level_execution_observation_fields() -> None:
    volume = np.full((6, 1), 2.0)
    dataset = _market(volume=volume)
    executor = _executor(dataset, max_participation_rate=1.0)
    result = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (_intent(executor, 3.0),),
        start_index=0,
        bars=1,
    )

    assert result.requested_notional_by_symbol.tolist() == pytest.approx([300.0])
    assert result.filled_notional_by_symbol.tolist() == pytest.approx([200.0])
    assert result.participation_by_symbol.tolist() == pytest.approx([1.0])
    assert result.cost_by_symbol.tolist() == pytest.approx([0.0])
    assert np.isfinite(result.interval_gross_return)


def test_fill_ratio_uses_submission_reference_basis() -> None:
    shape = (6, 1)
    open_price = np.full(shape, 100.0)
    close = np.full(shape, 100.0)
    high = np.full(shape, 120.0)
    low = np.full(shape, 90.0)
    volume = np.full(shape, 1_000.0)
    volume[1, 0] = 10.8
    dataset = _market(
        open=open_price,
        high=high,
        low=low,
        close=close,
        volume=volume,
    )
    executor = _executor(
        dataset,
        max_participation_rate=1.0,
        lot_size=1.0,
        trigger_volume_fractions=(1.0, 1.0, 1.0, 1.0),
    )
    intent = _intent(
        executor,
        10.0,
        order_type=OrderType.STOP_MARKET,
        stop_price=105.0,
    )

    result = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )

    assert result.order_book.active_orders[0].remaining_quantity == pytest.approx(1.0)
    assert result.requested_notional == pytest.approx(1_000.0)
    assert result.filled_notional == pytest.approx(1_080.0)
    assert result.requested_turnover == pytest.approx(1.0)
    assert result.filled_turnover == pytest.approx(1.08)
    assert result.fill_ratio == pytest.approx(0.9)
    assert result.unfilled_turnover == pytest.approx(0.1)


def test_interval_gross_return_uses_actual_fill_price_on_observed_path() -> None:
    open_price = np.full((6, 1), 100.0)
    close = np.full((6, 1), 100.0)
    close[1, 0] = 110.0
    high = np.full((6, 1), 110.0)
    low = np.full((6, 1), 90.0)
    dataset = _market(open=open_price, high=high, low=low, close=close)
    executor = _executor(dataset, max_participation_rate=1.0)
    intent = _intent(
        executor,
        5.0,
        order_type=OrderType.STOP_MARKET,
        stop_price=105.0,
    )

    result = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (intent,),
        start_index=0,
        bars=1,
    )

    fill_events = [
        event
        for event in result.order_events
        if event.event_type in {"filled", "partial_fill"}
    ]
    assert len(fill_events) == 1
    assert fill_events[0].execution_price == pytest.approx(110.0)
    assert result.interval_cost == 0.0
    assert result.interval_funding == 0.0
    assert result.interval_borrow_cost == 0.0
    assert result.interval_dividend == 0.0
    assert result.interval_cash_interest == 0.0
    assert result.interval_net_return == pytest.approx(0.0)
    assert result.interval_gross_return == pytest.approx(result.interval_net_return)


def test_interval_gross_return_reconciles_explicit_execution_cost() -> None:
    close = np.full((6, 1), 100.0)
    close[1, 0] = 110.0
    dataset = _market(close=close)
    executor = _executor(
        dataset,
        max_participation_rate=1.0,
        fee_rate=0.01,
    )

    result = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (_intent(executor, 5.0),),
        start_index=0,
        bars=1,
    )

    assert result.interval_cost == pytest.approx(5.0)
    assert result.interval_funding == 0.0
    assert result.interval_borrow_cost == 0.0
    assert result.interval_dividend == 0.0
    assert result.interval_cash_interest == 0.0
    assert result.interval_net_return == pytest.approx(0.045)
    assert result.interval_gross_return == pytest.approx(0.05)
    gross_value = (
        result.book.portfolio_value
        + result.interval_cost
        - result.interval_funding
        + result.interval_borrow_cost
        - result.interval_dividend
        - result.interval_cash_interest
    )
    assert gross_value / 1_000.0 - 1.0 == pytest.approx(result.interval_gross_return)


def test_interval_gross_return_removes_signed_funding_from_same_fill_path() -> None:
    shape = (6, 1)
    funding_rate = np.zeros(shape)
    funding_rate[1, 0] = 0.001
    funding_due = np.zeros(shape, dtype=np.bool_)
    funding_due[1, 0] = True
    dataset = _market(
        funding_rate=funding_rate,
        funding_due=funding_due,
    )
    executor = _executor(dataset, max_participation_rate=1.0)

    result = executor.execute_orders(
        _zero_book(dataset),
        OrderBookState.empty(),
        (_intent(executor, 10.0),),
        start_index=0,
        bars=1,
    )

    assert result.interval_cost == 0.0
    assert result.interval_funding == pytest.approx(-1.0)
    assert result.interval_net_return == pytest.approx(-0.001)
    assert result.interval_gross_return == pytest.approx(0.0)
    gross_value = (
        result.book.portfolio_value
        + result.interval_cost
        - result.interval_funding
        + result.interval_borrow_cost
        - result.interval_dividend
        - result.interval_cash_interest
    )
    assert gross_value / 1_000.0 - 1.0 == pytest.approx(result.interval_gross_return)


def test_open_gap_refreshes_peak_before_projected_book_clone() -> None:
    open_price = np.full((6, 1), 100.0)
    close = np.full((6, 1), 100.0)
    open_price[1, 0] = 110.0
    close[1, 0] = 110.0
    dataset = _market(
        open=open_price,
        high=np.maximum(open_price, close) + 1.0,
        low=np.minimum(open_price, close) - 1.0,
        close=close,
    )
    executor = _executor(dataset)
    book = BookState.from_weights(
        weights=np.array((1.0,)),
        capital=1_000.0,
        prices=dataset.close[0],
        peak_value=1_000.0,
        max_gross=1.0,
    )

    result = executor.execute_orders(
        book,
        OrderBookState.empty(),
        (),
        start_index=0,
        bars=1,
    )

    assert result.book.peak_value >= result.book.portfolio_value


def test_cancel_and_replace_emits_cancellation_before_replacement_submission() -> None:
    dataset = _market(volume=np.zeros((6, 1), dtype=np.float64))
    executor = _executor(dataset, max_participation_rate=1.0)

    first = execute_target_statefully(
        executor,
        _zero_book(dataset),
        OrderBookState.empty(),
        np.array((0.5,), dtype=np.float64),
        start_index=0,
        bars=1,
        target_identity="target-a",
    )
    replaced_order = first.order_book.active_orders[0]

    second = execute_target_statefully(
        executor,
        first.book,
        first.order_book,
        np.array((0.2,), dtype=np.float64),
        start_index=1,
        bars=1,
        target_identity="target-b",
    )

    assert second.order_events[0].event_type == "cancelled"
    assert second.order_events[0].order_id == replaced_order.order_id
    assert second.order_events[0].new_status is OrderStatus.CANCELLED
    assert second.order_events[1].event_type == "submitted"
    assert second.order_events[1].replaced_order_id == replaced_order.order_id
    assert tuple(event.sequence for event in second.order_events) == tuple(
        range(len(second.order_events))
    )


def test_reservation_cash_overflow_rejects_before_eligible_event() -> None:
    """Reject a finite reservation whose cash leg cannot be represented."""
    prices = np.ones((6, 1))
    dataset = _market(
        open=prices.copy(),
        high=prices.copy(),
        low=prices.copy(),
        close=prices.copy(),
        contract_multipliers=np.array([1e308]),
    )
    executor = _executor(dataset, max_leverage=1.0)
    book = BookState(
        quantities=np.array([-0.7]),
        cash=1.7e308,
        mark_prices=np.array([1.0]),
        peak_value=1e308,
        contract_multipliers=np.array([1e308]),
    )
    runtime = StatefulExecutionRuntime.create(executor, book, OrderBookState.empty())
    runtime.submit_intents((_intent(executor, -0.2, submission_reference_price=1.0),))
    runtime.initialize_metrics()
    context = SimpleNamespace(
        processing_index=1,
        open_prices=np.array([1.0]),
        tick_size=np.zeros(1),
        lot_size=np.zeros(1),
        minimum_notional=np.zeros(1),
    )

    accepted = StatefulOrderTransitionProcessor(executor).prepare_orders(
        runtime, context
    )

    assert accepted == []
    assert [(event.event_type, event.reason) for event in runtime.events] == [
        ("submitted", None),
        ("rejected", "unrepresentable_notional"),
    ]
    assert runtime.rejected_count == 1
    assert runtime.book.quantities.tolist() == [-0.7]
    assert runtime.book.cash == 1.7e308
    assert runtime.fill_count == 0
    assert runtime.order_book.active_orders == ()
