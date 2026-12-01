"""Order admission and fill evidence cannot reach outside the current decision."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tests.simulation.test_order_admission import _evaluate
from tests.simulation.test_orders import _intent as _domain_intent
from tests.simulation.test_stateful_execution import (
    _executor,
    _intent,
    _market,
    _zero_book,
)
from trade_rl.simulation.orders.admission import OrderAdmissionError
from trade_rl.simulation.orders.model import (
    OrderBookState,
    OrderDomainError,
    OrderIntent,
    OrderStatus,
    OrderType,
    PendingOrder,
)


def _with_symbol(intent: OrderIntent, symbol: int) -> OrderIntent:
    # Valid canonical positive index may still exceed this market's roster.
    if symbol >= 0:
        payload = intent.canonical_payload()
        del payload["order_id"]
        payload["symbol_index"] = symbol
        return OrderIntent.create(**payload)
    # The direct dataclass constructor also needs fail-closed consumers.
    return replace(intent, symbol_index=symbol)


@pytest.mark.parametrize("source", ["new", "pending"])
@pytest.mark.parametrize("symbol", [-1, 1, 100])
def test_stateful_refuses_out_of_roster_orders(source: str, symbol: int) -> None:
    data = _market()
    executor = _executor(data)
    book = _zero_book(data)
    intent = _with_symbol(_intent(executor, 1.0), symbol)
    state = OrderBookState.empty()
    intents = (intent,)
    if source == "pending":
        state = state.add(PendingOrder.from_intent(intent))
        intents = ()
    before = book.clone()
    with pytest.raises(OrderAdmissionError, match="symbol is outside"):
        executor.execute_orders(book, state, intents, start_index=0, bars=1)
    assert book.cash == before.cash
    np.testing.assert_array_equal(book.quantities, before.quantities)
    assert book.returns_history == before.returns_history


@pytest.mark.parametrize("source", ["new", "pending"])
def test_stateful_refuses_orders_submitted_after_start(source: str) -> None:
    data = _market()
    executor = _executor(data)
    book = _zero_book(data)
    intent = _intent(executor, 1.0, submit_index=1, eligible_index=1)
    state = OrderBookState.empty()
    intents = (intent,)
    if source == "pending":
        state = state.add(PendingOrder.from_intent(intent))
        intents = ()
    with pytest.raises(OrderDomainError, match="submission.*start_index"):
        executor.execute_orders(book, state, intents, start_index=0, bars=1)
    assert book.cash == 1000.0
    assert book.exact_quantities == (0,)


def test_stateful_refuses_pending_state_from_future_bar() -> None:
    data = _market()
    executor = _executor(data)
    book = _zero_book(data)
    intent = _intent(executor, 1.0, submit_index=0, eligible_index=1)
    pending = PendingOrder.from_intent(intent).mark_eligible(processing_index=1)
    state = OrderBookState.empty().add(pending)
    with pytest.raises(OrderDomainError, match="pending.*start_index"):
        executor.execute_orders(book, state, (), start_index=0, bars=1)
    assert state.active_orders == (pending,)
    assert book.cash == 1000.0


def test_stateful_allows_known_order_with_later_eligibility_and_resume() -> None:
    data = _market()
    executor = _executor(data)
    intent = _intent(executor, 1.0, submit_index=0, eligible_index=2)
    first = executor.execute_orders(
        _zero_book(data), OrderBookState.empty(), (intent,), start_index=0, bars=1
    )
    assert first.fill_count == 0
    assert first.order_book.active_orders[0].status is OrderStatus.LATENCY_WAIT
    second = executor.execute_orders(
        first.book, first.order_book, (), start_index=1, bars=1
    )
    assert second.fill_count == 1
    assert second.book.exact_quantities == (1,)
    assert second.book.portfolio_value == pytest.approx(1000.0)


@pytest.mark.parametrize("index", [4, 5, 8])
def test_pending_fill_refuses_ineligible_or_expired_time(index: int) -> None:
    pending = PendingOrder.from_intent(_domain_intent(eligible_index=6, expiry_index=7))
    with pytest.raises(OrderDomainError, match="eligible|expiry"):
        pending.apply_fill(quantity=1.0, notional=99.0, processing_index=index)
    assert pending.status is OrderStatus.SUBMITTED
    assert pending.remaining_quantity == 10.0
    assert pending.evidence_version == 0


def test_pending_fill_accepts_inclusive_time_bounds() -> None:
    pending = PendingOrder.from_intent(_domain_intent(eligible_index=6, expiry_index=7))
    first = pending.apply_fill(quantity=4.0, notional=396.0, processing_index=6)
    final = first.apply_fill(quantity=6.0, notional=594.0, processing_index=7)
    assert final.status is OrderStatus.FILLED
    assert final.cumulative_filled_notional == 990.0
    assert final.remaining_quantity == 0.0


def test_standalone_admission_refuses_negative_symbol_alias() -> None:
    intent = replace(_domain_intent(), symbol_index=-1)
    with pytest.raises(OrderAdmissionError, match="symbol is outside"):
        _evaluate(intent)


def test_stateful_refuses_pending_trigger_from_future_bar() -> None:
    data = _market()
    executor = _executor(data)
    book = _zero_book(data)
    intent = _intent(executor, 1.0, order_type=OrderType.STOP_MARKET, stop_price=100.0)
    pending = replace(
        PendingOrder.from_intent(intent),
        status=OrderStatus.TRIGGERED,
        trigger_index=1,
        last_processed_index=0,
    )
    state = OrderBookState.empty().add(pending)
    with pytest.raises(OrderDomainError, match="pending.*start_index"):
        executor.execute_orders(book, state, (), start_index=0, bars=1)
    assert state.active_orders == (pending,)
    assert book.cash == 1000.0
