"""Order admission and fill evidence cannot reach outside the current decision."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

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
from trade_rl.simulation.orders.admission import (
    OrderAdmissionError,
    OrderAdmissionPolicy,
)
from trade_rl.simulation.orders.model import (
    OrderBookState,
    OrderDomainError,
    OrderIntent,
    OrderStatus,
    OrderType,
    PendingOrder,
)
from trade_rl.simulation.stateful.execution import execute_stateful_orders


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
    with pytest.raises(OrderDomainError, match="symbol is outside"):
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
    assert [
        event.processing_index
        for event in second.order_events
        if event.event_type in {"filled", "partially_filled"}
    ] == [2]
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


@pytest.mark.parametrize("symbol", [-1, 1, 100])
def test_standalone_admission_refuses_out_of_roster_symbol(symbol: int) -> None:
    intent = replace(_domain_intent(), symbol_index=symbol)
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


class _LyingClock(int):
    def __ge__(self, other):
        return True

    def __le__(self, other):
        return True

    def __lt__(self, other):
        return False

    def __gt__(self, other):
        return False


class _LyingSymbol(_LyingClock):
    def __lt__(self, other):
        return True


class _ClockTrap(int):
    def __lt__(self, other):
        raise AssertionError("comparison before native integer validation")

    __le__ = __gt__ = __ge__ = __lt__

    def __index__(self):
        raise AssertionError("index conversion before native integer validation")

    def __int__(self):
        raise AssertionError("int conversion before native integer validation")

    def __bool__(self):
        raise AssertionError("truth evaluation before native integer validation")


@pytest.mark.parametrize(
    "symbol",
    [_LyingSymbol(-1), _ClockTrap(0), _ClockTrap(100), True, False, np.int64(0)],
)
def test_admission_rejects_nonnative_symbol_before_comparison(symbol: int) -> None:
    intent = replace(_domain_intent(), symbol_index=symbol)
    with pytest.raises(OrderAdmissionError, match="symbol is outside"):
        _evaluate(intent, processing_index=6)


@pytest.mark.parametrize(
    "index", [_LyingClock(5), _LyingClock(8), _ClockTrap(6), True, False, np.int64(6)]
)
def test_direct_fill_rejects_nonnative_processing_index(index: int) -> None:
    pending = PendingOrder.from_intent(_domain_intent(eligible_index=6, expiry_index=7))
    with pytest.raises(OrderDomainError, match="processing_index"):
        pending.apply_fill(quantity=1.0, notional=99.0, processing_index=index)
    assert pending.remaining_quantity == 10.0
    assert pending.evidence_version == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("submit_index", _LyingClock(8)),
        ("eligible_index", _LyingClock(7)),
        ("expiry_index", _LyingClock(5)),
        ("submit_index", _ClockTrap(4)),
        ("eligible_index", _ClockTrap(6)),
        ("expiry_index", _ClockTrap(7)),
        *(
            (field, v)
            for field in ("submit_index", "eligible_index", "expiry_index")
            for v in (True, False, np.int64(6))
        ),
    ],
)
def test_direct_fill_rejects_nonnative_intent_clock(field: str, value: int) -> None:
    intent = replace(_domain_intent(eligible_index=6, expiry_index=7), **{field: value})
    pending = PendingOrder.from_intent(intent)
    with pytest.raises(OrderDomainError, match=field):
        pending.apply_fill(quantity=1.0, notional=99.0, processing_index=6)
    assert pending.remaining_quantity == 10.0
    assert pending.evidence_version == 0


@pytest.mark.parametrize(
    "index", [_LyingClock(8), _ClockTrap(6), True, False, np.int64(6)]
)
def test_direct_fill_rejects_nonnative_previous_index(index: int) -> None:
    pending = replace(
        PendingOrder.from_intent(_domain_intent(eligible_index=6, expiry_index=7)),
        last_processed_index=index,
    )
    with pytest.raises(OrderDomainError, match="last_processed_index"):
        pending.apply_fill(quantity=1.0, notional=99.0, processing_index=6)
    assert pending.remaining_quantity == 10.0


@pytest.mark.parametrize("source", ["new", "pending"])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("symbol_index", _LyingSymbol(-1)),
        ("symbol_index", _ClockTrap(0)),
        ("submit_index", _LyingClock(1)),
        ("submit_index", _ClockTrap(0)),
        ("eligible_index", _LyingClock(1)),
        ("expiry_index", _ClockTrap(2)),
        ("symbol_index", _ClockTrap(100)),
        *(
            (field, v)
            for field in (
                "symbol_index",
                "submit_index",
                "eligible_index",
                "expiry_index",
            )
            for v in (True, False, np.int64(0))
        ),
    ],
)
def test_stateful_rejects_nonnative_order_clock(
    source: str, field: str, value: int
) -> None:
    data = _market()
    executor = _executor(data)
    book = _zero_book(data)
    intent = replace(_intent(executor, 1.0), **{field: value})
    state = OrderBookState.empty()
    intents = (intent,)
    if source == "pending":
        state = state.add(PendingOrder.from_intent(intent))
        intents = ()
    before = state.active_orders
    with pytest.raises(
        OrderDomainError,
        match="symbol is outside" if field == "symbol_index" else field,
    ):
        executor.execute_orders(book, state, intents, start_index=0, bars=1)
    assert book.cash == 1000.0
    assert book.exact_quantities == (0,)
    assert state.active_orders == before


@pytest.mark.parametrize("field", ["last_processed_index", "trigger_index"])
@pytest.mark.parametrize(
    "value", [_LyingClock(1), _ClockTrap(0), True, False, np.int64(0)]
)
def test_stateful_rejects_nonnative_pending_indices(field: str, value: int) -> None:
    data = _market()
    executor = _executor(data)
    book = _zero_book(data)
    pending = replace(
        PendingOrder.from_intent(_intent(executor, 1.0)), **{field: value}
    )
    state = OrderBookState.empty().add(pending)
    with pytest.raises(OrderDomainError, match="pending.*start_index"):
        executor.execute_orders(book, state, (), start_index=0, bars=1)
    assert state.active_orders == (pending,)
    assert book.exact_quantities == (0,)


@pytest.mark.parametrize("field", ["start_index", "bars"])
@pytest.mark.parametrize("value", [_ClockTrap(1), True, False, np.int64(1)])
def test_stateful_rejects_nonnative_invocation_clock(field: str, value: int) -> None:
    data = _market()
    executor = _executor(data)
    args = {"start_index": 0, "bars": 1}
    args[field] = value
    book = _zero_book(data)
    with pytest.raises(ValueError, match=field):
        executor.execute_orders(book, OrderBookState.empty(), (), **args)
    assert book.exact_quantities == (0,)


@pytest.mark.parametrize(
    "field", ["symbol_index", "submit_index", "eligible_index", "expiry_index"]
)
@pytest.mark.parametrize("value", [_ClockTrap(6), True, False, np.int64(6)])
def test_order_create_rejects_nonnative_index_before_comparison(
    field: str, value: int
) -> None:
    payload = _domain_intent(eligible_index=6, expiry_index=7).canonical_payload()
    del payload["order_id"]
    payload[field] = value
    with pytest.raises(OrderDomainError, match=field):
        OrderIntent.create(**payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("processing_index", _LyingClock(5)),
        ("processing_index", _ClockTrap(6)),
        ("eligible_index", _LyingClock(7)),
        ("expiry_index", _ClockTrap(7)),
        ("submit_index", _ClockTrap(4)),
        *(
            (field, v)
            for field in (
                "processing_index",
                "submit_index",
                "eligible_index",
                "expiry_index",
            )
            for v in (True, False, np.int64(6))
        ),
    ],
)
def test_admission_rejects_nonnative_timing(field: str, value: int) -> None:
    intent = _domain_intent(eligible_index=6, expiry_index=7)
    processing = 6
    if field == "processing_index":
        processing = value
    else:
        intent = replace(intent, **{field: value})
    with pytest.raises(OrderAdmissionError, match=field):
        _evaluate(intent, processing_index=processing)


@pytest.mark.parametrize(
    ("clocks", "field"),
    [
        ({"submit_index": 2, "eligible_index": 1}, "eligible_index"),
        ({"eligible_index": 3, "expiry_index": 2}, "expiry_index"),
        ({"submit_index": -1}, "submit_index"),
        ({"eligible_index": -1}, "eligible_index"),
        ({"expiry_index": -1}, "expiry_index"),
    ],
)
@pytest.mark.parametrize("boundary", ["fill", "admission", "new", "pending"])
def test_forged_native_clock_order_is_rejected(clocks, field, boundary) -> None:
    if boundary in {"fill", "admission"}:
        intent = _domain_intent(submit_index=0, eligible_index=1, expiry_index=7)
        intent = replace(intent, **clocks)
        if boundary == "fill":
            pending = PendingOrder.from_intent(intent)
            with pytest.raises(OrderDomainError, match=field):
                pending.apply_fill(quantity=1.0, notional=100.0, processing_index=3)
            assert pending.evidence_version == 0
        else:
            with pytest.raises(OrderAdmissionError, match=field):
                _evaluate(intent, processing_index=3)
        return
    data = _market()
    executor = _executor(data)
    book = _zero_book(data)
    intent = replace(_intent(executor, 1.0), **clocks)
    state = OrderBookState.empty()
    intents = (intent,)
    if boundary == "pending":
        state = state.add(PendingOrder.from_intent(intent))
        intents = ()
    before = state.active_orders
    with pytest.raises(OrderDomainError, match=field):
        executor.execute_orders(book, state, intents, start_index=2, bars=1)
    assert state.active_orders == before
    assert book.cash == 1000.0
    assert book.exact_quantities == (0,)


@pytest.mark.parametrize("source", ["new", "pending"])
def test_future_submission_cannot_enter_longer_execution_window(source) -> None:
    data = _market()
    executor = _executor(data)
    book = _zero_book(data)
    intent = _intent(executor, 1.0, submit_index=2, eligible_index=2)
    state = OrderBookState.empty()
    intents = (intent,)
    if source == "pending":
        state = state.add(PendingOrder.from_intent(intent))
        intents = ()
    before = state.active_orders
    with pytest.raises(OrderDomainError, match="submission.*start_index"):
        executor.execute_orders(book, state, intents, start_index=0, bars=4)
    assert state.active_orders == before
    assert book.cash == 1000.0
    assert book.exact_quantities == (0,)


def test_open_ended_fill_and_monotonic_processing() -> None:
    pending = PendingOrder.from_intent(
        _domain_intent(eligible_index=6, expiry_index=None)
    )
    first = pending.apply_fill(quantity=4.0, notional=400.0, processing_index=100)
    with pytest.raises(OrderDomainError, match="monotonic"):
        first.apply_fill(quantity=1.0, notional=100.0, processing_index=99)
    assert first.remaining_quantity == 6.0
    assert first.evidence_version == 1
    final = first.apply_fill(quantity=6.0, notional=600.0, processing_index=101)
    assert final.status is OrderStatus.FILLED
    assert final.remaining_quantity == 0.0


@pytest.mark.parametrize("field", ["submit_index", "eligible_index", "expiry_index"])
def test_create_rejects_negative_native_clock(field: str) -> None:
    with pytest.raises(OrderDomainError, match=field):
        _domain_intent(**{field: -1})


@pytest.mark.parametrize("field", ["last_processed_index", "trigger_index"])
def test_future_pending_state_cannot_enter_longer_execution_window(field: str) -> None:
    data = _market()
    executor = _executor(data)
    book = _zero_book(data)
    pending = replace(PendingOrder.from_intent(_intent(executor, 1.0)), **{field: 2})
    state = OrderBookState.empty().add(pending)
    with pytest.raises(OrderDomainError, match="pending.*start_index"):
        executor.execute_orders(book, state, (), start_index=0, bars=4)
    assert state.active_orders == (pending,)
    assert book.cash == 1000.0
    assert book.exact_quantities == (0,)


@pytest.mark.parametrize(
    "multiplier",
    [
        None,
        np.nan,
        np.inf,
        -np.inf,
        0.0,
        -0.0,
        -1.0,
        -1e-16,
        -float(np.nextafter(0.0, 1.0)),
    ],
)
@pytest.mark.parametrize("view", ["book", "projection"])
def test_admission_rejects_invalid_contract_multiplier(multiplier, view) -> None:
    # BookState is mutable; a protocol-compatible projection may also expose
    # bad units. Neither path may reach price/quantity arithmetic.
    book = _zero_book(_market())
    values = None if multiplier is None else np.array([multiplier])
    if view == "book":
        book.contract_multipliers = values
    else:
        book = SimpleNamespace(
            quantities=np.array([0.0]),
            contract_multipliers=values,
            portfolio_value=1000.0,
            insolvent=False,
        )
    with (
        np.errstate(all="raise"),
        pytest.raises(OrderAdmissionError, match="contract_multipliers"),
    ):
        _evaluate(book=book)
    assert book.quantities.tolist() == [0.0]


def test_admission_rejects_invalid_multiplier_on_unselected_symbol() -> None:
    view = SimpleNamespace(
        quantities=np.array([0.0, 0.0]),
        contract_multipliers=np.array([1.0, -1e-16]),
        portfolio_value=1000.0,
        insolvent=False,
    )
    intent = _domain_intent(submit_index=0, eligible_index=1)
    policy = OrderAdmissionPolicy(
        expected_dataset_id=intent.dataset_id,
        expected_execution_policy_digest=intent.execution_policy_digest,
        allow_short=True,
        max_leverage=1.0,
    )
    with pytest.raises(OrderAdmissionError, match="contract_multipliers"):
        policy.evaluate(
            intent,
            book=view,
            processing_index=1,
            asset_active=True,
            tradable=True,
            buy_allowed=True,
            sell_allowed=True,
            borrow_available=True,
            tick_size=0.0,
            lot_size=0.0,
            minimum_notional=0.0,
            reference_prices=np.array([100.0, 100.0]),
        )


@pytest.mark.parametrize("multiplier", [1.0, float(np.nextafter(0.0, 1.0))])
def test_admission_preserves_positive_finite_multiplier(multiplier: float) -> None:

    view = SimpleNamespace(
        quantities=np.array([0.0]),
        contract_multipliers=np.array([multiplier]),
        portfolio_value=1000.0,
        insolvent=False,
    )
    with np.errstate(all="raise"):
        decision = _evaluate(book=view)
    assert decision.accepted
    assert decision.admitted_notional == 100.0 * multiplier
    assert decision.admitted_notional > 0


@pytest.mark.parametrize(
    ("source", "field", "value"),
    [
        ("updated", "last_processed_index", 3),
        ("updated", "last_processed_index", _LyingClock(3)),
        ("previous", "trigger_index", 3),
        ("previous", "trigger_index", _ClockTrap(0)),
        ("previous", "last_processed_index", -1),
    ],
)
def test_reconciliation_cancellation_rejects_unknown_state(
    source, field, value
) -> None:
    data = _market()
    executor = _executor(data)
    book = _zero_book(data)
    previous = PendingOrder.from_intent(_intent(executor, 1.0))
    if source == "previous":
        previous = replace(previous, **{field: value})
        # Construct a matching cancellation without invoking the suspect
        # previous clock on the test setup path.
        updated = replace(
            previous,
            status=OrderStatus.CANCELLED,
            last_processed_index=0,
            trigger_index=None,
            terminal_reason="superseded",
            evidence_version=previous.evidence_version + 1,
        )
    else:
        updated = replace(
            previous.cancel(processing_index=0, reason="superseded"), **{field: value}
        )
    state = OrderBookState.empty().add(previous).replace(updated)
    with pytest.raises(OrderDomainError, match="pending.*start_index"):
        execute_stateful_orders(
            executor,
            book,
            state,
            (),
            start_index=0,
            bars=1,
            reconciliation_cancellations=((previous, updated),),
        )
    assert book.cash == 1000.0
    assert book.exact_quantities == (0,)
    assert state.active_orders == ()
    assert state.terminal_orders[-1] is updated


@pytest.mark.parametrize("symbol", [-1, 1])
def test_reconciliation_cancellation_rejects_out_of_roster_symbol(symbol) -> None:
    data = _market()
    executor = _executor(data)
    book = _zero_book(data)
    previous = PendingOrder.from_intent(_with_symbol(_intent(executor, 1.0), symbol))
    updated = previous.cancel(processing_index=0, reason="superseded")
    state = OrderBookState.empty().add(previous).replace(updated)
    with pytest.raises(OrderDomainError, match="symbol is outside"):
        execute_stateful_orders(
            executor,
            book,
            state,
            (),
            start_index=0,
            bars=1,
            reconciliation_cancellations=((previous, updated),),
        )
    assert book.cash == 1000.0


@pytest.mark.parametrize("cancel_index", [0, 1])
def test_known_reconciliation_cancellation_preserves_event_time(cancel_index) -> None:
    data = _market()
    executor = _executor(data)
    book = _zero_book(data)
    previous = PendingOrder.from_intent(_intent(executor, 1.0))
    updated = previous.cancel(processing_index=cancel_index, reason="superseded")
    state = OrderBookState.empty().add(previous).replace(updated)
    result = execute_stateful_orders(
        executor,
        book,
        state,
        (),
        start_index=1,
        bars=1,
        reconciliation_cancellations=((previous, updated),),
    )
    assert result.next_index == 2
    assert result.fill_count == 0
    assert [(e.event_type, e.processing_index) for e in result.order_events] == [
        ("cancelled", cancel_index)
    ]
    assert result.book.exact_quantities == (0,)


@pytest.mark.parametrize("multipliers", [np.array([]), np.array([1.0, 1.0])])
def test_admission_rejects_mismatched_multiplier_roster(multipliers) -> None:
    view = SimpleNamespace(
        quantities=np.array([0.0]),
        contract_multipliers=multipliers,
        portfolio_value=1000.0,
        insolvent=False,
    )
    with pytest.raises(OrderAdmissionError, match="contract_multipliers"):
        _evaluate(book=view)


@pytest.mark.parametrize("field", ["trigger_index", "last_processed_index"])
@pytest.mark.parametrize("source", ["previous", "updated"])
def test_reconciliation_cancellation_uses_decision_not_execution_end(
    field, source
) -> None:
    data = _market()
    executor = _executor(data)
    book = _zero_book(data)
    previous = PendingOrder.from_intent(_intent(executor, 1.0))
    if source == "previous":
        previous = replace(previous, **{field: 2})
        # Deliberately valid updated clock: the entry guard must inspect the
        # prior snapshot, not rely on the invalid value surviving cancellation.
        updated = replace(
            previous,
            status=OrderStatus.CANCELLED,
            last_processed_index=0,
            trigger_index=None,
            terminal_reason="superseded",
            evidence_version=previous.evidence_version + 1,
        )
    elif field == "last_processed_index":
        updated = previous.cancel(processing_index=2, reason="superseded")
    else:
        updated = replace(
            previous.cancel(processing_index=0, reason="superseded"), trigger_index=2
        )
    state = OrderBookState.empty().add(previous).replace(updated)
    with pytest.raises(OrderDomainError, match="pending.*start_index"):
        execute_stateful_orders(
            executor,
            book,
            state,
            (),
            start_index=0,
            bars=4,
            reconciliation_cancellations=((previous, updated),),
        )
    assert book.cash == 1000.0
    assert book.exact_quantities == (0,)
    assert state.active_orders == ()
    assert state.terminal_orders[-1] is updated


@pytest.mark.parametrize("source", ["previous", "updated"])
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("symbol_index", 1, "symbol is outside"),
        ("symbol_index", _ClockTrap(0), "symbol is outside"),
        ("submit_index", 2, "submission.*start_index"),
        ("submit_index", _ClockTrap(0), "submit_index"),
        ("eligible_index", _ClockTrap(3), "eligible_index"),
        ("eligible_index", -1, "eligible_index"),
        ("expiry_index", _ClockTrap(4), "expiry_index"),
        ("expiry_index", 2, "expiry_index"),
    ],
)
def test_reconciliation_validates_each_intent_before_transition_equality(
    source, field, value, message
) -> None:
    data = _market()
    executor = _executor(data)
    book = _zero_book(data)
    previous = PendingOrder.from_intent(
        _intent(executor, 1.0, eligible_index=3, expiry_index=4)
    )
    updated = previous.cancel(processing_index=0, reason="superseded")
    # Archive holds the authentic cancellation. The explicitly supplied pair
    # is independently forged; validation must fail before equality or lookup.
    state = OrderBookState.empty().add(previous).replace(updated)
    if source == "previous":
        previous = replace(previous, intent=replace(previous.intent, **{field: value}))
    else:
        updated = replace(updated, intent=replace(updated.intent, **{field: value}))
    with pytest.raises(OrderDomainError, match=message):
        execute_stateful_orders(
            executor,
            book,
            state,
            (),
            start_index=0,
            bars=4,
            reconciliation_cancellations=((previous, updated),),
        )
    assert book.cash == 1000.0
    assert book.exact_quantities == (0,)
    assert state.active_orders == ()


@pytest.mark.parametrize("value", [_ClockTrap(0), _LyingClock(2), True])
def test_reconciliation_rejects_updated_trigger_hooks(value) -> None:
    data = _market()
    executor = _executor(data)
    previous = PendingOrder.from_intent(_intent(executor, 1.0))
    updated = replace(
        previous.cancel(processing_index=0, reason="superseded"), trigger_index=value
    )
    state = OrderBookState.empty().add(previous).replace(updated)
    book = _zero_book(data)
    with pytest.raises(OrderDomainError, match="pending.*start_index"):
        execute_stateful_orders(
            executor,
            book,
            state,
            (),
            start_index=0,
            bars=4,
            reconciliation_cancellations=((previous, updated),),
        )
    assert book.exact_quantities == (0,)
    assert state.terminal_orders[-1] is updated
