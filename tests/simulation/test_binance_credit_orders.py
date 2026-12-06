"""Opt-in hourly auto-borrow: independent charge, reservation and settlement oracles."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_binance_credit_interest import EFFECTIVE, HOUR, SEC
from tests.simulation.test_credit_event import _event, _row, _state
from tests.simulation.test_credit_reservation import _intent, _open
from trade_rl.simulation.orders.model import TimeInForce
from trade_rl.simulation.product_accounts.credit_event import (
    advance_credit_event,
    verify_credit_event,
)
from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape


def hourly_order_tape(
    *, rates=(F(1, 10000), F(0), F(0)), fill_rates=None, count=6, shift=0, limits=None
):
    native = _open() if limits is None else limits
    s = _state(native)
    policy = replace(
        s.policy, binance_hourly_interest=True, binance_order_execution=True
    )
    start = EFFECTIVE + shift * HOUR
    events = tuple(
        _event(
            s,
            index=i,
            timestamp_ns=start + i * HOUR,
            available_at_ns=start + i * HOUR,
            policy_digest=policy.digest,
            rates=(F(0),) * 3,
            borrowing=None
            if native.credit.borrowing is None
            else replace(native.credit.borrowing, index=i),
            hourly_interest_rates=fill_rates
            if i == 1 and fill_rates is not None
            else rates,
            rows=(_row("AAA", 100, capacity=F(20)), _row("BBB", 50, capacity=F(20))),
        )
        for i in range(count)
    )
    return CreditEventTape(events), policy, native.credit.policy


def opening(tape, policy, limits):
    return tape.open_flat(
        policy=policy,
        limits=limits,
        initial_quote=F(1000),
        expected_tape_digest=tape.digest,
        expected_policy_digest=policy.digest,
    )


def reserve(s, q, *, index=0, fee=F(0), auto_borrow=True, tif=TimeInForce.IOC):
    return s.reserve(
        _intent(s.account, q, symbol_index=index, tif=tif),
        price_bound=s.account.credit.account.balances[index + 1].mark_price_quote,
        fee_rate_ceiling=fee,
        auto_borrow=auto_borrow,
        auto_repay=True,
    )


def advance(s, e, **kw):
    return advance_credit_event(s, e, expected_event_digest=e.digest, **kw)


def test_hourly_actual_long_borrow_fee_and_periodic_are_separate():
    t, p, limits = hourly_order_tape()
    s = opening(t, p, limits)
    pending = reserve(s, 15)
    assert pending.account.credit.account == s.account.credit.account
    r = advance(pending, t.events[1])
    assert r.interest_units == (0, 0, 0)
    fill = r.fills[0]
    assert fill.filled_quantity == 15
    assert fill.borrowed_units == (F(500), 0, 0)
    assert fill.on_borrow_interest_units == (F(1, 20), 0, 0)
    assert r.after.account.credit.account.balance("USDT").interest == F(1, 20)
    assert r.after.account.credit.account.equity_quote == F(19999, 20)
    b = advance(r.after, t.events[2])
    assert b.interest_units == (F(1, 20), 0, 0)
    assert b.after.account.credit.account.balance("USDT").debt == F(5001, 10)
    assert (
        verify_credit_event(
            pending,
            t.events[1],
            r.payload(),
            expected_event_digest=t.event_digests[1],
            expected_digest=r.digest,
        )
        == r
    )


def test_hourly_reservation_includes_charge_and_actual_rate_can_reduce_fill():
    from trade_rl.simulation.product_accounts.credit_margin import CreditAdmissionError

    native = _open(quote_cap=F(500), ratio=F(1))
    t, p, limits = hourly_order_tape(limits=native)
    s = opening(t, p, limits)
    with pytest.raises(CreditAdmissionError):
        reserve(s, 15)
    t, p, limits = hourly_order_tape(
        limits=native, rates=(F(0),) * 3, fill_rates=(F(1, 100), F(0), F(0))
    )
    s = opening(t, p, limits)
    pending = reserve(s, 15)
    r = advance(pending, t.events[1])
    assert r.fills[0].filled_quantity == 14
    assert r.fills[0].borrowed_units == (F(400), 0, 0)
    assert r.fills[0].on_borrow_interest_units == (F(4), 0, 0)
    assert r.remaining_capacity == (6, 20)
    assert r.after.account.credit.account.balance("USDT").debt == 404
    assert r.after.account.credit.account.balance("AAA").free == 14
    assert r.after.account.credit.account.equity_quote == 996
    assert not r.after.account.order_book.active_orders


def test_hourly_short_actual_base_charge_and_intrahour_proration():
    t, p, limits = hourly_order_tape(rates=(F(0), F(1, 1000), F(0)))
    e = replace(
        t.events[1],
        timestamp_ns=EFFECTIVE + 1800 * SEC,
        available_at_ns=EFFECTIVE + 1800 * SEC,
    )
    s = reserve(opening(t, p, limits), -5)
    r = advance(s, e)
    assert r.interest_units == (0, 0, 0)
    assert r.fills[0].borrowed_units == (0, F(5), 0)
    assert r.fills[0].on_borrow_interest_units == (0, F(1, 400), 0)
    assert r.after.account.credit.account.balance("AAA").principal == 5
    assert r.after.account.credit.account.balance("AAA").interest == F(1, 400)
    assert r.after.account.credit.account.balance("USDT").free == 1500
    assert r.after.account.credit.account.equity_quote == F(3999, 4)


def test_hourly_no_borrow_or_fee_on_refused_fill_and_gtc_refused():
    t, p, limits = hourly_order_tape()
    s = opening(t, p, limits)
    with pytest.raises(ValueError, match="IOC"):
        reserve(s, 1, tif=TimeInForce.GTC)
    pending = reserve(s, 15)
    e = replace(
        t.events[1], rows=(_row("AAA", 100, capacity=F(0)), t.events[1].rows[1])
    )
    r = advance(pending, e)
    assert r.fills[0].filled_quantity == 0
    assert r.fills[0].borrowed_units == (0, 0, 0)
    assert r.fills[0].on_borrow_interest_units == (0, 0, 0)
    assert r.after.account.credit.account.equity_quote == 1000
    assert r.after.account.credit.account.liability_value_quote == 0


def test_hourly_target_terminal_cash_and_exact_hold():
    from tests.simulation.test_credit_target_session import _session

    t, p, limits = hourly_order_tape(count=5)
    s = _session(t, p, limits)
    a = s.step((F(15), None))
    b = s.step((None, None))
    c = s.step((None, None))
    assert not b.transitions[0].submitted_orders
    assert c.settlement_complete
    # first loan 500 * .0001, three hourly charges (incl terminal hour)
    assert c.after.account.credit.account.balance("USDT").free == F(4999, 5)
    assert sum((x.reward for x in (a, b, c)), F(0)) == -F(1, 5000)


def test_hourly_dynamic_borrow_cap_includes_first_charge():
    from tests.simulation.test_credit_dynamic_borrowing import _dynamic, _terms

    native = _dynamic(_terms(caps=(1000, 10, 20)))
    tape, policy, limits = hourly_order_tape(
        limits=native, fill_rates=(F(1, 100), F(0), F(0))
    )
    s = reserve(opening(tape, policy, limits), 15)
    event = replace(tape.events[1], borrowing=_terms(1, caps=(500, 10, 20)))
    result = advance(s, event)
    assert result.fills[0].filled_quantity == 14
    assert result.fills[0].borrowed_units == (F(400), 0, 0)
    assert result.fills[0].on_borrow_interest_units == (F(4), 0, 0)
    assert result.after.account.credit.borrow_headroom_units[0] == 96
    blocked = replace(event, borrowing=_terms(1, caps=(500, 10, 20), buy=(False, True)))
    result = advance(s, blocked)
    # Borrow permission is not a trading ban: the existing 1000 quote
    # still buys ten whole AAA without a new loan or first charge.
    assert result.fills[0].filled_quantity == 10
    assert result.fills[0].borrowed_units == (0, 0, 0)
    assert result.fills[0].on_borrow_interest_units == (0, 0, 0)
    assert result.after.account.credit.account.balance("USDT").free == 0
    assert result.after.account.credit.account.liability_value_quote == 0


def test_hourly_shared_quote_reservation_includes_all_rounding_and_actual_trade_fee():
    from trade_rl.simulation.product_accounts.credit_margin import CreditAdmissionError

    t, p, limits = hourly_order_tape(
        limits=_open(quote_cap=F(50001, 100)), rates=(F(1, 10000), F(0), F(0))
    )
    s = opening(t, p, limits)
    a = reserve(s, 10)
    # Two buys need 500 quote principal plus .05 of interest.
    with pytest.raises(CreditAdmissionError):
        reserve(a, 10, index=1)
    t, p, limits = hourly_order_tape(rates=(F(1, 100), F(0), F(0)))
    s = reserve(opening(t, p, limits), 12, fee=F(1, 100))
    event = replace(
        t.events[1],
        rows=(
            replace(t.events[1].rows[0], taker_fee_rate=F(1, 100)),
            t.events[1].rows[1],
        ),
    )
    r = advance(s, event)
    assert r.fills[0].fee_quote == 12
    assert r.fills[0].borrowed_units == (F(212), 0, 0)
    assert r.fills[0].on_borrow_interest_units == (F(53, 25), 0, 0)
    assert r.after.account.credit.account.balance("USDT").principal == 212
    assert r.after.account.credit.account.balance("USDT").interest == F(53, 25)
    assert r.after.account.credit.account.equity_quote == F(24647, 25)
    # Buy inventory closes with actual proceeds; existing interest first.
    after = r.after
    sold = advance(reserve(after, -12), t.events[2])
    assert sold.interest_units == (F(53, 25), 0, 0)
    assert sold.fills[0].borrowed_units == (0, 0, 0)
    assert sold.after.account.credit.account.balance("USDT").debt == 0
    assert sold.after.account.credit.account.balance("USDT").free == F(24594, 25)


def test_hourly_fill_hard_risk_is_evaluated_after_interest():
    from trade_rl.simulation.product_accounts.credit_reservation import CreditFillLimits

    t, p, limits = hourly_order_tape(rates=(F(1, 100), F(0), F(0)))
    s = reserve(opening(t, p, limits), 15)
    # 1500/1000 == 1.5 before interest, but actual equity is 995.
    r = advance(s, t.events[1], fill_limits=CreditFillLimits(F(3, 2), F(3, 2)))
    assert r.fills[0].filled_quantity == 14
    assert r.fills[0].on_borrow_interest_units == (F(4), 0, 0)
    assert r.after.account.credit.account.equity_quote == 996
