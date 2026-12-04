"""Explicit local sublot terminal conversion, not an exchange order claim."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_binance_credit_orders import hourly_order_tape
from tests.simulation.test_credit_event import _row
from tests.simulation.test_credit_target_session import _config, _session, _tape
from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape


def _case(*, enabled=True, capacity=F(20), ceiling=F(1, 100)):
    tape, policy, limits = hourly_order_tape(count=4, rates=(F(0), F(1, 1000), F(0)))
    last = replace(
        tape.events[-1],
        rows=(
            _row("AAA", 100, buy=F(101), fee=F(1, 100), capacity=capacity),
            tape.events[-1].rows[1],
        ),
    )
    tape = CreditEventTape((*tape.events[:-1], last))
    config = _config(
        price_buffer_rate=F(1, 50),
        fee_rate_ceiling=ceiling,
        terminal_fractional_settlement=enabled,
    )
    s = _session(tape, policy, limits, config)
    a = s.step((F(-5), None))
    b = s.step((None, None))
    return a, b, s, tape


def test_fractional_terminal_exact_cost_and_capacity():
    a, r, s, tape = _case()
    assert a.after.account.credit.account.balance("AAA").interest == F(1, 200)
    assert not a.transitions[0].event.fractional_fills
    final = r.transitions[-1].event
    assert final.interest_units == (0, F(1, 200), 0)
    assert final.fills[0].filled_quantity == 5
    fill = final.fractional_fills[0]
    assert fill.quantity == F(3, 200)
    assert fill.price == 101
    assert fill.fee_quote == F(303, 20000)
    assert fill.net_equity_delta_quote == -F(603, 20000)
    assert final.remaining_capacity == (F(2997, 200), 20)
    assert r.settlement_complete
    assert r.after.account.credit.account.balance("USDT").free == F(19768397, 20000)
    assert r.after.account.credit.account.liability_value_quote == 0
    assert (
        a.reward + r.reward
        == (r.after.account.credit.account.equity_quote - 1000) / 1000
    )


@pytest.mark.parametrize(
    "enabled,capacity,ceiling",
    [(False, F(20), F(1, 100)), (True, F(5), F(1, 100)), (True, F(20), F(0))],
)
def test_fractional_terminal_does_not_write_off_or_reuse_capacity(
    enabled, capacity, ceiling
):
    _, r, _, _ = _case(enabled=enabled, capacity=capacity, ceiling=ceiling)
    final = r.transitions[-1].event
    assert not r.settlement_complete
    assert not final.fractional_fills
    assert r.after.account.credit.account.balance("AAA").debt > 0


def test_fractional_terminal_annual_interest_is_opt_in_and_cash_only():
    tape, policy, limits = _tape(count=4, rates=(F(0), F(365, 100), F(0)))
    s = _session(tape, policy, limits, _config(terminal_fractional_settlement=True))
    first = s.step((F(-5), None))
    result = s.step((None, None))
    final = result.transitions[-1].event
    assert final.fractional_fills[0].quantity == F(1, 10)
    assert result.settlement_complete
    assert result.after.account.credit.account.balance("USDT").free == 990
    assert first.reward + result.reward == -F(1, 100)


def test_fractional_terminal_observed_sale_and_verified_receipt():
    from tests.simulation.test_credit_event import _event, _state
    from tests.simulation.test_credit_reservation import _open
    from trade_rl.artifacts.hashing import content_digest
    from trade_rl.simulation.product_accounts.credit_event import (
        advance_credit_event,
        verify_credit_event,
    )

    a = _open()
    a = replace(a, credit=a.credit.trade("AAA", F(1, 2), F(100), F(0)))
    state = _state(a)
    event = _event(
        state,
        rows=(
            _row("AAA", 100, sell=F(98), fee=F(1, 100), capacity=F(1, 2)),
            _row("BBB", 50),
        ),
    )
    kw = dict(
        expected_event_digest=event.digest, terminal_fractional_fee_ceiling=F(1, 100)
    )
    result = advance_credit_event(state, event, **kw)
    assert result.fractional_fills[0].quantity == -F(1, 2)
    assert result.remaining_capacity == (F(0), F(10))
    assert result.after.account.credit.account.balance("AAA").free == 0
    assert result.after.account.credit.account.balance("USDT").free == F(99851, 100)
    assert result.net_equity_delta_quote == -F(149, 100)
    assert (
        verify_credit_event(
            state, event, result.payload(), expected_digest=result.digest, **kw
        )
        == result
    )
    forged = result.payload()
    forged["fractional_terminal_settlement"]["fills"][0]["fee_quote"] = "0"
    with pytest.raises(ValueError):
        verify_credit_event(
            state, event, forged, expected_digest=content_digest(forged), **kw
        )


def test_fractional_terminal_refuses_unaffordable_cover_and_whole_lot():
    from tests.simulation.test_credit_event import _event, _state
    from tests.simulation.test_credit_reservation import _open
    from trade_rl.simulation.product_accounts.credit_event import advance_credit_event

    for q, buy in ((F(-1, 2), F(10000)), (F(-1), F(100))):
        a = _open()
        a = replace(a, credit=a.credit.trade("AAA", q, F(100), F(0), auto_borrow=True))
        state = _state(a)
        event = _event(state, rows=(_row("AAA", 100, buy=buy), _row("BBB", 50)))
        result = advance_credit_event(
            state,
            event,
            expected_event_digest=event.digest,
            terminal_fractional_fee_ceiling=F(0),
        )
        assert not result.fractional_fills
        assert result.remaining_capacity == (10, 10)
        assert result.after.account.credit.account.balance("AAA").debt == -q
        assert result.after.account.credit.account.balance("USDT").principal == 0


def test_fractional_terminal_does_not_bypass_native_liquidation():
    from tests.simulation.test_credit_event import _event, _state
    from tests.simulation.test_credit_reservation import _open
    from trade_rl.simulation.product_accounts.credit_event import advance_credit_event

    a = _open()
    a = replace(
        a, credit=a.credit.trade("AAA", F(-1, 2), F(100), F(0), auto_borrow=True)
    )
    state = _state(a)
    event = _event(state, rows=(_row("AAA", 3000, capacity=F(1, 2)), _row("BBB", 50)))
    r = advance_credit_event(
        state,
        event,
        expected_event_digest=event.digest,
        terminal_fractional_fee_ceiling=F(0),
    )
    assert r.liquidation is not None
    assert r.after.account.liquidation_attempted
    assert not r.fractional_fills
    assert r.after.account.credit.account.balance("AAA").debt == F(1, 2)
