"""Offline numeric inventory targets through the exact credit event ledger."""

from fractions import Fraction as F

import pytest

from tests.simulation.test_credit_event import DAY, _event, _row, _state
from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape
from trade_rl.simulation.stateful.credit_session import (
    CreditTargetSession,
    CreditTargetSessionConfig,
)


def _tape(*, count=5, terminal_capacity=F(20), rates=(F(0), F(0), F(0)), prices=None):
    s = _state()
    if prices is None:
        prices = (100,) * count
    events = tuple(
        _event(
            s,
            index=i,
            timestamp_ns=(i + 1) * DAY,
            available_at_ns=(i + 1) * DAY,
            rows=(
                _row(
                    "AAA",
                    prices[i],
                    capacity=terminal_capacity if i == count - 1 else F(20),
                ),
                _row("BBB", 50, capacity=F(20)),
            ),
            rates=rates,
        )
        for i in range(count)
    )
    return CreditEventTape(events), s.policy, s.account.credit.policy


def _config(**kw):
    return CreditTargetSessionConfig(
        **(
            {
                "initial_quote": F(1000),
                "allow_borrow": True,
                "price_buffer_rate": F(0),
                "fee_rate_ceiling": F(0),
                "terminal_reserve_events": 1,
                "max_order_lots": 1024,
            }
            | kw
        )
    )


def _session(tape=None, policy=None, limits=None, config=None):
    if tape is None:
        tape, policy, limits = _tape()
    return CreditTargetSession(
        tape,
        policy,
        limits,
        config=config or _config(),
        expected_tape_digest=tape.digest,
        expected_policy_digest=policy.digest,
    )


def test_long_targets_hold_and_terminal_cash_reconcile():
    s = _session()
    first = s.step((F(15), None))
    assert first.after.account.credit.account.balance("AAA").free == 15
    assert first.after.account.credit.account.balance("USDT").debt == 500
    assert first.reward == 0
    second = s.step((None, None))
    assert not second.transitions[0].submitted_orders
    assert second.after.account.credit.account.balance("AAA").free == 15
    last = s.step((None, None))
    assert (
        last.terminated and last.settlement_complete and last.objective_endpoint_valid
    )
    assert last.after.account.credit.account.balance("AAA").free == 0
    assert last.after.account.credit.account.balance("USDT").debt == 0
    assert last.after.account.credit.account.balance("USDT").free == 1000
    assert sum((r.reward for r in (first, second, last)), F(0)) == 0
    assert all(t.kind == "terminal_settlement" for t in last.transitions[1:])
    with pytest.raises(RuntimeError):
        s.step((None, None))


def test_short_uses_actual_debt_and_closes_without_new_borrow():
    s = _session()
    r = s.step((F(-5), None))
    assert r.after.account.credit.account.balance("AAA").debt == 5
    assert r.after.account.credit.account.balance("USDT").free == 1500
    s.step((None, None))
    last = s.step((None, None))
    assert last.settlement_complete
    assert last.after.account.credit.account.liability_value_quote == 0
    assert last.after.account.credit.account.balance("USDT").free == 1000


def test_future_price_does_not_resize_actor_order():
    t, p, limits = _tape(prices=(100, 100, 90, 90, 90))
    other, p2, l2 = _tape(prices=(100, 200, 300, 400, 500))
    a = _session(t, p, limits)
    b = _session(other, p2, l2)
    r = a.step((F(5), None))
    r2 = b.step((F(5), None))
    # Different observed execution outcome, but identical decision intent.
    assert r.transitions[0].submitted_orders == r2.transitions[0].submitted_orders
    assert r.after.account.credit.account.balance("AAA").free == 5
    assert r2.after.account.credit.account.balance("AAA").free == 0
    assert r2.transitions[0].event.fills[0].outcome == "unaffordable"


def test_capacity_and_fractional_interest_residuals_are_not_faked():
    t, p, limits = _tape(terminal_capacity=F(0))
    s = _session(t, p, limits)
    s.step((F(5), None))
    s.step((None, None))
    r = s.step((None, None))
    assert r.terminated and not r.settlement_complete and not r.objective_endpoint_valid
    assert r.after.account.credit.account.balance("AAA").free == 5
    t, p, limits = _tape(rates=(F(0), F(365, 100), F(0)))
    s = _session(t, p, limits)
    s.step((F(-5), None))
    s.step((None, None))
    r = s.step((None, None))
    # Interest is a debt unit, not a rounded inventory quantity.
    assert r.terminated and not r.settlement_complete
    assert F(0) < r.after.account.credit.account.balance("AAA").debt < F(1)


def test_max_order_lots_is_explicit_and_no_borrow_mode():
    t, p, limits = _tape()
    s = _session(t, p, limits, config=_config(max_order_lots=3))
    r = s.step((F(10), None))
    assert r.after.account.credit.account.balance("AAA").free == 3
    assert r.transitions[0].requested_lot_deltas == (F(3), F(0))
    s = _session(t, p, limits, config=_config(allow_borrow=False))
    r = s.step((F(-1), None))
    assert r.transitions[0].refused_orders
    assert r.after.account.credit.account.liability_value_quote == 0


def test_invalid_targets_and_pins_fail_without_partial_commit():
    t, p, limits = _tape()
    s = _session(t, p, limits)
    before = s.state.digest
    for target in ((F(1, 2), None), (1.0, None), (F(1),), (True, None)):
        with pytest.raises(ValueError):
            s.step(target)
        assert s.state.digest == before
    with pytest.raises(ValueError):
        CreditTargetSession(
            t,
            p,
            limits,
            config=_config(),
            expected_tape_digest="a" * 64,
            expected_policy_digest=p.digest,
        )
    with pytest.raises(ValueError):
        _session(t, p, limits, config=_config(terminal_reserve_events=4))


def test_repeated_session_replay_exactly_matches_receipts():
    a, b = _session(), _session()
    for target in ((F(4), F(-2)), (None, None), (F(2), F(0))):
        ra, rb = a.step(target), b.step(target)
        assert ra.digest == rb.digest and ra.payload() == rb.payload()
    assert a.state.digest == b.state.digest


def test_context_drift_refuses_before_another_fill():
    from dataclasses import replace

    s = _session()
    s.step((F(3), None))
    before = s.state.digest
    s._config = replace(s._config, allow_borrow=False)
    with pytest.raises(ValueError, match="context"):
        s.step((F(4), None))
    assert s.state.digest == before


def test_terminal_never_borrows_to_cover_even_when_original_mode_allows_credit():
    from dataclasses import replace

    tape, policy, limits = _tape()
    tape = CreditEventTape(
        tuple(
            replace(
                event,
                rows=(event.rows[0], replace(event.rows[1], executable_quantity=F(30))),
            )
            for event in tape.events
        )
    )
    session = _session(tape, policy, limits)
    first = session.step((F(-5), F(28)))
    assert first.after.account.credit.account.balance("USDT").free == 100
    assert first.after.account.credit.account.balance("AAA").debt == 5
    assert first.after.account.credit.account.balance("BBB").free == 28
    session.step((None, None))
    last = session.step((None, None))
    assert last.terminated and not last.settlement_complete
    assert last.transitions[-1].refused_orders[0][0] == 0
    assert last.after.account.credit.account.balance("USDT").debt == 0
    assert last.after.account.credit.account.balance("AAA").debt == 5
    assert last.after.account.credit.account.balance("BBB").free == 0


def test_nonpositive_equity_finishes_observed_window_with_invalid_residual():
    tape, policy, limits = _tape(prices=(100, 100, 500, 500, 500))
    s = _session(tape, policy, limits)
    s.step((F(-5), None))
    r = s.step((None, None))
    assert r.terminated and not r.objective_endpoint_valid
    assert r.after.account.mark_index == tape.events[-1].index
    assert r.after.account.credit.account.liability_value_quote > 0
    assert r.after.account.credit.account.equity_quote < 0
    assert s.remaining_actor_events == 0
