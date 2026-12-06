"""Official Binance interest-clock examples, independent exact software oracles."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_credit_event import _event, _row, _state
from tests.simulation.test_credit_reservation import _open
from trade_rl.simulation.product_accounts.credit_event import (
    CreditEventState,
    advance_credit_event,
)
from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape

HOUR = 3_600_000_000_000
SEC = 1_000_000_000
# 2026-04-30 08:00 UTC
EFFECTIVE = 1_777_536_000 * SEC


def hourly_fixture(
    *, stamp=EFFECTIVE + 30 * 60 * SEC + 49 * SEC, rate=F(4, 1_000_000), borrowed=False
):
    account = _open(quote_cap=F(30000), ratio=F(1))
    s = _state(account)
    policy = replace(s.policy, binance_hourly_interest=True)
    # At a full hour the first charge is one full subsequent hour, never
    # double count with periodic interest on the preexisting principal.
    hour = (stamp // HOUR + 1) * HOUR
    events = tuple(
        _event(
            s,
            index=i,
            timestamp_ns=t,
            available_at_ns=t,
            policy_digest=policy.digest,
            hourly_interest_rates=(r, F(0), F(0)),
            rates=(F(0), F(0), F(0)),
        )
        for i, (t, r) in enumerate(
            (
                (stamp, rate),
                (hour, rate),
                (hour + HOUR, rate),
                (hour + 2 * HOUR, F(3, 1_000_000)),
            )
        )
    )
    tape = CreditEventTape(events)
    state = tape.open_flat(
        policy=policy,
        limits=account.credit.policy,
        initial_quote=F(100000),
        expected_tape_digest=tape.digest,
        expected_policy_digest=policy.digest,
    )
    if borrowed:
        from trade_rl.simulation.product_accounts.credit_event import (
            borrow_binance_credit,
        )

        state = borrow_binance_credit(
            state, events[0], "USDT", F(10000), expected_event_digest=events[0].digest
        ).after
    return state, tape


def test_binance_2026_first_charge_hourly_and_interest_first_repayment():
    from trade_rl.simulation.product_accounts.credit_event import (
        borrow_binance_credit,
        verify_binance_credit_borrow,
    )

    s, t = hourly_fixture()
    a = borrow_binance_credit(
        s, t.events[0], "USDT", F(10000), expected_event_digest=t.event_digests[0]
    )
    assert a.charge_units == F(1945556, 100000000)
    assert a.after.account.credit.account.balance("USDT").principal == 10000
    assert a.after.account.credit.account.balance("USDT").free == 110000
    assert a.after.account.credit.account.equity_quote == 100000 - a.charge_units
    assert (
        verify_binance_credit_borrow(
            s,
            t.events[0],
            a.payload(),
            expected_event_digest=t.event_digests[0],
            expected_digest=a.digest,
        )
        == a
    )
    b = advance_credit_event(
        a.after, t.events[1], expected_event_digest=t.event_digests[1]
    )
    assert b.interest_units == (F(4, 100), F(0), F(0))
    c = advance_credit_event(
        b.after, t.events[2], expected_event_digest=t.event_digests[2]
    )
    d = advance_credit_event(
        c.after, t.events[3], expected_event_digest=t.event_digests[3]
    )
    assert d.interest_units == (F(3, 100), F(0), F(0))
    assert d.after.account.credit.account.balance("USDT").interest == F(
        12945556, 100000000
    )
    # Repayment cannot refund the initial/entered-hour charge.
    paid = replace(d.after, account=d.after.account.repay("USDT", F(1000)))
    assert paid.account.credit.account.balance("USDT").interest == 0
    assert paid.account.credit.account.balance("USDT").principal == F(9000) + F(
        12945556, 100000000
    )
    assert (
        CreditEventState.from_payload(
            paid.payload(),
            expected_digest=paid.digest,
            policy=paid.policy,
            expected_policy_digest=paid.policy.digest,
        )
        == paid
    )


@pytest.mark.parametrize(
    "stamp,expected",
    [
        (EFFECTIVE - SEC, F(4, 100)),
        (EFFECTIVE, F(4, 100)),
        (EFFECTIVE + 30 * 60 * SEC + 49 * SEC + 171112000, F(1945556, 100000000)),
        (EFFECTIVE + HOUR - SEC, F(1112, 100000000)),
    ],
)
def test_binance_first_charge_cutover_and_second_floor(stamp, expected):
    from trade_rl.simulation.product_accounts.binance_interest import (
        first_interest_charge,
    )

    assert first_interest_charge(F(10000), F(4, 1000000), stamp) == expected


def test_binance_hourly_gap_and_unbound_rates_refused():
    s, t = hourly_fixture(borrowed=True)
    e = t.events[1]
    missing = replace(e, hourly_interest_rates=None)
    with pytest.raises(ValueError, match="hourly"):
        advance_credit_event(s, missing, expected_event_digest=missing.digest)
    late = replace(
        e, timestamp_ns=e.timestamp_ns + SEC, available_at_ns=e.timestamp_ns + SEC
    )
    with pytest.raises(ValueError, match="hourly.*boundary"):
        advance_credit_event(s, late, expected_event_digest=late.digest)
    with pytest.raises(ValueError, match="hourly"):
        CreditEventTape((t.events[0], late, *t.events[2:]))


def test_binance_early_repayment_and_reduced_principal_at_current_hour():
    from trade_rl.simulation.product_accounts.credit_event import borrow_binance_credit

    s, t = hourly_fixture()
    a = borrow_binance_credit(
        s, t.events[0], "USDT", F(10000), expected_event_digest=t.event_digests[0]
    )
    fully = replace(
        a.after, account=a.after.account.repay("USDT", F(10000) + a.charge_units)
    )
    r = advance_credit_event(
        fully, t.events[1], expected_event_digest=t.event_digests[1]
    )
    assert r.interest_units == (0, 0, 0)
    assert r.after.account.credit.account.equity_quote == 100000 - a.charge_units
    partly = replace(
        a.after, account=a.after.account.repay("USDT", F(5000) + a.charge_units)
    )
    r = advance_credit_event(
        partly, t.events[1], expected_event_digest=t.event_digests[1]
    )
    assert r.interest_units == (F(2, 100), 0, 0)
    assert r.after.account.credit.account.balance("USDT").principal == 5000
    assert r.after.account.credit.account.balance("USDT").interest == F(2, 100)


def test_binance_hour_boundary_borrow_and_intrahour_no_second_charge():
    from trade_rl.simulation.product_accounts.credit_event import borrow_binance_credit

    s, t = hourly_fixture(stamp=EFFECTIVE)
    first = borrow_binance_credit(
        s, t.events[0], "USDT", F(10000), expected_event_digest=t.event_digests[0]
    )
    assert first.charge_units == F(4, 100)
    second = borrow_binance_credit(
        first.after,
        t.events[0],
        "USDT",
        F(1000),
        expected_event_digest=t.event_digests[0],
    )
    assert second.charge_units == F(4, 1000)
    assert second.after.account.accrued_assets == ("USDT", "AAA", "BBB")
    mid = replace(
        t.events[1],
        timestamp_ns=EFFECTIVE + 1800 * SEC,
        available_at_ns=EFFECTIVE + 1800 * SEC,
        hourly_interest_rates=(F(99), F(0), F(0)),
    )
    r = advance_credit_event(second.after, mid, expected_event_digest=mid.digest)
    assert r.interest_units == (0, 0, 0)
    assert r.after.account.credit.account.balance("USDT").interest == F(44, 1000)
    assert r.after.account.accrued_assets == ()
    hour = replace(t.events[1], index=2)
    r = advance_credit_event(r.after, hour, expected_event_digest=hour.digest)
    assert r.interest_units == (F(44, 1000), F(0), F(0))


def test_binance_interest_is_included_in_actual_borrow_admission_and_legacy_refused():
    from trade_rl.evaluation.credit_dataset import credit_tape_provenance
    from trade_rl.simulation.product_accounts.credit_event import borrow_binance_credit
    from trade_rl.simulation.product_accounts.credit_margin import CreditAdmissionError

    s, t = hourly_fixture()
    before = s.digest
    # Existing static cap is exactly 30,000 principal + interest.
    with pytest.raises(CreditAdmissionError, match="credit limits"):
        borrow_binance_credit(
            s, t.events[0], "USDT", F(30000), expected_event_digest=t.event_digests[0]
        )
    assert s.digest == before
    with pytest.raises(ValueError, match="pinned current"):
        borrow_binance_credit(
            s,
            replace(t.events[0], hourly_interest_rates=(F(0), F(0), F(0))),
            "USDT",
            F(100),
            expected_event_digest=t.event_digests[0],
        )
    with pytest.raises(ValueError, match="ACT/365F"):
        credit_tape_provenance(t, s.policy)
    assert CreditEventTape.from_payload(t.payload(), expected_digest=t.digest) == t
    assert (
        type(s.policy).from_payload(s.policy.payload(), expected_digest=s.policy.digest)
        == s.policy
    )
    with pytest.raises(ValueError, match="ordinary"):
        from tests.simulation.test_credit_reservation import _intent

        s.reserve(
            _intent(s.account, 1),
            price_bound=F(100),
            fee_rate_ceiling=F(0),
            auto_borrow=True,
        )
    # Existing target/PPO path uses annual-rate observations, so fail closed.
    from trade_rl.simulation.stateful.credit_session import (
        CreditTargetSession,
        CreditTargetSessionConfig,
    )

    with pytest.raises(ValueError, match="not target session"):
        CreditTargetSession(
            t,
            s.policy,
            s.account.credit.policy,
            config=CreditTargetSessionConfig(F(1000), True, F(0), F(0), 1, 10),
            expected_tape_digest=t.digest,
            expected_policy_digest=s.policy.digest,
        )


def hourly_clearing_plan():
    from tests.simulation.test_clearing_product_clock import credit_plan

    p = credit_plan()
    old = p.product_clocks[0]
    policy = replace(old.policy, binance_hourly_interest=True)
    clocks = []
    stamps = (
        EFFECTIVE + 1800 * SEC,
        EFFECTIVE + HOUR,
        EFFECTIVE + 2 * HOUR,
        EFFECTIVE + 3 * HOUR,
    )
    rates = (F(1, 10), F(1, 5), F(1, 10), F(1, 10))
    for c in p.product_clocks:
        tape = CreditEventTape(
            tuple(
                replace(
                    e,
                    policy_digest=policy.digest,
                    timestamp_ns=stamp,
                    available_at_ns=stamp,
                    next_annual_rates=(F(0), F(0), F(0)),
                    hourly_interest_rates=(F(0), rate, F(0)),
                )
                for e, stamp, rate in zip(c.tape.events, stamps, rates, strict=True)
            )
        )
        clocks.append(replace(c, policy=policy, tape=tape))
    return replace(p, batch_id="BINANCE_CLOCK", product_clocks=tuple(clocks))


def test_binance_clearing_clock_repayment_affects_next_hour():
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingClockRequest,
        ClearingRequest,
        apply_clearing_request,
    )

    p = hourly_clearing_plan()
    a = apply_clearing_request(
        p, p.initial_snapshot(), ClearingClockRequest("MARK2", p.digest, 2)
    )
    assert a.receipt.interest_delta_quote == -1200
    assert a.after.member("A").credit.account.balance("AAA").interest == F(3, 2)
    b = apply_clearing_request(
        p,
        a.after,
        ClearingRequest(
            "PAY", a.digest, "A", "FUND", "credit_payment", asset="AAA", limit=F(2)
        ),
    )
    assert b.receipt.interest_paid_units == F(3, 2)
    assert b.receipt.principal_paid_units == F(1, 2)
    c = apply_clearing_request(p, b.after, ClearingClockRequest("MARK3", b.digest, 3))
    assert c.receipt.interest_delta_quote == -495
    assert c.after.member("A").credit.account.balance("AAA").principal == F(9, 2)
    assert c.after.member("A").credit.account.balance("AAA").interest == F(9, 20)
    assert c.after.member("FUND").credit.account.balance("AAA").free == 1
    assert (
        c.after.total_equity_quote
        == b.after.total_equity_quote
        + c.receipt.mark_delta_quote
        + c.receipt.interest_delta_quote
        + c.receipt.execution_delta_quote
    )


def test_binance_current_hour_interest_triggers_native_maintenance():
    from tests.simulation.test_credit_liquidation import _short
    from trade_rl.simulation.product_accounts.credit_event import CreditEventPolicy

    native = _short().mark((F(200), F(50)), processing_index=1)
    old = _state(native)
    policy = CreditEventPolicy(old.policy.rules, binance_hourly_interest=True)
    start = EFFECTIVE + 1800 * SEC
    s = CreditEventState.open(
        native,
        policy=policy,
        expected_policy_digest=policy.digest,
        timestamp_ns=start,
        annual_rates=(F(0), F(0), F(0)),
        hourly_interest_rates=(F(0), F(0), F(0)),
    )
    assert native.credit.account.equity_quote == 500
    assert native.credit.account.liability_value_quote == 1000
    e = _event(
        old,
        index=2,
        timestamp_ns=EFFECTIVE + HOUR,
        available_at_ns=EFFECTIVE + HOUR,
        policy_digest=policy.digest,
        rows=(_row("AAA", 200, capacity=F(0)), _row("BBB", 50, capacity=F(0))),
        hourly_interest_rates=(F(0), F(1, 10000), F(0)),
    )
    r = advance_credit_event(s, e, expected_event_digest=e.digest)
    assert r.interest_units == (0, F(1, 2000), 0)
    assert r.after.account.credit.account.equity_quote == F(4999, 10)
    assert r.liquidation is not None and r.liquidation.filled_quantity == 0
    assert r.liquidation.status == "still_breached"
    assert r.after.account.credit.account.balance("AAA").principal == 5
    assert r.after.account.credit.account.balance("AAA").interest == F(1, 2000)


def test_binance_subquantum_ceiling_and_borrow_receipt_forgery():
    from trade_rl.artifacts.hashing import content_digest
    from trade_rl.simulation.product_accounts.binance_interest import rounded_interest
    from trade_rl.simulation.product_accounts.credit_event import (
        borrow_binance_credit,
        verify_binance_credit_borrow,
    )

    assert rounded_interest(F(1), F(1, 10**12)) == F(1, 10**8)
    assert rounded_interest(F(1), F(1, 10**8)) == F(1, 10**8)
    assert rounded_interest(F(1), F(0)) == 0
    s, t = hourly_fixture()
    r = borrow_binance_credit(
        s, t.events[0], "USDT", F(10000), expected_event_digest=t.event_digests[0]
    )
    forged = r.payload() | {"charge_units": "0"}
    with pytest.raises(ValueError):
        verify_binance_credit_borrow(
            s,
            t.events[0],
            forged,
            expected_event_digest=t.event_digests[0],
            expected_digest=content_digest(forged),
        )
    with pytest.raises(ValueError, match="hourly"):
        replace(t.events[0], next_annual_rates=(F(1), F(0), F(0)))
