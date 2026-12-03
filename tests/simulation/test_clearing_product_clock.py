"""Exact credit and owned collateral clearing-clock oracles."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_credit_clearing import _pair
from tests.simulation.test_credit_event import DAY, _event, _row, _state
from tests.simulation.test_multi_collateral_tape import _case
from trade_rl.simulation.stateful.clearing_batch import (
    ClearingBatchPlan,
    ClearingClockRequest,
    ClearingMember,
    ClearingRequest,
    apply_clearing_request,
)


def credit_plan():
    from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape
    from trade_rl.simulation.stateful.clearing_product_clock import CreditClearingClock

    pair = _pair()
    a = _state(pair.debtor)
    events = (
        _event(
            a,
            index=1,
            timestamp_ns=DAY,
            available_at_ns=DAY,
            rows=(_row("AAA", 1000), _row("BBB", 50)),
            rates=(F(0), F(365, 10), F(0)),
        ),
        _event(
            a,
            index=2,
            timestamp_ns=2 * DAY,
            available_at_ns=2 * DAY,
            rows=(_row("AAA", 1200), _row("BBB", 50)),
            rates=(F(0), F(365, 5), F(0)),
        ),
        _event(
            a,
            index=3,
            timestamp_ns=3 * DAY,
            available_at_ns=3 * DAY,
            rows=(_row("AAA", 1100), _row("BBB", 50)),
            rates=(F(0), F(999), F(0)),
        ),
    )
    events = (
        *events[:-1],
        replace(events[-1], next_annual_rates=(F(0), F(365, 10), F(0))),
        replace(events[-1], index=4, timestamp_ns=4 * DAY, available_at_ns=4 * DAY),
    )
    tape = CreditEventTape(events)
    return ClearingBatchPlan(
        "CREDIT_CLOCK",
        (ClearingMember("A", pair.debtor), ClearingMember("FUND", pair.fund)),
        clock_enabled=True,
        product_clocks=(
            CreditClearingClock("A", a.policy, tape),
            CreditClearingClock("FUND", a.policy, tape),
        ),
    )


def multi_plan():
    from trade_rl.simulation.product_accounts.collateral_tape import (
        MultiCollateralEventTape,
    )
    from trade_rl.simulation.stateful.clearing_product_clock import (
        MultiCollateralClearingClock,
    )

    p, t = _case(third_btc=F(50))
    # Two separate starting inventories, both long 16 contracts. A cash-only
    # donor has a distinct native policy and opening collateral roster.
    members = []
    clocks = []
    for name, cash, inventory, long in (
        ("A", F(100), p.collateral.assets, True),
        ("B", F(110), p.collateral.assets, True),
        (
            "FUND",
            F(59901, 100),
            tuple(
                replace(r, initial_units=F(1) if r.asset == "EUR" else F(0))
                for r in p.collateral.assets
            ),
            False,
        ),
    ):
        cp = replace(p.collateral, assets=inventory)
        policy = replace(p, collateral=cp, initial_quote=cash)
        tape = MultiCollateralEventTape(
            tuple(
                replace(
                    e,
                    policy_digest=policy.digest,
                    collateral=replace(e.collateral, policy_digest=cp.digest),
                )
                for e in t.events
            )
        )
        state = policy.open_flat(
            tape.events[0],
            expected_policy_digest=policy.digest,
            expected_event_digest=tape.events[0].digest,
        )
        if long:
            state = replace(state, account=state.account.fill("X", F(16), F(100), F(0)))
        else:
            from trade_rl.simulation.product_accounts.collateral_conversion import (
                convert_collateral,
            )

            state = convert_collateral(
                state, "EUR", F(-1), processing_index=state.mark_index
            ).after
            assert state.account.wallet_quote == 600
        members.append(ClearingMember(name, state))
        clocks.append(MultiCollateralClearingClock(name, policy, tape))
    return ClearingBatchPlan(
        "MULTI_CLOCK", tuple(members), clock_enabled=True, product_clocks=tuple(clocks)
    )


def advance(p, before, index):
    return apply_clearing_request(
        p, before, ClearingClockRequest(f"MARK{index}", before.head_digest, index)
    )


def pay(p, before, key, kind, limit, *, asset=None):
    return apply_clearing_request(
        p,
        before,
        ClearingRequest(
            key, before.head_digest, "A", "FUND", kind, asset=asset, limit=limit
        ),
    )


def test_credit_interest_and_in_kind_repayment_continue_across_clock():
    p = credit_plan()
    first = advance(p, p.initial_snapshot(), 2)
    assert first.receipt.mark_delta_quote == -500
    assert first.receipt.interest_delta_quote == -600
    assert first.receipt.execution_delta_quote == 0
    assert first.after.total_equity_quote == -2900
    paid = pay(p, first.after, "PAY", "credit_payment", F(1), asset="AAA")
    assert (
        paid.receipt.interest_paid_units == 1 and paid.receipt.principal_paid_units == 0
    )
    second = advance(p, paid.after, 3)
    assert second.receipt.mark_delta_quote == 300
    assert second.receipt.interest_delta_quote == -1100
    assert second.after.total_equity_quote == -3700
    last = pay(p, second.after, "PAY2", "credit_payment", F(100), asset="AAA")
    assert last.receipt.paid_units == 2
    assert last.receipt.interest_paid_units == 1
    assert last.receipt.principal_paid_units == 1
    assert last.after.member("A").credit.account.balance("AAA").debt == 4
    assert last.after.member("FUND").credit.account.balance("AAA").free == 0
    assert last.after.total_equity_quote == -3700
    next_ = advance(p, last.after, 4)
    assert next_.receipt.interest_delta_quote == -440
    assert next_.after.member("A").credit.account.balance("AAA").principal == 4
    assert next_.after.member("A").credit.account.balance("AAA").interest == F(2, 5)
    assert next_.after.total_equity_quote == -4140


def test_credit_clock_uses_shared_market_capacity_and_no_ordinary_borrow():
    from tests.simulation.test_credit_liquidation import _short
    from tests.simulation.test_credit_reservation import _open
    from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape
    from trade_rl.simulation.stateful.clearing_product_clock import CreditClearingClock

    a = _short()
    b = _open()
    b = replace(b, credit=b.credit.trade("AAA", F(-4), F(100), F(0), auto_borrow=True))
    s = _state(a)
    tape = CreditEventTape(
        (
            _event(s, index=0, timestamp_ns=DAY, available_at_ns=DAY),
            _event(s, index=1, rows=(_row("AAA", 250, capacity=F(2)), _row("BBB", 50))),
            _event(
                s,
                index=2,
                timestamp_ns=3 * DAY,
                available_at_ns=3 * DAY,
                rows=(_row("AAA", 250, capacity=F(0)), _row("BBB", 50)),
            ),
        )
    )
    p = ClearingBatchPlan(
        "CREDIT_CAP",
        (ClearingMember("A", a), ClearingMember("B", b)),
        clock_enabled=True,
        product_clocks=(
            CreditClearingClock("A", s.policy, tape),
            CreditClearingClock("B", s.policy, tape),
        ),
    )
    r = advance(p, p.initial_snapshot(), 1)
    assert r.after.member("A").credit.account.balance("AAA").debt == 3
    assert r.after.member("B").credit.account.balance("AAA").debt == 4
    assert r.receipt.remaining_capacity == (("AAA", F(0)), ("BBB", F(10)))
    assert r.receipt.mark_delta_quote == -1350
    assert r.receipt.interest_delta_quote == r.receipt.execution_delta_quote == 0
    assert r.after.total_equity_quote == 650


def test_multi_shared_liquidation_and_current_row_collateral_sales():
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingCollateralSaleRequest,
    )

    p = multi_plan()
    first = advance(p, p.initial_snapshot(), 1)
    assert first.receipt.funding_delta_quote == -F(16, 5)
    second = advance(p, first.after, 2)
    assert second.receipt.mark_delta_quote == -1160
    assert second.receipt.remaining_capacity == (("X", F(0)),)
    assert second.after.member("A").account.positions[0].quantity == 0
    assert second.after.member("B").account.positions[0].quantity == 16
    assert second.after.member("A").account.wallet_quote == -F(1908, 5)
    assert second.after.member("A").account.equity_quote == -F(408, 5)

    def sale(before, key, user, asset, units):
        return apply_clearing_request(
            p,
            before,
            ClearingCollateralSaleRequest(key, before.head_digest, user, asset, units),
        )

    with pytest.raises(ValueError, match="inventory"):
        pay(p, second.after, "EARLY", "flat_debt_payment", F(80))
    btc = sale(second.after, "BTC", "A", "BTC", F(2))
    assert btc.receipt.fee_quote == 1
    assert btc.after.member("A").account.wallet_quote == -F(1413, 5)
    with pytest.raises(ValueError, match="shared.*capacity"):
        sale(btc.after, "DOUBLE", "B", "BTC", F(1))
    eur = sale(btc.after, "EUR", "A", "EUR", F(200))
    assert eur.after.member("A").account.wallet_quote == -F(423, 5)
    paid = pay(p, eur.after, "PAY", "flat_debt_payment", F(80))
    assert paid.after.member("FUND").account.wallet_quote == 520
    assert paid.after.member("A").account.wallet_quote == -F(23, 5)
    third = advance(p, paid.after, 3)
    assert third.after.member("FUND").account.wallet_quote == 520
    assert third.after.member("A").account.net_external_clearing_quote == 80
    assert third.after.member("B").account.collateral.used_capacity_units == (0, 0)
    assert sale(third.after, "NEXTBTC", "B", "BTC", F(1)).receipt.quantity_units == -1
    done = pay(p, third.after, "PAY2", "flat_debt_payment", F(100))
    assert done.receipt.cash_to_user_quote == F(23, 5)
    assert done.after.member("A").cash_settled
    assert done.after.member("FUND").account.wallet_quote == F(2577, 5)


def test_product_clock_rejects_conflicting_market_rates_and_opening_sale_capacity():
    from trade_rl.simulation.product_accounts.collateral_conversion import (
        convert_collateral,
    )
    from trade_rl.simulation.product_accounts.collateral_tape import (
        MultiCollateralEventTape,
    )
    from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape

    plan = credit_plan()
    c = plan.product_clocks[-1]
    events = list(c.tape.events)
    events[1] = replace(events[1], next_annual_rates=(F(0), F(100), F(0)))
    other = replace(c, tape=CreditEventTape(tuple(events)))
    with pytest.raises(ValueError, match="shared credit"):
        replace(plan, product_clocks=(plan.product_clocks[0], other))
    with pytest.raises(ValueError, match="ordered native clock"):
        replace(plan, product_clocks=tuple(reversed(plan.product_clocks)))
    plan = multi_plan()
    c = plan.product_clocks[1]
    events = list(c.tape.events)
    obs = events[2].collateral
    events[2] = replace(
        events[2],
        collateral=replace(
            obs, prices=(replace(obs.prices[0], executable_units=F(3)), obs.prices[1])
        ),
    )
    other = replace(c, tape=MultiCollateralEventTape(tuple(events)))
    with pytest.raises(ValueError, match="shared collateral"):
        replace(
            plan,
            product_clocks=(plan.product_clocks[0], other, plan.product_clocks[-1]),
        )
    # Individually admissible opening conversions may still exceed shared
    # capacity. They must not be admitted as independent consumed capacities.
    a, b, fund = plan.members
    a = replace(
        a, state=convert_collateral(a.state, "BTC", F(-2), processing_index=0).after
    )
    b = replace(
        b, state=convert_collateral(b.state, "BTC", F(-1), processing_index=0).after
    )
    with pytest.raises(ValueError, match="shared collateral conversion capacity"):
        replace(plan, members=(a, b, fund))


def test_dynamic_credit_clock_keeps_observed_debt_cap_and_refuses_new_borrowing():
    from tests.simulation.test_credit_dynamic_borrowing import _dynamic, _terms
    from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape
    from trade_rl.simulation.stateful.clearing_product_clock import CreditClearingClock

    a = _dynamic()
    a = replace(a, credit=a.credit.trade("AAA", F(-5), F(100), F(0), auto_borrow=True))
    b = _dynamic()
    state = _state(a)
    events = (
        _event(
            state,
            index=0,
            timestamp_ns=DAY,
            available_at_ns=DAY,
            borrowing=_terms(0),
            rates=(F(0), F(365, 10), F(0)),
        ),
        _event(
            state,
            index=1,
            borrowing=_terms(
                1, caps=(0, 0, 0), buy=(False, False), sell=(False, False)
            ),
        ),
        _event(
            state,
            index=2,
            timestamp_ns=3 * DAY,
            available_at_ns=3 * DAY,
            borrowing=_terms(
                2, caps=(0, 0, 0), buy=(False, False), sell=(False, False)
            ),
        ),
    )
    tape = CreditEventTape(events)
    plan = ClearingBatchPlan(
        "DYNAMIC_CLOCK",
        (ClearingMember("A", a), ClearingMember("FUND", b)),
        clock_enabled=True,
        product_clocks=(
            CreditClearingClock("A", state.policy, tape),
            CreditClearingClock("FUND", state.policy, tape),
        ),
    )
    r = advance(plan, plan.initial_snapshot(), 1)
    debtor = r.after.member("A")
    assert debtor.credit.borrowing == events[1].borrowing
    assert debtor.credit.account.balance("AAA").principal == 5
    assert debtor.credit.account.balance("AAA").interest == F(1, 2)
    assert debtor.credit.borrow_headroom_units == (0, 0, 0)
    assert r.receipt.interest_delta_quote == -50
    assert r.receipt.execution_delta_quote == 0
    assert r.after.member("FUND").credit.account.liability_value_quote == 0


def test_product_clock_native_helpers_refuse_forged_observation_and_capacity():
    from trade_rl.simulation.stateful.clearing_product_clock import (
        advance_credit_clock,
        advance_multi_clock,
    )

    p = credit_plan()
    c = p.product_clocks[0]
    state = p.members[0].state
    event = c.at(state.mark_index + 1)
    caps = {row.asset: row.executable_quantity for row in event.rows}
    forged = replace(event, next_annual_rates=(F(0), F(123), F(0)))
    with pytest.raises(ValueError, match="pinned next row"):
        advance_credit_clock(c, state, forged, caps)
    with pytest.raises(ValueError, match="exceeds observed"):
        advance_credit_clock(c, state, event, caps | {"AAA": caps["AAA"] + 1})
    p = multi_plan()
    c = p.product_clocks[0]
    state = p.members[0].state
    event = c.at(1)
    caps = {r.symbol: r.executable_contracts for r in event.rows}
    forged = replace(event, rows=(replace(event.rows[0], funding_rate=F(123)),))
    with pytest.raises(ValueError, match="pinned next row"):
        advance_multi_clock(c, state, forged, caps)
    with pytest.raises(ValueError, match="exceeds observed"):
        advance_multi_clock(c, state, event, caps | {"X": caps["X"] + 1})
