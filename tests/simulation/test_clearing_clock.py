"""Exact multi-account observed clock and shared-capacity recovery oracles."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_hyperliquid_event import MS, _market, _row
from tests.simulation.test_hyperliquid_local_account import HOUR, _event, _state


def _plan(*, later_mark=F(850)):
    from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingBatchPlan,
        ClearingMember,
    )

    a = _state(wallet=F(200), quantity=F(1), leverage=5, timestamp=HOUR - MS)
    b = _state(
        wallet=F(100),
        quantity=F(1),
        leverage=5,
        timestamp=HOUR - MS,
        rules=a.hyperliquid_rules,
    )
    fund = _state(
        wallet=F(1000), leverage=5, timestamp=HOUR - MS, rules=a.hyperliquid_rules
    )
    # At the hour both longs gap to 700; only one BTC can be liquidated.
    # Funding uses oracle=900 and 0.001, i.e. .9 quote per original long.
    events = (
        _market(a, stamp=HOUR - MS, index=0, rows=(_row(mark=F(1000), fee=F(0)),)),
        _market(
            a,
            stamp=HOUR,
            index=1,
            rows=(_row(mark=F(700), capacity=F(1)),),
            funding=(_event(),),
        ),
        _market(a, stamp=HOUR + MS, index=2, rows=(_row(mark=F(750), capacity=F(0)),)),
        _market(
            a,
            stamp=HOUR + 2 * MS,
            index=3,
            rows=(_row(mark=later_mark, capacity=F(0)),),
        ),
    )
    tape = HyperliquidEventTape(events)
    return ClearingBatchPlan(
        "CLOCK",
        (ClearingMember("A", a), ClearingMember("B", b), ClearingMember("FUND", fund)),
        tapes=(tape,),
        clock_enabled=True,
    )


def _advance(plan, before, key, index):
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingClockRequest,
        apply_clearing_request,
    )

    return apply_clearing_request(
        plan, before, ClearingClockRequest(key, before.head_digest, index)
    )


def _pay(plan, before, key, user, limit):
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingRequest,
        apply_clearing_request,
    )

    return apply_clearing_request(
        plan,
        before,
        ClearingRequest(
            key, before.head_digest, user, "FUND", "flat_debt_payment", limit=limit
        ),
    )


def test_clock_shared_capacity_funding_and_later_vault_marks():
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingRequest,
        apply_clearing_request,
    )

    plan = _plan()
    first = _advance(plan, plan.initial_snapshot(), "HOUR", 1)
    a, b, fund = (first.after.member(k) for k in ("A", "B", "FUND"))
    assert a.account.positions[0].quantity == 0
    assert b.account.positions[0].quantity == 1
    assert a.account.wallet_quote == -F(508, 5)  # 200-300-.9-.7
    assert b.account.equity_quote == -F(2009, 10)
    assert fund.account.wallet_quote == 1000
    assert a.account.funding_pnl_quote == b.account.funding_pnl_quote == -F(9, 10)
    assert first.receipt.remaining_capacity == (("BTC", F(0)),)
    assert first.receipt.mark_delta_quote == -600
    assert first.receipt.funding_delta_quote == -F(9, 5)
    assert first.receipt.execution_delta_quote == -F(7, 10)
    assert first.after.total_equity_quote == F(1395, 2)
    assert len(first.after.current_backstops) == 1
    evidence = first.after.current_backstops[0]
    assert evidence.book.after == b
    # Spend some capital on A, then transfer B's remaining position into the vault.
    payment = _pay(plan, first.after, "PAY", "A", F(80))
    request = ClearingRequest(
        "BACKSTOP",
        payment.digest,
        "B",
        "FUND",
        "scope_backstop",
        evidence_digest=evidence.book.digest,
    )
    vault = apply_clearing_request(plan, payment.after, request)
    assert vault.after.member("A").account.wallet_quote == -F(108, 5)
    assert vault.after.member("B").account.wallet_quote == 0
    assert vault.after.member("FUND").account.wallet_quote == F(7191, 10)
    assert vault.after.member("FUND").account.positions[0].quantity == 1
    assert vault.after.total_equity_quote == first.after.total_equity_quote
    next_ = _advance(plan, vault.after, "NEXT", 2)
    assert next_.after.member("FUND").account.equity_quote == F(7691, 10)
    assert next_.after.member("FUND").account.net_external_clearing_quote == -F(
        2809, 10
    )
    assert next_.receipt.mark_delta_quote == 50
    assert next_.receipt.funding_delta_quote == 0
    assert next_.after.current_backstops == ()
    assert next_.after.total_equity_quote - vault.after.total_equity_quote == 50
    # Cannot use the prior hourly book receipt or reset the fund's consumed cash.
    with pytest.raises(ValueError, match="evidence"):
        apply_clearing_request(
            plan,
            next_.after,
            replace(request, operation_id="OLD", expected_head_digest=next_.digest),
        )
    with pytest.raises(ValueError, match="flat"):
        _pay(plan, next_.after, "PAYMORE", "A", F(100))
    last = _advance(plan, next_.after, "LAST", 3)
    assert last.after.member("FUND").account.equity_quote == F(8691, 10)
    with pytest.raises(ValueError, match="end"):
        _advance(plan, last.after, "END", 4)


def test_clock_rejects_wrong_index_and_genesis_marks_and_fixed_mode():
    from tests.evaluation.test_clearing_registry import _plan as fixed
    from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingClockRequest,
        apply_clearing_request,
    )

    p = _plan()
    before = p.initial_snapshot()
    for index in (0, 2):
        with pytest.raises(ValueError, match="next"):
            _advance(p, before, "BAD", index)
    with pytest.raises(ValueError, match="stale"):
        apply_clearing_request(p, before, ClearingClockRequest("OLD", "a" * 64, 1))
    f = fixed()
    with pytest.raises(ValueError, match="clock"):
        _advance(f, f.initial_snapshot(), "DISABLED", 2)
    events = list(p.tapes[0].events)
    events[0] = replace(events[0], rows=(_row(mark=F(1001)),))
    with pytest.raises(ValueError, match="opening"):
        replace(p, tapes=(HyperliquidEventTape(tuple(events)),))


def test_future_perturbation_cannot_change_current_financial_results():
    a, b = _plan(), _plan(later_mark=F(5000))
    x, y = (_advance(p, p.initial_snapshot(), "FIRST", 1) for p in (a, b))
    assert x.after.members == y.after.members
    assert x.receipt == y.receipt
    assert x.digest != y.digest


def _scope_plan(*, conflicting_capacity=False, conflicting_rules=False):
    from tests.simulation.test_hyperliquid_local_account import _local_rules
    from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
    from trade_rl.simulation.product_accounts.futures import (
        FuturesAccount,
        LinearContract,
    )
    from trade_rl.simulation.product_accounts.reservation import FuturesMarginAccount
    from trade_rl.simulation.stateful.clearing_batch import ClearingMember

    plan = _plan()
    a = plan.members[0].state
    isolated = replace(a, account=replace(a.account, collateral_scope="isolated"))
    rules = _local_rules(symbols=("BTC", "ETH"))
    if conflicting_rules:
        rules = replace(rules, network="testnet")
    contracts = tuple(
        LinearContract(r.name, F(1), F(5), F(5), F(1, 2 * r.tiers[0].max_leverage))
        for r in rules.assets
    )
    account = FuturesAccount.open(
        "USDC", F(100), contracts, (F(1000), F(100)), collateral_scope="cross"
    )
    account = account.fill("BTC", F(1), F(1000), F(0))
    b = FuturesMarginAccount.open(
        account,
        dataset_id=a.dataset_id,
        mark_time_ns=a.mark_time_ns,
        hyperliquid_rules=rules,
    )
    events = []
    for event in plan.tapes[0].events:
        rows = event.rows
        if conflicting_capacity and event.index == 1:
            rows = (replace(rows[0], executable_quantity=F(2)),)
        funding = event.funding
        if funding:
            funding = (
                *funding,
                _event(
                    symbol="ETH", stamp=event.timestamp_ns, rate=F(0), oracle=F(100)
                ),
            )
        events.append(
            replace(
                event,
                rules_digest=rules.digest,
                rows=(*rows, _row(symbol="ETH", mark=F(100), capacity=F(2))),
                funding=funding,
            )
        )
    return replace(
        plan,
        members=(
            ClearingMember("A", isolated, owner_id="OWNER_A"),
            ClearingMember("B", b, owner_id="OWNER_B"),
            plan.members[2],
        ),
        tapes=(plan.tapes[0], HyperliquidEventTape(tuple(events))),
    )


def test_clock_shared_capacity_across_different_native_scope_rosters():
    plan = _scope_plan()
    result = _advance(plan, plan.initial_snapshot(), "HOUR", 1)
    assert result.after.member("A").account.positions[0].quantity == 0
    assert tuple(p.quantity for p in result.after.member("B").account.positions) == (
        F(1),
        F(0),
    )
    assert result.receipt.remaining_capacity == (("BTC", F(0)), ("ETH", F(2)))
    assert result.after.total_equity_quote == F(1395, 2)
    assert result.after.entry("A").economic_owner_id == "OWNER_A"
    assert result.after.entry("B").economic_owner_id == "OWNER_B"
    with pytest.raises(ValueError, match="shared market observation"):
        _scope_plan(conflicting_capacity=True)
    with pytest.raises(ValueError, match="shared venue rules"):
        _scope_plan(conflicting_rules=True)


def test_clock_acquired_vault_position_funds_at_later_hour_once():
    from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingRequest,
        apply_clearing_request,
    )

    plan = _plan()
    last = plan.tapes[0].events[-1]
    second_hour = replace(
        last,
        index=4,
        timestamp_ns=2 * HOUR,
        available_at_ns=2 * HOUR,
        funding=(_event(stamp=2 * HOUR, oracle=F(800), rate=F(1, 500)),),
    )
    plan = replace(
        plan, tapes=(HyperliquidEventTape((*plan.tapes[0].events, second_hour)),)
    )
    a = _advance(plan, plan.initial_snapshot(), "HOUR", 1)
    pay = _pay(plan, a.after, "PAY", "A", F(80))
    book = pay.after.current_backstops[0].book
    request = ClearingRequest(
        "BACKSTOP",
        pay.digest,
        "B",
        "FUND",
        "scope_backstop",
        evidence_digest=book.digest,
    )
    vault = apply_clearing_request(plan, pay.after, request)
    assert vault.after.current_backstops == ()
    for i in (2, 3, 4):
        vault = _advance(plan, vault.after, f"MARK{i}", i)
    assert vault.receipt.funding_delta_quote == -F(8, 5)
    assert vault.receipt.mark_delta_quote == 0
    assert vault.after.member("FUND").account.wallet_quote == F(1435, 2)
    assert vault.after.member("FUND").account.equity_quote == F(1735, 2)
    assert vault.after.member("FUND").account.funding_pnl_quote == -F(8, 5)
    assert vault.after.member("A").account.funding_pnl_quote == -F(9, 10)
    assert vault.after.member("B").account.funding_pnl_quote == -F(9, 10)
    with pytest.raises(ValueError, match="next"):
        _advance(plan, vault.after, "DUPLICATE", 4)


def test_clock_adl_uses_previous_observed_mark_and_carries_positions():
    from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingRequest,
        apply_clearing_request,
    )

    plan = _plan()
    fund = plan.members[-1]
    fund = replace(
        fund,
        state=replace(
            fund.state, account=fund.state.account.fill("BTC", F(-1), F(1000), F(0))
        ),
    )
    events = list(plan.tapes[0].events)
    events[1] = replace(
        events[1], rows=(replace(events[1].rows[0], executable_quantity=F(0)),)
    )
    plan = replace(
        plan,
        members=(*plan.members[:-1], fund),
        tapes=(HyperliquidEventTape(tuple(events)),),
    )
    first = _advance(plan, plan.initial_snapshot(), "HOUR", 1)
    request = ClearingRequest(
        "ADL",
        first.digest,
        "A",
        "FUND",
        "bilateral_adl",
        asset="BTC",
        limit=F(1, 10),
        evidence_digest=plan.tapes[0].digest,
    )
    result = apply_clearing_request(plan, first.after, request)
    assert result.after.member("A").account.equity_quote == -F(709, 10)
    assert result.after.member("FUND").account.equity_quote == F(12709, 10)
    assert result.after.member("B") == first.after.member("B")
    assert result.after.total_equity_quote == first.after.total_equity_quote
    assert len(result.after.current_backstops) == 1
    assert result.after.current_backstops[0].book.after == result.after.member("B")
    next_ = _advance(plan, result.after, "NEXT", 2)
    assert next_.after.member("A").account.positions[0].quantity == F(9, 10)
    assert next_.after.member("FUND").account.positions[0].quantity == -F(9, 10)
    assert next_.receipt.mark_delta_quote == 50
    assert next_.receipt.funding_delta_quote == 0


@pytest.mark.parametrize(
    "side,mark,execution", [(1, F(700), F(690)), (-1, F(1300), F(1310))]
)
def test_clock_partial_liquidation_execution_slippage_is_not_mark_or_funding(
    side, mark, execution
):
    from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingBatchPlan,
        ClearingMember,
    )

    a = _state(wallet=F(200), quantity=F(side), leverage=5, timestamp=HOUR - MS)
    b = _state(
        wallet=F(1000), leverage=5, timestamp=HOUR - MS, rules=a.hyperliquid_rules
    )
    row = _row(
        mark=mark,
        buy=execution if side < 0 else mark,
        sell=execution if side > 0 else mark,
        capacity=F(1, 2),
    )
    tape = HyperliquidEventTape(
        (
            _market(a, stamp=HOUR - MS, index=0, rows=(_row(),)),
            _market(a, stamp=HOUR, index=1, rows=(row,), funding=(_event(),)),
            _market(
                a, stamp=HOUR + MS, index=2, rows=(_row(mark=mark, capacity=F(0)),)
            ),
        )
    )
    plan = ClearingBatchPlan(
        "SLIPPAGE",
        (ClearingMember("A", a), ClearingMember("FUND", b)),
        tapes=(tape,),
        clock_enabled=True,
    )
    result = _advance(plan, plan.initial_snapshot(), "FIRST", 1)
    expected_fee = execution / F(2000)
    expected_funding = -side * F(9, 10)
    expected_execution = -F(5) - expected_fee
    assert result.receipt.mark_delta_quote == -300
    assert result.receipt.funding_delta_quote == expected_funding
    assert result.receipt.execution_delta_quote == expected_execution
    assert (
        result.after.total_equity_quote
        == F(900) + expected_funding + expected_execution
    )
    assert result.after.member("A").account.positions[0].quantity == side * F(1, 2)
    assert result.after.member("A").account.fees_quote == expected_fee
    assert result.after.member("A").account.net_external_clearing_quote == 0
    assert result.receipt.remaining_capacity == (("BTC", F(0)),)
