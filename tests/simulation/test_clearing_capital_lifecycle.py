"""Finite pre-registered clearing capital lifecycle, exact independent oracles."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.evaluation.test_clearing_registry import _plan, _request
from tests.simulation.test_clearing_product_clock import credit_plan
from trade_rl.simulation.stateful.clearing_batch import (
    ClearingMember,
    apply_clearing_request,
)


def funded_plan():
    p = _plan()
    fund = p.members[-1].state
    reserve = replace(fund, account=replace(fund.account, initial_wallet_quote=F(250)))
    return replace(
        p,
        members=(*p.members, ClearingMember("RESERVE", reserve)),
        reserve_account_ids=("RESERVE",),
    )


def submit(p, before, request):
    return apply_clearing_request(p, before, request)


def transfer(p, before, key, units, asset="USDT", source="RESERVE", target="FUND"):
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingCapitalTransferRequest,
    )

    return submit(
        p,
        before,
        ClearingCapitalTransferRequest(
            key, before.head_digest, source, target, asset, units
        ),
    )


def membership(p, before, key, account, action):
    from trade_rl.simulation.stateful.clearing_batch import ClearingMembershipRequest

    return submit(
        p, before, ClearingMembershipRequest(key, before.head_digest, account, action)
    )


def test_finite_reserve_topup_and_permanent_retirement():
    p = funded_plan()
    before = p.initial_snapshot()
    assert before.lifecycle.reserve_ids == ("RESERVE",)
    assert before.total_equity_quote == -1060
    a = submit(p, before, _request(before.head_digest, "PAY", cap=F(600)))
    assert a.after.member("FUND").account.wallet_quote == 0
    assert a.after.member("A").account.wallet_quote == -405
    with pytest.raises(ValueError, match="active"):
        submit(p, a.after, replace(_request(a.digest, "DIRECT"), fund_id="RESERVE"))
    b = transfer(p, a.after, "TOPUP", F(200))
    assert b.after.member("RESERVE").account.wallet_quote == 50
    assert b.after.member("FUND").account.wallet_quote == 200
    assert b.after.member("FUND").account.initial_wallet_quote == 600
    assert b.after.member("FUND").account.realized_pnl_quote == 0
    assert b.after.member("FUND").account.net_external_clearing_quote == -400
    assert b.receipt.marked_value_quote == 200
    assert b.after.total_equity_quote == before.total_equity_quote
    with pytest.raises(ValueError, match="available"):
        transfer(p, b.after, "OVERDRAW", F(51))
    with pytest.raises(ValueError, match="empty"):
        membership(p, b.after, "TOOEARLY", "RESERVE", "retire")
    c = transfer(p, b.after, "DRAIN", F(50))
    retired = membership(p, c.after, "RETIRE", "RESERVE", "retire")
    assert retired.after.lifecycle.reserve_ids == ()
    assert retired.after.lifecycle.retired_ids == ("RESERVE",)
    assert retired.after.member("RESERVE").account.wallet_quote == 0
    with pytest.raises(ValueError, match="reserve"):
        membership(p, retired.after, "REVIVE", "RESERVE", "activate")
    with pytest.raises(ValueError, match="reserve"):
        transfer(p, retired.after, "REUSE", F(1))
    last = submit(p, retired.after, _request(retired.digest, "PAY2", cap=F(250)))
    assert last.after.member("A").account.wallet_quote == -155
    assert last.after.member("FUND").account.wallet_quote == 0
    assert last.after.lifecycle == retired.after.lifecycle
    assert last.after.total_equity_quote == before.total_equity_quote


def test_reserve_activation_does_not_add_new_capital_or_reset_claim():
    p = funded_plan()
    before = p.initial_snapshot()
    active = membership(p, before, "ACTIVATE", "RESERVE", "activate")
    assert active.after.members == before.members
    assert active.after.lifecycle.reserve_ids == ()
    assert active.after.total_equity_quote == before.total_equity_quote
    with pytest.raises(ValueError, match="reserve"):
        transfer(p, active.after, "TOPUP", F(1))
    payment = submit(
        p,
        active.after,
        replace(_request(active.digest, "PAY", cap=F(250)), fund_id="RESERVE"),
    )
    assert payment.after.member("RESERVE").account.wallet_quote == 0
    assert payment.after.member("A").account.wallet_quote == -755
    retired = membership(p, payment.after, "RETIRE", "RESERVE", "retire")
    assert retired.after.lifecycle.retired_ids == ("RESERVE",)
    with pytest.raises(ValueError, match="active"):
        submit(
            p,
            retired.after,
            replace(_request(retired.digest, "AGAIN"), fund_id="RESERVE"),
        )


def test_reserve_admission_rejects_same_owner_debt_wrong_asset_and_no_opt_in():
    p = funded_plan()
    fund, reserve = p.members[-2:]
    with pytest.raises(ValueError, match="reserve"):
        replace(p, reserve_account_ids=("A",))
    q = replace(
        p,
        members=(
            *p.members[:-2],
            replace(fund, owner_id="SAME"),
            replace(reserve, owner_id="SAME"),
        ),
    )
    with pytest.raises(ValueError, match="same owner"):
        transfer(q, q.initial_snapshot(), "SAME", F(1))
    with pytest.raises(ValueError, match="settlement"):
        transfer(p, p.initial_snapshot(), "ASSET", F(1), asset="AAA")
    with pytest.raises(ValueError, match="debt-free"):
        transfer(p, p.initial_snapshot(), "NOT_REPAYMENT", F(1), target="A")
    with pytest.raises(ValueError, match="invalid sign"):
        transfer(p, p.initial_snapshot(), "ZERO", F(0))
    with pytest.raises(ValueError, match="reserve"):
        transfer(p, p.initial_snapshot(), "ACTIVE", F(1), source="FUND", target="A")
    with pytest.raises(ValueError, match="lifecycle"):
        transfer(_plan(), _plan().initial_snapshot(), "DISABLED", F(1))


def credit_funded_plan():
    p = credit_plan()
    from tests.simulation.test_credit_reservation import _open

    # An independent synthetic starting wallet buys two AAA for 300 quote.
    start = _open()
    donor = replace(
        start, credit=start.credit.trade("AAA", F(2), F(150), F(0), auto_borrow=False)
    )
    donor = donor.mark((F(1000), F(50)), processing_index=1)
    assert donor.credit.account.balance("USDT").free == 700
    c = replace(p.product_clocks[-1], account_id="RESERVE")
    return replace(
        p,
        members=(*p.members, ClearingMember("RESERVE", donor)),
        product_clocks=(*p.product_clocks, c),
        reserve_account_ids=("RESERVE",),
    )


def test_credit_reserve_units_and_clock_continuity():
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingClockRequest,
        ClearingRequest,
    )

    p = credit_funded_plan()
    first = submit(p, p.initial_snapshot(), ClearingClockRequest("MARK2", p.digest, 2))
    assert first.after.lifecycle.reserve_ids == ("RESERVE",)
    with pytest.raises(ValueError, match="debt-free"):
        transfer(p, first.after, "NOT_REPAYMENT", F(1), asset="AAA", target="A")
    a = transfer(p, first.after, "TOPUP", F(2), asset="AAA")
    assert a.after.member("RESERVE").credit.account.balance("AAA").free == 0
    assert a.after.member("FUND").credit.account.balance("AAA").free == 5
    assert a.receipt.marked_value_quote == 2400
    assert a.after.total_equity_quote == first.after.total_equity_quote
    assert a.after.member("FUND").credit.account.liability_value_quote == 0
    b = submit(
        p,
        a.after,
        ClearingRequest(
            "PAY", a.digest, "A", "FUND", "credit_payment", asset="AAA", limit=F(3)
        ),
    )
    assert b.after.member("A").credit.account.balance("AAA").principal == 3
    assert b.after.member("A").credit.account.balance("AAA").interest == 0
    c = submit(p, b.after, ClearingClockRequest("MARK3", b.digest, 3))
    assert c.receipt.interest_delta_quote == -660
    assert c.after.member("FUND").credit.account.balance("AAA").free == 2
    assert c.after.lifecycle.reserve_ids == ("RESERVE",)
    d = transfer(p, c.after, "CASH", F(700), asset="USDT")
    retired = membership(p, d.after, "RETIRE", "RESERVE", "retire")
    assert retired.after.lifecycle.retired_ids == ("RESERVE",)
    assert retired.after.member("RESERVE").credit.account.equity_quote == 0
    final = submit(p, retired.after, ClearingClockRequest("MARK4", retired.digest, 4))
    assert final.after.lifecycle == retired.after.lifecycle
    assert final.after.member("RESERVE").credit.account.equity_quote == 0
    assert final.receipt.interest_delta_quote == -330


def test_hyperliquid_reserve_replenishes_healthy_vault_after_position_transfer():
    from tests.simulation.test_clearing_clock import _plan as clock_plan
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingClockRequest,
        ClearingRequest,
    )

    p = clock_plan()
    fund = p.members[-1].state
    reserve = replace(fund, account=replace(fund.account, initial_wallet_quote=F(300)))
    p = replace(
        p,
        members=(*p.members, ClearingMember("RESERVE", reserve)),
        reserve_account_ids=("RESERVE",),
    )
    first = submit(p, p.initial_snapshot(), ClearingClockRequest("MARK1", p.digest, 1))
    book = first.after.current_backstops[0].book
    vault = submit(
        p,
        first.after,
        ClearingRequest(
            "BACKSTOP",
            first.digest,
            "B",
            "FUND",
            "scope_backstop",
            evidence_digest=book.digest,
        ),
    )
    assert vault.after.member("FUND").account.wallet_quote == F(7991, 10)
    replenished = transfer(p, vault.after, "CAPITAL", F(300), asset="USDC")
    assert replenished.after.member("FUND").account.wallet_quote == F(10991, 10)
    assert (
        replenished.after.member("FUND").account.positions
        == vault.after.member("FUND").account.positions
    )
    assert replenished.after.member("FUND").account.net_external_clearing_quote == F(
        991, 10
    )
    retired = membership(p, replenished.after, "RETIRE", "RESERVE", "retire")
    advanced = submit(
        p, retired.after, ClearingClockRequest("MARK2", retired.digest, 2)
    )
    assert advanced.after.lifecycle.retired_ids == ("RESERVE",)
    assert advanced.after.member("FUND").account.equity_quote == F(11491, 10)
    assert advanced.receipt.mark_delta_quote == 50
    assert advanced.after.member("RESERVE").account.wallet_quote == 0


def test_generic_multi_collateral_reserve_topup_keeps_inventory_and_clock():
    from tests.simulation.test_clearing_product_clock import multi_plan
    from trade_rl.simulation.product_accounts.collateral_conversion import (
        convert_collateral,
    )
    from trade_rl.simulation.product_accounts.collateral_tape import (
        MultiCollateralEventTape,
    )
    from trade_rl.simulation.stateful.clearing_batch import (
        ClearingClockRequest,
        ClearingCollateralSaleRequest,
    )
    from trade_rl.simulation.stateful.clearing_product_clock import (
        MultiCollateralClearingClock,
    )

    p = multi_plan()
    c = p.product_clocks[-1]
    policy = replace(c.policy, initial_quote=F(9901, 100))
    tape = MultiCollateralEventTape(
        tuple(replace(e, policy_digest=policy.digest) for e in c.tape.events)
    )
    reserve = policy.open_flat(
        tape.events[0],
        expected_policy_digest=policy.digest,
        expected_event_digest=tape.events[0].digest,
    )
    reserve = convert_collateral(reserve, "EUR", F(-1), processing_index=0).after
    assert reserve.account.wallet_quote == 100
    p = replace(
        p,
        members=(*p.members, ClearingMember("RESERVE", reserve)),
        product_clocks=(
            *p.product_clocks,
            MultiCollateralClearingClock("RESERVE", policy, tape),
        ),
        reserve_account_ids=("RESERVE",),
    )
    with pytest.raises(ValueError, match="active"):
        submit(
            p,
            p.initial_snapshot(),
            ClearingCollateralSaleRequest("SALE", p.digest, "RESERVE", "EUR", F(1)),
        )
    topup = transfer(p, p.initial_snapshot(), "TOPUP", F(100), asset="USDC")
    assert topup.after.member("FUND").account.wallet_quote == 700
    assert (
        topup.after.member("FUND").account.collateral
        == p.members[-2].state.account.collateral
    )
    retired = membership(p, topup.after, "RETIRE", "RESERVE", "retire")
    advanced = submit(
        p, retired.after, ClearingClockRequest("MARK1", retired.digest, 1)
    )
    assert advanced.after.member("FUND").account.wallet_quote == 700
    assert advanced.after.member("RESERVE").account.wallet_quote == 0
    assert advanced.receipt.funding_delta_quote == -F(16, 5)
    assert advanced.after.lifecycle.retired_ids == ("RESERVE",)
