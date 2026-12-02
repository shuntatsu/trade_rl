"""Causal credit event orchestration with independent exact ledger checks."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_credit_liquidation import _rule, _short
from tests.simulation.test_credit_reservation import _intent, _open, _reserve
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.orders.model import TimeInForce
from trade_rl.simulation.product_accounts.credit_event import (
    CreditEventPolicy,
    CreditEventState,
    CreditMarketEvent,
    CreditMarketRow,
    advance_credit_event,
    verify_credit_event,
)

DAY = 86_400_000_000_000


def _state(account=None, *, rates=(F(0), F(0), F(0))):
    account = _open() if account is None else account
    policy = CreditEventPolicy(
        (_rule(account, asset="AAA"), _rule(account, asset="BBB"))
    )
    return CreditEventState.open(
        account,
        policy=policy,
        expected_policy_digest=policy.digest,
        timestamp_ns=DAY,
        annual_rates=rates,
    )


def _row(asset, mark, *, capacity=F(10), fee=F(0), buy=None, sell=None):
    return CreditMarketRow(
        asset,
        F(mark),
        F(mark) if buy is None else buy,
        F(mark) if sell is None else sell,
        capacity,
        fee,
    )


def _event(s, *, rows=None, rates=(F(0), F(0), F(0)), **kw):
    return CreditMarketEvent(
        **(
            {
                "dataset_id": s.account.dataset_id,
                "policy_digest": s.policy.digest,
                "source_sha256": "d" * 64,
                "index": s.account.mark_index + 1,
                "timestamp_ns": s.timestamp_ns + DAY,
                "available_at_ns": s.timestamp_ns + DAY,
                "rows": (_row("AAA", 100), _row("BBB", 50)) if rows is None else rows,
                "next_annual_rates": rates,
            }
            | kw
        )
    )


def _advance(s, e):
    return advance_credit_event(s, e, expected_event_digest=e.digest)


def test_rate_for_elapsed_interval_is_previous_observation_and_principal():
    a = _reserve(_open(), -5, auto_borrow=True)
    s = _state(a, rates=(F(0), F(365, 10), F(0)))
    e = _event(s, rates=(F(0), F(365, 20), F(0)))
    r = _advance(s, e)
    # No principal existed during the elapsed interval: pending order is not a loan.
    assert r.interest_units == (0, 0, 0)
    assert r.after.account.credit.account.balance("AAA").principal == 5
    assert r.after.account.credit.account.balance("AAA").interest == 0
    assert r.after.account.credit.account.balance("USDT").free == 1500
    assert r.remaining_capacity == (5, 10)
    b = _advance(r.after, _event(r.after, rates=(F(0), F(999), F(0))))
    assert b.interest_units == (0, F(1, 4), 0)
    assert b.after.account.credit.account.balance("AAA").interest == F(1, 4)
    assert b.net_equity_delta_quote == -25
    assert b.elapsed_years == F(1, 365)
    assert a.credit.account.liability_value_quote == 0


def test_maintenance_preempts_ordinary_orders_and_uses_observed_capacity():
    a = _short()
    a = _reserve(a, 1, symbol_index=1, price=F(50))
    s = _state(a)
    e = _event(s, rows=(_row("AAA", 250, capacity=F(2)), _row("BBB", 50)))
    r = _advance(s, e)
    assert not r.fills
    assert r.liquidation is not None
    assert r.liquidation.side == "buy_to_cover"
    assert r.liquidation.filled_quantity == 2
    assert r.liquidation.cancelled_order_ids == (
        a.order_book.active_orders[0].order_id,
    )
    assert r.after.account.credit.account.balance("AAA").debt == 3
    assert r.after.account.credit.account.equity_quote == 250
    assert r.remaining_capacity == (0, 10)
    assert r.liquidation.status == "still_breached"
    assert not r.after.account.reservations


def test_select_executable_cover_then_collateral_sale_when_cash_unavailable():
    from trade_rl.simulation.product_accounts.credit import CreditBalance

    a = _open()
    ledger = replace(
        a.credit.account,
        balances=(
            CreditBalance("USDT", F(0), F(600), F(0), F(1)),
            CreditBalance("AAA", F(20), F(0), F(0), F(100)),
            CreditBalance("BBB", F(0), F(16), F(0), F(50)),
        ),
    )
    s = _state(replace(a, credit=replace(a.credit, account=ledger)))
    r = _advance(
        s,
        _event(s, rows=(_row("AAA", 100, capacity=F(20), sell=F(80)), _row("BBB", 50))),
    )
    assert r.liquidation is not None
    assert r.liquidation.side == "sell_collateral"
    assert r.liquidation.filled_quantity == -6
    assert r.liquidation.status == "restored"
    assert r.after.account.credit.account.balance("USDT").debt == 120
    assert r.after.account.credit.account.balance("BBB").debt == 16
    assert r.net_equity_delta_quote == -120
    assert r.remaining_capacity == (14, 10)


def test_interest_can_trigger_liquidation_and_no_capacity_is_not_a_fill():
    s = _state(_short(), rates=(F(0), F(365), F(0)))
    e = _event(
        s, rows=(_row("AAA", 150, capacity=F(0)), _row("BBB", 50, capacity=F(0)))
    )
    r = _advance(s, e)
    assert r.interest_units == (0, 5, 0)
    assert r.liquidation is not None and r.liquidation.filled_quantity == 0
    assert r.liquidation.status == "still_breached"
    assert r.after.account.credit.account.balance("AAA").debt == 10
    assert r.after.account.credit.account.equity_quote == 0
    assert r.net_equity_delta_quote == -1000


def test_capacity_fills_use_roster_order_and_preserve_ioc_remainder():
    a = _open()
    a = _reserve(a, 4, symbol_index=1, price=F(50), tif=TimeInForce.IOC)
    a = _reserve(a, 5, fee=F(1, 100), tag="other")
    s = _state(a)
    e = _event(
        s,
        rows=(
            _row("AAA", 100, capacity=F(2), fee=F(1, 100)),
            _row("BBB", 50, capacity=F(1)),
        ),
    )
    r = _advance(s, e)
    assert tuple(f.order_id for f in r.fills) == tuple(
        o.order_id for o in reversed(a.order_book.active_orders)
    )
    assert tuple(f.filled_quantity for f in r.fills) == (2, 1)
    assert r.after.account.credit.account.balance("USDT").free == 748
    assert r.after.account.credit.account.equity_quote == 998
    assert r.remaining_capacity == (0, 0)
    assert r.after.account.order_book.active_orders[0].remaining_quantity == 3
    assert (
        r.after.account.order_book.terminal_orders[-1].terminal_reason
        == "ioc_remainder"
    )


@pytest.mark.parametrize(
    "bad", ["dataset", "policy", "index", "time", "late", "roster", "rates", "pin"]
)
def test_bad_event_is_atomic_and_refused(bad):
    s = _state(_reserve(_open(), 2))
    before = s.digest
    e = _event(s)
    with pytest.raises(ValueError):
        if bad == "pin":
            advance_credit_event(s, e, expected_event_digest="f" * 64)
        else:
            kw = {
                "dataset": {"dataset_id": "f" * 64},
                "policy": {"policy_digest": "f" * 64},
                "index": {"index": 2},
                "time": {
                    "timestamp_ns": s.timestamp_ns,
                    "available_at_ns": s.timestamp_ns,
                },
                "late": {"available_at_ns": e.timestamp_ns + 1},
                "roster": {"rows": tuple(reversed(e.rows))},
                "rates": {"next_annual_rates": (F(0),)},
            }[bad]
            _advance(s, replace(e, **kw))
    assert s.digest == before


def test_checkpoint_and_receipt_replay_and_duplicate_rejection():
    s = _state(_reserve(_open(), 2))
    e = _event(s)
    assert CreditMarketEvent.from_payload(e.payload(), expected_digest=e.digest) == e
    assert (
        CreditEventPolicy.from_payload(
            s.policy.payload(), expected_digest=s.policy.digest
        )
        == s.policy
    )
    r = _advance(s, e)
    assert (
        CreditEventState.from_payload(
            r.after.payload(),
            expected_digest=r.after.digest,
            policy=s.policy,
            expected_policy_digest=s.policy.digest,
        )
        == r.after
    )
    assert (
        verify_credit_event(
            s, e, r.payload(), expected_event_digest=e.digest, expected_digest=r.digest
        )
        == r
    )
    bad = r.payload() | {"interest_units": ["0", "1", "0"]}
    with pytest.raises(ValueError):
        verify_credit_event(
            s,
            e,
            bad,
            expected_event_digest=e.digest,
            expected_digest=content_digest(bad),
        )
    with pytest.raises(ValueError):
        _advance(r.after, e)


def test_reserve_binds_lot_and_current_mark_before_next_event():
    s = _state()
    before = s.digest
    with pytest.raises(ValueError, match="lot"):
        s.reserve(
            _intent(s.account, F(1, 2)), price_bound=F(100), fee_rate_ceiling=F(0)
        )
    s2 = s.reserve(_intent(s.account, 2), price_bound=F(100), fee_rate_ceiling=F(0))
    assert s2.account.credit == s.account.credit
    assert s.digest == before
    assert (
        _advance(s2, _event(s2)).after.account.credit.account.balance("AAA").free == 2
    )


@pytest.mark.parametrize("delta_ns", [1, DAY // 3, DAY, 7 * DAY])
@pytest.mark.parametrize("previous_rate", [F(0), F(1, 10), F(365, 10)])
def test_irregular_clock_interest_is_exact_and_independent_of_next_rate(
    delta_ns, previous_rate
):
    a = _open()
    a = replace(a, credit=a.credit.borrow("USDT", F(200)))
    s = _state(a, rates=(previous_rate, F(0), F(0)))
    e = _event(
        s,
        timestamp_ns=s.timestamp_ns + delta_ns,
        available_at_ns=s.timestamp_ns + delta_ns,
        rates=(F(123), F(456), F(789)),
    )
    r = _advance(s, e)
    expected = 200 * previous_rate * F(delta_ns, 365 * DAY)
    assert r.interest_units == (expected, 0, 0)
    assert r.net_equity_delta_quote == -expected
    assert r.after.account.credit.account.balance("USDT").principal == 200
    assert r.after.annual_rates == e.next_annual_rates
    assert r.after.timestamp_ns == e.timestamp_ns


@pytest.mark.parametrize(
    "capacity_a, capacity_b, expected_asset",
    [
        (F(2), F(2), "AAA"),
        (F(0), F(2), "BBB"),
        (F(1, 2), F(2), "BBB"),
    ],
)
def test_cover_priority_tie_is_stable_and_skips_unexecutable_debt(
    capacity_a, capacity_b, expected_asset
):
    from trade_rl.simulation.product_accounts.credit import CreditBalance

    a = _open()
    ledger = replace(
        a.credit.account,
        balances=(
            CreditBalance("USDT", F(1500), F(0), F(0), F(1)),
            CreditBalance("AAA", F(0), F(5), F(0), F(100)),
            CreditBalance("BBB", F(0), F(10), F(0), F(50)),
        ),
    )
    s = _state(replace(a, credit=replace(a.credit, account=ledger)))
    r = _advance(
        s,
        _event(
            s,
            rows=(
                _row("AAA", 150, capacity=capacity_a),
                _row("BBB", 75, capacity=capacity_b),
            ),
        ),
    )
    assert r.liquidation is not None
    assert r.liquidation.side == "buy_to_cover"
    assert r.liquidation.filled_quantity == 2
    assert r.liquidation.fill_repayment_asset == expected_asset
    assert r.after.account.credit.account.equity_quote == 0


def test_sweep_only_repayment_without_executable_market_preserves_actual_units():
    a = _open()
    a = replace(a, credit=a.credit.borrow("USDT", F(500)).borrow("AAA", F(5)))
    s = _state(a, rates=(F(0), F(365), F(0)))
    r = _advance(
        s,
        _event(
            s, rows=(_row("AAA", 100, capacity=F(0)), _row("BBB", 50, capacity=F(0)))
        ),
    )
    assert r.liquidation is not None
    assert r.liquidation.swept_repayments == (("USDT", F(500)), ("AAA", F(5)))
    assert r.liquidation.filled_quantity == 0
    assert r.liquidation.status == "restored"
    assert r.after.account.credit.account.balance("AAA").principal == 5
    assert r.after.account.credit.account.balance("AAA").interest == 0
    assert r.after.account.credit.account.equity_quote == 500


def test_structural_search_overflow_aborts_entire_event():
    a = _open()
    # Valid native reservation, but the execution lot search is deliberately
    # bounded. An arithmetic/structural failure must not commit accrued rates.
    a = _reserve(a, 5)
    policy = CreditEventPolicy(
        (_rule(a, asset="AAA", lot=F(1, 1000)), _rule(a, asset="BBB"))
    )
    s = CreditEventState.open(
        a,
        policy=policy,
        expected_policy_digest=policy.digest,
        timestamp_ns=DAY,
        annual_rates=(F(1), F(2), F(3)),
    )
    before = s.digest
    with pytest.raises(ValueError, match="bound"):
        _advance(s, _event(s))
    assert s.digest == before


def test_policy_expiry_and_reordered_rule_roster_are_refused():
    a = _open()
    policy = CreditEventPolicy((_rule(a, asset="BBB"), _rule(a, asset="AAA")))
    with pytest.raises(ValueError, match="roster"):
        CreditEventState.open(
            a,
            policy=policy,
            expected_policy_digest=policy.digest,
            timestamp_ns=DAY,
            annual_rates=(F(0), F(0), F(0)),
        )
    policy = CreditEventPolicy(
        tuple(
            replace(_rule(a, asset=name), valid_until_index=1)
            for name in ("AAA", "BBB")
        )
    )
    s = CreditEventState.open(
        a,
        policy=policy,
        expected_policy_digest=policy.digest,
        timestamp_ns=DAY,
        annual_rates=(F(0), F(0), F(0)),
    )
    with pytest.raises(ValueError, match="validity"):
        _advance(s, _event(s))


def test_policy_cannot_mix_maintenance_thresholds_or_non_decimal_lots():
    a = _open()
    for rule in (
        _rule(a, asset="BBB", ratio=F(1, 3)),
        _rule(a, asset="BBB", lot=F(1, 3)),
    ):
        with pytest.raises(ValueError):
            CreditEventPolicy((_rule(a, asset="AAA"), rule))


def test_future_eligible_order_has_no_fill_or_capacity_consumption():
    a = _open()
    from trade_rl.simulation.orders.model import OrderIntent

    old = _intent(a, 2)
    p = old.canonical_payload()
    del p["order_id"]
    p["eligible_index"] = 2
    intent = OrderIntent.create(**p)
    s = _state(a).reserve(intent, price_bound=F(100), fee_rate_ceiling=F(0))
    r = _advance(s, _event(s))
    assert not r.fills and r.remaining_capacity == (10, 10)
    assert r.after.account.order_book.active_orders[0].remaining_quantity == 2
    b = _advance(r.after, _event(r.after))
    assert b.fills[0].filled_quantity == 2
    assert b.remaining_capacity == (8, 10)


def test_restored_partial_order_requires_original_native_lot_alignment():
    a = _reserve(_open(), F(5, 2))
    a = a.mark((F(100), F(50)), processing_index=1)
    a = a.fill(
        a.order_book.active_orders[0].order_id,
        quantity=F(1, 2),
        price=F(100),
        fee_quote=F(0),
        processing_index=1,
    )
    assert a.order_book.active_orders[0].remaining_quantity == 2
    # An arbitrary pre-existing lower-level account may have an aligned
    # remainder but must not be admitted as a native-lot event order.
    with pytest.raises(ValueError, match="lot"):
        _state(a)


def test_actual_fill_risk_uses_fee_adjusted_equity_and_replays_exactly():
    from trade_rl.simulation.product_accounts.credit_reservation import CreditFillLimits

    account = _reserve(_open(), 5, fee=F(1, 100), auto_borrow=True)
    s = _state(account)
    event = _event(s, rows=(_row("AAA", 100, fee=F(1, 100)), _row("BBB", 50)))
    limits = CreditFillLimits(F(1, 2), F(1, 2))
    ordinary = _advance(s, event)
    assert ordinary.fills[0].filled_quantity == 5
    actual = advance_credit_event(
        s, event, expected_event_digest=event.digest, fill_limits=limits
    )
    assert actual.fills[0].filled_quantity == 4
    assert actual.fills[0].fee_quote == 4
    assert actual.after.account.credit.account.equity_quote == 996
    assert actual.remaining_capacity == (6, 10)
    assert (
        verify_credit_event(
            s,
            event,
            actual.payload(),
            expected_event_digest=event.digest,
            expected_digest=actual.digest,
            fill_limits=limits,
        )
        == actual
    )
    for changed in (None, CreditFillLimits(F(1), F(1))):
        with pytest.raises(ValueError):
            verify_credit_event(
                s,
                event,
                actual.payload(),
                expected_event_digest=event.digest,
                expected_digest=actual.digest,
                fill_limits=changed,
            )
    assert ordinary.payload()["schema"] == "local_credit_event_receipt_v1"
    assert "fill_limits" not in ordinary.payload()


def test_actual_fill_risk_is_portfolio_wide_and_retains_capacity_on_refusal():
    from trade_rl.simulation.product_accounts.credit_reservation import CreditFillLimits

    a = _reserve(_open(), 5)
    a = _reserve(a, 5, symbol_index=1, price=F(50))
    s = _state(a)
    event = _event(s)
    r = advance_credit_event(
        s,
        event,
        expected_event_digest=event.digest,
        fill_limits=CreditFillLimits(F(1, 2), F(1, 2)),
    )
    assert [f.filled_quantity for f in r.fills] == [5, 0]
    assert r.fills[1].outcome == "unaffordable"
    assert r.remaining_capacity == (5, 10)
    assert r.after.account.credit.account.balance("BBB").free == 0
    assert r.after.account.credit.account.equity_quote == 1000


def test_actual_fill_risk_allows_reduction_not_reversal_at_zero_limit():
    from trade_rl.simulation.product_accounts.credit_reservation import CreditFillLimits

    a = _reserve(_short(), 6, auto_repay=True)
    s = _state(a)
    e = _event(s)
    r = advance_credit_event(
        s, e, expected_event_digest=e.digest, fill_limits=CreditFillLimits(F(0), F(0))
    )
    assert r.fills[0].filled_quantity == 5
    b = r.after.account.credit.account.balance("AAA")
    assert b.free == b.debt == 0
    assert r.after.account.credit.account.equity_quote == 1000
    assert r.remaining_capacity == (5, 10)
