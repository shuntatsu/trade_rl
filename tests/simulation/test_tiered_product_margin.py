"""Exact progressive product reservation and concave liquidation oracles."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_futures_liquidation import _policy, _run
from tests.simulation.test_product_accounts import _account, _intent
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.margin import (
    FixedMarginSchedule,
    MarginBracket,
    SymbolMarginBrackets,
)
from trade_rl.simulation.product_accounts.futures import FuturesAccount, LinearContract
from trade_rl.simulation.product_accounts.reservation import FuturesMarginAccount


def _schedule(account, *, rows=None, **changes):
    if rows is None:
        rows = tuple(
            SymbolMarginBrackets(
                p.contract.symbol,
                (MarginBracket(1000, 0.5, 0.125), MarginBracket(None, 0.75, 0.25)),
                (MarginBracket(1000, 0.5, 0.125), MarginBracket(None, 1.0, 0.25)),
            )
            for p in account.positions
        )
    return FixedMarginSchedule(
        **(
            {
                "dataset_id": "d" * 64,
                "quote_currency": "USDT",
                "source_sha256": "a" * 64,
                "known_at_ns": 10,
                "effective_from_ns": 10,
                "valid_until_ns": 1000,
                "symbols": rows,
            }
            | changes
        )
    )


def _open(account, schedule=None, **changes):
    return FuturesMarginAccount.open(
        account,
        **(
            {
                "dataset_id": "d" * 64,
                "mark_index": 0,
                "margin_schedule": _schedule(account) if schedule is None else schedule,
                "mark_time_ns": 10,
            }
            | changes
        ),
    )


def _mark(state, marks, index=1, timestamp=20):
    return state.mark(marks, processing_index=index, mark_time_ns=timestamp)


def test_tiered_reservation_charges_occupied_bracket_marginal_rate():
    a = _account().fill("AAA", F(4), F(100), F(0))
    s = _open(a)
    # Existing marked 800 uses 400; at ceiling, held 880 and order 440 cross 1000.
    order = _intent(s, 2)
    b = s.reserve(order, price_ceiling=F(110), fee_rate_ceiling=F(1, 100))
    assert b.margin.position_initial_quote == 400
    assert b.margin.reserved_initial_quote == 60 + 320 * F(3, 4)
    assert b.margin.reserved_fee_quote == F(22, 5)
    assert b.margin.available_quote == F(1478, 5)
    c = _mark(b, (F(100), F(200))).fill(
        order.order_id, quantity=1.0, price=F(100), fee_quote=F(2), processing_index=1
    )
    assert c.account.positions[0].quantity == 5
    assert c.margin.position_initial_quote == 500
    assert c.margin.reserved_initial_quote == 165
    assert c.margin.reserved_fee_quote == F(11, 5)
    assert c.account.wallet_quote == 998


def test_tiered_reservation_denies_expansion_that_standalone_tier_would_admit():
    a = FuturesAccount.open(
        "USDT", F(610), (_account().positions[0].contract,), (F(100),)
    ).fill("AAA", F(4), F(100), F(0))
    s = _open(a)
    # Standalone 400 notional costs 200, but incremental cost is 250.
    before = s.digest
    with pytest.raises(ValueError, match="insufficient initial margin"):
        s.reserve(_intent(s, 2), price_ceiling=F(100), fee_rate_ceiling=F(0))
    assert s.digest == before


def test_opposite_side_reservation_does_not_spend_unfilled_close_margin():
    a = _account().fill("AAA", F(4), F(100), F(0))
    s = _open(a)
    with pytest.raises(ValueError, match="insufficient initial margin"):
        s.reserve(_intent(s, -6), price_ceiling=F(100), fee_rate_ceiling=F(0))
    r = s.reserve(
        _intent(s, -4, reduce_only=True),
        price_ceiling=F(100),
        fee_rate_ceiling=F(1, 100),
    )
    assert r.margin.position_initial_quote == 400
    assert r.margin.reserved_initial_quote == 0 and r.margin.reserved_fee_quote == 8


def test_tiered_checkpoint_requires_same_explicit_schedule_and_native_clock():
    s = _open(_account())
    old = FuturesMarginAccount.open(_account(), dataset_id="d" * 64)
    assert (
        s.policy_digest != old.policy_digest
        and s.payload()["schema"] != old.payload()["schema"]
    )
    assert (
        FuturesMarginAccount.from_payload(old.payload(), expected_digest=old.digest)
        == old
    )
    changed = replace(s.margin_schedule, source_sha256="b" * 64)
    tampered = s.payload() | {"margin_schedule": changed.payload()}
    with pytest.raises(ValueError, match="schedule"):
        FuturesMarginAccount.from_payload(
            tampered, expected_digest=content_digest(tampered)
        )
    restored = FuturesMarginAccount.from_payload(s.payload(), expected_digest=s.digest)
    assert restored == s
    b = _mark(restored, (F(100), F(200)))
    assert b.policy_digest == s.policy_digest and b.mark_time_ns == 20
    with pytest.raises(ValueError, match="time|timestamp|nanoseconds"):
        b.mark((F(100), F(200)), processing_index=2)
    with pytest.raises(ValueError, match="time|timestamp|nanoseconds"):
        _mark(b, (F(100), F(200)), index=2, timestamp=20)
    with pytest.raises(ValueError, match="schedule"):
        _mark(b, (F(100), F(200)), index=2, timestamp=1000)


@pytest.mark.parametrize(
    "changes",
    [
        {"known_at_ns": 11},
        {"effective_from_ns": 11},
        {"valid_until_ns": 10},
        {"dataset_id": "b" * 64},
        {"quote_currency": "USD"},
    ],
)
def test_product_rejects_wrong_or_future_schedule(changes):
    a = _account()
    with pytest.raises(ValueError, match="margin schedule"):
        _open(a, _schedule(a, **changes))


def _liquidation_state(side, wallet):
    a = FuturesAccount.open(
        "USDT", wallet, (LinearContract("AAA", F(1), F(2), F(2), F(1, 16)),), (F(100),)
    ).fill("AAA", F(side * 10), F(100), F(0))
    tiers = (MarginBracket(500, 0.5, 0.0625), MarginBracket(None, 0.75, 0.25))
    return _open(
        a,
        _schedule(a, rows=(SymbolMarginBrackets("AAA", tiers, tiers),)),
        mark_index=1,
        mark_time_ns=20,
    )


@pytest.mark.parametrize("side", [-1, 1])
def test_interior_cure_exists_even_though_full_close_is_insolvent(side):
    s = _liquidation_state(side, F(110))
    result = _run(s, _policy(liquidation_fee_rate=F(3, 20)))
    # Start surplus 110-156.25 = -46.25; first five lots improve it by 10.
    # Closing more than five reduces equity faster than maintenance falls.
    assert result.closed_quantity == -side * 5
    assert result.after.account.positions[0].quantity == side * 5
    assert result.after.account.equity_quote == 35
    assert result.after.margin.maintenance_quote == F(125, 4)
    assert result.status == "restored"
    assert s.account.equity_quote - 10 * 15 == -40


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("fee", [F(0), F(1, 20), F(3, 20), F(1, 4)])
@pytest.mark.parametrize("cap", [0, 2, 5, 7, 10])
def test_tiered_liquidation_matches_exhaustive_independent_oracle(side, fee, cap):
    s = _liquidation_state(side, F(110))
    price = F(100 - side)
    result = _run(
        s,
        _policy(liquidation_fee_rate=fee),
        execution_price=price,
        max_executable_quantity=F(cap),
    )
    possible = []
    for k in range(1, cap + 1):
        n = F(100 * (10 - k))
        maintenance = min(n, F(500)) / 16 + max(n - 500, F(0)) / 4
        equity = F(110) - k - k * price * fee
        if equity > maintenance:
            possible.append(k)
    expected = min(possible) if possible else cap
    assert result.closed_quantity == -side * expected
    assert result.after.account.equity_quote == 110 - expected - expected * price * fee
    n = F(100 * (10 - expected))
    assert (
        result.after.margin.maintenance_quote
        == min(n, F(500)) / 16 + max(n - 500, F(0)) / 4
    )


def test_repriced_pending_order_cannot_fill_above_tiered_headroom():
    a = FuturesAccount.open(
        "USDT", F(1000), (_account().positions[0].contract,), (F(100),)
    )
    s = _open(a)
    order = _intent(s, 8)
    reserved = s.reserve(order, price_ceiling=F(100), fee_rate_ceiling=F(0))
    assert reserved.margin.reserved_initial_quote == 950
    marked = _mark(reserved, (F(110),))
    assert marked.margin.reserved_initial_quote == 1070
    assert marked.margin.initial_deficit_quote == 70
    before = marked.digest
    with pytest.raises(ValueError, match="actual initial margin"):
        marked.fill(
            order.order_id,
            quantity=8.0,
            price=F(110),
            fee_quote=F(0),
            processing_index=1,
        )
    assert marked.digest == before
    assert (
        marked.account.wallet_quote == 1000
        and marked.account.positions[0].quantity == 0
    )


def test_restore_partial_order_preserves_occupied_tiers_and_policy():
    s = _open(_account().fill("AAA", F(4), F(100), F(0)))
    order = _intent(s, 2)
    b = s.reserve(order, price_ceiling=F(110), fee_rate_ceiling=F(1, 100))
    c = _mark(b, (F(100), F(200))).fill(
        order.order_id, quantity=1.0, price=F(100), fee_quote=F(2), processing_index=1
    )
    restored = FuturesMarginAccount.from_payload(c.payload(), expected_digest=c.digest)
    assert restored == c and restored.margin.reserved_initial_quote == 165
    final = _mark(restored, (F(100), F(200)), index=2, timestamp=30).fill(
        order.order_id, quantity=1.0, price=F(100), fee_quote=F(2), processing_index=2
    )
    assert final.margin.position_initial_quote == 650
    assert final.margin.reserved_initial_quote == final.margin.reserved_fee_quote == 0
    assert final.account.wallet_quote == 996
    assert final.account.positions[0].quantity == 6


def test_tiered_side_leverage_and_roster_are_not_silently_relaxed():
    a = _account()
    s = _schedule(a)
    bad = SymbolMarginBrackets(
        "AAA", s.symbols[0].long, (MarginBracket(None, 0.25, 0.125),)
    )
    with pytest.raises(ValueError, match="leverage"):
        _open(a, replace(s, symbols=(bad, s.symbols[1])))
    with pytest.raises(ValueError, match="ordered symbols"):
        _open(a, replace(s, symbols=tuple(reversed(s.symbols))))
    with pytest.raises(ValueError, match="time|timestamp|nanoseconds"):
        _open(a, s, mark_time_ns=True)
    legacy = FuturesMarginAccount.open(a, dataset_id="d" * 64)
    bad = legacy.payload() | {"margin_schedule": s.payload()}
    with pytest.raises(ValueError):
        FuturesMarginAccount.from_payload(bad, expected_digest=content_digest(bad))


def test_tiered_liquidation_receipt_restores_only_with_pinned_schedule():
    from trade_rl.simulation.product_accounts.liquidation import (
        verify_liquidation_receipt,
    )

    s = _liquidation_state(1, F(110))
    rule = _policy(liquidation_fee_rate=F(3, 20))
    result = _run(s, rule)
    restored = FuturesMarginAccount.from_payload(
        result.after.payload(),
        expected_digest=result.after.digest,
    )
    assert restored == result.after
    assert (
        verify_liquidation_receipt(
            s, rule, result.payload(), expected_digest=result.digest
        )
        == result
    )
    assert result.after.mark_time_ns == s.mark_time_ns


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("fee", [F(0), F(1, 16), F(3, 16), F(3, 8)])
@pytest.mark.parametrize("cap", [F(1, 2), F(3), F(7), F(9)])
def test_three_tiers_fractional_lots_and_other_symbol_exact_oracle(side, fee, cap):
    contracts = (
        LinearContract("AAA", F(2), F(2), F(2), F(1, 16)),
        LinearContract("BBB", F(1), F(2), F(2), F(1, 8)),
    )
    a = FuturesAccount.open("USDT", F(100), contracts, (F(64), F(32)))
    a = a.fill("AAA", F(side * 8), F(64), F(0)).fill("BBB", F(2), F(32), F(0))
    tiers = (
        MarginBracket(256, 0.5, 0.0625),
        MarginBracket(640, 0.5, 0.125),
        MarginBracket(None, 0.75, 0.375),
    )
    other = (MarginBracket(None, 0.5, 0.125),)
    s = _open(
        a,
        _schedule(
            a,
            rows=(
                SymbolMarginBrackets("AAA", tiers, tiers),
                SymbolMarginBrackets("BBB", other, other),
            ),
        ),
        mark_index=1,
        mark_time_ns=20,
    )
    assert s.margin.maintenance_breached
    price = F(64 - side)
    lot = F(1, 2)
    result = _run(
        s,
        _policy(lot_size=lot, liquidation_fee_rate=fee),
        execution_price=price,
        max_executable_quantity=cap,
    )
    max_lots = min(F(8), cap) // lot
    possible = []

    def oracle(k):
        q = k * lot
        remaining_notional = (8 - q) * 2 * 64
        mm = (
            min(remaining_notional, F(256)) / 16
            + min(max(remaining_notional - 256, F(0)), F(384)) / 8
            + max(remaining_notional - 640, F(0)) * F(3, 8)
            + 8
        )
        equity = F(100) - 2 * q - q * 2 * price * fee
        return equity, mm

    for k in range(1, max_lots + 1):
        equity, mm = oracle(k)
        if equity > mm:
            possible.append(k)
    expected = min(possible) if possible else max_lots
    equity, mm = oracle(expected)
    assert result.closed_quantity == -side * expected * lot
    assert result.after.account.equity_quote == equity
    assert result.after.margin.maintenance_quote == mm
    assert result.after.account.positions[1].quantity == 2
