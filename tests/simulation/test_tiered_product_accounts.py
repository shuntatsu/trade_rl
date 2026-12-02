"""Tiered futures wallet reservation and liquidation oracles."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_futures_liquidation import _policy, _run
from tests.simulation.test_product_accounts import _intent
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.margin import (
    FixedMarginSchedule,
    MarginBracket,
    SymbolMarginBrackets,
)
from trade_rl.simulation.product_accounts.futures import FuturesAccount, LinearContract
from trade_rl.simulation.product_accounts.liquidation import verify_liquidation_receipt
from trade_rl.simulation.product_accounts.reservation import FuturesMarginAccount


def schedule(**changes):
    return FixedMarginSchedule(
        **(
            {
                "dataset_id": "d" * 64,
                "quote_currency": "USDT",
                "source_sha256": "a" * 64,
                "known_at_ns": 0,
                "effective_from_ns": 0,
                "valid_until_ns": 100,
                "symbols": (
                    SymbolMarginBrackets(
                        "AAA",
                        (
                            MarginBracket(500.0, 0.25, 0.0625),
                            MarginBracket(None, 0.5, 0.5),
                        ),
                        (
                            MarginBracket(500.0, 0.5, 0.125),
                            MarginBracket(None, 0.75, 0.5),
                        ),
                    ),
                ),
            }
            | changes
        )
    )


def state(*, wallet=F(1000), side=0, qty=F(10), table=None):
    c = LinearContract("AAA", F(1), F(4), F(2), F(1, 16))
    a = FuturesAccount.open("USDT", wallet, (c,), (F(100),))
    if side:
        a = a.fill("AAA", side * qty, F(100), F(0))
    return FuturesMarginAccount.open(
        a,
        dataset_id="d" * 64,
        margin_schedule=schedule() if table is None else table,
        mark_time_ns=0,
    )


def test_tiered_account_reservation_uses_incremental_position_band():
    s = state(side=1, qty=F(4))
    assert s.margin.position_initial_quote == 100
    a = s.reserve(_intent(s, 3), price_ceiling=F(100), fee_rate_ceiling=F(0))
    assert a.margin.reserved_initial_quote == 125
    b = a.mark((F(100),), processing_index=1, mark_time_ns=1)
    c = b.fill(
        a.order_book.active_orders[0].order_id,
        quantity=2.0,
        price=F(100),
        fee_quote=F(0),
        processing_index=1,
    )
    assert c.account.positions[0].quantity == 6
    assert c.margin.position_initial_quote == 175
    assert c.margin.reserved_initial_quote == 50
    assert c.margin.available_quote == 775
    d = c.cancel(a.order_book.active_orders[0].order_id, processing_index=1)
    assert d.margin.reserved_initial_quote == 0


def test_short_side_progressive_and_no_unfilled_close_credit():
    s = state(side=1, qty=F(4))
    a = s.reserve(_intent(s, -7), price_ceiling=F(100), fee_rate_ceiling=F(0))
    assert a.margin.position_initial_quote == 100
    assert a.margin.reserved_initial_quote == 400
    r = s.reserve(
        _intent(s, -4, reduce_only=True),
        price_ceiling=F(100),
        fee_rate_ceiling=F(1, 100),
    )
    assert (
        r.margin.position_initial_quote == 100 and r.margin.reserved_initial_quote == 0
    )
    assert r.margin.reserved_fee_quote == 4


def test_reservation_rejects_underpriced_fresh_tier_and_preserves_original():
    s = state(side=1, qty=F(5), wallet=F(200))
    # Current 500 costs 125, remaining equity 75. New 200 must use next 50%
    # band (100), not the fresh first 25% band (50).
    before = s.digest
    with pytest.raises(ValueError, match="margin"):
        s.reserve(_intent(s, 2), price_ceiling=F(100), fee_rate_ceiling=F(0))
    assert s.digest == before


@pytest.mark.parametrize(
    "change",
    ["dataset", "currency", "symbol", "future", "expired", "rate", "maintenance"],
)
def test_invalid_binding_is_refused(change):
    rows = schedule().symbols
    if change == "dataset":
        t = schedule(dataset_id="b" * 64)
    elif change == "currency":
        t = schedule(quote_currency="USDC")
    elif change == "symbol":
        t = schedule(symbols=(replace(rows[0], symbol="OTHER"),))
    elif change == "future":
        t = schedule(known_at_ns=1)
    elif change == "expired":
        t = schedule(known_at_ns=-2, effective_from_ns=-2, valid_until_ns=0)
    elif change == "rate":
        t = schedule(
            symbols=(replace(rows[0], short=(MarginBracket(None, 0.25, 0.125),)),)
        )
    else:
        t = schedule(
            symbols=(replace(rows[0], long=(MarginBracket(None, 0.25, 0.03125),)),)
        )
    with pytest.raises(ValueError):
        state(table=t)


def test_mark_coverage_and_monotonic_time_required():
    s = state()
    for t in (None, False, 0, 100, 101):
        with pytest.raises(ValueError):
            s.mark((F(100),), processing_index=1, mark_time_ns=t)
    a = s.mark((F(100),), processing_index=1, mark_time_ns=1)
    assert a.mark_time_ns == 1 and a.policy_digest == s.policy_digest
    with pytest.raises(ValueError):
        a.mark((F(100),), processing_index=2, mark_time_ns=1)


def test_versioned_state_and_legacy_identity_roundtrip():
    s = state()
    a = s.reserve(_intent(s, 3), price_ceiling=F(100), fee_rate_ceiling=F(0))
    p = a.payload()
    assert p["schema"] == "linear_futures_margin_account_tiered_v1"
    assert p["margin_schedule"] == a.margin_schedule.payload()
    assert p["margin_schedule_digest"] == a.margin_schedule.digest
    assert FuturesMarginAccount.from_payload(p, expected_digest=a.digest) == a
    for change in (
        {"margin_schedule_digest": "0" * 64},
        {"mark_time_ns": 100},
        {
            "margin_schedule": replace(
                a.margin_schedule, source_sha256="b" * 64
            ).payload()
        },
    ):
        bad = p | change
        with pytest.raises(ValueError):
            FuturesMarginAccount.from_payload(bad, expected_digest=content_digest(bad))
    legacy = FuturesMarginAccount.open(s.account, dataset_id=s.dataset_id)
    assert legacy.payload()["schema"] == "linear_futures_margin_account_v1"
    assert "margin_schedule" not in legacy.payload()
    assert legacy.policy_digest != s.policy_digest
    assert (
        FuturesMarginAccount.from_payload(
            legacy.payload(), expected_digest=legacy.digest
        )
        == legacy
    )


@pytest.mark.parametrize("side", [-1, 1])
def test_liquidation_finds_healthy_interior_even_when_full_close_defaults(side):
    s = state(side=side, wallet=F(140))
    # Long: maintenance at 5 remaining =31.25, equity 40.
    # Short first-band maintenance 62.5: use wallet=170 for interior cure.
    if side < 0:
        s = state(side=side, wallet=F(170))
    assert s.margin.maintenance_breached
    rule = _policy(liquidation_fee_rate=F(1, 5))
    r = _run(s, rule, execution_price=F(100), max_executable_quantity=F(10))
    assert r.status == "restored"
    assert r.closed_quantity == F(-side * 5)
    assert r.after.account.positions[0].quantity == side * 5
    assert r.after.account.equity_quote == (F(40) if side > 0 else F(70))
    assert r.after.margin.maintenance_quote == (F(125, 4) if side > 0 else F(125, 2))
    assert s.account.equity_quote - 200 < 0
    assert (
        verify_liquidation_receipt(s, rule, r.payload(), expected_digest=r.digest) == r
    )


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("wallet", [F(10), F(80), F(140), F(170), F(200)])
@pytest.mark.parametrize("fee", [F(0), F(1, 20), F(1, 5), F(1, 2)])
@pytest.mark.parametrize("cap", [0, 3, 6, 10])
def test_tiered_liquidation_matches_exhaustive_exact_oracle(side, wallet, fee, cap):
    s = state(side=side, wallet=wallet)
    assert s.margin.maintenance_breached
    price = F(100 - side)
    r = _run(
        s,
        _policy(liquidation_fee_rate=fee),
        execution_price=price,
        max_executable_quantity=F(cap),
    )
    first_rate = F(1, 16) if side > 0 else F(1, 8)

    def surplus(n):
        notional = (10 - n) * 100
        maintenance = min(notional, 500) * first_rate + max(notional - 500, 0) * F(1, 2)
        return wallet + n * side * (price - 100) - n * price * fee - maintenance

    healthy = [n for n in range(1, cap + 1) if surplus(n) > 0]
    chosen = min(healthy) if healthy else cap
    assert r.closed_quantity == F(-side * chosen)
    assert r.after.account.positions[0].quantity == side * (10 - chosen)
    assert (
        r.after.account.equity_quote
        == wallet + chosen * side * (price - 100) - chosen * price * fee
    )
    assert r.after.margin_schedule == s.margin_schedule
    assert r.after.mark_time_ns == s.mark_time_ns


def test_ceiling_crosses_tier_before_current_mark_and_revalues_partial_reserve():
    s = state(side=1, qty=F(4))
    a = s.reserve(_intent(s, 3), price_ceiling=F(150), fee_rate_ceiling=F(1, 100))
    # Existing at current mark: 400*25%; at ceiling, all 450 new
    # notional enters the upper tier. The pending reserve is conservative.
    assert a.margin.position_initial_quote == 100
    assert a.margin.reserved_initial_quote == 225
    assert a.margin.reserved_fee_quote == F(9, 2)
    b = a.mark((F(120),), processing_index=1, mark_time_ns=1)
    c = b.fill(
        a.order_book.active_orders[0].order_id,
        quantity=1.0,
        price=F(120),
        fee_quote=F(1),
        processing_index=1,
    )
    assert c.margin.position_initial_quote == 175
    assert c.margin.reserved_initial_quote == 150
    assert c.margin.reserved_fee_quote == 3
    assert c.account.positions[0].quantity == 5
    assert c.account.wallet_quote == 999
    assert c.account.equity_quote == 1079


def test_changed_schedule_recomputed_digest_cannot_rebind_active_order():
    s = state()
    a = s.reserve(_intent(s, 3), price_ceiling=F(100), fee_rate_ceiling=F(0))
    changed = replace(a.margin_schedule, source_sha256="b" * 64)
    without_orders = FuturesMarginAccount.open(
        a.account, dataset_id=a.dataset_id, margin_schedule=changed, mark_time_ns=0
    )
    bad = a.payload() | {
        "margin_schedule": changed.payload(),
        "margin_schedule_digest": changed.digest,
        "policy_digest": without_orders.policy_digest,
    }
    with pytest.raises(ValueError, match="policy"):
        FuturesMarginAccount.from_payload(bad, expected_digest=content_digest(bad))


def test_legacy_policy_preimage_and_event_contract_remain_unchanged():
    s = state()
    legacy = FuturesMarginAccount.open(s.account, dataset_id=s.dataset_id)
    assert legacy.policy_digest == content_digest(
        {
            "schema": "linear_futures_reservation_policy_v1",
            "quote_currency": s.account.quote_currency,
            "contracts": [p.contract.payload() for p in s.account.positions],
            "order_semantics": "one_market_order_per_symbol_exact_remaining",
            "reservation_semantics": "full_opening_notional_plus_fee_no_unfilled_close_credit",
            "fill_mark_semantics": "current_explicit_mark_and_actual_price",
        }
    )
    assert legacy.mark((F(100),), processing_index=1).mark_time_ns is None
    with pytest.raises(ValueError, match="legacy"):
        legacy.mark((F(100),), processing_index=1, mark_time_ns=1)


def test_tiered_liquidation_search_is_logarithmically_bounded(monkeypatch):
    s = state(side=1, wallet=F(140), qty=F(10))
    count = 0
    original = FuturesAccount.fill

    def counted(self, *args, **kwargs):
        nonlocal count
        count += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(FuturesAccount, "fill", counted)
    result = _run(
        s,
        _policy(lot_size=F(1, 100000), liquidation_fee_rate=F(1, 5)),
        execution_price=F(100),
        max_executable_quantity=F(10),
    )
    assert result.status == "restored"
    # Surplus before closing 5 is -141.25 + 30*n; strict cure at n>113/24.
    assert result.closed_quantity == -F(470834, 100000)
    assert count < 100
