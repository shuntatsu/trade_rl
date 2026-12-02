"""Causal local event integration; independent exact cash and capacity oracles."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_hyperliquid_local_account import (
    DATASET,
    HOUR,
    _event,
    _local_rules,
    _state,
)
from tests.simulation.test_product_accounts import _intent
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.orders.model import OrderStatus, TimeInForce
from trade_rl.simulation.product_accounts.futures import FuturesAccount, LinearContract
from trade_rl.simulation.product_accounts.reservation import FuturesMarginAccount

MS = 1_000_000


def _row(
    *, symbol="BTC", mark=F(1000), buy=None, sell=None, capacity=F(10), fee=F(1, 1000)
):
    from trade_rl.simulation.product_accounts.event import HyperliquidMarketRow

    return HyperliquidMarketRow(
        symbol,
        mark,
        mark if buy is None else buy,
        mark if sell is None else sell,
        capacity,
        fee,
    )


def _market(s, *, stamp=HOUR, rows=None, funding=None, **changes):
    from trade_rl.simulation.product_accounts.event import HyperliquidMarketEvent

    if rows is None:
        rows = (_row(),)
    if funding is None:
        funding = (
            tuple(_event(symbol=r.symbol, stamp=stamp) for r in rows)
            if stamp % HOUR == 0
            else ()
        )
    return HyperliquidMarketEvent(
        **(
            {
                "dataset_id": s.dataset_id,
                "rules_digest": s.hyperliquid_rules.digest,
                "source_sha256": "a" * 64,
                "index": s.mark_index + 1,
                "timestamp_ns": stamp,
                "available_at_ns": stamp,
                "rows": rows,
                "funding": funding,
            }
            | changes
        )
    )


def _advance(s, e):
    from trade_rl.simulation.product_accounts.event import advance_hyperliquid_event

    return advance_hyperliquid_event(s, e, expected_event_digest=e.digest)


@pytest.mark.parametrize("side", [1, -1])
def test_previous_orders_partial_fill_then_funding_and_replay(side):
    from trade_rl.simulation.product_accounts.event import (
        HyperliquidMarketEvent,
        verify_hyperliquid_event_receipt,
    )

    s = _state(leverage=5, timestamp=HOUR - MS)
    order = _intent(s, side * 2)
    s = s.reserve(order, price_ceiling=F(1010), fee_rate_ceiling=F(1, 1000))
    e = _market(s, rows=(_row(mark=F(1005), buy=F(1010), sell=F(1000), capacity=F(1)),))
    restored = HyperliquidMarketEvent.from_payload(
        e.payload(), expected_digest=e.digest
    )
    assert restored == e
    before = s.digest
    r = _advance(s, restored)
    fill_price = F(1010 if side > 0 else 1000)
    fee = fill_price / 1000
    # Entry-to-mark slippage is -5 for either direction; funding uses oracle 900, not 1005.
    assert r.after.account.wallet_quote == 1000 - fee - side * F(9, 10)
    assert r.after.account.equity_quote == 1000 - fee - side * F(9, 10) - 5
    assert r.after.account.positions[0].quantity == side
    assert r.after.order_book.active_orders[0].remaining_quantity == side
    assert r.fills[0].quantity == side and r.fills[0].fee_quote == fee
    assert r.remaining_capacity == (F(0),)
    assert r.net_equity_delta_quote == -fee - side * F(9, 10) - 5
    assert r.reward == r.net_equity_delta_quote / 1000
    assert r.liquidation is None
    assert s.digest == before
    assert (
        verify_hyperliquid_event_receipt(
            s, e, r.payload(), expected_event_digest=e.digest, expected_digest=r.digest
        )
        == r
    )
    tampered = r.payload() | {"net_equity_delta_quote": "0"}
    with pytest.raises(ValueError):
        verify_hyperliquid_event_receipt(
            s,
            e,
            tampered,
            expected_event_digest=e.digest,
            expected_digest=content_digest(tampered),
        )
    with pytest.raises(ValueError):
        _advance(r.after, e)


def test_shared_capacity_is_not_reused_for_liquidation():
    # Breached account can still execute a previously reserved reduce-only order.
    # Adverse mark makes equity 9; maintenance after ordinary reduction stays >9.
    s = _state(wallet=F(10), quantity=F(1), leverage=5, timestamp=HOUR - 2 * MS)
    order = _intent(s, -F(1, 10), reduce_only=True)
    s = s.reserve(order, price_ceiling=F(1000), fee_rate_ceiling=F(0))
    e = _market(
        s, stamp=HOUR - MS, rows=(_row(mark=F(999), capacity=F(1, 10), fee=F(0)),)
    )
    r = _advance(s, e)
    assert r.fills[0].quantity == -F(1, 10)
    assert r.liquidation is not None
    assert r.liquidation.max_executable_quantity == r.liquidation.filled_quantity == 0
    assert r.liquidation.status == "still_breached"
    assert r.after.account.positions[0].quantity == F(9, 10)
    assert r.after.account.equity_quote == 9
    assert r.remaining_capacity == (F(0),)


def test_funding_can_trigger_liquidation_at_hour_without_inventing_fee():
    s = _state(wallet=F(25, 2), quantity=F(1), timestamp=HOUR - MS)
    e = _market(s, rows=(_row(capacity=F(0)),))
    r = _advance(s, e)
    assert r.after.account.funding_pnl_quote == -F(9, 10)
    assert r.liquidation is not None
    assert r.liquidation.requested_quantity == -1
    assert r.liquidation.filled_quantity == r.after.account.fees_quote == 0
    assert r.after.account.positions[0].quantity == 1
    assert r.after.account.equity_quote == F(58, 5)


@pytest.mark.parametrize("tif", [TimeInForce.GTC, TimeInForce.IOC])
def test_zero_capacity_expiration_and_pending_continuation(tif):
    s = _state(leverage=5, timestamp=HOUR - 2 * MS)
    order = _intent(s, 1, tif=tif)
    s = s.reserve(order, price_ceiling=F(1000), fee_rate_ceiling=F(1, 1000))
    r = _advance(s, _market(s, stamp=HOUR - MS, rows=(_row(capacity=F(0)),)))
    assert r.after.account == replace(s.account, revision=s.account.revision + 1)
    assert r.fills[0].quantity == r.fills[0].fee_quote == 0
    if tif is TimeInForce.IOC:
        assert not r.after.order_book.active_orders
        assert r.after.order_book.terminal_orders[-1].status is OrderStatus.EXPIRED
        assert not r.after.reservations
    else:
        assert r.after.order_book.active_orders == s.order_book.active_orders
        assert r.after.reservations == s.reservations


def test_admission_refusal_releases_order_without_fabricated_fill():
    s = _state(wallet=F(10000), timestamp=HOUR - MS)
    o = _intent(s, 1)
    s = s.reserve(o, price_ceiling=F(1000), fee_rate_ceiling=F(1, 1000))
    r = _advance(s, _market(s, rows=(_row(mark=F(1600)),)))
    assert r.fills[0].quantity == r.fills[0].fee_quote == 0
    assert r.fills[0].outcome == "tier_leverage"
    assert r.after.order_book.terminal_orders[-1].status is OrderStatus.CANCELLED
    assert r.after.account.positions[0].quantity == 0
    assert r.after.account.wallet_quote == 10000
    assert not r.after.reservations
    assert r.remaining_capacity == (F(10),)


def test_malformed_internal_fill_is_not_reclassified_as_market_refusal(monkeypatch):
    s = _state(leverage=5, timestamp=HOUR - MS)
    s = s.reserve(_intent(s, 1), price_ceiling=F(1000), fee_rate_ceiling=F(1, 1000))
    e = _market(s)
    before = s.digest

    def broken(*args, **kwargs):
        raise ValueError("invalid exact accounting")

    monkeypatch.setattr(FuturesMarginAccount, "fill", broken)
    with pytest.raises(ValueError, match="invalid exact accounting"):
        _advance(s, e)
    assert s.digest == before


def test_largest_marked_position_liquidates_first_with_roster_tie_break():
    rules = _local_rules(symbols=("BTC", "ETH"))
    contracts = (
        LinearContract("BTC", F(1), F(5), F(5), F(1, 80)),
        LinearContract("ETH", F(1), F(5), F(5), F(1, 40)),
    )
    a = FuturesAccount.open("USDC", F(1), contracts, (F(1000), F(200)))
    a = a.fill("BTC", F(1), F(1000), F(0)).fill("ETH", F(6), F(200), F(0))
    s = FuturesMarginAccount.open(
        a, dataset_id=DATASET, hyperliquid_rules=rules, mark_time_ns=HOUR - MS
    )
    rows = (
        _row(capacity=F(1), fee=F(0)),
        _row(symbol="ETH", mark=F(200), capacity=F(6), fee=F(0)),
    )
    r = _advance(s, _market(s, rows=rows))
    assert r.liquidation.symbol == "ETH"
    assert r.after.account.positions[0].quantity == 1
    assert r.after.account.positions[1].quantity == 0
    assert r.remaining_capacity == (F(1), F(0))
    tied = FuturesMarginAccount.open(
        a.fill("ETH", F(-1), F(200), F(0)),
        dataset_id=DATASET,
        hyperliquid_rules=rules,
        mark_time_ns=HOUR - MS,
    )
    r = _advance(tied, _market(tied, rows=rows))
    assert r.liquidation.symbol == "BTC"


@pytest.mark.parametrize(
    "changes",
    [
        {"index": 2},
        {"dataset_id": "e" * 64},
        {"rules_digest": "e" * 64},
        {"available_at_ns": HOUR + MS},
        {"timestamp_ns": HOUR + MS, "available_at_ns": HOUR},
        {"timestamp_ns": HOUR - 1, "available_at_ns": HOUR - 1},
        {"funding": ()},
        {"funding": (_event(dataset="e" * 64),)},
        {"funding": (_event(stamp=2 * HOUR),)},
        {"rows": ()},
    ],
)
def test_malformed_or_future_event_fails_atomically(changes):
    s = _state(timestamp=HOUR - MS)
    before = s.digest
    with pytest.raises(ValueError):
        _advance(s, _market(s, **changes))
    assert s.digest == before


def test_pin_and_complete_symbol_roster_required():
    from trade_rl.simulation.product_accounts.event import (
        HyperliquidMarketEvent,
        advance_hyperliquid_event,
    )

    s = _state(timestamp=HOUR - MS)
    e = _market(s)
    with pytest.raises(ValueError, match="digest"):
        advance_hyperliquid_event(s, e, expected_event_digest="f" * 64)
    bad = e.payload() | {"source_sha256": "b" * 64}
    with pytest.raises(ValueError):
        HyperliquidMarketEvent.from_payload(bad, expected_digest=e.digest)
    with pytest.raises(ValueError, match="roster"):
        _advance(s, _market(s, rows=(_row(symbol="ETH"),)))
    with pytest.raises(ValueError):
        replace(e.rows[0], sell_price=F(1001))


def test_multi_event_exact_lots_funding_and_close_receipt_chain():
    from trade_rl.simulation.product_accounts.event import (
        verify_hyperliquid_event_receipt,
    )

    s = _state(wallet=F(1000), leverage=5, timestamp=HOUR - 2 * MS)
    order = _intent(s, F(3, 10))
    s = s.reserve(order, price_ceiling=F(1010), fee_rate_ceiling=F(1, 1000))
    e1 = _market(
        s, stamp=HOUR - MS, rows=(_row(buy=F(1010), capacity=F(100009, 1000000)),)
    )
    r1 = _advance(s, e1)
    assert r1.fills[0].quantity == F(1, 10)
    assert r1.remaining_capacity == (F(9, 1000000),)
    assert r1.after.order_book.active_orders[0].remaining_quantity == 0.2
    e2 = _market(r1.after, rows=(_row(mark=F(1005), buy=F(1010), capacity=F(1)),))
    r2 = _advance(r1.after, e2)
    assert r2.fills[0].quantity == F(1, 5)
    assert not r2.after.order_book.active_orders
    assert r2.after.account.funding_pnl_quote == -F(27, 100)
    close = _intent(r2.after, -F(3, 10), seq=2, reduce_only=True)
    closing = r2.after.reserve(
        close, price_ceiling=F(1005), fee_rate_ceiling=F(1, 1000)
    )
    e3 = _market(
        closing,
        stamp=HOUR + MS,
        rows=(_row(mark=F(1100), sell=F(1090), capacity=F(1)),),
    )
    r3 = _advance(closing, e3)
    assert r3.after.account.positions[0].quantity == 0
    assert r3.after.account.realized_pnl_quote == 24
    assert r3.after.account.fees_quote == F(63, 100)
    assert r3.after.account.wallet_quote == F(10231, 10)
    assert r3.after.account.equity_quote == r3.after.account.wallet_quote
    assert sum((r.reward for r in (r1, r2, r3)), F(0)) == F(231, 10000)
    for prior, event, result in ((s, e1, r1), (r1.after, e2, r2), (closing, e3, r3)):
        assert (
            verify_hyperliquid_event_receipt(
                prior,
                event,
                result.payload(),
                expected_event_digest=event.digest,
                expected_digest=result.digest,
            )
            == result
        )


def test_missing_hour_and_unfunded_initial_boundary_fail_closed():
    s = _state(timestamp=HOUR - MS)
    with pytest.raises(ValueError, match="hourly"):
        _advance(s, _market(s, stamp=HOUR + MS))
    s = _state(timestamp=HOUR)
    with pytest.raises(ValueError, match="funding"):
        _advance(s, _market(s, stamp=HOUR + MS))


def test_failed_fee_ceiling_is_a_typed_refusal_not_a_fill():
    s = _state(timestamp=HOUR - MS)
    order = _intent(s, 1)
    s = s.reserve(order, price_ceiling=F(1000), fee_rate_ceiling=F(0))
    r = _advance(s, _market(s))
    assert r.fills[0].outcome == "reservation_ceiling"
    assert r.fills[0].quantity == r.after.account.fees_quote == 0
    assert not r.after.reservations


def test_negative_equity_is_retained_and_reward_is_not_floored():
    s = _state(wallet=F(20), quantity=F(1), timestamp=HOUR - MS)
    e = _market(s, rows=(_row(mark=F(900), sell=F(890), fee=F(1, 1000)),))
    r = _advance(s, e)
    assert r.liquidation.status == "default"
    expected = F(20) - 110 - F(9, 10) - F(89, 100)
    assert r.after.account.wallet_quote == r.after.account.equity_quote == expected
    assert r.liquidation.residual_debt_quote == -expected
    assert r.reward == (expected - 20) / 20


def test_receipt_lists_ioc_expiry_even_after_partial_fill():
    s = _state(leverage=5, timestamp=HOUR - MS)
    order = _intent(s, 2, tif=TimeInForce.IOC)
    s = s.reserve(order, price_ceiling=F(1000), fee_rate_ceiling=F(1, 1000))
    r = _advance(s, _market(s, rows=(_row(capacity=F(1)),)))
    assert r.fills[0].quantity == 1
    assert r.after.order_book.terminal_orders[-1].status is OrderStatus.EXPIRED
    assert r.expired_order_ids == (order.order_id,)
    assert not r.after.reservations


def test_maintenance_and_repriced_initial_margin_refusals_are_distinct():
    # Mark expansion consumes initial margin without requiring a maintenance breach.
    s = _state(wallet=F(201), leverage=5, timestamp=HOUR - MS)
    order = _intent(s, 1)
    s = s.reserve(order, price_ceiling=F(1000), fee_rate_ceiling=F(0))
    r = _advance(s, _market(s, rows=(_row(mark=F(1100), fee=F(0)),)))
    assert r.fills[0].outcome == "initial_margin"
    assert r.after.account.wallet_quote == 201
    assert r.after.account.positions[0].quantity == 0

    s = _state(wallet=F(300), quantity=F(1), leverage=5, timestamp=HOUR - MS)
    order = _intent(s, F(1, 10))
    s = s.reserve(order, price_ceiling=F(1000), fee_rate_ceiling=F(0))
    r = _advance(s, _market(s, rows=(_row(mark=F(700), fee=F(0)),)))
    assert r.fills[0].outcome == "maintenance"
    assert r.liquidation is not None
    assert r.liquidation.filled_quantity == -1
    assert r.remaining_capacity == (F(9),)
