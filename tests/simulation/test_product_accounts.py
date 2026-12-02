"""Literal exact oracles for product-specific wallet, credit and reservation state."""

from fractions import Fraction as F

import pytest

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.orders.model import OrderIntent, OrderType, TimeInForce
from trade_rl.simulation.product_accounts.credit import CreditAccount
from trade_rl.simulation.product_accounts.futures import FuturesAccount, LinearContract
from trade_rl.simulation.product_accounts.reservation import FuturesMarginAccount


def _contracts():
    return (
        LinearContract("AAA", F(2), F(4), F(2), F(1, 10)),
        LinearContract("BBB", F(1), F(3), F(3), F(1, 10)),
    )


def _account():
    return FuturesAccount.open("USDT", F(1000), _contracts(), (F(100), F(200)))


@pytest.mark.parametrize("side", [1, -1])
def test_futures_wallet_is_not_signed_notional_cash(side):
    a = _account()
    b = a.fill("AAA", F(side * 5), F(100), F(2))
    assert a.wallet_quote == 1000 and a.positions[0].quantity == 0
    assert b.wallet_quote == 998 and b.realized_pnl_quote == 0
    assert b.positions[0].entry_price == 100
    c = b.mark((F(110), F(200)))
    assert c.wallet_quote == 998
    assert c.unrealized_pnl_quote == side * 100
    assert c.equity_quote == 998 + side * 100
    d = c.fill("AAA", F(-side * 5), F(110), F(3))
    assert d.positions[0].quantity == 0 and d.positions[0].entry_price is None
    assert d.realized_pnl_quote == side * 100
    assert d.wallet_quote == d.equity_quote == 995 + side * 100


@pytest.mark.parametrize("side", [1, -1])
def test_average_entry_partial_close_and_reversal(side):
    a = _account().fill("AAA", F(side * 3), F(100), F(1))
    b = a.fill("AAA", F(side * 2), F(125), F(2))
    assert b.positions[0].entry_price == 110
    c = b.fill("AAA", F(-side * 2), F(130), F(3))
    assert c.positions[0].quantity == side * 3
    assert c.positions[0].entry_price == 110
    assert c.realized_pnl_quote == side * 80
    d = c.fill("AAA", F(-side * 4), F(90), F(4))
    assert d.positions[0].quantity == -side
    assert d.positions[0].entry_price == 90
    assert d.realized_pnl_quote == -side * 40
    assert d.wallet_quote == 990 - side * 40
    assert d.unrealized_pnl_quote == -side * 20
    assert d.equity_quote == 990 - side * 60


@pytest.mark.parametrize("side", [1, -1])
def test_funding_uses_explicit_event_price_and_no_borrow_or_sale_proceeds(side):
    a = _account().fill("AAA", F(side * 5), F(100), F(0))
    b = a.fund("AAA", F(120), F(1, 100))
    assert b.funding_pnl_quote == -side * 12
    assert b.wallet_quote == 1000 - side * 12
    assert b.positions == a.positions


def test_futures_retains_debt_after_gap_and_close():
    a = _account().fill("AAA", F(-10), F(100), F(0))
    b = a.mark((F(200), F(200)))
    assert b.equity_quote == -1000 and b.wallet_quote == 1000
    c = b.fill("AAA", F(10), F(200), F(5))
    assert c.wallet_quote == c.equity_quote == -1005


def test_credit_quote_borrow_interest_and_repayment():
    a = CreditAccount.open("USDT", F(1000), ("AAA",), (F(100),))
    b = a.borrow("USDT", F(1000))
    assert b.balance("USDT").free == 2000 and b.balance("USDT").principal == 1000
    assert b.equity_quote == a.equity_quote == 1000
    c = b.trade("AAA", F(15), F(100), F(5))
    assert c.balance("USDT").free == 495
    assert c.balance("AAA").free == 15
    assert c.equity_quote == 995
    d = c.accrue("USDT", F(1, 10), F(1, 2))
    assert d.balance("USDT").interest == 50 and d.equity_quote == 945
    e = d.repay("USDT", F(100))
    assert e.balance("USDT").interest == 0 and e.balance("USDT").principal == 950
    assert e.balance("USDT").free == 395 and e.equity_quote == 945


def test_credit_base_borrow_short_sell_buyback_and_repay_interest():
    a = CreditAccount.open("USDT", F(1000), ("AAA",), (F(100),))
    b = a.borrow("AAA", F(10)).trade("AAA", F(-10), F(100), F(2))
    assert b.balance("AAA").free == 0
    assert b.balance("AAA").principal == 10
    assert b.balance("USDT").free == 1998 and b.equity_quote == 998
    c = b.accrue("AAA", F(1, 10), F(1, 2)).mark((F(80),))
    assert c.balance("AAA").interest == F(1, 2)
    assert c.equity_quote == 1158
    d = c.trade("AAA", F(21, 2), F(80), F(3)).repay("AAA", F(21, 2))
    assert d.balance("AAA").free == d.balance("AAA").debt == 0
    assert d.balance("USDT").free == d.equity_quote == 1155


@pytest.mark.parametrize("operation", ["borrow", "repay", "trade", "accrue"])
def test_credit_rejects_invalid_transition_without_mutating_original(operation):
    a = CreditAccount.open("USDT", F(1000), ("AAA",), (F(100),))
    before = a.payload()
    with pytest.raises(ValueError):
        if operation == "borrow":
            a.borrow("USDT", F(-1))
        elif operation == "repay":
            a.repay("USDT", F(1))
        elif operation == "trade":
            a.trade("AAA", F(-1), F(100), F(0))
        else:
            a.accrue("USDT", F(1, 10), F(-1))
    assert a.payload() == before


def test_credit_never_implicitly_borrows_and_can_have_negative_equity():
    a = CreditAccount.open("USDT", F(1000), ("AAA",), (F(100),))
    with pytest.raises(ValueError, match="balance"):
        a.trade("AAA", F(11), F(100), F(0))
    b = a.borrow("AAA", F(10)).trade("AAA", F(-10), F(100), F(0))
    c = b.mark((F(300),))
    assert c.equity_quote == -1000
    with pytest.raises(ValueError, match="balance"):
        c.repay("AAA", F(1))


@pytest.mark.parametrize("kind", ["futures", "credit"])
def test_canonical_state_roundtrip_and_digest(kind):
    if kind == "futures":
        a = _account().fill("AAA", F(1, 3), F(100), F(1, 7))
        factory = FuturesAccount
    else:
        a = CreditAccount.open("USDT", F(1000), ("AAA",), (F(100),)).borrow(
            "AAA", F(1, 3)
        )
        factory = CreditAccount
    p = a.payload()
    assert factory.from_payload(p, expected_digest=a.digest) == a
    bad = {**p, "unexpected": True}
    with pytest.raises(ValueError):
        factory.from_payload(bad, expected_digest=content_digest(bad))
    with pytest.raises(ValueError):
        factory.from_payload(p, expected_digest="0" * 64)


def _session():
    return FuturesMarginAccount.open(_account(), dataset_id="d" * 64)


def _intent(s, quantity, *, symbol=0, seq=0, reduce_only=False, tif=TimeInForce.GTC):
    return OrderIntent.create(
        dataset_id=s.dataset_id,
        target_identity=f"target-{seq}-{symbol}",
        execution_policy_digest=s.policy_digest,
        symbol_index=symbol,
        requested_quantity=float(quantity),
        order_type=OrderType.MARKET,
        time_in_force=tif,
        limit_price=None,
        stop_price=None,
        submit_index=seq,
        eligible_index=seq + 1,
        expiry_index=None,
        submission_reference_price=float(s.account.positions[symbol].mark_price),
        decision_equity=float(s.account.equity_quote),
        reduce_only=reduce_only,
    )


def test_directional_margin_and_persistent_reservation():
    s = _session()
    # $1600 long uses 4x (400), same short uses 2x (800).
    long = _intent(s, 8)
    short = _intent(s, -8)
    a = s.reserve(long, price_ceiling=F(100), fee_rate_ceiling=F(1, 100))
    assert a.margin.reserved_initial_quote == 400
    assert a.margin.reserved_fee_quote == 16
    assert a.margin.available_quote == 584
    b = s.reserve(short, price_ceiling=F(100), fee_rate_ceiling=F(1, 100))
    assert b.margin.reserved_initial_quote == 800
    assert b.margin.available_quote == 184
    marked = a.mark((F(120), F(200)), processing_index=1)
    assert marked.margin.reserved_initial_quote == 480
    assert marked.margin.reserved_fee_quote == F(96, 5)
    assert len(marked.order_book.active_orders) == 1
    assert marked.account.wallet_quote == 1000
    assert s.margin.available_quote == 1000


def test_reservation_does_not_release_unfilled_closing_proceeds():
    s = _session()
    a = s.reserve(_intent(s, 18), price_ceiling=F(100), fee_rate_ceiling=F(0))
    b = a.mark((F(100), F(200)), processing_index=1).fill(
        a.order_book.active_orders[0].order_id,
        quantity=18.0,
        price=F(100),
        fee_quote=F(0),
        processing_index=1,
    )
    close = _intent(b, -18, seq=1, reduce_only=True)
    c = b.reserve(close, price_ceiling=F(100), fee_rate_ceiling=F(0))
    assert (
        c.margin.position_initial_quote == 900 and c.margin.reserved_initial_quote == 0
    )
    opening = _intent(c, 3, symbol=1, seq=1)
    with pytest.raises(ValueError, match="margin"):
        c.reserve(opening, price_ceiling=F(200), fee_rate_ceiling=F(0))
    d = c.mark((F(100), F(200)), processing_index=2).fill(
        close.order_id, quantity=-18.0, price=F(100), fee_quote=F(0), processing_index=2
    )
    assert d.margin.available_quote == 1000


def test_partial_fill_releases_only_consumed_reserve_and_cancel_releases_rest():
    s = _session()
    order = _intent(s, 8)
    a = s.reserve(order, price_ceiling=F(100), fee_rate_ceiling=F(1, 100))
    b = a.mark((F(100), F(200)), processing_index=1).fill(
        order.order_id, quantity=3.0, price=F(100), fee_quote=F(3), processing_index=1
    )
    assert b.account.positions[0].quantity == 3
    assert b.account.wallet_quote == 997
    assert b.margin.position_initial_quote == 150
    assert b.margin.reserved_initial_quote == 250
    assert b.margin.reserved_fee_quote == 10
    assert b.order_book.active_orders[0].remaining_quantity == 5
    assert a.order_book.active_orders[0].remaining_quantity == 8
    c = b.mark((F(100), F(200)), processing_index=2).cancel(
        order.order_id, processing_index=2
    )
    assert c.margin.reserved_initial_quote == c.margin.reserved_fee_quote == 0
    assert c.margin.available_quote == 847
    with pytest.raises(ValueError):
        c.reserve(order, price_ceiling=F(100), fee_rate_ceiling=F(0))


def test_fee_price_and_eligibility_fail_without_consuming_reservation():
    s = _session()
    order = _intent(s, 8)
    a = s.reserve(order, price_ceiling=F(100), fee_rate_ceiling=F(1, 100))
    for change in (
        {"price": F(101)},
        {"fee_quote": F(17)},
        {"processing_index": 0},
        {"quantity": -8.0},
    ):
        kwargs = {
            "quantity": 8.0,
            "price": F(100),
            "fee_quote": F(16),
            "processing_index": 1,
        } | change
        with pytest.raises(ValueError):
            a.mark((F(100), F(200)), processing_index=1).fill(order.order_id, **kwargs)
    assert a.account.wallet_quote == 1000 and a.account.positions[0].quantity == 0
    assert a.margin.reserved_initial_quote == 400


def test_ioc_residual_is_released_and_gtc_survives():
    s = _session()
    order = _intent(s, 8, tif=TimeInForce.IOC)
    a = s.reserve(order, price_ceiling=F(100), fee_rate_ceiling=F(0))
    b = a.mark((F(100), F(200)), processing_index=1).fill(
        order.order_id, quantity=3.0, price=F(100), fee_quote=F(0), processing_index=1
    )
    assert not b.order_book.active_orders and b.margin.reserved_initial_quote == 0
    assert b.order_book.terminal_orders[0].terminal_reason == "ioc_remainder"


def test_reduce_only_cannot_reverse_and_margin_deficit_never_auto_floors():
    s = _session()
    order = _intent(s, -8)
    a = s.reserve(order, price_ceiling=F(100), fee_rate_ceiling=F(0))
    b = a.mark((F(100), F(200)), processing_index=1).fill(
        order.order_id, quantity=-8.0, price=F(100), fee_quote=F(0), processing_index=1
    )
    c = b.mark((F(200), F(200)), processing_index=2)
    assert c.account.equity_quote == -600
    assert c.margin.maintenance_breached
    # Explicit reduction still works while insolvent. OrderIntent needs a positive
    # decision equity receipt; prepare closing order before the adverse mark.
    close = _intent(b, 8, seq=1, reduce_only=True)
    d = b.reserve(close, price_ceiling=F(200), fee_rate_ceiling=F(0)).mark(
        (F(200), F(200)), processing_index=2
    )
    e = d.fill(
        close.order_id, quantity=8.0, price=F(200), fee_quote=F(0), processing_index=2
    )
    assert e.account.wallet_quote == -600 and e.account.positions[0].quantity == 0
    assert e.margin.available_quote == 0
    wrong = _intent(b, 9, seq=1, reduce_only=True)
    with pytest.raises(ValueError):
        b.reserve(wrong, price_ceiling=F(200), fee_rate_ceiling=F(0))


def test_reservation_state_roundtrip_rejects_missing_or_extra_order():
    s = _session()
    order = _intent(s, 8)
    a = s.reserve(order, price_ceiling=F(100), fee_rate_ceiling=F(1, 100))
    assert FuturesMarginAccount.from_payload(a.payload(), expected_digest=a.digest) == a
    bad = a.payload() | {"reservations": []}
    with pytest.raises(ValueError):
        FuturesMarginAccount.from_payload(bad, expected_digest=content_digest(bad))


@pytest.mark.parametrize("bad", [F(0), F(-1), F(11), 2.0, True])
def test_leverage_requires_exact_valid_contract(bad):
    with pytest.raises(ValueError):
        LinearContract("AAA", F(1), bad, F(2), F(1, 10))


def test_funding_barrier_survives_restore_and_blocks_all_same_mark_fills():
    s = _session()
    a = s.reserve(_intent(s, 4), price_ceiling=F(100), fee_rate_ceiling=F(0))
    a = a.reserve(_intent(a, 1, symbol=1), price_ceiling=F(200), fee_rate_ceiling=F(0))
    b = a.mark((F(100), F(200)), processing_index=1)
    b = b.fill(
        a.order_book.active_orders[0].order_id,
        quantity=4.0,
        price=F(100),
        fee_quote=F(0),
        processing_index=1,
    )
    c = b.fund("AAA", F(100), F(1, 100), processing_index=1)
    restored = FuturesMarginAccount.from_payload(c.payload(), expected_digest=c.digest)
    assert restored == c and restored.account.wallet_quote == 992
    with pytest.raises(ValueError, match="already applied"):
        restored.fund("AAA", F(100), F(1, 100), processing_index=1)
    with pytest.raises(ValueError, match="funding"):
        restored.fill(
            a.order_book.active_orders[1].order_id,
            quantity=1.0,
            price=F(200),
            fee_quote=F(0),
            processing_index=1,
        )
    d = restored.mark((F(100), F(200)), processing_index=2)
    assert not d.funded_symbols
    e = d.fill(
        a.order_book.active_orders[1].order_id,
        quantity=1.0,
        price=F(200),
        fee_quote=F(0),
        processing_index=2,
    )
    assert e.account.positions[1].quantity == 1


def test_multi_symbol_reservation_revalues_and_refuses_unaffordable_fill():
    s = _session()
    a = s.reserve(_intent(s, 10), price_ceiling=F(100), fee_rate_ceiling=F(0))
    b = a.reserve(_intent(a, -6, symbol=1), price_ceiling=F(200), fee_rate_ceiling=F(0))
    assert b.margin.reserved_initial_quote == 900
    with pytest.raises(ValueError, match="pending"):
        b.reserve(_intent(b, -1), price_ceiling=F(100), fee_rate_ceiling=F(0))
    c = b.mark((F(200), F(200)), processing_index=1)
    assert c.margin.initial_deficit_quote == 400
    with pytest.raises(ValueError, match="actual initial margin"):
        c.fill(
            b.order_book.active_orders[0].order_id,
            quantity=10.0,
            price=F(200),
            fee_quote=F(0),
            processing_index=1,
        )
    assert c.account.wallet_quote == 1000 and c.margin.reserved_initial_quote == 1400


def test_ioc_without_fill_expires_on_next_mark():
    s = _session()
    order = _intent(s, 8, tif=TimeInForce.IOC)
    a = s.reserve(order, price_ceiling=F(100), fee_rate_ceiling=F(0))
    b = a.mark((F(100), F(200)), processing_index=1)
    c = b.mark((F(100), F(200)), processing_index=2)
    assert c.margin.reserved_initial_quote == 0
    assert c.order_book.terminal_orders[0].terminal_reason == "time_in_force_expired"


def test_restored_order_cannot_hide_partial_fill_status():
    s = _session()
    order = _intent(s, 8)
    a = s.reserve(order, price_ceiling=F(100), fee_rate_ceiling=F(0))
    b = a.mark((F(100), F(200)), processing_index=1).fill(
        order.order_id,
        quantity=3.0,
        price=F(100),
        fee_quote=F(0),
        processing_index=1,
    )
    payload = b.payload()
    payload["active_orders"][0]["status"] = "submitted"
    with pytest.raises(ValueError, match="state"):
        FuturesMarginAccount.from_payload(
            payload, expected_digest=content_digest(payload)
        )


def test_maintenance_rate_cannot_exceed_one_at_subunit_leverage():
    with pytest.raises(ValueError, match="maintenance"):
        LinearContract("AAA", F(1), F(1, 2), F(1, 2), F(3, 2))
