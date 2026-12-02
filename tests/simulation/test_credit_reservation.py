"""Credit reservation: no preborrow, no double-spend, exact partial fills."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.orders.model import OrderIntent, OrderType, TimeInForce
from trade_rl.simulation.product_accounts.credit import CreditAccount
from trade_rl.simulation.product_accounts.credit_margin import (
    CreditAdmissionError,
    CreditAssetLimit,
    CreditLimitPolicy,
    CreditMarginAccount,
)
from trade_rl.simulation.product_accounts.credit_reservation import CreditOrderAccount


def _open(*, ratio=F(1), quote_cap=F(1000), base_cap=F(10)):
    ledger = CreditAccount.open("USDT", F(1000), ("AAA", "BBB"), (F(100), F(50)))
    policy = CreditLimitPolicy(
        "USDT",
        (
            CreditAssetLimit("USDT", quote_cap),
            CreditAssetLimit("AAA", base_cap),
            CreditAssetLimit("BBB", F(20)),
        ),
        ratio,
        "a" * 64,
    )
    return CreditOrderAccount.open(
        CreditMarginAccount.open(ledger, policy=policy), dataset_id="b" * 64
    )


def _intent(s, quantity, *, symbol_index=0, tif=TimeInForce.GTC, expiry=None, tag="a"):
    return OrderIntent.create(
        dataset_id=s.dataset_id,
        target_identity=tag,
        execution_policy_digest=s.policy_digest,
        symbol_index=symbol_index,
        requested_quantity=float(quantity),
        order_type=OrderType.MARKET,
        time_in_force=tif,
        limit_price=None,
        stop_price=None,
        submit_index=s.mark_index,
        eligible_index=s.mark_index + 1,
        expiry_index=expiry,
        submission_reference_price=float(
            s.credit.account.balances[symbol_index + 1].mark_price_quote
        ),
        decision_equity=float(s.credit.account.equity_quote),
    )


def _reserve(
    s,
    quantity,
    *,
    symbol_index=0,
    price=F(100),
    fee=F(0),
    auto_borrow=False,
    auto_repay=False,
    tif=TimeInForce.GTC,
    expiry=None,
    tag="a",
):
    intent = _intent(
        s, quantity, symbol_index=symbol_index, tif=tif, expiry=expiry, tag=tag
    )
    return s.reserve(
        intent,
        price_bound=price,
        fee_rate_ceiling=fee,
        auto_borrow=auto_borrow,
        auto_repay=auto_repay,
    )


def _fill(s, quantity, *, price=F(100), fee=F(0), order=0):
    return s.fill(
        s.order_book.active_orders[order].order_id,
        quantity=quantity,
        price=price,
        fee_quote=fee,
        processing_index=s.mark_index,
    )


def test_joint_cash_reservations_do_not_double_spend():
    s = _open()
    a = _reserve(s, 8)
    assert a.snapshot.required_units == (800, 0, 0)
    assert a.snapshot.projected_debt_units == (0, 0, 0)
    assert a.credit == s.credit
    with pytest.raises(CreditAdmissionError):
        _reserve(a, 5, symbol_index=1, price=F(50))
    assert a.credit.account.balance("USDT").free == 1000
    b = _reserve(a, 4, symbol_index=1, price=F(50))
    assert b.snapshot.required_units == (1000, 0, 0)
    with pytest.raises(ValueError):
        _reserve(b, 1)
    c = b.mark((F(100), F(50)), processing_index=1)
    d = _fill(c, F(3))
    assert d.credit.account.balance("USDT").free == 700
    assert d.snapshot.required_units == (700, 0, 0)
    assert d.order_book.active_orders[0].remaining_quantity == 5
    with pytest.raises(ValueError, match="one|already"):
        _fill(d, F(1))
    e = _fill(d, F(4), price=F(50), order=1)
    assert e.credit.account.balance("USDT").free == 500
    assert e.snapshot.required_units == (500, 0, 0)
    f = e.cancel(e.order_book.active_orders[0].order_id, processing_index=1)
    assert f.snapshot.required_units == (0, 0, 0)
    assert f.credit == e.credit


def test_future_sale_proceeds_are_not_credit_and_reserve_is_not_a_loan():
    s = _open()
    a = _reserve(s, -5, auto_borrow=True)
    assert a.snapshot.projected_debt_units == (0, 5, 0)
    assert a.credit.account.liability_value_quote == 0
    assert a.credit.account.balance("USDT").free == 1000
    with pytest.raises(CreditAdmissionError):
        _reserve(a, 21, symbol_index=1, price=F(50))
    with pytest.raises(CreditAdmissionError):
        _reserve(a, 32, symbol_index=1, price=F(50), auto_borrow=True)
    b = _reserve(a, 28, symbol_index=1, price=F(50), auto_borrow=True)
    assert b.snapshot.projected_debt_units == (400, 5, 0)
    assert b.credit.account.liability_value_quote == 0
    c = b.mark((F(100), F(50)), processing_index=1)
    d = _fill(c, F(-2))
    assert d.credit.account.balance("AAA").principal == 2
    assert d.credit.account.balance("USDT").free == 1200
    assert d.snapshot.projected_debt_units == (200, 5, 0)
    assert d.credit.account.fees_quote == 0


def test_price_fee_bounds_and_partial_financing():
    s = _reserve(_open(), 15, price=F(105), fee=F(1, 100), auto_borrow=True)
    assert s.snapshot.required_units[0] == F(6363, 4)
    assert s.snapshot.projected_debt_units[0] == F(2363, 4)
    assert s.snapshot.worst_equity_quote == F(3637, 4)
    a = s.mark((F(100), F(50)), processing_index=1)
    for price, fee in ((F(106), F(0)), (F(100), F(13))):
        with pytest.raises(CreditAdmissionError):
            _fill(a, F(12), price=price, fee=fee)
    assert a.credit.account.liability_value_quote == 0
    b = _fill(a, F(12), fee=F(12))
    assert b.credit.account.balance("USDT").principal == 212
    assert b.credit.account.balance("AAA").free == 12
    assert b.credit.account.equity_quote == 988
    assert b.snapshot.projected_debt_units[0] == F(10603, 20)
    assert b.snapshot.required_units[0] == F(6363, 20)


def test_ioc_partial_and_expiration_release_only_unfilled_commitment():
    s = _reserve(_open(), 5, tif=TimeInForce.IOC)
    a = s.mark((F(100), F(50)), processing_index=1)
    b = _fill(a, F(2))
    assert not b.order_book.active_orders
    assert b.snapshot.required_units == (0, 0, 0)
    assert b.order_book.terminal_orders[-1].remaining_quantity == 3
    assert b.order_book.terminal_orders[-1].terminal_reason == "ioc_remainder"
    assert b.credit.account.balance("AAA").free == 2
    c = s.mark((F(100), F(50)), processing_index=2)
    assert not c.order_book.active_orders
    assert c.credit.account.balance("USDT").free == 1000


def test_adverse_marks_and_interest_preserve_debt_and_pending_deficits():
    s = _reserve(_open(), -5, auto_borrow=True)
    a = _fill(s.mark((F(100), F(50)), processing_index=1), F(-5))
    b = _reserve(a, -1, auto_borrow=True, tag="next")
    c = b.mark((F(200), F(50)), processing_index=2)
    assert not c.credit.within_limits
    assert not c.snapshot.can_admit
    assert c.credit.account.balance("AAA").principal == 5
    with pytest.raises(CreditAdmissionError):
        _fill(c, F(-1), price=F(200))
    d = c.accrue("AAA", F(1, 10), F(1, 2), processing_index=2)
    assert d.credit.account.balance("AAA").interest == F(1, 4)
    with pytest.raises(ValueError, match="already"):
        d.accrue("AAA", F(1, 10), F(1, 2), processing_index=2)
    e = d.cancel(d.order_book.active_orders[0].order_id, processing_index=2)
    assert e.credit == d.credit and not e.snapshot.can_admit
    assert not e.reservations


def test_sell_floor_and_interest_first_repayment():
    s = _reserve(_open(), -5, auto_borrow=True, price=F(95), fee=F(1, 100))
    a = s.mark((F(100), F(50)), processing_index=1)
    with pytest.raises(CreditAdmissionError):
        _fill(a, F(-5), price=F(94))
    a = _fill(a, F(-5))
    b = a.accrue("AAA", F(1, 10), F(1, 2), processing_index=1)
    b = _reserve(b, 2, auto_repay=True, tag="cover")
    c = _fill(b.mark((F(100), F(50)), processing_index=2), F(2))
    assert c.credit.account.balance("AAA").interest == 0
    assert c.credit.account.balance("AAA").principal == F(13, 4)
    assert c.credit.account.balance("AAA").free == 0


def test_checkpoint_binds_exact_orders_and_policy():
    a = _reserve(_open(), 5, fee=F(1, 100))
    a = _fill(a.mark((F(100), F(50)), processing_index=1), F(2), fee=F(1))
    p = a.payload()
    assert (
        CreditOrderAccount.from_payload(
            p, expected_digest=a.digest, expected_policy_digest=a.policy_digest
        )
        == a
    )
    with pytest.raises(ValueError):
        CreditOrderAccount.from_payload(
            p, expected_digest=a.digest, expected_policy_digest="f" * 64
        )
    tampered = {**p, "reservations": []}
    with pytest.raises(ValueError):
        CreditOrderAccount.from_payload(
            tampered,
            expected_digest=content_digest(tampered),
            expected_policy_digest=a.policy_digest,
        )
    assert a.credit.account.fees_quote == 1


def test_fill_rejects_foreign_order_clock_and_exact_overfill():
    s = _reserve(_open(), 5)
    with pytest.raises(ValueError):
        _fill(s, F(1))
    a = s.mark((F(100), F(50)), processing_index=1)
    before = a.digest
    for quantity in (F(-1), F(6), F(0), F(1, 3)):
        with pytest.raises(ValueError):
            _fill(a, quantity)
    with pytest.raises(ValueError):
        a.reserve(
            replace(_intent(a, 1, symbol_index=1), dataset_id="f" * 64),
            price_bound=F(50),
            fee_rate_ceiling=F(0),
        )
    assert a.digest == before
    assert a.credit.account.balances == s.credit.account.balances


def test_ioc_capacity_finds_largest_affordable_lot_after_revaluation():
    s = _reserve(_open(), -10, auto_borrow=True, tif=TimeInForce.IOC)
    a = s.mark((F(150), F(50)), processing_index=1)
    assert not a.snapshot.can_admit
    result = a.fill_available(
        a.order_book.active_orders[0].order_id,
        price=F(150),
        fee_rate=F(0),
        lot_size=F(1),
        max_executable_quantity=F(10),
        processing_index=1,
    )
    assert result.outcome == "filled"
    assert result.filled_quantity == -6
    assert result.after.credit.account.balance("AAA").debt == 6
    assert result.after.credit.account.balance("USDT").free == 1900
    assert result.after.credit.account.equity_quote == 1000
    assert not result.after.reservations
    assert result.after.order_book.terminal_orders[-1].remaining_quantity == -4
    assert a.credit.account.liability_value_quote == 0


def test_capacity_search_preserves_other_pending_cash_and_gtc_when_unaffordable():
    s = _reserve(_open(), 8)
    s = _reserve(s, 8, symbol_index=1, price=F(50), auto_borrow=True)
    # The auto-financed order must not consume another order's cash-only reserve.
    a = s.mark((F(100), F(50)), processing_index=1)
    r = a.fill_available(
        a.order_book.active_orders[1].order_id,
        price=F(50),
        fee_rate=F(0),
        lot_size=F(1),
        max_executable_quantity=F(8),
        processing_index=1,
    )
    assert r.filled_quantity == 4
    assert r.after.credit.account.balance("USDT").free == 800
    assert r.after.snapshot.cash_only_units[0] == 800
    assert r.after.snapshot.projected_debt_units[0] == 200
    b = r.after.mark((F(100), F(50)), processing_index=2)
    r2 = b.fill_available(
        b.order_book.active_orders[1].order_id,
        price=F(50),
        fee_rate=F(0),
        lot_size=F(1),
        max_executable_quantity=F(4),
        processing_index=2,
    )
    assert r2.outcome == "unaffordable"
    assert r2.filled_quantity == 0 and r2.after == b


def test_zero_capacity_ioc_expires_without_fee_or_borrow():
    s = _reserve(_open(), -2, auto_borrow=True, tif=TimeInForce.IOC)
    a = s.mark((F(100), F(50)), processing_index=1)
    r = a.fill_available(
        a.order_book.active_orders[0].order_id,
        price=F(100),
        fee_rate=F(0),
        lot_size=F(1),
        max_executable_quantity=F(1, 2),
        processing_index=1,
    )
    assert r.outcome == "no_capacity" and r.filled_quantity == r.fee_quote == 0
    assert r.after.credit == a.credit
    assert not r.after.reservations
    assert r.after.order_book.terminal_orders[-1].terminal_reason == "ioc_no_capacity"


def test_capacity_search_bound_and_structural_errors_propagate():
    s = _reserve(_open(), 10)
    a = s.mark((F(100), F(50)), processing_index=1)
    kwargs = dict(
        price=F(100),
        fee_rate=F(0),
        lot_size=F(1, 1000),
        max_executable_quantity=F(10),
        processing_index=1,
    )
    order_id = a.order_book.active_orders[0].order_id
    with pytest.raises(ValueError, match="bound"):
        a.fill_available(order_id, **kwargs)
    with pytest.raises(ValueError, match="decimal"):
        a.fill_available(order_id, **(kwargs | {"lot_size": F(1, 3)}))
    with pytest.raises(ValueError, match="current"):
        a.fill_available(order_id, **(kwargs | {"processing_index": 2}))
    assert a.credit.account.balance("USDT").free == 1000


def test_restore_rejects_forged_terminal_completion_even_with_new_digest():
    from trade_rl.artifacts.canonical import to_json_value
    from trade_rl.simulation.orders.model import OrderStatus

    s = _reserve(_open(), 5, tif=TimeInForce.IOC)
    s = _fill(s.mark((F(100), F(50)), processing_index=1), F(2))
    bad_order = replace(
        s.order_book.terminal_orders[-1],
        status=OrderStatus.FILLED,
        terminal_reason="filled",
    )
    payload = s.payload() | {"terminal_orders": [to_json_value(bad_order)]}
    with pytest.raises(ValueError, match="terminal order"):
        CreditOrderAccount.from_payload(
            payload,
            expected_digest=content_digest(payload),
            expected_policy_digest=s.policy_digest,
        )


def test_ioc_partial_cannot_remain_active_after_restore():
    from trade_rl.simulation.orders.model import OrderBookState

    s = _reserve(_open(), 5, tif=TimeInForce.IOC)
    s = s.mark((F(100), F(50)), processing_index=1)
    order = s.order_book.active_orders[0].apply_fill(
        quantity=2.0,
        notional=200.0,
        processing_index=1,
    )
    with pytest.raises(ValueError, match="active credit"):
        replace(s, order_book=OrderBookState((order,), ()))


@pytest.mark.parametrize("mark", [100, 125, 150, 200])
@pytest.mark.parametrize("capacity", [0, 2, 7, 10])
@pytest.mark.parametrize("fee_rate", [F(0), F(1, 100)])
def test_affordable_ioc_search_exact_independent_oracle(mark, capacity, fee_rate):
    # Reserve at 100, with fee headroom; at execution, value and borrow
    # headroom depend on the new mark and actual paid fee.
    s = _reserve(_open(), -8, auto_borrow=True, tif=TimeInForce.IOC, fee=F(1, 100))
    s = s.mark((F(mark), F(50)), processing_index=1)
    possible = [
        q
        for q in range(1, min(8, capacity) + 1)
        if q * mark <= 1000 - q * mark * fee_rate
    ]
    expected = max(possible, default=0)
    result = s.fill_available(
        s.order_book.active_orders[0].order_id,
        price=F(mark),
        fee_rate=fee_rate,
        lot_size=F(1),
        max_executable_quantity=F(capacity),
        processing_index=1,
    )
    assert result.filled_quantity == -expected
    assert result.after.credit.account.balance("AAA").debt == expected
    assert result.after.credit.account.equity_quote == 1000 - expected * mark * fee_rate
    assert not result.after.reservations


def test_non_native_ioc_enum_cannot_bypass_expiry():
    s = _open()
    intent = _intent(s, 5, tif=TimeInForce.IOC)
    # StrEnum equality makes this look canonical to a dataclass comparison,
    # but identity-based IOC transitions would treat it as GTC.
    forged = replace(intent, time_in_force=TimeInForce.IOC.value)
    assert forged == intent and type(forged.time_in_force) is str
    with pytest.raises(ValueError, match="native|intent"):
        s.reserve(forged, price_bound=F(100), fee_rate_ceiling=F(0))


@pytest.mark.parametrize("start", [-3, -1, 0, 1, 3])
@pytest.mark.parametrize("requested", [-4, -2, 2, 4])
@pytest.mark.parametrize("cap", [F(0), F(1, 4), F(1, 2)])
@pytest.mark.parametrize("fee_rate", [F(0), F(1, 100)])
def test_credit_fill_limits_match_independent_lot_oracle(
    start, requested, cap, fee_rate
):
    from trade_rl.simulation.product_accounts.credit_reservation import (
        CreditFillLimits,
        verify_credit_capacity_fill,
    )

    a = _open()
    if start:
        a = replace(
            a,
            credit=a.credit.trade(
                "AAA", F(start), F(100), F(0), auto_borrow=True, auto_repay=True
            ),
        )
    mark = F(105)
    price = F(106 if requested > 0 else 104)
    a = _reserve(
        a,
        requested,
        price=price if requested > 0 else min(price, F(100)),
        fee=fee_rate,
        auto_borrow=True,
        auto_repay=True,
        tif=TimeInForce.IOC,
        expiry=1,
    )
    before = a.mark((mark, F(50)), processing_index=1)
    limits = CreditFillLimits(cap, cap)
    result = before.fill_available(
        before.order_book.active_orders[0].order_id,
        price=price,
        fee_rate=fee_rate,
        lot_size=F(1),
        max_executable_quantity=F(3),
        processing_index=1,
        fill_limits=limits,
    )
    cash = 1000 - start * 100
    expected = F(0)
    # Independent signed-inventory/cash arithmetic and exhaustive integer lots.
    for count in range(min(abs(requested), 3), 0, -1):
        q = F(count if requested > 0 else -count)
        inventory = start + q
        fee = abs(q) * price * fee_rate
        equity = cash - q * price - fee + inventory * mark
        reduction = abs(inventory) < abs(start) and inventory * start >= 0
        if reduction or (equity > 0 and abs(inventory) * mark <= cap * equity):
            expected = q
            break
    assert result.filled_quantity == expected
    assert result.fee_quote == abs(expected) * price * fee_rate
    ledger = result.after.credit.account
    assert ledger.balance("AAA").free - ledger.balance("AAA").debt == start + expected
    assert ledger.equity_quote == (
        cash - expected * price - result.fee_quote + (start + expected) * mark
    )
    assert not result.after.order_book.active_orders
    assert (
        verify_credit_capacity_fill(
            before, result.payload(), expected_digest=result.digest, fill_limits=limits
        )
        == result
    )
    with pytest.raises(ValueError):
        verify_credit_capacity_fill(
            before, result.payload(), expected_digest=result.digest
        )
