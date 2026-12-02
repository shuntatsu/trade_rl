"""Independent rational credit-liquidation cash/debt oracles."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_credit_reservation import _open, _reserve
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts.credit_liquidation import (
    CreditLiquidationRule,
    liquidate_credit,
    verify_credit_liquidation,
)
from trade_rl.simulation.product_accounts.credit_reservation import (
    verify_credit_capacity_fill,
)


def _rule(s, *, asset="AAA", ratio=F(1, 2), fees=(F(0), F(0)), lot=F(1)):
    return CreditLiquidationRule(
        dataset_id=s.dataset_id,
        reservation_policy_digest=s.policy_digest,
        source_digest="c" * 64,
        asset=asset,
        minimum_equity_per_debt=ratio,
        lot_size=lot,
        execution_fee_rate=fees[0],
        liquidation_fee_rate=fees[1],
        valid_from_index=0,
        valid_until_index=100,
    )


def _liquidate(s, *, rule=None, side="buy_to_cover", price=F(300), capacity=F(10)):
    rule = rule or _rule(s)
    return liquidate_credit(
        s,
        rule,
        expected_rule_digest=rule.digest,
        side=side,
        price=price,
        max_executable_quantity=capacity,
        processing_index=s.mark_index,
    )


def _short():
    s = _open()
    credit = s.credit.trade("AAA", F(-5), F(100), F(0), auto_borrow=True)
    return replace(s, credit=credit)


def test_initial_breach_is_not_maintenance_breach():
    s = _short().mark((F(210), F(50)), processing_index=1)
    assert not s.credit.within_limits
    # Equity 450, debt 1050 -> maintenance threshold 1/3 * 1050 = 350.
    with pytest.raises(ValueError, match="maintenance"):
        _liquidate(s, rule=_rule(s, ratio=F(1, 3)), price=F(210))


def test_cover_minimum_strictly_restoring_lots_and_cancel_reservations():
    s = _short()
    s = _reserve(s, 1, symbol_index=1, price=F(50))
    s = s.mark((F(250), F(50)), processing_index=1)
    # Equity=250, debt=1250. With no fees, 3 lots leaves 500 debt
    # and equality is breached; 4 leaves 250 debt and is healthy.
    r = _liquidate(s, price=F(250))
    assert r.filled_quantity == 4
    assert r.after.credit.account.equity_quote == 250
    assert r.after.credit.account.balance("AAA").debt == 1
    assert r.after.credit.account.balance("USDT").free == 500
    assert r.status == "restored"
    assert r.cancelled_order_ids == (s.order_book.active_orders[0].order_id,)
    assert not r.after.reservations
    assert r.after.liquidation_attempted
    with pytest.raises(ValueError, match="already"):
        _liquidate(r.after, price=F(250))
    with pytest.raises(ValueError, match="liquidation"):
        _reserve(r.after, 1)
    assert s.credit.account.balance("AAA").debt == 5
    assert not s.liquidation_attempted


def test_adverse_cover_preserves_residual_liability_and_exact_fees():
    s = _short().mark((F(350), F(50)), processing_index=1)
    rule = _rule(s, fees=(F(1, 100), F(1, 100)))
    r = _liquidate(s, rule=rule, price=F(360))
    assert r.filled_quantity == 4  # 4*360*1.02=1468.8; no new borrowing
    assert r.execution_fee_quote == F(72, 5)
    assert r.liquidation_fee_quote == F(72, 5)
    assert r.after.credit.account.fees_quote == F(144, 5)
    assert r.after.credit.account.balance("USDT").free == F(156, 5)
    assert r.after.credit.account.balance("AAA").debt == 1
    assert r.after.credit.account.equity_quote == F(-1594, 5)
    assert r.status == "still_breached"
    assert r.residual_liability_quote == 350


def test_sell_collateral_repay_quote_debt_and_no_phantom_gain():
    s = _open()
    s = replace(s, credit=s.credit.trade("AAA", F(20), F(100), F(0), auto_borrow=True))
    s = s.mark((F(60), F(50)), processing_index=1)
    # Equity 200, quote debt 1000, sell at mark. q=10 reaches equality
    # (200 vs 400/2), q=11 first restores.
    r = _liquidate(s, side="sell_collateral", price=F(60), capacity=F(20))
    assert r.filled_quantity == -11
    assert r.after.credit.account.balance("AAA").free == 9
    assert r.after.credit.account.balance("USDT").debt == 340
    assert r.after.credit.account.balance("USDT").free == 0
    assert r.after.credit.account.equity_quote == 200
    assert r.status == "restored"


def test_same_asset_sweep_cures_without_fabricating_fill():
    s = _open()
    s = replace(s, credit=s.credit.borrow("AAA", F(5)).borrow("USDT", F(500)))
    # Interest on previously borrowed units leaves an observed breach.
    s = s.accrue("AAA", F(1), F(1), processing_index=0)
    assert not s.credit.within_limits
    s = s.mark((F(100), F(50)), processing_index=1)
    r = _liquidate(s, price=F(100), capacity=F(0))
    assert r.filled_quantity == 0
    assert r.swept_repayments == (("USDT", F(500)), ("AAA", F(5)))
    assert r.after.credit.account.balance("AAA").interest == 0
    assert r.after.credit.account.balance("AAA").principal == 5
    assert r.after.credit.account.equity_quote == 500
    assert r.status == "restored"


def test_zero_capacity_keeps_debt_and_cancelled_orders():
    s = _short().mark((F(300), F(50)), processing_index=1)
    r = _liquidate(s, price=F(300), capacity=F(1, 2))
    assert r.filled_quantity == r.execution_fee_quote == r.liquidation_fee_quote == 0
    assert r.after.credit == s.credit
    assert r.status == "still_breached"
    assert r.after.liquidation_attempted
    after = r.after.mark((F(300), F(50)), processing_index=2)
    assert not after.liquidation_attempted


def test_liquidation_restore_and_receipt_verification():
    from trade_rl.simulation.product_accounts.credit_reservation import (
        CreditOrderAccount,
    )

    s = _short().mark((F(250), F(50)), processing_index=1)
    rule = _rule(s)
    r = _liquidate(s, rule=rule, price=F(250))
    assert (
        verify_credit_liquidation(
            s,
            rule,
            r.payload(),
            expected_rule_digest=rule.digest,
            expected_digest=r.digest,
        )
        == r
    )
    assert (
        CreditOrderAccount.from_payload(
            r.after.payload(),
            expected_digest=r.after.digest,
            expected_policy_digest=r.after.policy_digest,
        )
        == r.after
    )
    changed = r.payload() | {"filled_quantity": "5"}
    with pytest.raises(ValueError):
        verify_credit_liquidation(
            s,
            rule,
            changed,
            expected_rule_digest=rule.digest,
            expected_digest=content_digest(changed),
        )


def test_liquidation_refuses_bad_policy_time_price_and_pin():
    s = _short().mark((F(250), F(50)), processing_index=1)
    rule = _rule(s)
    with pytest.raises(ValueError, match="price"):
        _liquidate(s, rule=rule, price=F(249))
    for bad in (
        replace(rule, dataset_id="f" * 64),
        replace(rule, valid_from_index=2),
        replace(rule, minimum_equity_per_debt=F(2)),
    ):
        with pytest.raises(ValueError):
            _liquidate(s, rule=bad, price=F(250))
    with pytest.raises(ValueError, match="digest"):
        liquidate_credit(
            s,
            rule,
            expected_rule_digest="f" * 64,
            side="buy_to_cover",
            price=F(250),
            max_executable_quantity=F(5),
            processing_index=1,
        )


def test_capacity_receipt_replay_binds_original_state():
    s = _reserve(_open(), -2, auto_borrow=True)
    s = s.mark((F(100), F(50)), processing_index=1)
    r = s.fill_available(
        s.order_book.active_orders[0].order_id,
        price=F(100),
        fee_rate=F(0),
        lot_size=F(1),
        max_executable_quantity=F(1),
        processing_index=1,
    )
    assert verify_credit_capacity_fill(s, r.payload(), expected_digest=r.digest) == r
    bad = r.payload() | {"filled_quantity": "-2"}
    with pytest.raises(ValueError):
        verify_credit_capacity_fill(s, bad, expected_digest=content_digest(bad))


@pytest.mark.parametrize("mark", [250, 300, 350])
@pytest.mark.parametrize("slippage", [0, 10, 25])
@pytest.mark.parametrize("fee_rate", [F(0), F(1, 50), F(1, 20)])
@pytest.mark.parametrize("capacity", [0, 1, 3, 10])
def test_cover_lot_search_matches_independent_cash_oracle(
    mark, slippage, fee_rate, capacity
):
    s = _short().mark((F(mark), F(50)), processing_index=1)
    price = F(mark + slippage)
    rule = _rule(s, fees=(fee_rate / 2, fee_rate / 2))
    lots = min(5, capacity, F(1500) // (price * (1 + fee_rate)))

    def equations(q):
        cash = 1500 - q * price * (1 + fee_rate)
        debt = F((5 - q) * mark)
        return cash, debt, cash - debt

    cures = [
        q
        for q in range(1, lots + 1)
        if equations(q)[1] == 0 or equations(q)[2] > equations(q)[1] / 2
    ]
    expected = cures[0] if cures else lots
    # Use exact rational oracle even at equality (all inputs above are rational).
    r = _liquidate(s, rule=rule, price=price, capacity=F(capacity))
    assert r.filled_quantity == expected
    cash, debt, equity = equations(expected)
    assert r.after.credit.account.balance("USDT").free == cash
    assert r.residual_liability_quote == debt
    assert r.after.credit.account.equity_quote == equity
    assert (
        r.execution_fee_quote + r.liquidation_fee_quote == expected * price * fee_rate
    )


def _mixed_collateral():
    from trade_rl.simulation.product_accounts.credit import CreditBalance

    s = _open()
    ledger = replace(
        s.credit.account,
        balances=(
            CreditBalance("USDT", F(0), F(600), F(0), F(1)),
            CreditBalance("AAA", F(20), F(0), F(0), F(100)),
            CreditBalance("BBB", F(0), F(16), F(0), F(50)),
        ),
    )
    return replace(s, credit=replace(s.credit, account=ledger))


@pytest.mark.parametrize("price", [F(70), F(80), F(90), F(100)])
@pytest.mark.parametrize("rate", [F(0), F(1, 100), F(1, 20)])
@pytest.mark.parametrize("cap", [0, 3, 9, 20])
def test_collateral_sell_search_matches_independent_piecewise_oracle(price, rate, cap):
    s = _mixed_collateral()
    rule = _rule(s, fees=(rate, F(0)))

    def equations(q):
        proceeds = q * price * (1 - rate)
        debt = max(F(0), 600 - proceeds) + 800
        equity = 600 - q * (100 - price * (1 - rate))
        cash = max(F(0), proceeds - 600)
        return cash, debt, equity

    cures = [q for q in range(1, cap + 1) if equations(q)[2] > equations(q)[1] / 2]
    expected = cures[0] if cures else cap
    r = _liquidate(s, rule=rule, side="sell_collateral", price=price, capacity=F(cap))
    cash, debt, equity = equations(expected)
    assert r.filled_quantity == -expected
    assert r.after.credit.account.balance("USDT").free == cash
    assert r.after.credit.account.balance("AAA").free == 20 - expected
    assert r.residual_liability_quote == debt
    assert r.after.credit.account.equity_quote == equity
    assert r.after.credit.account.balance("BBB") == s.credit.account.balance("BBB")


def test_interior_only_cure_and_exact_residual_debt():
    s = _mixed_collateral()
    r = _liquidate(s, side="sell_collateral", price=F(80), capacity=F(20))
    assert r.filled_quantity == -6 and r.status == "restored"
    # The full 20-lot sale has equity 200, remaining debt 800: still breached.
    s = _short().mark((F(300), F(50)), processing_index=1)
    r = _liquidate(s, price=F(375))
    assert r.filled_quantity == 4
    assert r.residual_liability_quote == 300
    assert r.after.credit.account.equity_quote == -300
    assert r.status == "residual_debt"
    assert all(not b.free for b in r.after.credit.account.balances)


def test_rule_restores_and_maintenance_is_strictly_below_initial_boundary():
    s = _short().mark((F(250), F(50)), processing_index=1)
    rule = _rule(s)
    assert (
        CreditLiquidationRule.from_payload(rule.payload(), expected_digest=rule.digest)
        == rule
    )
    with pytest.raises(ValueError):
        _liquidate(s, rule=replace(rule, minimum_equity_per_debt=F(1)), price=F(250))
