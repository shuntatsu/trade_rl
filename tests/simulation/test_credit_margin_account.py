"""Exact local credit admission, automatic financing and repayment oracles."""

from fractions import Fraction as F

import pytest

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts.credit import CreditAccount
from trade_rl.simulation.product_accounts.credit_margin import (
    CreditAssetLimit,
    CreditLimitPolicy,
    CreditMarginAccount,
)


def _policy(*, quote_cap=F(1000), base_cap=F(10), ratio=F(1)):
    return CreditLimitPolicy(
        "USDT",
        (CreditAssetLimit("USDT", quote_cap), CreditAssetLimit("AAA", base_cap)),
        ratio,
        "a" * 64,
    )


def _open(**kwargs):
    return CreditMarginAccount.open(
        CreditAccount.open("USDT", F(1000), ("AAA",), (F(100),)),
        policy=_policy(**kwargs),
    )


def test_manual_borrow_exact_asset_and_total_limits():
    a = _open()
    b = a.borrow("USDT", F(600)).borrow("AAA", F(4))
    assert b.account.liability_value_quote == 1000
    assert b.account.equity_quote == 1000
    assert b.within_limits
    for asset in ("USDT", "AAA"):
        with pytest.raises(ValueError, match="credit limits"):
            b.borrow(asset, F(1, 100))
    with pytest.raises(ValueError, match="credit limits"):
        _open(quote_cap=F(100)).borrow("USDT", F(101))
    assert a.account.liability_value_quote == 0


def test_auto_buy_borrows_only_actual_fee_adjusted_shortfall():
    a = _open()
    b = a.trade("AAA", F(15), F(100), F(5), auto_borrow=True)
    assert b.account.balance("USDT").free == 0
    assert b.account.balance("USDT").principal == 505
    assert b.account.balance("AAA").free == 15
    assert b.account.equity_quote == 995
    assert b.within_limits
    with pytest.raises(ValueError, match="balance"):
        a.trade("AAA", F(15), F(100), F(5))
    with pytest.raises(ValueError, match="credit limits"):
        a.trade("AAA", F(20), F(100), F(1), auto_borrow=True)
    assert a.account.balance("USDT").free == 1000


def test_auto_short_cover_repays_received_units_interest_first():
    a = _open().trade("AAA", F(-5), F(100), F(2), auto_borrow=True)
    assert a.account.balance("AAA").principal == 5
    assert a.account.balance("USDT").free == 1498
    b = a.accrue("AAA", F(1, 10), F(1, 2)).mark((F(80),))
    assert b.account.balance("AAA").interest == F(1, 4)
    c = b.trade("AAA", F(2), F(80), F(3), auto_repay=True)
    assert c.account.balance("AAA").interest == 0
    assert c.account.balance("AAA").principal == F(13, 4)
    assert c.account.balance("AAA").free == 0
    assert c.account.equity_quote == b.account.equity_quote - 3
    d = c.trade("AAA", F(13, 4), F(80), F(1), auto_repay=True)
    assert d.account.balance("AAA").debt == 0
    assert d.account.balance("USDT").free == d.account.equity_quote == 1074


def test_auto_repay_quote_uses_net_received_proceeds_not_existing_cash():
    a = _open().borrow("USDT", F(200)).trade("AAA", F(5), F(100), F(0))
    b = a.trade("AAA", F(-1), F(100), F(5), auto_repay=True)
    assert b.account.balance("USDT").principal == 105
    assert b.account.balance("USDT").free == 700
    assert b.account.equity_quote == 995


def test_no_debt_created_when_cash_or_inventory_is_sufficient():
    a = _open().trade("AAA", F(2), F(100), F(5), auto_borrow=True)
    b = a.trade("AAA", F(-1), F(100), F(3), auto_borrow=True)
    assert b.account.liability_value_quote == 0
    assert b.account.equity_quote == 992


def test_sale_fee_can_require_quote_financing_in_addition_to_base():
    a = _open(ratio=F(10)).trade("AAA", F(10), F(100), F(0))
    with pytest.raises(ValueError, match="credit limits"):
        a.trade("AAA", F(-11), F(100), F(1101), auto_borrow=True)
    assert a.account.equity_quote == 1000


def test_fee_or_adverse_fill_can_cross_limit_even_without_new_borrow():
    a = _open().borrow("USDT", F(1000))
    with pytest.raises(ValueError, match="credit limits"):
        a.trade("AAA", F(1), F(100), F(1))
    with pytest.raises(ValueError, match="credit limits"):
        a.trade("AAA", F(1), F(101), F(0))
    assert a.account.equity_quote == 1000


def test_mark_and_interest_can_breach_but_no_new_debt_and_repay_allowed():
    a = _open().trade("AAA", F(-5), F(100), F(0), auto_borrow=True)
    b = a.mark((F(200),))
    assert b.account.equity_quote == 500 and not b.within_limits
    with pytest.raises(ValueError, match="credit limits"):
        b.borrow("USDT", F(1))
    with pytest.raises(ValueError, match="credit limits"):
        b.trade("AAA", F(-1), F(200), F(0), auto_borrow=True)
    c = b.trade("AAA", F(1), F(200), F(1), auto_repay=True)
    assert not c.within_limits and c.account.balance("AAA").debt == 4
    d = c.trade("AAA", F(2), F(200), F(1), auto_repay=True)
    assert d.within_limits
    e = _open(quote_cap=F(100)).borrow("USDT", F(100))
    f = e.accrue("USDT", F(1, 10), F(1))
    assert not f.within_limits
    assert f.repay("USDT", F(10)).within_limits


def test_breached_account_no_new_borrow_even_if_receiving_other_debt():
    a = _open(ratio=F(1)).trade("AAA", F(-5), F(100), F(0), auto_borrow=True)
    b = a.mark((F(300),))
    assert not b.within_limits
    with pytest.raises(ValueError, match="credit limits"):
        b.trade("AAA", F(5), F(300), F(1), auto_borrow=True, auto_repay=True)
    assert b.account.balance("AAA").principal == 5


def test_zero_debt_policy_is_cash_only_and_rejects_financing():
    a = _open(ratio=F(0))
    assert a.trade("AAA", F(10), F(100), F(0)).within_limits
    with pytest.raises(ValueError, match="credit limits"):
        a.borrow("USDT", F(1))


def test_restore_binds_policy_and_preserves_mark_breach():
    a = _open().trade("AAA", F(-5), F(100), F(0), auto_borrow=True).mark((F(300),))
    p = a.payload()
    assert (
        CreditMarginAccount.from_payload(
            p, expected_digest=a.digest, expected_policy_digest=a.policy.digest
        )
        == a
    )
    with pytest.raises(ValueError, match="policy"):
        CreditMarginAccount.from_payload(
            p,
            expected_digest=a.digest,
            expected_policy_digest=_policy(ratio=F(2)).digest,
        )
    bad = {**p, "extra": 0}
    with pytest.raises(ValueError):
        CreditMarginAccount.from_payload(
            bad,
            expected_digest=content_digest(bad),
            expected_policy_digest=a.policy.digest,
        )
    legacy = a.account.payload()
    assert (
        CreditAccount.from_payload(legacy, expected_digest=a.account.digest)
        == a.account
    )


@pytest.mark.parametrize("bad", [F(-1), 1, 1.0, True])
def test_limits_require_bounded_native_fraction(bad):
    with pytest.raises(ValueError):
        CreditAssetLimit("AAA", bad)
    with pytest.raises(ValueError):
        _policy(ratio=bad)


def test_policy_rejects_roster_drift_and_non_native_flags():
    a = _open()
    with pytest.raises(ValueError, match="roster"):
        CreditMarginAccount.open(
            a.account,
            policy=CreditLimitPolicy(
                "USDT",
                (CreditAssetLimit("USDT", F(100)), CreditAssetLimit("BBB", F(1))),
                F(1),
                "a" * 64,
            ),
        )
    for kwargs in ({"auto_borrow": 1}, {"auto_repay": "yes"}):
        with pytest.raises(ValueError, match="bool"):
            a.trade("AAA", F(1), F(100), F(0), **kwargs)


@pytest.mark.parametrize("quantity", [F(-12), F(-8), F(-1), F(1), F(8), F(12)])
@pytest.mark.parametrize("price", [F(80), F(100), F(120)])
@pytest.mark.parametrize("fee", [F(0), F(5), F(100)])
def test_fresh_auto_fills_match_independent_exact_oracle(quantity, price, fee):
    # Independent cash-flow equations from a debt-free, cash-only opening.
    base_debt = max(F(0), -quantity)
    net_cash = F(1000) - quantity * price - fee
    quote_debt = max(F(0), -net_cash)
    equity = F(1000) + quantity * (100 - price) - fee
    liability = quote_debt + base_debt * 100
    permitted = (
        base_debt <= 10 and quote_debt <= 1000 and liability <= max(F(0), equity)
    )
    a = _open()
    if not permitted:
        with pytest.raises(ValueError, match="credit limits"):
            a.trade("AAA", quantity, price, fee, auto_borrow=True)
    else:
        b = a.trade("AAA", quantity, price, fee, auto_borrow=True)
        assert b.account.balance("AAA").free == max(F(0), quantity)
        assert b.account.balance("AAA").debt == base_debt
        assert b.account.balance("USDT").free == max(F(0), net_cash)
        assert b.account.balance("USDT").debt == quote_debt
        assert b.account.equity_quote == equity
        assert b.account.liability_value_quote == liability
        assert b.account.fees_quote == fee
    assert a.account.revision == 0


def test_two_asset_financing_only_covers_actual_missing_units():
    policy = CreditLimitPolicy(
        "USDT",
        (
            CreditAssetLimit("USDT", F(1000)),
            CreditAssetLimit("AAA", F(10)),
            CreditAssetLimit("BBB", F(0)),
        ),
        F(1),
        "b" * 64,
    )
    a = CreditMarginAccount.open(
        CreditAccount.open("USDT", F(1000), ("AAA", "BBB"), (F(100), F(50))),
        policy=policy,
    ).trade("BBB", F(20), F(50), F(0))
    b = a.trade("AAA", F(-1), F(100), F(110), auto_borrow=True, auto_repay=True)
    assert b.account.balance("AAA").principal == 1
    assert b.account.balance("USDT").principal == 10
    assert b.account.balance("USDT").free == 0
    assert b.account.balance("BBB").free == 20
    assert b.account.liability_value_quote == 110
    assert b.account.equity_quote == 890
    assert b.account.fees_quote == 110


def test_restore_rejects_rehashed_policy_tampering():
    a = _open()
    bad = a.payload()
    changed_policy = _policy(ratio=F(5))
    bad["policy"] = changed_policy.payload()
    bad["policy_digest"] = changed_policy.digest
    with pytest.raises(ValueError, match="policy"):
        CreditMarginAccount.from_payload(
            bad,
            expected_digest=content_digest(bad),
            expected_policy_digest=a.policy.digest,
        )
