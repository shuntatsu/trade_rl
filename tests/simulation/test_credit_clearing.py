"""Explicit same-asset default recovery without manufactured quote conversion."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_credit_reservation import _open, _reserve
from trade_rl.artifacts.hashing import content_digest


def _pair():
    from trade_rl.simulation.product_accounts.credit_clearing import CreditClearingPair

    # Own capital 1000, borrow 5 AAA and sell at 100 => 1500 quote.
    # Accrue 2 AAA interest. Gap to 1000, buy 1.5 AAA using all cash,
    # repay interest first. Remaining principal=5, interest=0.5, no assets.
    start = _open()
    a = start.credit.account.borrow("AAA", F(5)).trade("AAA", F(-5), F(100), F(0))
    a = a.accrue("AAA", F(2, 5), F(1)).mark((F(1000), F(50)))
    a = a.trade("AAA", F(3, 2), F(1000), F(0)).repay("AAA", F(3, 2))
    debtor = replace(start, credit=replace(start.credit, account=a), mark_index=1)
    donor = start.credit.account.trade("AAA", F(3), F(100), F(0)).mark((F(1000), F(50)))
    fund = replace(start, credit=replace(start.credit, account=donor), mark_index=1)
    return CreditClearingPair("BORROWER", "FUNDER", debtor, fund)


def test_credit_default_payment_exact_asset_interest_then_principal():
    from trade_rl.simulation.product_accounts.credit_clearing import (
        CreditClearingPair,
        pay_credit_default,
        verify_credit_clearing,
    )

    pair = _pair()
    a = pay_credit_default(
        pair, "AAA", max_units=F(1, 4), expected_pair_digest=pair.digest
    )
    assert (
        a.paid_units == a.interest_paid_units == F(1, 4) and a.principal_paid_units == 0
    )
    b = a.after.debtor.credit.account.balance("AAA")
    assert (b.free, b.principal, b.interest) == (0, 5, F(1, 4))
    assert a.after.fund.credit.account.balance("AAA").free == F(11, 4)
    assert a.after.total_equity_quote == pair.total_equity_quote == -1800
    assert (
        verify_credit_clearing(
            pair,
            a.payload(),
            expected_pair_digest=pair.digest,
            expected_digest=a.digest,
        )
        == a
    )
    b = pay_credit_default(
        a.after, "AAA", max_units=F(100), expected_pair_digest=a.after.digest
    )
    assert (
        b.paid_units == F(11, 4)
        and b.interest_paid_units == F(1, 4)
        and b.principal_paid_units == F(5, 2)
    )
    assert b.after.debtor.credit.account.balance("AAA").debt == F(5, 2)
    assert b.after.fund.credit.account.balance("AAA").free == 0
    assert b.after.fund.credit.account.balance("USDT").free == 700
    assert b.after.debtor.credit.account.equity_quote == -2500
    assert b.after.fund.credit.account.equity_quote == 700
    assert b.after.total_equity_quote == pair.total_equity_quote
    assert (
        CreditClearingPair.from_payload(
            b.after.payload(),
            expected_digest=b.after.digest,
            expected_debtor_policy_digest=pair.debtor.policy_digest,
            expected_fund_policy_digest=pair.fund.policy_digest,
        )
        == b.after
    )
    with pytest.raises(ValueError, match="fund"):
        pay_credit_default(
            b.after, "AAA", max_units=F(1), expected_pair_digest=b.after.digest
        )
    bad = b.payload() | {"paid_units": "100"}
    with pytest.raises(ValueError):
        verify_credit_clearing(
            a.after,
            bad,
            expected_pair_digest=a.after.digest,
            expected_digest=content_digest(bad),
        )
    assert pair.debtor.credit.account.balance("AAA").debt == F(11, 2)


def test_credit_default_requires_no_assets_and_fund_has_no_borrowed_inventory():
    from trade_rl.simulation.product_accounts.credit_clearing import pay_credit_default

    pair = _pair()
    with pytest.raises(ValueError, match="liability"):
        pay_credit_default(
            pair, "USDT", max_units=F(1), expected_pair_digest=pair.digest
        )
    bad = replace(
        pair.fund,
        credit=replace(
            pair.fund.credit, account=pair.fund.credit.account.borrow("AAA", F(1))
        ),
    )
    p = replace(pair, fund=bad)
    with pytest.raises(ValueError, match="fund"):
        pay_credit_default(p, "AAA", max_units=F(1), expected_pair_digest=p.digest)
    debtor = replace(
        pair.debtor,
        credit=replace(
            pair.debtor.credit, account=pair.debtor.credit.account.borrow("USDT", F(1))
        ),
    )
    p = replace(pair, debtor=debtor)
    with pytest.raises(ValueError, match="assets"):
        pay_credit_default(p, "AAA", max_units=F(1), expected_pair_digest=p.digest)
    with pytest.raises(ValueError, match="pending"):
        replace(pair, fund=_reserve(pair.fund, 1, price=F(1000), auto_borrow=True))
