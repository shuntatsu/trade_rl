"""Explicit in-kind credit default repayment from unborrowed fund assets.

This paired transfer uses the original credit balance and repayment owner.
No implicit FX purchase, debt forgiveness, new borrowing or actor reward.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import (
    ZERO,
    amount,
    fraction,
    record,
    require_payload,
    symbol,
)
from trade_rl.simulation.product_accounts.collateral import _pin
from trade_rl.simulation.product_accounts.credit_reservation import CreditOrderAccount


@dataclass(frozen=True, slots=True)
class CreditClearingPair:
    debtor_id: str
    fund_id: str
    debtor: CreditOrderAccount
    fund: CreditOrderAccount

    def __post_init__(self) -> None:
        symbol(self.debtor_id)
        symbol(self.fund_id)
        if (
            self.debtor_id == self.fund_id
            or type(self.debtor) is not CreditOrderAccount
            or type(self.fund) is not CreditOrderAccount
        ):
            raise ValueError("credit clearing requires distinct native accounts")
        a, b = self.debtor, self.fund
        if (
            a.dataset_id != b.dataset_id
            or a.mark_index != b.mark_index
            or a.credit.account.quote_currency != b.credit.account.quote_currency
            or tuple((v.asset, v.mark_price_quote) for v in a.credit.account.balances)
            != tuple((v.asset, v.mark_price_quote) for v in b.credit.account.balances)
        ):
            raise ValueError("credit clearing Dataset, clock, currency or marks differ")
        if any(s.order_book.active_orders or s.reservations for s in (a, b)):
            raise ValueError("credit clearing requires no pending orders")
        _ = self.total_equity_quote

    @property
    def total_equity_quote(self) -> Fraction:
        return amount(
            self.debtor.credit.account.equity_quote
            + self.fund.credit.account.equity_quote,
            "combined credit clearing equity",
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_credit_clearing_pair_v1",
            "debtor_id": self.debtor_id,
            "fund_id": self.fund_id,
            "debtor": self.debtor.payload(),
            "fund": self.fund.payload(),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(
        cls,
        value: object,
        *,
        expected_digest: str,
        expected_debtor_policy_digest: str,
        expected_fund_policy_digest: str,
    ) -> CreditClearingPair:
        _pin(expected_digest, "credit clearing pair")
        p = record(
            value,
            {"schema", "debtor_id", "fund_id", "debtor", "fund"},
            field="credit clearing pair",
        )
        if (
            type(p["schema"]) is not str
            or p["schema"] != "local_credit_clearing_pair_v1"
            or content_digest(value) != expected_digest
        ):
            raise ValueError("credit clearing pair snapshot differs")
        result = cls(
            symbol(p["debtor_id"]),
            symbol(p["fund_id"]),
            CreditOrderAccount.from_payload(
                p["debtor"],
                expected_digest=content_digest(p["debtor"]),
                expected_policy_digest=expected_debtor_policy_digest,
            ),
            CreditOrderAccount.from_payload(
                p["fund"],
                expected_digest=content_digest(p["fund"]),
                expected_policy_digest=expected_fund_policy_digest,
            ),
        )
        require_payload(result.payload(), value, expected_digest)
        return result


@dataclass(frozen=True, slots=True)
class CreditClearingResult:
    before_digest: str
    asset: str
    max_units: Fraction
    paid_units: Fraction
    interest_paid_units: Fraction
    principal_paid_units: Fraction
    marked_payment_quote: Fraction
    after: CreditClearingPair

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_credit_default_payment_v1",
            "before_digest": self.before_digest,
            "asset": self.asset,
            "max_units": str(self.max_units),
            "paid_units": str(self.paid_units),
            "interest_paid_units": str(self.interest_paid_units),
            "principal_paid_units": str(self.principal_paid_units),
            "marked_payment_quote": str(self.marked_payment_quote),
            "after_digest": self.after.digest,
            "debtor_equity_quote": str(self.after.debtor.credit.account.equity_quote),
            "fund_equity_quote": str(self.after.fund.credit.account.equity_quote),
            "residual_liability_quote": str(
                self.after.debtor.credit.account.liability_value_quote
            ),
            "combined_equity_quote": str(self.after.total_equity_quote),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def _require_pair(pair: CreditClearingPair, expected_digest: str) -> None:
    _pin(expected_digest, "credit clearing pair")
    if type(pair) is not CreditClearingPair or pair.digest != expected_digest:
        raise ValueError("credit clearing pair digest differs")


def pay_credit_default(
    pair: CreditClearingPair,
    asset: str,
    *,
    max_units: Fraction,
    expected_pair_digest: str,
) -> CreditClearingResult:
    """Pay a pure residual liability using a finite, unborrowed, same-asset balance."""
    _require_pair(pair, expected_pair_digest)
    symbol(asset)
    amount(max_units, "maximum in-kind payment", positive=True)
    debtor, fund = pair.debtor.credit.account, pair.fund.credit.account
    if any(b.free for b in debtor.balances):
        raise ValueError("credit default payment requires no residual debtor assets")
    if any(b.debt for b in fund.balances):
        raise ValueError("credit recovery fund must have no borrowed assets")
    debt = debtor.balance(asset)
    source = fund.balance(asset)
    if debt.debt <= ZERO:
        raise ValueError("credit default payment requires actual asset liability")
    if source.free <= ZERO:
        raise ValueError("credit recovery fund has no available units of this asset")
    paid = min(debt.debt, source.free, max_units)
    interest = min(debt.interest, paid)
    principal = paid - interest
    donor = fund._replace(fund._index(asset), replace(source, free=source.free - paid))
    # Incoming same-asset transfer is consumed immediately by the original
    # interest-first repayment owner, never treated as new borrowed principal.
    receiver = debtor._replace(debtor._index(asset), replace(debt, free=paid)).repay(
        asset, paid
    )
    after = replace(
        pair,
        debtor=replace(
            pair.debtor, credit=replace(pair.debtor.credit, account=receiver)
        ),
        fund=replace(pair.fund, credit=replace(pair.fund.credit, account=donor)),
    )
    marked = amount(
        paid * debt.mark_price_quote, "marked in-kind payment", positive=True
    )
    if (
        after.total_equity_quote != pair.total_equity_quote
        or receiver.equity_quote - debtor.equity_quote != marked
        or fund.equity_quote - donor.equity_quote != marked
        or receiver.balance(asset).principal != debt.principal - principal
        or receiver.balance(asset).interest != debt.interest - interest
        or receiver.balance(asset).free != ZERO
        or donor.balance(asset).free != source.free - paid
    ):
        raise ValueError(
            "credit default repayment does not conserve asset units and equity"
        )
    result = CreditClearingResult(
        pair.digest, asset, max_units, paid, interest, principal, marked, after
    )
    _ = result.digest
    return result


def verify_credit_clearing(
    pair: CreditClearingPair,
    value: object,
    *,
    expected_pair_digest: str,
    expected_digest: str,
) -> CreditClearingResult:
    _require_pair(pair, expected_pair_digest)
    _pin(expected_digest, "credit clearing receipt")
    p = record(
        value,
        {
            "schema",
            "before_digest",
            "asset",
            "max_units",
            "paid_units",
            "interest_paid_units",
            "principal_paid_units",
            "marked_payment_quote",
            "after_digest",
            "debtor_equity_quote",
            "fund_equity_quote",
            "residual_liability_quote",
            "combined_equity_quote",
        },
        field="credit clearing receipt",
    )
    if (
        type(p["schema"]) is not str
        or p["schema"] != "local_credit_default_payment_v1"
        or type(p["before_digest"]) is not str
        or p["before_digest"] != expected_pair_digest
    ):
        raise ValueError("credit clearing receipt context differs")
    result = pay_credit_default(
        pair,
        symbol(p["asset"]),
        max_units=fraction(p["max_units"], "maximum in-kind payment"),
        expected_pair_digest=expected_pair_digest,
    )
    require_payload(result.payload(), value, expected_digest)
    return result
