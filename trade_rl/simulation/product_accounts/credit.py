"""Exact explicit cash-credit assets, principal, interest and repayment.

One quote numeraire; actual asset units, no implicit borrow, no futures
funding. Borrow/repay are explicit ledger events, not venue credit approval.
Interest is simple principal-only ACT/365F when supplied an elapsed fraction.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import (
    ONE,
    ZERO,
    amount,
    fraction,
    record,
    require_payload,
    revision,
    roster,
    rows,
    symbol,
)

_SCHEMA = "cash_credit_account_v1"


@dataclass(frozen=True, slots=True)
class CreditBalance:
    asset: str
    free: Fraction
    principal: Fraction
    interest: Fraction
    mark_price_quote: Fraction

    def __post_init__(self) -> None:
        symbol(self.asset)
        for field in ("free", "principal", "interest"):
            amount(getattr(self, field), field, nonnegative=True)
        amount(self.mark_price_quote, "credit asset mark", positive=True)
        _ = self.debt
        _ = amount(self.free * self.mark_price_quote, "gross asset value")
        _ = amount(self.debt * self.mark_price_quote, "gross liability value")
        _ = self.net_value_quote

    @property
    def debt(self) -> Fraction:
        return amount(
            self.principal + self.interest, "total asset debt", nonnegative=True
        )

    @property
    def net_value_quote(self) -> Fraction:
        return amount(
            (self.free - self.debt) * self.mark_price_quote, "net asset value"
        )

    def payload(self) -> dict[str, object]:
        return {
            "asset": self.asset,
            "free": str(self.free),
            "principal": str(self.principal),
            "interest": str(self.interest),
            "mark_price_quote": str(self.mark_price_quote),
        }

    @classmethod
    def from_payload(cls, value: object) -> CreditBalance:
        p = record(
            value,
            {"asset", "free", "principal", "interest", "mark_price_quote"},
            field="credit balance",
        )
        return cls(
            symbol(p["asset"]),
            *(
                fraction(p[k], k)
                for k in ("free", "principal", "interest", "mark_price_quote")
            ),
        )


@dataclass(frozen=True, slots=True)
class CreditAccount:
    quote_currency: str
    balances: tuple[CreditBalance, ...]  # quote row first
    fees_quote: Fraction = ZERO
    revision: int = 0

    def __post_init__(self) -> None:
        symbol(self.quote_currency)
        roster(self.balances, CreditBalance, field="credit balances")
        if (
            len(self.balances) < 2
            or self.balances[0].asset != self.quote_currency
            or self.balances[0].mark_price_quote != ONE
        ):
            raise ValueError("credit account requires unit quote and base asset rows")
        if len({b.asset for b in self.balances}) != len(self.balances):
            raise ValueError("duplicate credit asset")
        amount(self.fees_quote, "fees", nonnegative=True)
        revision(self.revision)
        _ = self.equity_quote
        _ = self.liability_value_quote

    @classmethod
    def open(
        cls,
        quote_currency: str,
        initial_quote: Fraction,
        assets: tuple[str, ...],
        marks: tuple[Fraction, ...],
    ) -> CreditAccount:
        amount(initial_quote, "initial quote", positive=True)
        if (
            type(assets) is not tuple
            or type(marks) is not tuple
            or not 1 <= len(assets) <= 1023
            or len(marks) != len(assets)
        ):
            raise ValueError("credit assets and marks must align")
        return cls(
            quote_currency,
            (
                CreditBalance(quote_currency, initial_quote, ZERO, ZERO, ONE),
                *(
                    CreditBalance(name, ZERO, ZERO, ZERO, mark)
                    for name, mark in zip(assets, marks, strict=True)
                ),
            ),
        )

    def _index(self, asset: str) -> int:
        symbol(asset)
        for i, b in enumerate(self.balances):
            if b.asset == asset:
                return i
        raise ValueError("unknown credit asset")

    def balance(self, asset: str) -> CreditBalance:
        return self.balances[self._index(asset)]

    @property
    def equity_quote(self) -> Fraction:
        return amount(
            sum((b.net_value_quote for b in self.balances), ZERO), "credit equity"
        )

    @property
    def liability_value_quote(self) -> Fraction:
        return amount(
            sum((b.debt * b.mark_price_quote for b in self.balances), ZERO),
            "credit liabilities",
            nonnegative=True,
        )

    def _replace(self, i: int, new: CreditBalance) -> CreditAccount:
        balances = list(self.balances)
        balances[i] = new
        return replace(self, balances=tuple(balances), revision=self.revision + 1)

    def borrow(self, asset: str, quantity: Fraction) -> CreditAccount:
        amount(quantity, "borrow amount", positive=True)
        i = self._index(asset)
        b = self.balances[i]
        return self._replace(
            i, replace(b, free=b.free + quantity, principal=b.principal + quantity)
        )

    def repay(self, asset: str, quantity: Fraction) -> CreditAccount:
        amount(quantity, "repay amount", positive=True)
        i = self._index(asset)
        b = self.balances[i]
        if quantity > b.free:
            raise ValueError("insufficient asset balance for repayment")
        if quantity > b.debt:
            raise ValueError("repayment exceeds liability")
        interest_payment = min(b.interest, quantity)
        return self._replace(
            i,
            replace(
                b,
                free=b.free - quantity,
                interest=b.interest - interest_payment,
                principal=b.principal - (quantity - interest_payment),
            ),
        )

    def accrue(
        self, asset: str, annual_rate: Fraction, elapsed_years: Fraction
    ) -> CreditAccount:
        amount(annual_rate, "annual interest rate", nonnegative=True)
        amount(elapsed_years, "elapsed years", nonnegative=True)
        i = self._index(asset)
        b = self.balances[i]
        charge = amount(
            b.principal * annual_rate * elapsed_years,
            "interest charge",
            nonnegative=True,
        )
        return self._post_interest_charge(asset, charge)

    def _post_interest_charge(self, asset: str, charge: Fraction) -> CreditAccount:
        """Book an already determined exact charge; the native ledger owns interest."""
        amount(charge, "interest charge", nonnegative=True)
        i = self._index(asset)
        b = self.balances[i]
        return self._replace(i, replace(b, interest=b.interest + charge))

    def trade(
        self, base_asset: str, quantity: Fraction, price: Fraction, fee_quote: Fraction
    ) -> CreditAccount:
        amount(quantity, "signed base fill quantity")
        amount(price, "fill price", positive=True)
        amount(fee_quote, "quote fee", nonnegative=True)
        i = self._index(base_asset)
        if i == 0 or not quantity:
            raise ValueError("trade requires nonzero base quantity")
        base = self.balances[i]
        quote = self.balances[0]
        base_after = base.free + quantity
        quote_after = quote.free - quantity * price - fee_quote
        if base_after < 0 or quote_after < 0:
            raise ValueError(
                "insufficient asset balance; borrow explicitly before trade"
            )
        balances = list(self.balances)
        balances[i] = replace(base, free=base_after)
        balances[0] = replace(quote, free=quote_after)
        return replace(
            self,
            balances=tuple(balances),
            fees_quote=self.fees_quote + fee_quote,
            revision=self.revision + 1,
        )

    def mark(self, marks: tuple[Fraction, ...]) -> CreditAccount:
        if type(marks) is not tuple or len(marks) != len(self.balances) - 1:
            raise ValueError("marks must align with base assets")
        return replace(
            self,
            balances=(
                self.balances[0],
                *(
                    replace(b, mark_price_quote=m)
                    for b, m in zip(self.balances[1:], marks, strict=True)
                ),
            ),
            revision=self.revision + 1,
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema": _SCHEMA,
            "quote_currency": self.quote_currency,
            "balances": [b.payload() for b in self.balances],
            "fees_quote": str(self.fees_quote),
            "revision": self.revision,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(cls, value: object, *, expected_digest: str) -> CreditAccount:
        p = record(
            value,
            {"schema", "quote_currency", "balances", "fees_quote", "revision"},
            field="credit account",
        )
        if type(p["schema"]) is not str or p["schema"] != _SCHEMA:
            raise ValueError("unsupported credit account schema")
        account = cls(
            symbol(p["quote_currency"]),
            tuple(
                CreditBalance.from_payload(row)
                for row in rows(p["balances"], field="balances")
            ),
            fraction(p["fees_quote"], "fees"),
            revision(p["revision"]),
        )
        require_payload(account.payload(), value, expected_digest)
        return account
