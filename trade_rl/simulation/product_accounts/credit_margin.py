"""Explicit local credit limits around the existing exact cash-credit ledger.

Borrowing authority is a static, caller-pinned policy, not a venue approval.
The ledger remains the sole owner of assets, liabilities, fees and interest.
Marks/accrual may expose a breach; only voluntary admissions are gated.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from trade_rl._validation import require_sha256
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import (
    ZERO,
    amount,
    fraction,
    record,
    require_payload,
    roster,
    rows,
    symbol,
)
from trade_rl.simulation.product_accounts.credit import CreditAccount

_POLICY_SCHEMA = "local_cash_credit_limits_v1"
_STATE_SCHEMA = "local_cash_credit_margin_account_v1"


class CreditAdmissionError(ValueError):
    """A well-formed voluntary credit transition exceeds economic limits."""


@dataclass(frozen=True, slots=True)
class CreditAssetLimit:
    asset: str
    max_debt_units: Fraction  # principal plus accrued interest, in asset units

    def __post_init__(self) -> None:
        symbol(self.asset)
        amount(self.max_debt_units, "credit asset debt limit", nonnegative=True)

    def payload(self) -> dict[str, object]:
        return {"asset": self.asset, "max_debt_units": str(self.max_debt_units)}

    @classmethod
    def from_payload(cls, value: object) -> CreditAssetLimit:
        p = record(value, {"asset", "max_debt_units"}, field="credit asset limit")
        return cls(symbol(p["asset"]), fraction(p["max_debt_units"], "debt limit"))


@dataclass(frozen=True, slots=True)
class CreditLimitPolicy:
    quote_currency: str
    limits: tuple[CreditAssetLimit, ...]  # same ordered roster as the ledger
    max_debt_to_equity: Fraction
    source_digest: str

    def __post_init__(self) -> None:
        symbol(self.quote_currency)
        roster(self.limits, CreditAssetLimit, field="credit limits")
        if (
            len(self.limits) < 2
            or self.limits[0].asset != self.quote_currency
            or len({row.asset for row in self.limits}) != len(self.limits)
        ):
            raise ValueError("credit limits require a unique quote-first asset roster")
        amount(self.max_debt_to_equity, "credit debt/equity limit", nonnegative=True)
        if type(self.source_digest) is not str:
            raise ValueError("credit limit source digest must be native")
        require_sha256(self.source_digest, field="credit limit source digest")

    def payload(self) -> dict[str, object]:
        return {
            "schema": _POLICY_SCHEMA,
            "quote_currency": self.quote_currency,
            "limits": [row.payload() for row in self.limits],
            "max_debt_to_equity": str(self.max_debt_to_equity),
            "source_digest": self.source_digest,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(cls, value: object, *, expected_digest: str) -> CreditLimitPolicy:
        p = record(
            value,
            {
                "schema",
                "quote_currency",
                "limits",
                "max_debt_to_equity",
                "source_digest",
            },
            field="credit limit policy",
        )
        if type(p["schema"]) is not str or p["schema"] != _POLICY_SCHEMA:
            raise ValueError("unsupported credit limit policy schema")
        policy = cls(
            symbol(p["quote_currency"]),
            tuple(
                CreditAssetLimit.from_payload(row)
                for row in rows(p["limits"], field="limits")
            ),
            fraction(p["max_debt_to_equity"], "debt/equity limit"),
            p["source_digest"],
        )
        require_payload(policy.payload(), value, expected_digest)
        return policy


@dataclass(frozen=True, slots=True)
class CreditMarginAccount:
    account: CreditAccount
    policy: CreditLimitPolicy

    def __post_init__(self) -> None:
        if (
            type(self.account) is not CreditAccount
            or type(self.policy) is not CreditLimitPolicy
        ):
            raise ValueError("credit margin requires native account and policy")
        if self.account.quote_currency != self.policy.quote_currency or tuple(
            b.asset for b in self.account.balances
        ) != tuple(row.asset for row in self.policy.limits):
            raise ValueError("credit policy asset roster differs from account")
        # Breached states are valid observations and must survive restore.
        _ = self._deficits()

    @classmethod
    def open(
        cls, account: CreditAccount, *, policy: CreditLimitPolicy
    ) -> CreditMarginAccount:
        state = cls(account, policy)
        if not state.within_limits:
            raise ValueError("opening account exceeds credit limits")
        return state

    def _deficits(self) -> tuple[Fraction, ...]:
        # Asset deficits use native asset units; never compare or sum unlike units.
        # The final deficit is quote-valued and includes actual marked equity.
        equity = self.account.equity_quote
        liability = self.account.liability_value_quote
        return (
            *(
                max(ZERO, balance.debt - limit.max_debt_units)
                for balance, limit in zip(
                    self.account.balances, self.policy.limits, strict=True
                )
            ),
            amount(
                max(
                    ZERO, liability - self.policy.max_debt_to_equity * max(ZERO, equity)
                ),
                "aggregate credit limit deficit",
                nonnegative=True,
            ),
        )

    @property
    def within_limits(self) -> bool:
        return not any(self._deficits())

    def _admit(self, account: CreditAccount, *, borrowed: bool) -> CreditMarginAccount:
        after = replace(self, account=account)
        # No financing is allowed while the observed starting state is breached,
        # even if a simultaneous repayment could hide the transient new debt.
        before_deficits = self._deficits()
        if borrowed and any(before_deficits):
            raise CreditAdmissionError("new borrowing while outside credit limits")
        after_deficits = after._deficits()
        if not any(after_deficits):
            return after
        # A breached account may still de-risk. Each native-unit deficit and
        # the aggregate quote deficit must not worsen, and one must improve.
        if (
            not borrowed
            and any(before_deficits)
            and all(
                a <= b for a, b in zip(after_deficits, before_deficits, strict=True)
            )
            and any(a < b for a, b in zip(after_deficits, before_deficits, strict=True))
        ):
            return after
        raise CreditAdmissionError("transition exceeds credit limits")

    def borrow(self, asset: str, quantity: Fraction) -> CreditMarginAccount:
        return self._admit(self.account.borrow(asset, quantity), borrowed=True)

    def repay(self, asset: str, quantity: Fraction) -> CreditMarginAccount:
        return replace(self, account=self.account.repay(asset, quantity))

    def accrue(
        self, asset: str, annual_rate: Fraction, elapsed_years: Fraction
    ) -> CreditMarginAccount:
        return replace(
            self, account=self.account.accrue(asset, annual_rate, elapsed_years)
        )

    def mark(self, marks: tuple[Fraction, ...]) -> CreditMarginAccount:
        return replace(self, account=self.account.mark(marks))

    def trade(
        self,
        base_asset: str,
        quantity: Fraction,
        price: Fraction,
        fee_quote: Fraction,
        *,
        auto_borrow: bool = False,
        auto_repay: bool = False,
    ) -> CreditMarginAccount:
        """Admit one actual fill with optional exact deficit financing and repayment.

        No order reservation or future-fill credit. Repay only the units actually
        received by this fill (sale proceeds net of fees); do not sweep old cash.
        All candidate events are immutable and no partial candidate escapes.
        """
        if type(auto_borrow) is not bool or type(auto_repay) is not bool:
            raise ValueError("automatic credit flags must be native bool")
        amount(quantity, "signed base fill quantity")
        amount(price, "fill price", positive=True)
        amount(fee_quote, "quote fee", nonnegative=True)
        base = self.account.balance(base_asset)
        if base.asset == self.account.quote_currency or not quantity:
            raise ValueError("trade requires nonzero base quantity")
        quote = self.account.balances[0]
        quote_change = amount(-quantity * price - fee_quote, "net quote fill")
        base_shortfall = max(ZERO, -quantity - base.free)
        quote_shortfall = max(ZERO, -quote_change - quote.free)
        if not auto_borrow and (base_shortfall or quote_shortfall):
            raise CreditAdmissionError("insufficient asset balance for credit trade")
        candidate = self.account
        borrowed = False
        if auto_borrow:
            for asset, shortfall in (
                (base.asset, base_shortfall),
                (quote.asset, quote_shortfall),
            ):
                if shortfall:
                    candidate = candidate.borrow(asset, shortfall)
                    borrowed = True
        candidate = candidate.trade(base_asset, quantity, price, fee_quote)
        if auto_repay:
            for asset, received in (
                (base.asset, quantity),
                (quote.asset, quote_change),
            ):
                if received > 0:
                    balance = candidate.balance(asset)
                    payment = min(received, balance.free, balance.debt)
                    if payment:
                        candidate = candidate.repay(asset, payment)
        return self._admit(candidate, borrowed=borrowed)

    def payload(self) -> dict[str, object]:
        return {
            "schema": _STATE_SCHEMA,
            "policy": self.policy.payload(),
            "policy_digest": self.policy.digest,
            "account": self.account.payload(),
            "account_digest": self.account.digest,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(
        cls, value: object, *, expected_digest: str, expected_policy_digest: str
    ) -> CreditMarginAccount:
        p = record(
            value,
            {"schema", "policy", "policy_digest", "account", "account_digest"},
            field="credit margin account",
        )
        if type(p["schema"]) is not str or p["schema"] != _STATE_SCHEMA:
            raise ValueError("unsupported credit margin account schema")
        if (
            type(expected_policy_digest) is not str
            or type(p["policy_digest"]) is not str
            or p["policy_digest"] != expected_policy_digest
        ):
            raise ValueError("credit limit policy digest mismatch")
        policy = CreditLimitPolicy.from_payload(
            p["policy"], expected_digest=expected_policy_digest
        )
        account = CreditAccount.from_payload(
            p["account"], expected_digest=p["account_digest"]
        )
        state = cls(account, policy)
        require_payload(state.payload(), value, expected_digest)
        return state
