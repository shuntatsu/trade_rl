"""Exact single-quote linear futures wallet; one net position per contract.

No sale proceeds enter the wallet on opening a short. The account is immutable
and receives proposed realized fill/funding/mark events explicitly. This owner
does not infer exchange admission, data availability or liquidation execution.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Literal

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
from trade_rl.simulation.product_accounts.collateral import (
    CollateralInventory,
    CollateralMarketObservation,
)

_SCHEMA = "linear_futures_account_v1"


def _validate_collateral_scope(value: object) -> None:
    if value is not None and (
        type(value) is not str or value not in ("cross", "isolated")
    ):
        raise ValueError("invalid futures collateral scope")


@dataclass(frozen=True, slots=True)
class LinearContract:
    symbol: str
    multiplier: Fraction  # base units per contract
    long_leverage: Fraction
    short_leverage: Fraction
    maintenance_rate: Fraction

    def __post_init__(self) -> None:
        symbol(self.symbol)
        amount(self.multiplier, "contract multiplier", positive=True)
        for leverage in (self.long_leverage, self.short_leverage):
            amount(leverage, "leverage", positive=True)
            if leverage > 10:
                raise ValueError("leverage must not exceed 10")
        amount(self.maintenance_rate, "maintenance rate", nonnegative=True)
        if (
            self.maintenance_rate > ONE
            or self.maintenance_rate * max(self.long_leverage, self.short_leverage)
            > ONE
        ):
            raise ValueError("maintenance requirement exceeds initial margin")

    def payload(self) -> dict[str, object]:
        return {
            "symbol": self.symbol,
            "multiplier": str(self.multiplier),
            "long_leverage": str(self.long_leverage),
            "short_leverage": str(self.short_leverage),
            "maintenance_rate": str(self.maintenance_rate),
        }

    @classmethod
    def from_payload(cls, value: object) -> LinearContract:
        p = record(
            value,
            {
                "symbol",
                "multiplier",
                "long_leverage",
                "short_leverage",
                "maintenance_rate",
            },
            field="linear contract",
        )
        return cls(
            symbol(p["symbol"]),
            *(
                fraction(p[key], key)
                for key in (
                    "multiplier",
                    "long_leverage",
                    "short_leverage",
                    "maintenance_rate",
                )
            ),
        )


@dataclass(frozen=True, slots=True)
class FuturesPosition:
    contract: LinearContract
    quantity: Fraction  # signed contracts
    entry_price: Fraction | None  # quote per base unit
    mark_price: Fraction
    realized_pnl_quote: Fraction = ZERO

    def __post_init__(self) -> None:
        if type(self.contract) is not LinearContract:
            raise ValueError("position requires a native linear contract")
        amount(self.quantity, "position quantity")
        amount(self.mark_price, "mark price", positive=True)
        amount(self.realized_pnl_quote, "realized P&L")
        if self.quantity == 0:
            if self.entry_price is not None:
                raise ValueError("flat position must have no entry price")
        elif self.entry_price is None:
            raise ValueError("nonflat position requires entry price")
        else:
            amount(self.entry_price, "entry price", positive=True)
        _ = self.mark_notional
        _ = self.unrealized_pnl_quote

    @property
    def mark_notional(self) -> Fraction:
        return amount(
            self.quantity * self.contract.multiplier * self.mark_price,
            "marked position notional",
        )

    @property
    def unrealized_pnl_quote(self) -> Fraction:
        if self.entry_price is None:
            return ZERO
        return amount(
            self.quantity
            * self.contract.multiplier
            * (self.mark_price - self.entry_price),
            "unrealized P&L",
        )

    def _fill(self, quantity: Fraction, price: Fraction) -> FuturesPosition:
        amount(quantity, "fill quantity")
        amount(price, "fill price", positive=True)
        if not quantity:
            raise ValueError("fill quantity must not be zero")
        old = self.quantity
        new = old + quantity
        realized = self.realized_pnl_quote
        if old == 0:
            entry: Fraction | None = price
        elif old * quantity > 0:
            assert self.entry_price is not None
            entry = (abs(old) * self.entry_price + abs(quantity) * price) / abs(new)
        else:
            assert self.entry_price is not None
            closed = min(abs(old), abs(quantity))
            realized += (
                (1 if old > 0 else -1)
                * closed
                * self.contract.multiplier
                * (price - self.entry_price)
            )
            entry = None if new == 0 else (self.entry_price if old * new > 0 else price)
        return replace(
            self, quantity=new, entry_price=entry, realized_pnl_quote=realized
        )

    def payload(self) -> dict[str, object]:
        return {
            "contract": self.contract.payload(),
            "quantity": str(self.quantity),
            "entry_price": None if self.entry_price is None else str(self.entry_price),
            "mark_price": str(self.mark_price),
            "realized_pnl_quote": str(self.realized_pnl_quote),
        }

    @classmethod
    def from_payload(cls, value: object) -> FuturesPosition:
        p = record(
            value,
            {"contract", "quantity", "entry_price", "mark_price", "realized_pnl_quote"},
            field="futures position",
        )
        return cls(
            LinearContract.from_payload(p["contract"]),
            fraction(p["quantity"], "quantity"),
            None
            if p["entry_price"] is None
            else fraction(p["entry_price"], "entry price"),
            fraction(p["mark_price"], "mark price"),
            fraction(p["realized_pnl_quote"], "realized P&L"),
        )


@dataclass(frozen=True, slots=True)
class FuturesAccount:
    quote_currency: str
    initial_wallet_quote: Fraction
    positions: tuple[FuturesPosition, ...]
    fees_quote: Fraction = ZERO
    funding_pnl_quote: Fraction = ZERO
    revision: int = 0
    collateral_scope: Literal["cross", "isolated"] | None = None
    net_collateral_transfers_quote: Fraction = ZERO
    collateral: CollateralInventory | None = None
    net_external_clearing_quote: Fraction = ZERO
    external_clearing_operations: int = 0

    def __post_init__(self) -> None:
        symbol(self.quote_currency)
        amount(
            self.initial_wallet_quote,
            "initial wallet",
            nonnegative=True,
            positive=self.collateral is None,
        )
        if self.collateral is not None and (
            type(self.collateral) is not CollateralInventory
            or self.collateral.policy.quote_currency != self.quote_currency
        ):
            raise ValueError("collateral settlement currency differs from wallet")
        _ = self.initial_capital_quote
        _validate_collateral_scope(self.collateral_scope)
        amount(self.net_collateral_transfers_quote, "net internal collateral transfers")
        amount(self.net_external_clearing_quote, "net external clearing cash")
        count = revision(self.external_clearing_operations)
        if count > revision(self.revision) or (
            self.net_external_clearing_quote and not count
        ):
            raise ValueError("external clearing cash or operation history differs")
        if self.collateral_scope is None and self.net_collateral_transfers_quote:
            raise ValueError("internal collateral transfers require an explicit scope")
        if self.collateral is not None and self.collateral_scope is not None:
            raise ValueError(
                "multi-collateral and partitioned USDC scopes are mutually exclusive"
            )
        roster(self.positions, FuturesPosition, field="futures positions")
        if self.collateral_scope == "isolated" and len(self.positions) != 1:
            raise ValueError("isolated wallet requires one position")
        if len({p.contract.symbol for p in self.positions}) != len(self.positions):
            raise ValueError("duplicate futures contract")
        amount(self.fees_quote, "fees", nonnegative=True)
        amount(self.funding_pnl_quote, "funding P&L")
        revision(self.revision)
        _ = self.wallet_quote
        _ = self.equity_quote

    @classmethod
    def open(
        cls,
        quote_currency: str,
        initial_wallet_quote: Fraction,
        contracts: tuple[LinearContract, ...],
        marks: tuple[Fraction, ...],
        *,
        collateral_scope: Literal["cross", "isolated"] | None = None,
        collateral: CollateralInventory | None = None,
    ) -> FuturesAccount:
        if collateral is not None and (
            type(collateral) is not CollateralInventory
            or collateral.observation != collateral.initial_observation
            or collateral.quantities
            != tuple(r.initial_units for r in collateral.policy.assets)
            or any(collateral.used_capacity_units)
            or collateral.gross_conversion_cash_quote
            or collateral.conversion_fees_quote
        ):
            raise ValueError("opening wallet requires pristine collateral inventory")
        roster(contracts, LinearContract, field="contracts")
        if type(marks) is not tuple or len(marks) != len(contracts):
            raise ValueError("marks must align with contracts")
        return cls(
            quote_currency,
            initial_wallet_quote,
            tuple(
                FuturesPosition(contract, ZERO, None, mark)
                for contract, mark in zip(contracts, marks, strict=True)
            ),
            collateral_scope=collateral_scope,
            collateral=collateral,
        )

    @property
    def realized_pnl_quote(self) -> Fraction:
        return amount(
            sum((p.realized_pnl_quote for p in self.positions), ZERO),
            "account realized P&L",
        )

    @property
    def unrealized_pnl_quote(self) -> Fraction:
        return amount(
            sum((p.unrealized_pnl_quote for p in self.positions), ZERO),
            "account unrealized P&L",
        )

    @property
    def wallet_quote(self) -> Fraction:
        return amount(
            self.initial_wallet_quote
            + self.net_collateral_transfers_quote
            + self.net_external_clearing_quote
            + (
                ZERO
                if self.collateral is None
                else self.collateral.net_conversion_cash_quote
            )
            + self.realized_pnl_quote
            + self.funding_pnl_quote
            - self.fees_quote,
            "wallet",
        )

    @property
    def initial_capital_quote(self) -> Fraction:
        return amount(
            self.initial_wallet_quote
            + (
                ZERO
                if self.collateral is None
                else self.collateral.initial_market_value_quote
            ),
            "original capital",
            positive=True,
        )

    @property
    def equity_quote(self) -> Fraction:
        return amount(
            self.wallet_quote
            + self.unrealized_pnl_quote
            + (ZERO if self.collateral is None else self.collateral.market_value_quote),
            "equity",
        )

    @property
    def initial_margin_equity_quote(self) -> Fraction:
        return amount(
            self.wallet_quote
            + self.unrealized_pnl_quote
            + (
                ZERO
                if self.collateral is None
                else self.collateral.initial_credit_quote
            ),
            "initial margin equity",
        )

    @property
    def maintenance_margin_equity_quote(self) -> Fraction:
        return amount(
            self.wallet_quote
            + self.unrealized_pnl_quote
            + (
                ZERO
                if self.collateral is None
                else self.collateral.maintenance_credit_quote
            ),
            "maintenance margin equity",
        )

    def _index(self, name: str) -> int:
        symbol(name)
        for i, p in enumerate(self.positions):
            if p.contract.symbol == name:
                return i
        raise ValueError("unknown futures contract")

    def _apply_external_clearing_cash(self, delta: Fraction) -> FuturesAccount:
        """Cash leg of an explicitly paired clearing receipt, not P&L."""
        amount(delta, "external clearing cash delta")
        return replace(
            self,
            external_clearing_operations=self.external_clearing_operations + 1,
            net_external_clearing_quote=amount(
                self.net_external_clearing_quote + delta, "net external clearing cash"
            ),
            revision=self.revision + 1,
        )

    def fill(
        self, name: str, quantity: Fraction, price: Fraction, fee_quote: Fraction
    ) -> FuturesAccount:
        """Book one explicit fill with quote fee, not a proposed order."""
        amount(fee_quote, "fee", nonnegative=True)
        i = self._index(name)
        positions = list(self.positions)
        positions[i] = positions[i]._fill(quantity, price)
        return replace(
            self,
            positions=tuple(positions),
            fees_quote=self.fees_quote + fee_quote,
            revision=self.revision + 1,
        )

    def mark(
        self,
        marks: tuple[Fraction, ...],
        *,
        collateral_observation: CollateralMarketObservation | None = None,
        expected_collateral_digest: str | None = None,
    ) -> FuturesAccount:
        if type(marks) is not tuple or len(marks) != len(self.positions):
            raise ValueError("marks must align with contracts")
        collateral = self.collateral
        if collateral is None:
            if (
                collateral_observation is not None
                or expected_collateral_digest is not None
            ):
                raise ValueError(
                    "unscoped single-quote wallet rejects collateral observation"
                )
        else:
            if collateral_observation is None or expected_collateral_digest is None:
                raise ValueError("multi-collateral mark requires pinned observation")
            collateral = collateral.mark(
                collateral_observation, expected_digest=expected_collateral_digest
            )
        return replace(
            self,
            collateral=collateral,
            positions=tuple(
                replace(p, mark_price=m)
                for p, m in zip(self.positions, marks, strict=True)
            ),
            revision=self.revision + 1,
        )

    def fund(self, name: str, event_price: Fraction, rate: Fraction) -> FuturesAccount:
        p = self.positions[self._index(name)]
        amount(event_price, "funding event price", positive=True)
        amount(rate, "funding rate")
        payment = amount(
            -p.quantity * p.contract.multiplier * event_price * rate, "funding payment"
        )
        return replace(
            self,
            funding_pnl_quote=self.funding_pnl_quote + payment,
            revision=self.revision + 1,
        )

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": _SCHEMA,
            "quote_currency": self.quote_currency,
            "initial_wallet_quote": str(self.initial_wallet_quote),
            "positions": [p.payload() for p in self.positions],
            "fees_quote": str(self.fees_quote),
            "funding_pnl_quote": str(self.funding_pnl_quote),
            "revision": self.revision,
        }
        if self.collateral_scope is not None:
            payload.update(
                schema="linear_futures_collateral_scope_account_v1",
                collateral_scope=self.collateral_scope,
                net_collateral_transfers_quote=str(self.net_collateral_transfers_quote),
            )
        elif self.collateral is not None:
            payload.update(
                schema="linear_futures_multi_collateral_account_v1",
                collateral=self.collateral.payload(),
                collateral_digest=self.collateral.digest,
            )
        if self.external_clearing_operations:
            payload["external_clearing_operations"] = self.external_clearing_operations
            payload["schema"] = (
                str(payload["schema"]).removesuffix("_v1") + "_external_clearing_v1"
            )
            payload["net_external_clearing_quote"] = str(
                self.net_external_clearing_quote
            )
        return payload

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(cls, value: object, *, expected_digest: str) -> FuturesAccount:
        if type(value) is not dict or type(value.get("schema")) is not str:
            raise ValueError("unsupported futures account schema")
        schema = value["schema"]
        external = schema.endswith("_external_clearing_v1")
        base = (
            schema.removesuffix("_external_clearing_v1") + "_v1" if external else schema
        )
        scoped = base == "linear_futures_collateral_scope_account_v1"
        multi = base == "linear_futures_multi_collateral_account_v1"
        p = record(
            value,
            {
                "schema",
                "quote_currency",
                "initial_wallet_quote",
                "positions",
                "fees_quote",
                "funding_pnl_quote",
                "revision",
            }
            | (
                {"collateral_scope", "net_collateral_transfers_quote"}
                if scoped
                else set()
            )
            | ({"collateral", "collateral_digest"} if multi else set())
            | (
                {"net_external_clearing_quote", "external_clearing_operations"}
                if external
                else set()
            ),
            field="futures account",
        )
        if (not multi and not scoped and base != _SCHEMA) or (
            scoped
            and (
                type(p["collateral_scope"]) is not str
                or p["collateral_scope"] not in ("cross", "isolated")
            )
        ):
            raise ValueError("unsupported futures account schema")
        account = cls(
            symbol(p["quote_currency"]),
            fraction(p["initial_wallet_quote"], "initial wallet"),
            tuple(
                FuturesPosition.from_payload(row)
                for row in rows(p["positions"], field="positions")
            ),
            fraction(p["fees_quote"], "fees"),
            fraction(p["funding_pnl_quote"], "funding P&L"),
            revision(p["revision"]),
            p["collateral_scope"] if scoped else None,
            fraction(
                p["net_collateral_transfers_quote"], "net internal collateral transfers"
            )
            if scoped
            else ZERO,
            CollateralInventory.from_payload(
                p["collateral"], expected_digest=p["collateral_digest"]
            )
            if multi
            else None,
            fraction(p["net_external_clearing_quote"], "external clearing cash")
            if external
            else ZERO,
            revision(p["external_clearing_operations"]) if external else 0,
        )
        require_payload(account.payload(), value, expected_digest)
        return account
