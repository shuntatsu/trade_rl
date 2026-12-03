"""Observed lending constraints; no mutation of the monetary ledger.

The quote loan pool is shared by all buys, the base loan pools are native
asset quantities. Direction flags govern new financing, not cash trades.
An observed cap is a gross debt ceiling, not a promise of venue liquidity.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import cast

from trade_rl._validation import require_sha256
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import (
    ZERO,
    amount,
    fraction,
    record,
    require_payload,
    revision,
    rows,
    symbol,
)


@dataclass(frozen=True, slots=True)
class CreditBorrowingObservation:
    index: int
    source_digest: str
    assets: tuple[str, ...]
    max_debt_units: tuple[Fraction, ...]
    buy_borrow_allowed: tuple[bool, ...]
    sell_borrow_allowed: tuple[bool, ...]

    def __post_init__(self) -> None:
        revision(self.index)
        if type(self.source_digest) is not str or self.source_digest == "0" * 64:
            raise ValueError("credit borrowing source digest must be native non-null")
        require_sha256(self.source_digest, field="credit borrowing source")
        if (
            type(self.assets) is not tuple
            or not 2 <= len(self.assets) <= 1024
            or type(self.max_debt_units) is not tuple
            or len(self.max_debt_units) != len(self.assets)
            or any(
                type(flags) is not tuple
                or len(flags) != len(self.assets) - 1
                or any(type(v) is not bool for v in flags)
                for flags in (self.buy_borrow_allowed, self.sell_borrow_allowed)
            )
        ):
            raise ValueError("invalid quote-first borrowing observation roster")
        for asset in self.assets:
            symbol(asset)
        if len(set(self.assets)) != len(self.assets):
            raise ValueError("duplicate borrowing observation asset")
        for cap in self.max_debt_units:
            amount(cap, "observed credit debt ceiling", nonnegative=True)

    def allows(self, asset: str, quantity: Fraction) -> bool:
        symbol(asset)
        amount(quantity, "signed borrowing direction")
        if asset not in self.assets[1:] or not quantity:
            raise ValueError("borrowing direction requires a nonzero base trade")
        i = self.assets.index(asset) - 1
        return (
            self.buy_borrow_allowed if quantity > ZERO else self.sell_borrow_allowed
        )[i]

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_credit_borrowing_observation_v1",
            "index": self.index,
            "source_digest": self.source_digest,
            "assets": list(self.assets),
            "max_debt_units": [str(v) for v in self.max_debt_units],
            "buy_borrow_allowed": list(self.buy_borrow_allowed),
            "sell_borrow_allowed": list(self.sell_borrow_allowed),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(
        cls, value: object, *, expected_digest: str
    ) -> CreditBorrowingObservation:
        p = record(
            value,
            {
                "schema",
                "index",
                "source_digest",
                "assets",
                "max_debt_units",
                "buy_borrow_allowed",
                "sell_borrow_allowed",
            },
            field="credit borrowing observation",
        )

        # Bound both lists before copying, and do not coerce numbers to bool.
        def flags(name: str) -> tuple[bool, ...]:
            values = rows(p[name], field=name)
            if any(type(v) is not bool for v in values):
                raise ValueError("borrowing permissions must be native bool")
            return cast(tuple[bool, ...], tuple(values))

        observation = cls(
            revision(p["index"]),
            p["source_digest"],
            tuple(symbol(a) for a in rows(p["assets"], field="borrow assets")),
            tuple(
                fraction(v, "borrow cap")
                for v in rows(p["max_debt_units"], field="borrow caps")
            ),
            flags("buy_borrow_allowed"),
            flags("sell_borrow_allowed"),
        )
        require_payload(observation.payload(), value, expected_digest)
        return observation
