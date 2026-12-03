"""Exact conservative gross exposure admission for owned non-quote collateral.

Full marks, not margin-credit haircuts, measure economic risk. Gross exposure
never nets owned collateral against derivative shorts. This is a local hard
admission rule, not a maintenance requirement or a venue portfolio model.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import ZERO, amount
from trade_rl.simulation.product_accounts.reservation import (
    FuturesAdmissionError,
    FuturesMarginAccount,
)


@dataclass(frozen=True, slots=True)
class OwnedCollateralExposure:
    state_digest: str
    limits_digest: str
    equity_quote: Fraction
    assets: tuple[str, ...]
    owned_asset_notionals: tuple[Fraction, ...]
    derivative_gross_quote: Fraction
    breaches: tuple[str, ...]

    @property
    def owned_gross_quote(self) -> Fraction:
        return amount(
            sum(self.owned_asset_notionals, ZERO),
            "owned gross exposure",
            nonnegative=True,
        )

    @property
    def combined_gross_quote(self) -> Fraction:
        return amount(
            self.owned_gross_quote + self.derivative_gross_quote,
            "combined gross exposure",
            nonnegative=True,
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_owned_collateral_exposure_v1",
            "state_digest": self.state_digest,
            "limits_digest": self.limits_digest,
            "equity_quote": str(self.equity_quote),
            "assets": list(self.assets),
            "owned_asset_notionals": [str(x) for x in self.owned_asset_notionals],
            "owned_gross_quote": str(self.owned_gross_quote),
            "derivative_gross_quote": str(self.derivative_gross_quote),
            "combined_gross_quote": str(self.combined_gross_quote),
            "breaches": list(self.breaches),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


@dataclass(frozen=True, slots=True)
class OwnedCollateralRiskLimits:
    """Exact nonnegative caps relative to current full economic equity."""

    max_owned_weight: Fraction
    max_asset_weight: Fraction
    max_combined_gross: Fraction

    def __post_init__(self) -> None:
        for name in ("max_owned_weight", "max_asset_weight", "max_combined_gross"):
            amount(getattr(self, name), name, nonnegative=True)
        if (
            not self.max_asset_weight
            <= self.max_owned_weight
            <= self.max_combined_gross
            <= 10
        ):
            raise ValueError("invalid owned-collateral exposure limits")

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_owned_collateral_risk_limits_v1",
            "max_owned_weight": str(self.max_owned_weight),
            "max_asset_weight": str(self.max_asset_weight),
            "max_combined_gross": str(self.max_combined_gross),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    def exposure(self, state: FuturesMarginAccount) -> OwnedCollateralExposure:
        if type(state) is not FuturesMarginAccount or state.account.collateral is None:
            raise ValueError("owned exposure requires native multi-collateral account")
        account = state.account
        inv = account.collateral
        if inv is None:
            raise ValueError("owned exposure requires collateral inventory")
        equity = amount(account.equity_quote, "owned exposure economic equity")
        notionals = tuple(
            amount(q * p.mark_quote, "owned marked value", nonnegative=True)
            for q, p in zip(inv.quantities, inv.observation.prices, strict=True)
        )
        owned = amount(sum(notionals, ZERO), "owned gross exposure", nonnegative=True)
        derivatives = amount(
            sum((abs(p.mark_notional) for p in account.positions), ZERO),
            "derivative gross exposure",
            nonnegative=True,
        )
        combined = amount(
            owned + derivatives, "combined gross exposure", nonnegative=True
        )
        breaches = []
        if equity <= ZERO:
            breaches.append("nonpositive_equity")
        else:
            if owned > equity * self.max_owned_weight:
                breaches.append("owned_gross")
            breaches.extend(
                f"owned_asset:{name}"
                for name, v in zip(inv.policy.symbols, notionals, strict=True)
                if v > equity * self.max_asset_weight
            )
            if combined > equity * self.max_combined_gross:
                breaches.append("combined_gross")
        return OwnedCollateralExposure(
            state.digest,
            self.digest,
            equity,
            inv.policy.symbols,
            notionals,
            derivatives,
            tuple(breaches),
        )

    def require(self, state: FuturesMarginAccount) -> None:
        if self.exposure(state).breaches:
            raise FuturesAdmissionError(
                "hard_risk",
                "actual admission exceeds owned-collateral or combined gross exposure limits",
            )
