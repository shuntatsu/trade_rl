"""Opt-in strict single-collateral signed-notional cross margin.

This is a simulation accounting contract, not venue leverage brackets or a
wallet/liability ledger. Comparisons use exact rational values of the admitted
binary64 amounts; diagnostics are rounded only after decisions are made.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from trade_rl._array_snapshot import checked_array_input

STRICT_CROSS_MARGIN = "cross_strict"


class InitialMarginAdmissionError(ValueError):
    """An exposure-increasing fill cannot fund its actual initial margin."""


def _native(value: float, name: str) -> Fraction:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite native real")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return Fraction.from_float(number)


def _represented(value: Fraction, name: str) -> float:
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} cannot be represented") from exc
    if not math.isfinite(result) or (value != 0 and result == 0):
        raise ValueError(f"{name} cannot be represented")
    return result


def _position_margin_requirements(
    signed_notional: Fraction,
    long_leverage: Fraction,
    short_leverage: Fraction,
    maintenance_rate: Fraction,
) -> tuple[Fraction, Fraction]:
    """Common exact position requirement, with distinct long/short terms."""
    magnitude = abs(signed_notional)
    leverage = long_leverage if signed_notional >= 0 else short_leverage
    return magnitude / leverage, magnitude * maintenance_rate


@dataclass(frozen=True, slots=True)
class CrossMarginSnapshot:
    gross_notional: float
    collateral_equity: float
    initial_requirement: float
    maintenance_requirement: float
    available_initial_margin: float
    initial_deficit: float
    maintenance_deficit: float
    initial_sufficient: bool
    maintenance_breached: bool


@dataclass(frozen=True, slots=True)
class CrossMarginPolicy:
    max_leverage: float
    maintenance_margin_rate: float
    collateral_haircut: float

    def __post_init__(self) -> None:
        leverage = _native(self.max_leverage, "max_leverage")
        maintenance = _native(self.maintenance_margin_rate, "maintenance_margin_rate")
        haircut = _native(self.collateral_haircut, "collateral_haircut")
        if not 0 < leverage <= 10:
            raise ValueError("strict cross max_leverage must be within (0, 10]")
        if not 0 <= maintenance <= 1 or maintenance * leverage > 1:
            raise ValueError(
                "strict cross maintenance margin must not exceed initial margin"
            )
        if not 0 < haircut <= 1:
            raise ValueError("strict cross collateral_haircut must be within (0, 1]")
        # The conservative OHLC path must have one adverse extreme per symbol
        # for both equity and maintenance. Exclude non-monotone long collateral.
        if haircut < maintenance:
            raise ValueError(
                "strict cross collateral haircut must cover maintenance rate"
            )

    def assess(
        self, *, cash: float, position_values: np.ndarray
    ) -> CrossMarginSnapshot:
        raw = checked_array_input(position_values, field_name="margin position values")
        if (
            not isinstance(raw, np.ndarray)
            or raw.ndim != 1
            or raw.dtype != np.float64
            or raw.size == 0
            or not np.isfinite(raw).all()
        ):
            raise ValueError("margin position values must be a finite float64 vector")
        values = [Fraction.from_float(float(v)) for v in raw]
        zero = Fraction(0)
        gross = sum((abs(v) for v in values), zero)
        haircut = Fraction.from_float(float(self.collateral_haircut))
        collateral = _native(cash, "cash") + sum(
            (min(v, zero) + max(v, zero) * haircut for v in values), zero
        )
        # Never let cancellation/rounding in the legacy book valuation grant
        # headroom beyond that book's actual represented equity.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            represented_equity = float(cash + raw.sum())
        collateral = min(collateral, _native(represented_equity, "represented equity"))
        initial, maintenance = _position_margin_requirements(
            gross,
            Fraction.from_float(float(self.max_leverage)),
            Fraction.from_float(float(self.max_leverage)),
            Fraction.from_float(float(self.maintenance_margin_rate)),
        )
        available = collateral - initial
        return CrossMarginSnapshot(
            gross_notional=_represented(gross, "gross notional"),
            collateral_equity=_represented(collateral, "collateral equity"),
            initial_requirement=_represented(initial, "initial requirement"),
            maintenance_requirement=_represented(
                maintenance, "maintenance requirement"
            ),
            available_initial_margin=_represented(
                max(available, zero), "available initial margin"
            ),
            initial_deficit=_represented(max(-available, zero), "initial deficit"),
            maintenance_deficit=_represented(
                max(maintenance - collateral, zero), "maintenance deficit"
            ),
            initial_sufficient=collateral > 0 and available >= 0,
            maintenance_breached=gross > 0 and collateral <= maintenance,
        )

    def require_fill(
        self,
        *,
        cash_after: float,
        position_values: np.ndarray,
        exact_targets: tuple[Fraction, ...],
        delta: tuple[Fraction, ...],
    ) -> None:
        # Only a genuine same-direction position reduction may escape the
        # initial constraint. A reversal is not reduction, even if its net
        # absolute notional is smaller than the former position.
        reduction = all(
            target == target - change
            or (abs(target) < abs(target - change) and target * (target - change) >= 0)
            for target, change in zip(exact_targets, delta, strict=True)
        )
        state = self.assess(cash=cash_after, position_values=position_values)
        if not reduction and (
            not state.initial_sufficient or state.maintenance_breached
        ):
            raise InitialMarginAdmissionError("insufficient_initial_margin")


__all__ = [
    "STRICT_CROSS_MARGIN",
    "CrossMarginPolicy",
    "CrossMarginSnapshot",
    "InitialMarginAdmissionError",
]
