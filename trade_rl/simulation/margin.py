"""Opt-in strict single-collateral signed-notional cross margin.

This is a simulation accounting contract, not a venue-authenticated bracket
source or wallet/liability ledger. Comparisons use exact rational values of the admitted
binary64 amounts; diagnostics are rounded only after decisions are made.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from trade_rl._array_snapshot import checked_array_input
from trade_rl._validation import require_sha256
from trade_rl.artifacts.canonical import canonical_json_bytes, to_json_value
from trade_rl.artifacts.hashing import content_digest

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
class MarginBracket:
    """Progressive marginal quote-notional rates, not whole-position steps."""

    upper_notional: float | None
    initial_margin_rate: float
    maintenance_margin_rate: float

    def __post_init__(self) -> None:
        for name in (
            "upper_notional",
            "initial_margin_rate",
            "maintenance_margin_rate",
        ):
            value = getattr(self, name)
            if name == "upper_notional" and value is None:
                continue
            number = _native(value, f"margin bracket {name}")
            if type(value) is int and number != value:
                raise ValueError(f"margin bracket {name} must be exactly representable")
            object.__setattr__(self, name, float(number))
        upper = self.upper_notional
        if upper is not None and upper <= 0:
            raise ValueError("margin bracket upper notional must be positive")
        if not 0 < self.initial_margin_rate <= 1 or not (
            0 <= self.maintenance_margin_rate <= self.initial_margin_rate
        ):
            raise ValueError("margin bracket requires 0 <= maintenance <= initial <= 1")


def _validate_brackets(brackets: tuple[MarginBracket, ...]) -> None:
    if (
        type(brackets) is not tuple
        or not brackets
        or any(type(bracket) is not MarginBracket for bracket in brackets)
    ):
        raise ValueError("margin bracket schedule must be a nonempty native tuple")
    lower = 0.0
    initial = maintenance = 0.0
    for index, bracket in enumerate(brackets):
        upper = bracket.upper_notional
        if (upper is None) != (index == len(brackets) - 1):
            raise ValueError(
                "margin bracket schedule requires one final unbounded tier"
            )
        if upper is not None and upper <= lower:
            raise ValueError("margin bracket bounds must strictly increase")
        if (
            bracket.initial_margin_rate < initial
            or bracket.maintenance_margin_rate < maintenance
        ):
            raise ValueError("margin bracket marginal rates must be nondecreasing")
        if upper is not None:
            lower = upper
        initial = bracket.initial_margin_rate
        maintenance = bracket.maintenance_margin_rate


def _progressive_margin_requirements(
    notional: Fraction,
    bands: Iterable[tuple[Fraction | None, Fraction, Fraction]],
) -> tuple[Fraction, Fraction]:
    """Integrate admitted exact marginal bands; the final band is unbounded."""
    lower = initial = maintenance = Fraction(0)
    for limit, initial_rate, maintenance_rate in bands:
        upper = notional if limit is None else min(notional, limit)
        width = upper - lower
        initial += width * initial_rate
        maintenance += width * maintenance_rate
        if upper == notional:
            break
        lower = upper
    return initial, maintenance


def _bracket_requirements(
    notional: Fraction, brackets: tuple[MarginBracket, ...]
) -> tuple[Fraction, Fraction]:
    return _progressive_margin_requirements(
        notional,
        (
            (
                None
                if bracket.upper_notional is None
                else Fraction.from_float(bracket.upper_notional),
                Fraction.from_float(bracket.initial_margin_rate),
                Fraction.from_float(bracket.maintenance_margin_rate),
            )
            for bracket in brackets
        ),
    )


@dataclass(frozen=True, slots=True)
class SymbolMarginBrackets:
    """One net-position symbol with independently declared long/short tiers."""

    symbol: str
    long: tuple[MarginBracket, ...]
    short: tuple[MarginBracket, ...]

    def __post_init__(self) -> None:
        if (
            type(self.symbol) is not str
            or not self.symbol
            or self.symbol.strip() != self.symbol
        ):
            raise ValueError("margin schedule symbol must be a nonempty native string")
        _validate_brackets(self.long)
        _validate_brackets(self.short)


@dataclass(frozen=True, slots=True)
class FixedMarginSchedule:
    """Caller-pinned static schedule for one Dataset and one quote/collateral unit.

    Provenance and validity are declarations, not external authentication.
    The final tier is unbounded so existing exposure has a maintenance value
    even after a price jump. Dynamic venue rules require a separate protocol.
    """

    dataset_id: str
    quote_currency: str
    source_sha256: str
    known_at_ns: int
    effective_from_ns: int
    valid_until_ns: int
    symbols: tuple[SymbolMarginBrackets, ...]

    def __post_init__(self) -> None:
        for name in ("dataset_id", "source_sha256"):
            value = getattr(self, name)
            if type(value) is not str or value == "0" * 64:
                raise ValueError(f"margin schedule {name} must be a non-null digest")
            require_sha256(value, field=f"margin schedule {name}")
        unit = self.quote_currency
        if (
            type(unit) is not str
            or not unit
            or not unit.isascii()
            or not unit.isalnum()
            or unit != unit.upper()
        ):
            raise ValueError("margin schedule requires an explicit quote currency")
        for value in (self.known_at_ns, self.effective_from_ns, self.valid_until_ns):
            if type(value) is not int or not -(2**63) < value < 2**63:
                raise ValueError("margin schedule times must be exact UTC nanoseconds")
        if max(self.known_at_ns, self.effective_from_ns) >= self.valid_until_ns:
            raise ValueError("margin schedule validity interval is empty")
        if (
            type(self.symbols) is not tuple
            or not self.symbols
            or any(type(row) is not SymbolMarginBrackets for row in self.symbols)
        ):
            raise ValueError("margin schedule requires a nonempty native symbol roster")
        if len({row.symbol for row in self.symbols}) != len(self.symbols):
            raise ValueError("margin schedule symbol roster contains duplicates")

    def payload(self) -> dict[str, object]:
        """Retain the exact existing schedule digest preimage."""
        return {
            "schema_version": "fixed_progressive_margin_schedule_v1",
            "schedule": to_json_value(self),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())

    @classmethod
    def from_payload(
        cls, value: object, *, expected_digest: str
    ) -> FixedMarginSchedule:
        """Validate the canonical wire roster before restoring its native types."""
        if (
            type(value) is not dict
            or any(type(key) is not str for key in value)
            or set(value) != {"schema_version", "schedule"}
            or type(value["schema_version"]) is not str
            or value["schema_version"] != "fixed_progressive_margin_schedule_v1"
        ):
            raise ValueError("invalid margin schedule payload")
        row = value["schedule"]
        fields = {
            "dataset_id",
            "quote_currency",
            "source_sha256",
            "known_at_ns",
            "effective_from_ns",
            "valid_until_ns",
            "symbols",
        }
        if (
            type(row) is not dict
            or any(type(key) is not str for key in row)
            or set(row) != fields
            or type(row["symbols"]) is not list
            or not 1 <= len(row["symbols"]) <= 1024
        ):
            raise ValueError("invalid margin schedule field roster")

        def brackets(values: object) -> tuple[MarginBracket, ...]:
            if type(values) is not list or not 1 <= len(values) <= 1024:
                raise ValueError("invalid margin bracket wire roster")
            result = []
            for item in values:
                if (
                    type(item) is not dict
                    or any(type(key) is not str for key in item)
                    or set(item)
                    != {
                        "upper_notional",
                        "initial_margin_rate",
                        "maintenance_margin_rate",
                    }
                    or (
                        item["upper_notional"] is not None
                        and type(item["upper_notional"]) is not float
                    )
                    or type(item["initial_margin_rate"]) is not float
                    or type(item["maintenance_margin_rate"]) is not float
                ):
                    raise ValueError("invalid margin bracket wire fields")
                result.append(
                    MarginBracket(
                        item["upper_notional"],
                        item["initial_margin_rate"],
                        item["maintenance_margin_rate"],
                    )
                )
            return tuple(result)

        symbols = []
        for item in row["symbols"]:
            if (
                type(item) is not dict
                or any(type(key) is not str for key in item)
                or set(item) != {"symbol", "long", "short"}
            ):
                raise ValueError("invalid margin schedule symbol fields")
            symbols.append(
                SymbolMarginBrackets(
                    item["symbol"], brackets(item["long"]), brackets(item["short"])
                )
            )
        schedule = cls(
            row["dataset_id"],
            row["quote_currency"],
            row["source_sha256"],
            row["known_at_ns"],
            row["effective_from_ns"],
            row["valid_until_ns"],
            tuple(symbols),
        )
        if (
            type(expected_digest) is not str
            or schedule.digest != expected_digest
            or canonical_json_bytes(schedule.payload()) != canonical_json_bytes(value)
        ):
            raise ValueError("margin schedule payload or digest differs")
        return schedule

    def require_dataset(
        self, *, dataset_id: str, symbols: tuple[str, ...], first_ns: int, last_ns: int
    ) -> None:
        if dataset_id != self.dataset_id or symbols != tuple(
            row.symbol for row in self.symbols
        ):
            raise ValueError(
                "margin schedule does not match Dataset identity and ordered symbols"
            )
        if (
            max(self.known_at_ns, self.effective_from_ns) > first_ns
            or last_ns >= self.valid_until_ns
        ):
            raise ValueError(
                "margin schedule does not cover the complete Dataset time window"
            )

    def _validate_policy(self, *, leverage: Fraction, haircut: Fraction) -> None:
        for row in self.symbols:
            for bracket in (*row.long, *row.short):
                if Fraction.from_float(bracket.initial_margin_rate) * leverage < 1:
                    raise ValueError(
                        "margin schedule initial rate exceeds allowed leverage"
                    )
                if Fraction.from_float(bracket.maintenance_margin_rate) > haircut:
                    raise ValueError(
                        "margin schedule maintenance slope exceeds collateral haircut"
                    )

    def _requirements(self, values: list[Fraction]) -> tuple[Fraction, Fraction]:
        if len(values) != len(self.symbols):
            raise ValueError(
                "margin schedule requires the complete ordered position vector"
            )
        initial = maintenance = Fraction(0)
        for index, value in enumerate(values):
            i, m = self._position_requirements(index, value)
            initial += i
            maintenance += m
        return initial, maintenance

    def _position_requirements(
        self, index: int, signed_notional: Fraction
    ) -> tuple[Fraction, Fraction]:
        row = self.symbols[index]
        return _bracket_requirements(
            abs(signed_notional), row.long if signed_notional >= 0 else row.short
        )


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
    schedule: FixedMarginSchedule | None = None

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

        if self.schedule is not None:
            if type(self.schedule) is not FixedMarginSchedule:
                raise ValueError("margin schedule must be a native fixed schedule")
            self.schedule._validate_policy(leverage=leverage, haircut=haircut)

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
        if self.schedule is None:
            initial, maintenance = _position_margin_requirements(
                gross,
                Fraction.from_float(float(self.max_leverage)),
                Fraction.from_float(float(self.max_leverage)),
                Fraction.from_float(float(self.maintenance_margin_rate)),
            )
        else:
            initial, maintenance = self.schedule._requirements(values)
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
    "MarginBracket",
    "SymbolMarginBrackets",
    "FixedMarginSchedule",
    "CrossMarginSnapshot",
    "InitialMarginAdmissionError",
]
