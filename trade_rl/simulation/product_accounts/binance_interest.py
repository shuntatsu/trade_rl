"""Documented Binance margin interest clock (offline software only).

Source: the official 2026-04-30 announcement and FAQ updated 2026-06-16.
The profile pins the interpreted rules, not authenticated venue execution.
BNB conversion, portfolio margin and per-loan rounding allocation are excluded.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import ONE, ZERO, amount, revision

SECOND_NS = 1_000_000_000
HOUR_NS = 3_600 * SECOND_NS
PRORATED_FROM_NS = 1_777_536_000 * SECOND_NS
INTEREST_QUANTUM = Fraction(1, 100_000_000)


def interest_profile() -> dict[str, object]:
    return {
        "schema": "local_binance_margin_interest_profile_v1",
        "sources": [
            {
                "url": "https://www.binance.com/en/support/announcement/detail/96692c075f7642e99b28eb7e86c49f94",
                "published": "2026-04-30",
            },
            {
                "url": "https://www.binance.com/en/support/faq/detail/360030157812",
                "updated": "2026-06-16",
            },
            {
                "url": "https://developers.binance.com/en/docs/catalog/core-trading-margin-trading/api/rest-api/borrow-repay"
            },
        ],
        "checked_date_jst": "2026-12-04",
        "prorated_from_ns": PRORATED_FROM_NS,
        "before_cutover": "full_hour_on_borrow",
        "after_cutover": "floor_borrow_timestamp_to_second_then_fraction_to_next_utc_hour",
        "periodic": "full_hour_at_current_observed_rate_on_outstanding_principal",
        "rounding": "ceiling_to_1e-8_per_asset_charge",
        "ordering": "periodic_before_explicit_borrow_or_repayment_at_hourly_row",
        "scope": "same_asset_simple_interest_only",
        "venue_execution_certified": False,
    }


def interest_profile_digest() -> str:
    return content_digest(interest_profile())


def rounded_interest(
    principal: Fraction, hourly_rate: Fraction, hours: Fraction = ONE
) -> Fraction:
    amount(principal, "interest principal", nonnegative=True)
    amount(hourly_rate, "hourly interest rate", nonnegative=True)
    amount(hours, "interest-bearing hours", nonnegative=True)
    raw = amount(
        principal * hourly_rate * hours, "unrounded interest", nonnegative=True
    )
    return amount(
        -(-raw // INTEREST_QUANTUM) * INTEREST_QUANTUM,
        "rounded interest",
        nonnegative=True,
    )


def first_interest_charge(
    principal: Fraction, hourly_rate: Fraction, timestamp_ns: int
) -> Fraction:
    amount(principal, "borrowed principal", positive=True)
    revision(timestamp_ns)
    hours = ONE
    if timestamp_ns >= PRORATED_FROM_NS:
        seconds = timestamp_ns // SECOND_NS
        hours = Fraction(3600 - seconds % 3600, 3600)
    return rounded_interest(principal, hourly_rate, hours)


def require_hourly_interval(previous_ns: int, current_ns: int) -> None:
    revision(previous_ns)
    revision(current_ns)
    if not previous_ns < current_ns <= (previous_ns // HOUR_NS + 1) * HOUR_NS:
        raise ValueError("Binance hourly clock cannot skip a UTC hourly boundary")


def periodic_charges(
    principal: tuple[Fraction, ...],
    hourly_rates: tuple[Fraction, ...],
    previous_ns: int,
    current_ns: int,
) -> tuple[Fraction, ...]:
    require_hourly_interval(previous_ns, current_ns)
    if (
        type(principal) is not tuple
        or type(hourly_rates) is not tuple
        or len(principal) != len(hourly_rates)
    ):
        raise ValueError("hourly interest requires aligned native rates")
    for p, r in zip(principal, hourly_rates, strict=True):
        amount(p, "interest principal", nonnegative=True)
        amount(r, "hourly interest rate", nonnegative=True)
    return tuple(
        rounded_interest(p, r) if current_ns % HOUR_NS == 0 else ZERO
        for p, r in zip(principal, hourly_rates, strict=True)
    )


@dataclass(frozen=True, slots=True)
class BinanceFillInterest:
    """Observed rates/time for one fill; reservation uses a full-hour bound."""

    timestamp_ns: int
    hourly_rates: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        revision(self.timestamp_ns)
        if (
            type(self.hourly_rates) is not tuple
            or not 2 <= len(self.hourly_rates) <= 1024
        ):
            raise ValueError("Binance fill interest requires native quote-first rates")
        for rate in self.hourly_rates:
            amount(rate, "hourly fill interest rate", nonnegative=True)

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_binance_fill_interest_v1",
            "interest_profile_digest": interest_profile_digest(),
            "timestamp_ns": self.timestamp_ns,
            "hourly_rates": [str(r) for r in self.hourly_rates],
        }

    def charges(self, borrowed: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
        if type(borrowed) is not tuple or len(borrowed) != len(self.hourly_rates):
            raise ValueError("Binance fill interest roster differs")
        for q in borrowed:
            amount(q, "fill borrowed units", nonnegative=True)
        return tuple(
            first_interest_charge(q, rate, self.timestamp_ns) if q else ZERO
            for q, rate in zip(borrowed, self.hourly_rates, strict=True)
        )
