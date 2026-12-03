"""Explicit current-row owned-asset target allocation over the native cursor.

Target weights use the pre-conversion full economic equity, fixed once per
allocation. Sell first, then buy in canonical collateral roster order. All
accounting, fees, observed capacity and purchase admission belong to the
existing session/conversion owner. No learned allocation, automatic sale,
borrowing, cross-collateral subsidy or future observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import (
    ZERO,
    amount,
    fraction,
    record,
    require_payload,
)
from trade_rl.simulation.product_accounts.collateral import _pin
from trade_rl.simulation.product_accounts.collateral_conversion import (
    CollateralConversion,
)
from trade_rl.simulation.product_accounts.collateral_exposure import (
    OwnedCollateralExposure,
)
from trade_rl.simulation.product_accounts.reservation import FuturesAdmissionError
from trade_rl.simulation.stateful.multi_collateral_session import MultiCollateralSession

CollateralTargets = tuple[Fraction | None, ...]


@dataclass(frozen=True, slots=True)
class CollateralAllocationConfig:
    """Caller-declared local unit increments and bounded total lot search."""

    lot_units: tuple[Fraction, ...]
    max_lots: int

    def __post_init__(self) -> None:
        if type(self.lot_units) is not tuple or not 1 <= len(self.lot_units) <= 1024:
            raise ValueError("invalid collateral allocation lot roster")
        for lot in self.lot_units:
            amount(lot, "collateral allocation lot", positive=True)
        if type(self.max_lots) is not int or not 1 <= self.max_lots <= 1024:
            raise ValueError("invalid collateral allocation lot bound")

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_collateral_allocation_config_v1",
            "lot_units": [str(x) for x in self.lot_units],
            "max_lots": self.max_lots,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


@dataclass(frozen=True, slots=True)
class CollateralAllocation:
    before_digest: str
    config_digest: str
    policy_digest: str
    observation_digest: str
    requested_weights: CollateralTargets
    target_units: tuple[Fraction | None, ...]
    remaining_units: tuple[Fraction, ...]
    conversions: tuple[CollateralConversion, ...]
    refusals: tuple[tuple[str, str], ...]
    before_exposure: OwnedCollateralExposure
    after_exposure: OwnedCollateralExposure
    after: MultiCollateralSession

    @property
    def reward(self) -> Fraction:
        return amount(
            (self.after_exposure.equity_quote - self.before_exposure.equity_quote)
            / self.after.state.account.initial_capital_quote,
            "collateral allocation reward",
        )

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_owned_collateral_allocation_v1",
            "before_digest": self.before_digest,
            "config_digest": self.config_digest,
            "policy_digest": self.policy_digest,
            "observation_digest": self.observation_digest,
            "requested_weights": [
                None if x is None else str(x) for x in self.requested_weights
            ],
            "target_units": [None if x is None else str(x) for x in self.target_units],
            "remaining_units": [str(x) for x in self.remaining_units],
            "conversions": [c.payload() for c in self.conversions],
            "refusals": [list(x) for x in self.refusals],
            "before_exposure": self.before_exposure.payload(),
            "after_exposure": self.after_exposure.payload(),
            "after_digest": self.after.digest,
            "reward": str(self.reward),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def allocate_collateral(
    before: MultiCollateralSession,
    targets: CollateralTargets,
    *,
    config: CollateralAllocationConfig,
) -> CollateralAllocation:
    if (
        type(before) is not MultiCollateralSession
        or type(config) is not CollateralAllocationConfig
    ):
        raise ValueError("allocation requires native cursor and config")
    limits = before.policy.owned_collateral_risk
    if limits is None:
        raise ValueError("allocation requires pinned owned-collateral exposure policy")
    if before.state.order_book.active_orders:
        raise ValueError("collateral allocation cannot start with pending orders")
    inv = before.state.account.collateral
    assert inv is not None
    if (
        type(targets) is not tuple
        or len(targets) != len(inv.quantities)
        or len(config.lot_units) != len(inv.quantities)
    ):
        raise ValueError("collateral allocation target/lot roster differs")
    exposure = limits.exposure(before.state)
    units: list[Fraction | None] = []
    counts: list[int] = []
    # Compute every target and capacity-bounded search size before any conversion.
    for target, q, price, used, lot in zip(
        targets,
        inv.quantities,
        inv.observation.prices,
        inv.used_capacity_units,
        config.lot_units,
        strict=True,
    ):
        if target is None:
            units.append(None)
            counts.append(0)
            continue
        amount(target, "collateral target weight", nonnegative=True)
        if target > 10:
            raise ValueError("collateral target weight exceeds bound")
        if target and exposure.equity_quote <= ZERO:
            raise ValueError("positive allocation requires positive economic equity")
        if (q / lot).denominator != 1:
            raise ValueError(
                "owned inventory is not aligned to declared allocation lot"
            )
        raw = amount(
            target * max(ZERO, exposure.equity_quote) / price.mark_quote,
            "collateral target units",
            nonnegative=True,
        )
        desired = amount(
            (raw // lot) * lot, "lot-aligned collateral target", nonnegative=True
        )
        delta = desired - q
        lots = min(abs(delta) // lot, (price.executable_units - used) // lot)
        if before.at_end and delta > ZERO:
            raise ValueError("cannot purchase collateral at end of tape")
        units.append(desired)
        counts.append(lots if delta >= ZERO else -lots)
    if sum(map(abs, counts)) > config.max_lots:
        raise ValueError("collateral allocation lot search exceeds explicit bound")
    after = before
    conversions = []
    refusals = []
    for side in (-1, 1):
        for name, count, lot in zip(
            inv.policy.symbols, counts, config.lot_units, strict=True
        ):
            if count * side <= 0:
                continue
            if side < 0:
                after, result = after.convert(name, count * lot)
                conversions.append(result)
                continue
            # Every attempt starts at the same immutable current account. A
            # failed candidate consumes neither cash nor observed capacity.
            rejection = None
            for n in range(count, 0, -1):
                try:
                    candidate, result = after.convert(name, n * lot)
                except FuturesAdmissionError as error:
                    if error.code not in ("initial_margin", "hard_risk"):
                        raise
                    rejection = error.code
                else:
                    after = candidate
                    conversions.append(result)
                    break
            if rejection is not None:
                refusals.append((name, rejection))
    final = after.state.account.collateral
    assert final is not None
    remaining = tuple(
        ZERO
        if target is None
        else amount(target - q, "unfilled collateral target units")
        for target, q in zip(units, final.quantities, strict=True)
    )
    allocation = CollateralAllocation(
        before.digest,
        config.digest,
        before.policy.digest,
        inv.observation.digest,
        targets,
        tuple(units),
        remaining,
        tuple(conversions),
        tuple(refusals),
        exposure,
        limits.exposure(after.state),
        after,
    )
    # Independently join the actual native receipts, fixed observed prices and
    # initial capital. No economic value is invented by target projection.
    equity = exposure.equity_quote
    state_digest = before.state.digest
    marks = {p.asset: p.mark_quote for p in inv.observation.prices}
    for conversion in conversions:
        equity = amount(
            equity
            + conversion.quantity_units
            * (marks[conversion.asset] - conversion.execution_price_quote)
            - conversion.fee_quote,
            "allocation equity path",
        )
        if (
            conversion.before_digest != state_digest
            or conversion.observation_digest != inv.observation.digest
            or conversion.processing_index != before.state.mark_index
            or conversion.after.account.equity_quote != equity
        ):
            raise ValueError("allocation conversion chain differs")
        state_digest = conversion.after.digest
    if (
        equity != allocation.after_exposure.equity_quote
        or state_digest != after.state.digest
    ):
        raise ValueError("allocation equity path differs")
    _ = allocation.digest
    return allocation


def verify_collateral_allocation(
    before: MultiCollateralSession,
    value: object,
    *,
    config: CollateralAllocationConfig,
    expected_digest: str,
) -> CollateralAllocation:
    _pin(expected_digest, "collateral allocation receipt")
    p = record(
        value,
        {
            "schema",
            "before_digest",
            "config_digest",
            "policy_digest",
            "observation_digest",
            "requested_weights",
            "target_units",
            "remaining_units",
            "conversions",
            "refusals",
            "before_exposure",
            "after_exposure",
            "after_digest",
            "reward",
        },
        field="collateral allocation",
    )
    if (
        type(before) is not MultiCollateralSession
        or type(config) is not CollateralAllocationConfig
        or any(
            type(p[k]) is not str
            for k in (
                "schema",
                "before_digest",
                "config_digest",
                "policy_digest",
                "observation_digest",
            )
        )
        or p["schema"] != "local_owned_collateral_allocation_v1"
        or p["before_digest"] != before.digest
        or p["config_digest"] != config.digest
        or p["policy_digest"] != before.policy.digest
        or p["observation_digest"] != before.current_event.collateral.digest
    ):
        raise ValueError("collateral allocation context differs")
    weights = p["requested_weights"]
    if type(weights) is not list or len(weights) != len(config.lot_units):
        raise ValueError("invalid collateral allocation target roster")
    result = allocate_collateral(
        before,
        tuple(
            None if x is None else fraction(x, "collateral target weight")
            for x in weights
        ),
        config=config,
    )
    require_payload(result.payload(), value, expected_digest)
    return result
