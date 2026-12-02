"""Decision-known weight projection for the exact local credit ledger."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from trade_rl.risk.pretrade import PreTradeRisk, PreTradeRiskConfig
from trade_rl.simulation.product_accounts._values import ZERO, amount
from trade_rl.simulation.product_accounts.credit_event import CreditEventState
from trade_rl.simulation.product_accounts.credit_reservation import CreditFillLimits
from trade_rl.simulation.quantities import exact_quantity

WeightTargets = tuple[float | None, ...]
UnitTargets = tuple[Fraction | None, ...]


@dataclass(frozen=True, slots=True)
class CreditWeightDecision:
    requested_weights: WeightTargets
    current_weights: tuple[Fraction, ...]
    approved_weights: tuple[float, ...]
    effective_holds: tuple[int, ...]
    reasons: tuple[str, ...]
    risk_scale: float
    fill_limits: CreditFillLimits

    def payload(self) -> dict[str, object]:
        return {
            "requested_weights": list(self.requested_weights),
            "current_weights": [str(v) for v in self.current_weights],
            "approved_weights": list(self.approved_weights),
            "effective_holds": list(self.effective_holds),
            "reasons": list(self.reasons),
            "risk_scale": self.risk_scale,
            "fill_limits": self.fill_limits.payload(),
        }


def project_credit_weights(
    state: CreditEventState,
    config: PreTradeRiskConfig,
    targets: WeightTargets,
    *,
    drawdown: Fraction,
) -> tuple[UnitTargets, CreditWeightDecision]:
    """Use only current marked equity/inventory and the canonical risk projector."""
    if type(state) is not CreditEventState or type(config) is not PreTradeRiskConfig:
        raise ValueError(
            "credit weight projection requires native state and risk config"
        )
    amount(drawdown, "credit decision drawdown", nonnegative=True)
    if drawdown > 1:
        raise ValueError("credit decision drawdown exceeds one")
    balances = state.account.credit.account.balances[1:]
    if (
        type(targets) is not tuple
        or len(targets) != len(balances)
        or any(
            v is not None
            and (type(v) is not float or not np.isfinite(v) or abs(v) > 10)
            for v in targets
        )
    ):
        raise ValueError("invalid numeric credit weight vector")
    equity = state.account.credit.account.equity_quote
    current = tuple(
        amount(b.net_value_quote / equity, "current credit weight")
        if equity > ZERO
        else ZERO
        for b in balances
    )
    existing = np.asarray([float(v) for v in current], dtype=np.float64)
    requested = np.asarray(
        [existing[i] if v is None else v for i, v in enumerate(targets)],
        dtype=np.float64,
    )
    constrained = PreTradeRisk(config).constrain(
        requested,
        current=existing,
        drawdown=float(drawdown),
        emergency_flatten_mask=np.ones(len(balances), dtype=np.bool_)
        if equity <= ZERO
        else None,
    )
    weights = tuple(float(v) for v in constrained.weights)
    holds = tuple(
        i
        for i, v in enumerate(targets)
        if v is None and weights[i] == existing[i] and equity > ZERO
    )
    scale = exact_quantity(constrained.risk_scale)
    limits = CreditFillLimits(
        exact_quantity(float(config.max_gross)) * scale,
        exact_quantity(float(config.max_abs_weight)) * scale,
    )
    units: list[Fraction | None] = []
    for i, (b, rule, weight) in enumerate(
        zip(balances, state.policy.rules, weights, strict=True)
    ):
        if i in holds:
            units.append(None)
            continue
        raw = exact_quantity(weight) * max(ZERO, equity) / b.mark_price_quote
        units.append(
            amount(
                (1 if raw >= ZERO else -1)
                * (abs(raw) // rule.lot_size)
                * rule.lot_size,
                "credit weight target units",
            )
        )
    return tuple(units), CreditWeightDecision(
        targets,
        current,
        weights,
        holds,
        constrained.reasons,
        constrained.risk_scale,
        limits,
    )
