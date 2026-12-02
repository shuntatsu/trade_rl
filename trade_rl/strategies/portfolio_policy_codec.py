"""Pure array and action-code projection for joint portfolio policies."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import cast

import numpy as np

from trade_rl.strategies.portfolio import (
    PortfolioDecisionSnapshot,
    PortfolioPendingOrderSnapshot,
    PortfolioTargetProposal,
)

ACTION_HOLD = 0
ACTION_SHORT = 1
ACTION_FLAT = 2
ACTION_LONG = 3
ACTION_CODES = (ACTION_HOLD, ACTION_SHORT, ACTION_FLAT, ACTION_LONG)

PORTFOLIO_GYM_OBSERVATION_SCHEMA = "shared_portfolio_gym_observation_v1"
ACCOUNT_FIELDS = (
    "quantity",
    "weight",
    "mark_price",
    "contract_multiplier",
)
PORTFOLIO_GYM_OBSERVATION_KEYS = (
    "features",
    "feature_available",
    "feature_staleness",
    "global_features",
    "global_feature_available",
    "account",
    "portfolio",
    "risk",
    "active_orders",
    "clock",
    "terminal",
)
PORTFOLIO_STATE_FIELDS = (
    "cash",
    "portfolio_value",
    "peak_value",
    "max_drawdown",
    "turnover_total",
    "total_cost",
    "funding_pnl",
    "borrow_cost",
    "margin_used",
    "maintenance_margin",
    "maintenance_requirement",
    "margin_deficit",
    "insolvent",
    "termination_reason_code",
)
RISK_STATE_FIELDS = (
    "max_gross",
    "max_abs_weight",
    "max_turnover",
    "has_max_turnover",
    "drawdown_start",
    "drawdown_stop",
    "emergency_turnover_override",
    "fail_closed_tolerance",
)
ACTIVE_ORDER_FIELDS = (
    "present",
    "order_type_code",
    "time_in_force_code",
    "status_code",
    "requested_quantity",
    "remaining_quantity",
    "reduce_only",
    "submit_index",
    "eligible_index",
    "has_last_processed_index",
    "last_processed_index",
    "has_trigger_index",
    "trigger_index",
    "has_expiry_index",
    "expiry_index",
    "has_limit_price",
    "limit_price",
    "has_stop_price",
    "stop_price",
    "has_submission_reference_price",
    "submission_reference_price",
)

_ORDER_TYPE_CODES = {
    "market": 1,
    "limit": 2,
    "stop_market": 3,
}
_TIME_IN_FORCE_CODES = {
    "ioc": 1,
    "day": 2,
    "gtc": 3,
}
_ORDER_STATUS_CODES = {
    status: index
    for index, status in enumerate(
        (
            "submitted",
            "latency_wait",
            "eligible",
            "triggered",
            "partially_filled",
            "filled",
            "rejected",
            "expired",
            "cancelled",
        ),
        start=1,
    )
}
_TERMINATION_REASON_CODES = {
    reason: index
    for index, reason in enumerate(
        (
            "minimum_equity",
            "execution_cost_exhaustion",
            "margin_call",
            "liquidation",
            "drawdown_stop",
            "insolvency",
        ),
        start=1,
    )
}


def encode_portfolio_decision_snapshot(
    snapshot: PortfolioDecisionSnapshot,
) -> dict[str, np.ndarray]:
    """Return detached raw-v1 arrays for one nonterminal portfolio snapshot."""

    if not isinstance(snapshot, PortfolioDecisionSnapshot):
        raise TypeError("snapshot must be a PortfolioDecisionSnapshot")
    account = snapshot.account
    reason = account.termination_reason
    if reason is None:
        reason_code = 0
    else:
        try:
            reason_code = _TERMINATION_REASON_CODES[reason]
        except KeyError as error:
            raise ValueError("snapshot has an unknown termination reason") from error
    risk = snapshot.risk
    return {
        "features": np.asarray(snapshot.features, dtype=np.float64).copy(),
        "feature_available": np.asarray(
            snapshot.feature_available, dtype=np.int8
        ).copy(),
        "feature_staleness": np.asarray(
            snapshot.feature_staleness, dtype=np.float64
        ).copy(),
        "global_features": np.asarray(
            snapshot.global_features, dtype=np.float64
        ).copy(),
        "global_feature_available": np.asarray(
            snapshot.global_feature_available, dtype=np.int8
        ).copy(),
        "account": np.column_stack(
            (
                account.quantities,
                account.weights,
                account.mark_prices,
                account.contract_multipliers,
            )
        ).astype(np.float64, copy=False),
        "portfolio": np.asarray(
            (
                account.cash,
                account.portfolio_value,
                account.peak_value,
                account.max_drawdown,
                account.turnover_total,
                account.total_cost,
                account.funding_pnl,
                account.borrow_cost,
                account.margin_used,
                account.maintenance_margin,
                account.maintenance_requirement,
                account.margin_deficit,
                float(account.insolvent),
                float(reason_code),
            ),
            dtype=np.float64,
        ),
        "risk": np.asarray(
            (
                risk.max_gross,
                risk.max_abs_weight,
                0.0 if risk.max_turnover is None else risk.max_turnover,
                float(risk.max_turnover is not None),
                risk.drawdown_start,
                risk.drawdown_stop,
                float(risk.emergency_turnover_override),
                risk.fail_closed_tolerance,
            ),
            dtype=np.float64,
        ),
        "active_orders": encode_portfolio_active_orders(
            len(snapshot.symbols), snapshot.active_orders
        ),
        "clock": np.asarray(
            (
                snapshot.index,
                snapshot.timestamp_ns,
                snapshot.agent_stop_index,
                snapshot.remaining_decisions,
            ),
            dtype=np.int64,
        ),
        "terminal": np.zeros(1, dtype=np.int8),
    }


def encode_portfolio_active_orders(
    n_symbols: int,
    active_orders: tuple[PortfolioPendingOrderSnapshot, ...],
) -> np.ndarray:
    if type(n_symbols) is not int or n_symbols <= 0:
        raise ValueError("n_symbols must be a positive native integer")
    encoded = np.zeros((n_symbols, len(ACTIVE_ORDER_FIELDS)), dtype=np.float64)
    seen: set[int] = set()
    for order in active_orders:
        symbol_index = order.symbol_index
        if type(symbol_index) is not int or not 0 <= symbol_index < n_symbols:
            raise ValueError("active order symbol index must be in the roster")
        if symbol_index in seen:
            raise ValueError(
                "the observation supports at most one active order per symbol"
            )
        seen.add(symbol_index)
        try:
            order_type = _ORDER_TYPE_CODES[order.order_type]
            time_in_force = _TIME_IN_FORCE_CODES[order.time_in_force]
            status = _ORDER_STATUS_CODES[order.status]
        except KeyError as error:
            raise ValueError(
                "active order contains an unsupported enum value"
            ) from error
        values = (
            1.0,
            float(order_type),
            float(time_in_force),
            float(status),
            order.requested_quantity,
            order.remaining_quantity,
            float(order.reduce_only),
            float(order.submit_index),
            float(order.eligible_index),
            float(order.last_processed_index is not None),
            0.0
            if order.last_processed_index is None
            else float(order.last_processed_index),
            float(order.trigger_index is not None),
            0.0 if order.trigger_index is None else float(order.trigger_index),
            float(order.expiry_index is not None),
            0.0 if order.expiry_index is None else float(order.expiry_index),
            float(order.limit_price is not None),
            0.0 if order.limit_price is None else order.limit_price,
            float(order.stop_price is not None),
            0.0 if order.stop_price is None else order.stop_price,
            float(order.submission_reference_price is not None),
            (
                0.0
                if order.submission_reference_price is None
                else order.submission_reference_price
            ),
        )
        encoded[symbol_index] = np.asarray(values, dtype=np.float64)
    return encoded


def _decode_action_counts(action: object, counts: tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(action, (tuple, list)) and any(
        isinstance(value, (bool, np.bool_)) for value in action
    ):
        raise TypeError("action codes may not contain booleans")
    values = np.asarray(action)
    if values.shape != (len(counts),):
        raise ValueError("action must contain exactly one code per symbol")
    if values.dtype.kind not in "iu":
        raise TypeError("action codes must be integers, not booleans or floats")
    codes = tuple(int(value) for value in values)
    if any(not 0 <= code < count for code, count in zip(codes, counts, strict=True)):
        raise ValueError("action code is outside the declared action space")
    return codes


def decode_portfolio_action_codes(action: object, *, n_symbols: int) -> tuple[int, ...]:
    """Validate the legacy four native codes without reinterpretation."""
    if type(n_symbols) is not int or n_symbols <= 0:
        raise ValueError("n_symbols must be a positive native integer")
    return _decode_action_counts(action, (len(ACTION_CODES),) * n_symbols)


@dataclass(frozen=True, slots=True)
class ExposureActionGrid:
    """Immutable signed notional/equity targets, NOT venue leverage settings.

    Code zero means quantity-preserving HOLD. Codes 1..N index the exact
    ascending signed targets, including an explicit zero. Ordered symbol and
    target rosters are part of the versioned learning/inference declaration.
    The joint risk/execution owners may reduce or refuse any proposed target.
    """

    symbols: tuple[str, ...]
    signed_targets: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        if (
            type(self.symbols) is not tuple
            or not 1 <= len(self.symbols) <= 1024
            or any(
                type(name) is not str or not name or name.strip() != name
                for name in self.symbols
            )
            or len(set(self.symbols)) != len(self.symbols)
            or type(self.signed_targets) is not tuple
            or len(self.signed_targets) != len(self.symbols)
        ):
            raise ValueError(
                "exposure action grid requires an ordered unique symbol roster"
            )
        for row in self.signed_targets:
            if (
                type(row) is not tuple
                or not 3 <= len(row) <= 65
                or any(
                    type(value) is not float
                    or not math.isfinite(value)
                    or abs(value) > 10.0
                    or (value == 0.0 and math.copysign(1.0, value) < 0)
                    for value in row
                )
                or any(a >= b for a, b in zip(row, row[1:]))
                or row[0] >= 0.0
                or row[-1] <= 0.0
                or 0.0 not in row
            ):
                raise ValueError(
                    "exposure levels require strictly ordered finite native signed targets and one positive zero"
                )

    @property
    def action_counts(self) -> tuple[int, ...]:
        return tuple(len(row) + 1 for row in self.signed_targets)

    @property
    def max_abs_weights(self) -> tuple[float, ...]:
        return tuple(max(abs(row[0]), abs(row[-1])) for row in self.signed_targets)

    def payload(self) -> dict[str, object]:
        return {
            "schema": "portfolio_exposure_action_grid_v1",
            "symbols": list(self.symbols),
            "signed_targets": [list(row) for row in self.signed_targets],
        }

    @classmethod
    def from_payload(cls, value: object) -> ExposureActionGrid:
        if (
            type(value) is not dict
            or set(value) != {"schema", "symbols", "signed_targets"}
            or type(value["schema"]) is not str
            or value["schema"] != "portfolio_exposure_action_grid_v1"
            or type(value["symbols"]) is not list
            or type(value["signed_targets"]) is not list
            or not 1 <= len(value["symbols"]) <= 1024
            or len(value["signed_targets"]) != len(value["symbols"])
            or any(
                type(row) is not list or not 3 <= len(row) <= 65
                for row in value["signed_targets"]
            )
        ):
            raise ValueError("invalid exposure action grid payload")
        return cls(
            tuple(value["symbols"]),
            tuple(tuple(row) for row in value["signed_targets"]),
        )

    def require_limits(
        self,
        *,
        symbols: tuple[str, ...],
        target_abs_weights: tuple[float, ...],
        max_leverage: float,
        max_gross: float,
        max_abs_weight: float,
        margin_mode: str,
        allow_short: bool,
    ) -> None:
        if (
            type(margin_mode) is not str
            or margin_mode != "cross_strict"
            or allow_short is not True
        ):
            raise ValueError(
                "dynamic exposure requires explicit cross_strict with short admission"
            )
        limits = (max_leverage, max_gross, max_abs_weight)
        if any(
            type(v) not in (int, float) or not math.isfinite(v) or v <= 0
            for v in limits
        ):
            raise ValueError("dynamic exposure limits must be finite and positive")
        if not 0.0 < max_abs_weight <= max_gross <= max_leverage <= 10.0:
            raise ValueError("dynamic risk limits must fit execution max_leverage")

        if (
            symbols != self.symbols
            or target_abs_weights != self.max_abs_weights
            or any(v > min(limits) for v in self.max_abs_weights)
        ):
            raise ValueError(
                "dynamic exposure grid differs from symbol, target or risk limits"
            )

    def decode(self, action: object) -> tuple[int, ...]:
        return _decode_action_counts(action, self.action_counts)

    def proposal(
        self, action: object, snapshot: PortfolioDecisionSnapshot
    ) -> PortfolioTargetProposal:
        if (
            not isinstance(snapshot, PortfolioDecisionSnapshot)
            or snapshot.symbols != self.symbols
        ):
            raise ValueError("dynamic exposure snapshot symbol roster differs")
        codes = self.decode(action)
        holds = tuple(i for i, code in enumerate(codes) if code == 0)
        return PortfolioTargetProposal(
            target_weights=tuple(
                snapshot.account.weights[i] if code == 0 else row[code - 1]
                for i, (row, code) in enumerate(
                    zip(self.signed_targets, codes, strict=True)
                )
            ),
            hold_current_quantity_symbols=holds,
        )


def portfolio_action_to_proposal(
    action: object,
    snapshot: PortfolioDecisionSnapshot,
    target_abs_weights: tuple[float, ...],
) -> PortfolioTargetProposal:
    """Map action codes to numeric targets and explicit quantity-preserving HOLDs."""

    if not isinstance(snapshot, PortfolioDecisionSnapshot):
        raise TypeError("snapshot must be a PortfolioDecisionSnapshot")
    if type(target_abs_weights) is not tuple or len(target_abs_weights) != len(
        snapshot.symbols
    ):
        raise TypeError("target_abs_weights must be a symbol-aligned tuple")
    weights: list[float] = []
    for value in cast(tuple[object, ...], target_abs_weights):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError("target_abs_weights must contain real non-boolean values")
        try:
            resolved = float(value)
        except OverflowError as error:
            raise ValueError("target_abs_weights must be finite") from error
        if not math.isfinite(resolved) or resolved < 0.0:
            raise ValueError("target_abs_weights must be finite and non-negative")
        weights.append(resolved)

    codes = decode_portfolio_action_codes(action, n_symbols=len(snapshot.symbols))
    target_weights: list[float] = []
    hold_symbols: list[int] = []
    for symbol_index, code in enumerate(codes):
        if code == ACTION_HOLD:
            target_weights.append(snapshot.account.weights[symbol_index])
            hold_symbols.append(symbol_index)
        elif code == ACTION_SHORT:
            target_weights.append(-weights[symbol_index])
        elif code == ACTION_FLAT:
            target_weights.append(0.0)
        elif code == ACTION_LONG:
            target_weights.append(weights[symbol_index])
        else:
            raise ValueError("action code is not supported")
    return PortfolioTargetProposal(
        target_weights=tuple(target_weights),
        hold_current_quantity_symbols=tuple(hold_symbols),
    )


__all__ = [
    "ACCOUNT_FIELDS",
    "ACTION_CODES",
    "ACTION_FLAT",
    "ACTION_HOLD",
    "ACTION_LONG",
    "ACTION_SHORT",
    "ACTIVE_ORDER_FIELDS",
    "ExposureActionGrid",
    "PORTFOLIO_GYM_OBSERVATION_KEYS",
    "PORTFOLIO_GYM_OBSERVATION_SCHEMA",
    "PORTFOLIO_STATE_FIELDS",
    "RISK_STATE_FIELDS",
    "decode_portfolio_action_codes",
    "encode_portfolio_active_orders",
    "encode_portfolio_decision_snapshot",
    "portfolio_action_to_proposal",
]
