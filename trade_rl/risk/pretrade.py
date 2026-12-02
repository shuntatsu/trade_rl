"""Hard pre-trade portfolio constraints applied before market execution."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from trade_rl._array_snapshot import checked_array_input

_TOLERANCE = 1e-12


def _copied_weight_vector(value: np.ndarray, *, field_name: str) -> np.ndarray:
    vector = (
        np.asarray(checked_array_input(value, field_name=field_name), dtype=np.float64)
        .reshape(-1)
        .copy()
    )
    if vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError(f"{field_name} must be a non-empty finite vector")
    return np.frombuffer(vector.tobytes(), dtype=np.float64)


def _finite_turnover(
    target: np.ndarray, current: np.ndarray, *, field_name: str
) -> float:
    # Finite per-symbol weights do not imply a finite L1 sum or subtraction.
    # Never allow an infinite diagnostic or risk-budget intermediate to reach
    # an order decision or serialized risk evidence.
    with np.errstate(over="ignore", invalid="ignore"):
        turnover = float(np.abs(target - current).sum())
    if not math.isfinite(turnover):
        raise ValueError(f"{field_name} must be finite")
    return turnover


@dataclass(frozen=True, slots=True)
class PreTradeRiskConfig:
    max_gross: float = 1.0
    max_abs_weight: float = 0.40
    max_turnover: float | None = 1.0
    drawdown_start: float = 0.10
    drawdown_stop: float = 0.20
    emergency_turnover_override: bool = True
    fail_closed_tolerance: float = 1e-10

    def __post_init__(self) -> None:
        for field_name, value in (
            ("max_gross", self.max_gross),
            ("max_abs_weight", self.max_abs_weight),
            ("max_turnover", self.max_turnover),
            ("drawdown_start", self.drawdown_start),
            ("drawdown_stop", self.drawdown_stop),
            ("fail_closed_tolerance", self.fail_closed_tolerance),
        ):
            if field_name == "max_turnover" and value is None:
                continue
            if type(value) is not int and type(value) is not float:
                raise ValueError(f"{field_name} must be numeric")
            try:
                finite = math.isfinite(value)
            except OverflowError as error:
                raise ValueError(f"{field_name} must be finite") from error
            if not finite:
                raise ValueError(f"{field_name} must be finite")
        if not 0.0 < self.max_gross <= 10.0:
            raise ValueError("max_gross must be within (0, 10]")
        if not 0.0 < self.max_abs_weight <= self.max_gross:
            raise ValueError("max_abs_weight must be within (0, max_gross]")
        if self.max_turnover is not None and not (
            0.0 <= self.max_turnover <= 2.0 * self.max_gross
        ):
            raise ValueError("max_turnover must be null or within [0, 2 * max_gross]")
        if not 0.0 <= self.drawdown_start <= 1.0:
            raise ValueError("drawdown_start must be within [0, 1]")
        if not 0.0 <= self.drawdown_stop <= 1.0:
            raise ValueError("drawdown_stop must be within [0, 1]")
        if self.drawdown_stop < self.drawdown_start:
            raise ValueError("drawdown_stop must be at least drawdown_start")
        if self.fail_closed_tolerance < 0.0:
            raise ValueError("fail_closed_tolerance must be non-negative")
        if type(self.emergency_turnover_override) is not bool:
            raise ValueError("emergency_turnover_override must be a boolean")


@dataclass(frozen=True, slots=True)
class RiskConstrainedTarget:
    weights: np.ndarray
    requested_turnover: float
    constrained_turnover: float
    was_constrained: bool
    reasons: tuple[str, ...]
    risk_scale: float
    projection_l1: float = 0.0
    turnover_overridden: bool = False
    proposal_weights: np.ndarray | None = None
    pretrade_weights: np.ndarray | None = None
    max_gross: float | None = None
    drawdown_budget: float | None = None
    max_abs_weight: float | None = None
    fail_closed_tolerance: float | None = None

    def __post_init__(self) -> None:
        weights = _copied_weight_vector(self.weights, field_name="weights")
        proposal = _copied_weight_vector(
            weights if self.proposal_weights is None else self.proposal_weights,
            field_name="proposal_weights",
        )
        pretrade = _copied_weight_vector(
            weights if self.pretrade_weights is None else self.pretrade_weights,
            field_name="pretrade_weights",
        )
        if proposal.shape != weights.shape or pretrade.shape != weights.shape:
            raise ValueError("risk target pipeline stages must have the same shape")
        for field_name, value in (
            ("requested_turnover", self.requested_turnover),
            ("constrained_turnover", self.constrained_turnover),
            ("projection_l1", self.projection_l1),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{field_name} must be finite and non-negative")
        if not math.isfinite(self.risk_scale) or not 0.0 <= self.risk_scale <= 1.0:
            raise ValueError("risk_scale must be within [0, 1]")
        if self.max_gross is not None and (
            not math.isfinite(self.max_gross) or self.max_gross <= 0.0
        ):
            raise ValueError("max_gross must be finite and positive when provided")
        if self.drawdown_budget is not None and (
            not math.isfinite(self.drawdown_budget)
            or not 0.0 <= self.drawdown_budget <= 1.0
        ):
            raise ValueError("drawdown_budget must be within [0, 1] when provided")
        if self.max_abs_weight is not None and (
            not math.isfinite(self.max_abs_weight) or self.max_abs_weight <= 0.0
        ):
            raise ValueError("max_abs_weight must be finite and positive when provided")
        if self.fail_closed_tolerance is not None and (
            not math.isfinite(self.fail_closed_tolerance)
            or self.fail_closed_tolerance < 0.0
        ):
            raise ValueError("fail_closed_tolerance must be non-negative when provided")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "proposal_weights", proposal)
        object.__setattr__(self, "pretrade_weights", pretrade)


def should_rebind_strategy_proposal(constrained: RiskConstrainedTarget) -> bool:
    """Return whether a constrained strategy proposal should persist to the next bar."""

    if not isinstance(constrained, RiskConstrainedTarget):
        raise TypeError("constrained must be a RiskConstrainedTarget")
    if not constrained.was_constrained:
        return False
    transient_reasons = {"drawdown_deleveraging", "max_turnover"}
    return transient_reasons.isdisjoint(constrained.reasons)


class PreTradeRisk:
    """Apply hard exposure, drawdown, emergency and order-safety constraints."""

    def __init__(self, config: PreTradeRiskConfig | None = None) -> None:
        self.config = config or PreTradeRiskConfig()

    @classmethod
    def default_for_execution(
        cls, *, max_leverage: float, allow_leverage: bool = False
    ) -> PreTradeRisk:
        """Build the canonical default risk implied by an execution leverage limit."""

        if (
            isinstance(max_leverage, bool)
            or not isinstance(max_leverage, (int, float))
            or not math.isfinite(max_leverage)
            or max_leverage <= 0.0
        ):
            raise ValueError("max_leverage must be finite and positive")
        if type(allow_leverage) is not bool:
            raise ValueError("allow_leverage must be boolean")
        hard_limit = (
            float(max_leverage) if allow_leverage else min(1.0, float(max_leverage))
        )
        return cls(
            PreTradeRiskConfig(
                max_gross=hard_limit,
                max_abs_weight=hard_limit,
                max_turnover=None,
                drawdown_start=1.0,
                drawdown_stop=1.0,
            )
        )

    def risk_scale(self, drawdown: float) -> float:
        if not math.isfinite(drawdown) or not 0.0 <= drawdown <= 1.0:
            raise ValueError("drawdown must be finite and within [0, 1]")
        start = self.config.drawdown_start
        stop = self.config.drawdown_stop
        if drawdown <= start:
            return 1.0
        if drawdown >= stop or stop == start:
            return 0.0
        return 1.0 - (drawdown - start) / (stop - start)

    def _apply_hard_limits(
        self,
        value: np.ndarray,
        *,
        risk_scale: float,
        reasons: list[str],
    ) -> np.ndarray:
        weights = np.asarray(value, dtype=np.float64).reshape(-1).copy()
        clipped = np.clip(
            weights,
            -self.config.max_abs_weight,
            self.config.max_abs_weight,
        )
        if not np.allclose(clipped, weights, atol=0.0, rtol=0.0):
            weights = clipped
            reasons.append("max_abs_weight")
        gross = float(np.abs(weights).sum())
        if gross > self.config.max_gross:
            weights *= self.config.max_gross / gross
            reasons.append("max_gross")
        if risk_scale < 1.0:
            weights *= risk_scale
            reasons.append("drawdown_deleveraging")
        return weights

    def _validate_final(self, weights: np.ndarray, *, risk_scale: float) -> None:
        tolerance = self.config.fail_closed_tolerance
        if not np.isfinite(weights).all():
            raise RuntimeError("risk projection produced non-finite weights")
        if np.max(np.abs(weights), initial=0.0) > (
            self.config.max_abs_weight * risk_scale + tolerance
        ):
            raise RuntimeError("risk projection violated max_abs_weight")
        if float(np.abs(weights).sum()) > (
            self.config.max_gross * risk_scale + tolerance
        ):
            raise RuntimeError("risk projection violated max_gross")
        if risk_scale == 0.0 and np.any(np.abs(weights) > tolerance):
            raise RuntimeError("emergency drawdown stop did not flatten target")

    def _apply_order_safety_controls(
        self,
        requested: np.ndarray,
        existing: np.ndarray,
        *,
        reasons: list[str],
        emergency_mask: np.ndarray,
        reduce_only_mask: np.ndarray,
    ) -> np.ndarray:
        controlled = requested.copy()
        reduce_only_satisfied = False
        for index, (target, current) in enumerate(
            zip(requested, existing, strict=True)
        ):
            if emergency_mask[index]:
                controlled[index] = 0.0
                continue
            if not reduce_only_mask[index]:
                continue
            if abs(current) <= _TOLERANCE:
                controlled[index] = 0.0
                reduce_only_satisfied = True
                continue
            # A fixed product tolerance can hide an actual sign flip when
            # either exposure is tiny. Only an exactly flat target may cross zero.
            if target != 0.0 and (target < 0.0) != (current < 0.0):
                raise ValueError("reduce-only target cannot change sign")
            if abs(target) >= abs(current) - _TOLERANCE:
                controlled[index] = current
                reduce_only_satisfied = True
        if reduce_only_satisfied:
            reasons.append("reduce_only_satisfied")
        return controlled

    def constrain(
        self,
        target: np.ndarray,
        *,
        current: np.ndarray,
        drawdown: float,
        emergency_flatten_mask: np.ndarray | None = None,
        reduce_only_mask: np.ndarray | None = None,
    ) -> RiskConstrainedTarget:
        requested = np.asarray(
            checked_array_input(target, field_name="target"), dtype=np.float64
        ).reshape(-1)
        existing = np.asarray(
            checked_array_input(current, field_name="current"), dtype=np.float64
        ).reshape(-1)
        if requested.size == 0 or requested.shape != existing.shape:
            raise ValueError("target and current weights must have the same shape")
        if not np.isfinite(requested).all() or not np.isfinite(existing).all():
            raise ValueError("target and current weights must be finite")
        proposal_weights = requested.copy()

        if reduce_only_mask is None:
            reduce_mask = np.zeros(requested.shape, dtype=np.bool_)
        else:
            raw_reduce_mask = np.asarray(
                checked_array_input(
                    reduce_only_mask,
                    field_name="reduce_only_mask",
                    allow_object_arrays=False,
                )
            )
            if raw_reduce_mask.dtype != np.dtype(np.bool_):
                raise TypeError("reduce_only_mask must contain booleans")
            reduce_mask = raw_reduce_mask.reshape(-1).copy()
            if reduce_mask.shape != requested.shape:
                raise ValueError("reduce_only_mask must match target weights")

        if emergency_flatten_mask is None:
            emergency_mask = np.zeros(requested.shape, dtype=np.bool_)
        else:
            raw_emergency_mask = np.asarray(
                checked_array_input(
                    emergency_flatten_mask,
                    field_name="emergency_flatten_mask",
                    allow_object_arrays=False,
                )
            )
            if raw_emergency_mask.dtype != np.dtype(np.bool_):
                raise TypeError("emergency_flatten_mask must contain booleans")
            emergency_mask = raw_emergency_mask.reshape(-1).copy()
        if emergency_mask.shape != requested.shape:
            raise ValueError("emergency flatten mask must match target weights")

        scale = self.risk_scale(drawdown)
        reasons: list[str] = []
        if np.any(reduce_mask):
            reasons.append("reduce_only")
        requested_turnover = _finite_turnover(
            requested, existing, field_name="requested_turnover"
        )

        if np.any(emergency_mask):
            requested = requested.copy()
            requested[emergency_mask] = 0.0
            reasons.append("emergency_flatten")

        controlled = self._apply_order_safety_controls(
            requested,
            existing,
            reasons=reasons,
            emergency_mask=emergency_mask,
            reduce_only_mask=reduce_mask,
        )
        ordinary_mask = ~emergency_mask
        ordinary_turnover = _finite_turnover(
            controlled[ordinary_mask],
            existing[ordinary_mask],
            field_name="ordinary_turnover",
        )

        weights = controlled.copy()
        if (
            self.config.max_turnover is not None
            and ordinary_turnover > self.config.max_turnover
        ):
            if self.config.max_turnover == 0.0:
                weights[ordinary_mask] = existing[ordinary_mask]
            else:
                weights[ordinary_mask] = existing[ordinary_mask] + (
                    controlled[ordinary_mask] - existing[ordinary_mask]
                ) * (self.config.max_turnover / ordinary_turnover)
            reasons.append("max_turnover")

        before_hard = weights.copy()
        weights = self._apply_hard_limits(
            weights,
            risk_scale=scale,
            reasons=reasons,
        )
        hard_changed = not np.allclose(
            before_hard,
            weights,
            atol=_TOLERANCE,
            rtol=0.0,
        )
        constrained_turnover = _finite_turnover(
            weights, existing, field_name="constrained_turnover"
        )
        turnover_overridden = False

        emergency_turnover = _finite_turnover(
            weights[emergency_mask],
            existing[emergency_mask],
            field_name="emergency_turnover",
        )
        if emergency_turnover > _TOLERANCE:
            turnover_overridden = True
            reasons.append("emergency_turnover_override")
        if (
            hard_changed
            and self.config.max_turnover is not None
            and constrained_turnover > self.config.max_turnover + _TOLERANCE
        ):
            if self.config.emergency_turnover_override:
                turnover_overridden = True
                reasons.append("hard_risk_turnover_override")
            else:
                raise RuntimeError(
                    "hard risk target requires turnover above configured maximum"
                )

        self._validate_final(weights, risk_scale=scale)
        projection_l1 = _finite_turnover(
            proposal_weights, weights, field_name="projection_l1"
        )
        return RiskConstrainedTarget(
            weights=weights,
            requested_turnover=requested_turnover,
            constrained_turnover=constrained_turnover,
            was_constrained=bool(reasons),
            reasons=tuple(dict.fromkeys(reasons)),
            risk_scale=scale,
            projection_l1=projection_l1,
            turnover_overridden=turnover_overridden,
            proposal_weights=proposal_weights,
            pretrade_weights=weights,
            max_gross=self.config.max_gross,
            drawdown_budget=self.config.drawdown_start,
            max_abs_weight=self.config.max_abs_weight,
            fail_closed_tolerance=self.config.fail_closed_tolerance,
        )
