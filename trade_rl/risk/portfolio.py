"""Optional portfolio-level risk constraints applied before market execution."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from trade_rl.artifacts.hashing import content_digest

_TOLERANCE = 1e-12


def _quadratic_projection(
    weights: np.ndarray, covariance: np.ndarray
) -> tuple[float, float]:
    matrix_weights = weights @ covariance
    variance = float(matrix_weights @ weights)
    # A BLAS dot product may hide underflow flags. Check the second
    # contraction's operands explicitly when the result is tiny.
    if abs(variance) <= np.finfo(np.float64).tiny:
        np.multiply(matrix_weights, weights)
    cancellation_scale = float(
        np.sum(
            np.abs(weights[:, None] * covariance * weights[None, :]),
            dtype=np.float64,
        )
    )
    return variance, cancellation_scale


def _projected_variance(weights: np.ndarray, covariance: np.ndarray) -> float:
    # A minor underflowing term need not invalidate a normal-scale result.
    # Recheck tiny results only on the exceptional path, using the exact
    # binary64 inputs to distinguish genuine cancellation from lost variance.
    underflow = False
    try:
        with np.errstate(over="ignore", invalid="ignore", under="raise"):
            variance, cancellation_scale = _quadratic_projection(weights, covariance)
    except FloatingPointError:
        underflow = True
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            variance, cancellation_scale = _quadratic_projection(weights, covariance)
    if not math.isfinite(variance) or not math.isfinite(cancellation_scale):
        raise ValueError("covariance projection must be finite")
    if underflow and abs(variance) <= np.finfo(np.float64).tiny:
        exact_weights = tuple(Fraction(float(weight)) for weight in weights)
        exact = sum(
            (
                left * Fraction(float(covariance[i, j])) * right
                for i, left in enumerate(exact_weights)
                for j, right in enumerate(exact_weights)
            ),
            Fraction(),
        )
        if Fraction(variance) != exact:
            raise ValueError("covariance projection underflow")

    # The quadratic form uses two floating-point dot products. Bound only
    # cancellation-sized negatives using the sum of its actual term magnitudes.
    # Rounding the tolerance to zero only tightens the negative check.
    with np.errstate(under="ignore"):
        roundoff_bound = (
            8.0 * np.finfo(np.float64).eps * covariance.size * cancellation_scale
        )
    if variance < -roundoff_bound:
        raise ValueError("covariance implies negative portfolio variance")
    return max(variance, 0.0)


def _projected_exposure(weights: np.ndarray, vector: np.ndarray, *, name: str) -> float:
    underflow = False
    try:
        with np.errstate(over="ignore", invalid="ignore", under="raise"):
            value = float(weights @ vector)
            # Check products on the tiny-result path as a dot-product
            # implementation need not expose every individual underflow.
            if abs(value) <= np.finfo(np.float64).tiny:
                np.multiply(weights, vector)
    except FloatingPointError:
        underflow = True
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            value = float(weights @ vector)
    if not math.isfinite(value):
        raise ValueError(f"{name} projection must be finite")
    if underflow and abs(value) <= np.finfo(np.float64).tiny:
        exact = sum(
            (Fraction(float(w)) * Fraction(float(v)) for w, v in zip(weights, vector)),
            Fraction(),
        )
        if Fraction(value) != exact:
            raise ValueError(f"{name} projection underflow")
    return value


@dataclass(frozen=True, slots=True)
class PortfolioRiskConfig:
    max_abs_weight: float | None = None
    max_net_exposure: float | None = None
    max_position_to_market_notional: float | None = None
    volatility_target: float | None = None
    max_abs_beta: float | None = None
    max_stress_loss: float | None = None
    schema_version: str = "portfolio_risk_v1"

    def __post_init__(self) -> None:
        for field_name, value in (
            ("max_abs_weight", self.max_abs_weight),
            ("max_net_exposure", self.max_net_exposure),
            ("max_position_to_market_notional", self.max_position_to_market_notional),
            ("volatility_target", self.volatility_target),
            ("max_abs_beta", self.max_abs_beta),
            ("max_stress_loss", self.max_stress_loss),
        ):
            if value is not None and (not math.isfinite(value) or value < 0.0):
                raise ValueError(f"{field_name} must be finite and non-negative")
        if self.schema_version != "portfolio_risk_v1":
            raise ValueError("unsupported portfolio risk schema")


@dataclass(frozen=True, slots=True)
class PortfolioRiskResult:
    """Constrained weights and diagnostics evaluated on those final weights."""

    weights: np.ndarray
    was_constrained: bool
    reasons: tuple[str, ...]
    portfolio_volatility: float
    portfolio_beta: float
    stress_loss: float


class PortfolioRiskModel:
    """Apply deterministic concentration, liquidity and scenario constraints."""

    @property
    def requires_advanced_inputs(self) -> bool:
        return any(
            value is not None
            for value in (
                self.config.volatility_target,
                self.config.max_abs_beta,
                self.config.max_stress_loss,
            )
        )

    implementation_digest = content_digest(
        {"schema_version": "portfolio-risk-model-v1"}
    )

    def __init__(self, config: PortfolioRiskConfig | None = None) -> None:
        self.config = config or PortfolioRiskConfig()

    @staticmethod
    def _scale_to_limit(
        weights: np.ndarray,
        value: float,
        limit: float | None,
        reason: str,
        reasons: list[str],
    ) -> np.ndarray:
        if limit is None or value <= limit + _TOLERANCE:
            return weights
        if value <= 0.0:
            return weights
        reasons.append(reason)
        return weights * (limit / value)

    def constrain(
        self,
        target: np.ndarray,
        *,
        portfolio_value: float,
        market_notional: np.ndarray,
        covariance: np.ndarray | None = None,
        beta: np.ndarray | None = None,
        stress_losses: np.ndarray | None = None,
    ) -> PortfolioRiskResult:
        weights = np.asarray(target, dtype=np.float64).reshape(-1).copy()
        liquidity = np.asarray(market_notional, dtype=np.float64).reshape(-1)
        if weights.size == 0 or weights.shape != liquidity.shape:
            raise ValueError(
                "target and market_notional must have the same non-empty shape"
            )
        if not np.isfinite(weights).all() or not np.isfinite(liquidity).all():
            raise ValueError("portfolio risk inputs must be finite")
        if not math.isfinite(portfolio_value) or portfolio_value <= 0.0:
            raise ValueError("portfolio_value must be finite and positive")
        if np.any(liquidity < 0.0):
            raise ValueError("market_notional must be non-negative")

        reasons: list[str] = []
        if self.config.max_abs_weight is not None:
            clipped = np.clip(
                weights,
                -self.config.max_abs_weight,
                self.config.max_abs_weight,
            )
            if not np.array_equal(clipped, weights):
                weights = clipped
                reasons.append("max_abs_weight")

        if self.config.max_position_to_market_notional is not None:
            ratio = self.config.max_position_to_market_notional
            with np.errstate(
                over="ignore", invalid="ignore", under="ignore", divide="ignore"
            ):
                numerators = liquidity * ratio
                caps = numerators / portfolio_value
            # Infinity would silently remove a configured cap. A lost
            # positive cap is not the same as a deliberate zero-liquidity cap.
            if not np.isfinite(caps).all() or (
                ratio > 0.0 and np.any((liquidity > 0.0) & (caps == 0.0))
            ):
                raise ValueError("liquidity cap must be finite and representable")
            # A rounded nonzero subnormal intermediate can become a normal
            # cap after division, amplifying its rounding error. Check only
            # this exceptional range against the exact binary64-input ratio;
            # preserve ordinary arithmetic and conservative/exact tiny caps.
            normal_min = np.finfo(np.float64).tiny
            tiny_indices = np.flatnonzero(
                (caps > 0.0) & ((numerators <= normal_min) | (caps <= normal_min))
            )
            if tiny_indices.size:
                exact_ratio = Fraction(float(ratio))
                exact_capital = Fraction(float(portfolio_value))
                for index in tiny_indices:
                    if Fraction(float(caps[index])) * exact_capital > (
                        Fraction(float(liquidity[index])) * exact_ratio
                    ):
                        raise ValueError("liquidity cap rounds above its exact bound")
            clipped = np.clip(weights, -caps, caps)
            if not np.array_equal(clipped, weights):
                weights = clipped
                reasons.append("liquidity_cap")

        if self.config.max_net_exposure is not None:
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                net = abs(float(weights.sum()))
            if not math.isfinite(net):
                raise ValueError("net exposure projection must be finite")
            weights = self._scale_to_limit(
                weights,
                net,
                self.config.max_net_exposure,
                "max_net_exposure",
                reasons,
            )

        matrix: np.ndarray | None = None
        if covariance is not None:
            matrix = np.asarray(covariance, dtype=np.float64)
            if (
                matrix.shape != (weights.size, weights.size)
                or not np.isfinite(matrix).all()
            ):
                raise ValueError("covariance must be a finite square matrix")
            if self.config.volatility_target is not None:
                variance = _projected_variance(weights, matrix)
                volatility = math.sqrt(variance)
                weights = self._scale_to_limit(
                    weights,
                    volatility,
                    self.config.volatility_target,
                    "volatility_target",
                    reasons,
                )
        elif self.config.volatility_target is not None:
            raise ValueError("volatility_target requires covariance")

        beta_vector: np.ndarray | None = None
        if beta is not None:
            beta_vector = np.asarray(beta, dtype=np.float64).reshape(-1)
            if beta_vector.shape != weights.shape or not np.isfinite(beta_vector).all():
                raise ValueError("beta must be a finite vector matching target")
            if self.config.max_abs_beta is not None:
                portfolio_beta = _projected_exposure(weights, beta_vector, name="beta")
                weights = self._scale_to_limit(
                    weights,
                    abs(portfolio_beta),
                    self.config.max_abs_beta,
                    "max_abs_beta",
                    reasons,
                )
        elif self.config.max_abs_beta is not None:
            raise ValueError("max_abs_beta requires beta")

        stress_vector: np.ndarray | None = None
        if stress_losses is not None:
            stress_vector = np.asarray(stress_losses, dtype=np.float64).reshape(-1)
            if (
                stress_vector.shape != weights.shape
                or not np.isfinite(stress_vector).all()
            ):
                raise ValueError(
                    "stress_losses must be a finite vector matching target"
                )
            if self.config.max_stress_loss is not None:
                stress_loss = abs(
                    _projected_exposure(weights, stress_vector, name="stress loss")
                )
                weights = self._scale_to_limit(
                    weights,
                    stress_loss,
                    self.config.max_stress_loss,
                    "max_stress_loss",
                    reasons,
                )
        elif self.config.max_stress_loss is not None:
            raise ValueError("max_stress_loss requires stress_losses")

        if not np.isfinite(weights).all():
            raise RuntimeError("portfolio risk projection produced non-finite weights")
        # Later beta/stress constraints can shrink an earlier constrained
        # portfolio. Publish all diagnostics from the same returned weights.
        volatility = (
            0.0 if matrix is None else math.sqrt(_projected_variance(weights, matrix))
        )
        portfolio_beta = (
            0.0
            if beta_vector is None
            else _projected_exposure(weights, beta_vector, name="beta")
        )
        stress_loss = (
            0.0
            if stress_vector is None
            else abs(_projected_exposure(weights, stress_vector, name="stress loss"))
        )
        weights.setflags(write=False)
        return PortfolioRiskResult(
            weights=weights,
            was_constrained=bool(reasons),
            reasons=tuple(dict.fromkeys(reasons)),
            portfolio_volatility=volatility,
            portfolio_beta=portfolio_beta,
            stress_loss=stress_loss,
        )


__all__ = ["PortfolioRiskConfig", "PortfolioRiskModel", "PortfolioRiskResult"]
