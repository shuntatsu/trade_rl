"""Independent final-state and finite-projection risk oracles."""

from __future__ import annotations

import math

import numpy as np
import pytest

from trade_rl.risk.portfolio import PortfolioRiskConfig, PortfolioRiskModel


def test_final_diagnostics_describe_final_weights_after_all_limits() -> None:
    target = np.array([0.5, 0.5])
    result = PortfolioRiskModel(
        PortfolioRiskConfig(
            volatility_target=0.125,
            max_abs_beta=0.125,
            max_stress_loss=0.03125,
        )
    ).constrain(
        target,
        portfolio_value=1000.0,
        market_notional=np.array([10000.0, 10000.0]),
        covariance=np.eye(2) * 0.25,
        beta=np.array([1.0, 1.0]),
        stress_losses=np.array([0.5, 0.5]),
    )
    # Final stress cap gives 1/32 weight per symbol, not the intermediate
    # variance- or beta-limited weights.
    np.testing.assert_allclose(result.weights, [1 / 32, 1 / 32], rtol=1e-14, atol=0)
    assert result.portfolio_volatility == pytest.approx(math.sqrt(2) / 64)
    assert result.portfolio_beta == pytest.approx(1 / 16)
    assert result.stress_loss == pytest.approx(1 / 32)
    assert set(result.reasons) == {
        "volatility_target",
        "max_abs_beta",
        "max_stress_loss",
    }
    np.testing.assert_array_equal(target, [0.5, 0.5])


@pytest.mark.parametrize("field", ["beta", "stress_losses"])
@pytest.mark.parametrize("limit", [False, True])
@pytest.mark.parametrize("error_mode", ["ignore", "raise"])
def test_finite_inputs_cannot_publish_nonfinite_risk_projection(
    field: str, limit: bool, error_mode: str
) -> None:
    config = PortfolioRiskConfig(
        max_abs_beta=0.5 if field == "beta" and limit else None,
        max_stress_loss=0.5 if field == "stress_losses" and limit else None,
    )
    inputs = {field: np.array([1e308])}
    with (
        np.errstate(all=error_mode),
        pytest.raises(ValueError, match="projection must be finite"),
    ):
        PortfolioRiskModel(config).constrain(
            np.array([2.0]),
            portfolio_value=1000.0,
            market_notional=np.array([10000.0]),
            **inputs,
        )


def test_overflowed_liquidity_cap_cannot_grant_extra_exposure() -> None:
    # Algebraically the cap is 2. The old left-associated intermediate
    # overflows to infinity and incorrectly permits a weight of 3.
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="liquidity cap"):
        PortfolioRiskModel(
            PortfolioRiskConfig(max_position_to_market_notional=2.0)
        ).constrain(
            np.array([3.0]),
            portfolio_value=1e308,
            market_notional=np.array([1e308]),
        )


def test_unrepresentable_nonzero_liquidity_cap_fails_closed() -> None:
    # The intermediate underflows even though the algebraic cap is 1e-100.
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="liquidity cap"):
        PortfolioRiskModel(
            PortfolioRiskConfig(max_position_to_market_notional=1e-100)
        ).constrain(
            np.array([0.5]),
            portfolio_value=1e-300,
            market_notional=np.array([1e-300]),
        )


def test_net_limit_cannot_use_nonfinite_projection() -> None:
    with (
        np.errstate(all="ignore"),
        pytest.raises(ValueError, match="net exposure projection must be finite"),
    ):
        PortfolioRiskModel(PortfolioRiskConfig(max_net_exposure=0.5)).constrain(
            np.array([1e308, 1e308]),
            portfolio_value=1000.0,
            market_notional=np.array([10000.0, 10000.0]),
        )


def test_true_zero_and_representable_subnormal_liquidity_caps() -> None:
    result = PortfolioRiskModel(
        PortfolioRiskConfig(max_position_to_market_notional=1.0)
    ).constrain(
        np.array([0.5, -0.5]),
        portfolio_value=1.0,
        market_notional=np.array([0.0, 1e-320]),
    )
    np.testing.assert_array_equal(result.weights, [0.0, -1e-320])
    assert result.was_constrained
