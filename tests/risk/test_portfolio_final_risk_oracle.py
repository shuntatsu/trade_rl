"""Independent final-state and finite-projection risk oracles."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from trade_rl.risk.portfolio import (
    PortfolioRiskConfig,
    PortfolioRiskModel,
    _projected_variance,
)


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


@pytest.mark.parametrize("mode", ["ignore", "raise"])
def test_net_limit_cannot_use_nonfinite_projection(mode) -> None:
    with (
        np.errstate(all=mode),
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


_TINY = math.ulp(0.0)
_NORMAL_MIN = float(np.finfo(np.float64).tiny)


@pytest.mark.parametrize(
    ("liquidity", "capital", "ratio"),
    [
        (_TINY, _TINY, 0.75),
        (3 * _TINY, 3 * _TINY, 0.6),
        (_TINY, 2 * _TINY, 0.75),
        (1e-300, 1e-300, 1.4e-23),
        (_NORMAL_MIN, 1.5, 1.0),
    ],
)
@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("mode", ["ignore", "raise"])
def test_rounded_subnormal_liquidity_cap_cannot_grant_extra_exposure(
    liquidity, capital, ratio, sign, mode
):
    # Independent exact binary64-input rational oracle. Both the tiny
    # intermediate multiplication and final division can round upward.
    exact = Fraction(liquidity) * Fraction(ratio) / Fraction(capital)
    with np.errstate(all="ignore"):
        rounded = float(np.array([liquidity])[0] * ratio / capital)
    assert Fraction(rounded) > exact
    target = np.array([sign * 2.0])
    with np.errstate(all=mode), pytest.raises(ValueError, match="liquidity cap"):
        PortfolioRiskModel(
            PortfolioRiskConfig(max_position_to_market_notional=ratio)
        ).constrain(
            target,
            portfolio_value=capital,
            market_notional=np.array([liquidity]),
        )
    np.testing.assert_array_equal(target, [sign * 2.0])


@pytest.mark.parametrize("mode", ["ignore", "raise"])
def test_exact_subnormal_intermediate_and_conservative_rounding_remain_usable(mode):
    # A valid tiny intermediate is not itself evidence of an unsafe cap.
    target = np.array([2.0, -2.0, 2.0])
    with np.errstate(all=mode):
        result = PortfolioRiskModel(
            PortfolioRiskConfig(max_position_to_market_notional=0.5)
        ).constrain(
            target,
            portfolio_value=2 * _TINY,
            market_notional=np.array([0.0, 2 * _TINY, 4 * _TINY]),
        )
    np.testing.assert_array_equal(result.weights, [0.0, -0.5, 1.0])
    assert result.reasons == ("liquidity_cap",)
    np.testing.assert_array_equal(target, [2.0, -2.0, 2.0])
    with np.errstate(all=mode):
        result = PortfolioRiskModel(
            PortfolioRiskConfig(max_position_to_market_notional=1.0)
        ).constrain(
            np.array([2.0]),
            portfolio_value=3.0,
            market_notional=np.array([_NORMAL_MIN]),
        )
    exact = Fraction(_NORMAL_MIN) / 3
    assert 0 < Fraction(float(result.weights[0])) <= exact
    assert float(result.weights[0]) == float(exact)


@pytest.mark.parametrize("mode", ["ignore", "raise"])
@pytest.mark.parametrize("late", [False, True])
def test_lost_positive_covariance_projection_fails_closed(mode, late):
    config = PortfolioRiskConfig(max_stress_loss=1e-100 if late else None)
    target = np.array([1.0 if late else 1e-200])
    extras = {"stress_losses": np.array([1e100])} if late else {}
    assert 0 < Fraction(1e-200) ** 2
    assert float(Fraction(1e-200) ** 2) == 0.0
    with (
        np.errstate(all=mode),
        pytest.raises(ValueError, match="covariance projection.*underflow"),
    ):
        PortfolioRiskModel(config).constrain(
            target,
            portfolio_value=1.0,
            market_notional=np.array([1.0]),
            covariance=np.array([[1.0]]),
            **extras,
        )
    np.testing.assert_array_equal(target, [1.0 if late else 1e-200])


@pytest.mark.parametrize("mode", ["ignore", "raise"])
@pytest.mark.parametrize("variance", [0.0, _TINY])
def test_exact_tiny_covariance_projection_preserves_nonzero_variance(mode, variance):
    with np.errstate(all=mode):
        result = PortfolioRiskModel().constrain(
            np.array([1.0]),
            portfolio_value=1.0,
            market_notional=np.array([1.0]),
            covariance=np.array([[variance]]),
        )
    assert result.portfolio_volatility == math.sqrt(variance)
    assert result.weights[0] == 1.0


@pytest.mark.parametrize("mode", ["ignore", "raise"])
def test_covariance_projection_overflow_remains_domain_error(mode):
    with (
        np.errstate(all=mode),
        pytest.raises(ValueError, match="covariance projection must be finite"),
    ):
        PortfolioRiskModel().constrain(
            np.array([2.0]),
            portfolio_value=1.0,
            market_notional=np.array([1.0]),
            covariance=np.array([[1e308]]),
        )


@pytest.mark.parametrize("downstream", ["beta", "stress"])
def test_unlimited_diagnostics_still_describe_downstream_final_weights(downstream):
    model = PortfolioRiskModel(
        PortfolioRiskConfig(
            max_abs_beta=0.125 if downstream == "beta" else None,
            max_stress_loss=0.125 if downstream == "stress" else None,
        )
    )
    result = model.constrain(
        np.array([0.5, 0.5]),
        portfolio_value=1.0,
        market_notional=np.ones(2),
        covariance=np.eye(2),
        beta=np.ones(2),
        **({"stress_losses": np.ones(2)} if downstream == "stress" else {}),
    )
    np.testing.assert_array_equal(result.weights, [0.0625, 0.0625])
    assert result.portfolio_volatility == pytest.approx(math.sqrt(2) / 16)
    assert result.portfolio_beta == 0.125
    assert result.stress_loss == (0.125 if downstream == "stress" else 0.0)


@pytest.mark.parametrize("mode", ["ignore", "raise"])
@pytest.mark.parametrize("minor_covariance", [False, True])
def test_mixed_scale_normal_variance_preserved(mode, minor_covariance):
    if minor_covariance:
        target = np.array([0.3, 0.3])
        covariance = np.array([[0.04, 1e-308], [1e-308, 0.04]])
        expected = math.sqrt(0.0072)
        liquidity = np.ones(2)
    else:
        target = np.array([0.5, -0.5])
        covariance = np.eye(2)
        expected = 0.5
        liquidity = np.array([1.0, 1e-320])
    with np.errstate(all=mode):
        result = PortfolioRiskModel(
            PortfolioRiskConfig(max_position_to_market_notional=1.0)
        ).constrain(
            target,
            portfolio_value=1.0,
            market_notional=liquidity,
            covariance=covariance,
        )
    assert result.portfolio_volatility == pytest.approx(expected, rel=1e-15, abs=0)
    if not minor_covariance:
        np.testing.assert_array_equal(result.weights, [0.5, -1e-320])


@pytest.mark.parametrize("mode", ["ignore", "raise"])
@pytest.mark.parametrize("field", ["beta", "stress_losses"])
@pytest.mark.parametrize("late", [False, True])
def test_lost_linear_projection_fails_closed(mode, field, late):
    target = np.array([1.0 if late else 1e-200])
    kwargs = {field: np.array([1e-200])}
    config = {}
    if late:
        if field == "beta":
            kwargs["stress_losses"] = np.array([1e100])
            config["max_stress_loss"] = 1e-100
        else:
            kwargs["beta"] = np.array([1e100])
            config["max_abs_beta"] = 1e-100
    else:
        config["max_abs_beta" if field == "beta" else "max_stress_loss"] = 0.0
    with np.errstate(all=mode), pytest.raises(ValueError, match="projection underflow"):
        PortfolioRiskModel(PortfolioRiskConfig(**config)).constrain(
            target, portfolio_value=1.0, market_notional=np.ones(1), **kwargs
        )


@pytest.mark.parametrize("mode", ["ignore", "raise"])
def test_exact_cancellation_and_normal_signed_linear_projection(mode):
    with np.errstate(all=mode):
        result = PortfolioRiskModel().constrain(
            np.array([1e-200, 1e-200]),
            portfolio_value=1.0,
            market_notional=np.ones(2),
            covariance=np.array([[1.0, -1.0], [-1.0, 1.0]]),
            beta=np.array([1e-200, -1e-200]),
            stress_losses=np.array([1e-200, -1e-200]),
        )
        assert (
            result.portfolio_volatility
            == result.portfolio_beta
            == result.stress_loss
            == 0.0
        )
        result = PortfolioRiskModel().constrain(
            np.array([-0.5, 1e-200]),
            portfolio_value=1.0,
            market_notional=np.ones(2),
            beta=np.array([1.0, 1e-200]),
            stress_losses=np.array([1.0, 1e-200]),
        )
        assert result.portfolio_beta == -0.5
        assert result.stress_loss == 0.5


@pytest.mark.parametrize("mode", ["ignore", "raise"])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("weight, coefficient", [(1.0, _TINY), (0.5, 2 * _TINY)])
def test_exact_signed_subnormal_linear_projection(mode, sign, weight, coefficient):
    exact = Fraction(sign * weight) * Fraction(coefficient)
    assert exact != 0 and abs(exact) < Fraction(_NORMAL_MIN)
    with np.errstate(all=mode):
        result = PortfolioRiskModel().constrain(
            np.array([sign * weight]),
            portfolio_value=1.0,
            market_notional=np.ones(1),
            beta=np.array([coefficient]),
            stress_losses=np.array([coefficient]),
        )
    assert Fraction(result.portfolio_beta) == exact
    assert Fraction(result.stress_loss) == abs(exact)


@pytest.mark.parametrize("mode", ["ignore", "raise"])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("field", ["beta", "stress_losses"])
def test_inexact_nonzero_subnormal_linear_projection_rejected(mode, sign, field):
    exact = Fraction(sign * 0.75) * Fraction(2 * _TINY)
    rounded = float(exact)
    assert rounded != 0 and Fraction(rounded) != exact
    with np.errstate(all=mode), pytest.raises(ValueError, match="projection underflow"):
        PortfolioRiskModel().constrain(
            np.array([sign * 0.75]),
            portfolio_value=1.0,
            market_notional=np.ones(1),
            **{field: np.array([2 * _TINY])},
        )


@pytest.mark.parametrize("mode", ["ignore", "raise"])
def test_inexact_nonzero_subnormal_variance_rejected(mode):
    exact = Fraction(0.75) ** 2 * Fraction(2 * _TINY)
    assert float(exact) != 0 and Fraction(float(exact)) != exact
    with (
        np.errstate(all=mode),
        pytest.raises(ValueError, match="covariance projection underflow"),
    ):
        PortfolioRiskModel().constrain(
            np.array([0.75]),
            portfolio_value=1.0,
            market_notional=np.ones(1),
            covariance=np.array([[2 * _TINY]]),
        )


@pytest.mark.parametrize("mode", ["ignore", "raise"])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_disabled_beta_limit_does_not_require_intermediate_projection(mode, sign):
    target = np.array([sign * 2.0])
    with np.errstate(all=mode):
        result = PortfolioRiskModel(PortfolioRiskConfig(max_stress_loss=0.5)).constrain(
            target,
            portfolio_value=1.0,
            market_notional=np.ones(1),
            beta=np.array([1e308]),
            stress_losses=np.ones(1),
        )
    np.testing.assert_array_equal(result.weights, [sign * 0.5])
    assert result.portfolio_beta == sign * 5e307
    assert result.stress_loss == 0.5
    assert result.reasons == ("max_stress_loss",)
    np.testing.assert_array_equal(target, [sign * 2.0])


@pytest.mark.parametrize("mode", ["ignore", "raise"])
def test_disabled_volatility_limit_does_not_require_intermediate_projection(mode):
    with np.errstate(all=mode):
        result = PortfolioRiskModel(PortfolioRiskConfig(max_stress_loss=0.5)).constrain(
            np.array([2.0]),
            portfolio_value=1.0,
            market_notional=np.ones(1),
            covariance=np.array([[1e308]]),
            stress_losses=np.ones(1),
        )
    np.testing.assert_array_equal(result.weights, [0.5])
    assert result.portfolio_volatility == math.sqrt(2.5e307)
    assert result.stress_loss == 0.5
    assert result.reasons == ("max_stress_loss",)


@pytest.mark.parametrize("mode", ["ignore", "raise"])
@pytest.mark.parametrize("field", ["beta", "covariance"])
def test_enabled_limit_still_requires_intermediate_projection(mode, field):
    config = {"max_abs_beta": 1.0} if field == "beta" else {"volatility_target": 1.0}
    config["max_stress_loss"] = 0.5
    data = (
        {"beta": np.array([1e308])}
        if field == "beta"
        else {"covariance": np.array([[1e308]])}
    )
    with (
        np.errstate(all=mode),
        pytest.raises(ValueError, match="projection must be finite"),
    ):
        PortfolioRiskModel(PortfolioRiskConfig(**config)).constrain(
            np.array([2.0]),
            portfolio_value=1.0,
            market_notional=np.ones(1),
            stress_losses=np.ones(1),
            **data,
        )


@pytest.mark.parametrize("mode", ["ignore", "raise"])
def test_disabled_net_limit_does_not_require_intermediate_sum(mode):
    target = np.array([1e308, 1e308])
    with np.errstate(all=mode):
        result = PortfolioRiskModel().constrain(
            target, portfolio_value=1.0, market_notional=np.ones(2)
        )
    np.testing.assert_array_equal(result.weights, target)
    assert result.reasons == ()


class _FlagBlindMatmul(np.ndarray):
    """Keep actual matmul values but model a backend that hides underflow flags."""

    def __matmul__(self, other):
        with np.errstate(under="ignore"):
            result = np.asarray(self) @ np.asarray(other)
        if isinstance(result, np.ndarray):
            return result.view(type(self))
        return result


@pytest.mark.parametrize("mode", ["ignore", "raise"])
@pytest.mark.parametrize("hidden_flags", [False, True])
def test_tiny_quadratic_second_contraction_checks_underflow(mode, hidden_flags):
    # Positive definite: eigenvalues tiny and twice normal_min plus tiny terms.
    # The outer terms are normal; the first dot cancels to tiny values, which
    # the second dot multiplies by fractional weights. Real values are used
    # in both paths; only the reporting of matmul underflow is suppressed in
    # the flag-blind test double.
    diagonal = _NORMAL_MIN + 2 * _TINY
    offdiag = -(_NORMAL_MIN + _TINY)
    weights = np.array([1.25, 1.25])
    covariance = np.array([[diagonal, offdiag], [offdiag, diagonal]])
    exact = sum(
        (
            Fraction(float(weights[i]))
            * Fraction(float(covariance[i, j]))
            * Fraction(float(weights[j]))
            for i in range(2)
            for j in range(2)
        ),
        Fraction(),
    )
    assert exact == Fraction(25, 8) * Fraction(_TINY)
    if hidden_flags:
        with (
            np.errstate(all=mode),
            pytest.raises(ValueError, match="covariance projection underflow"),
        ):
            _projected_variance(weights.view(_FlagBlindMatmul), covariance)
    else:
        with (
            np.errstate(all=mode),
            pytest.raises(ValueError, match="covariance projection underflow"),
        ):
            PortfolioRiskModel().constrain(
                weights,
                portfolio_value=1.0,
                market_notional=np.ones(2),
                covariance=covariance,
            )
