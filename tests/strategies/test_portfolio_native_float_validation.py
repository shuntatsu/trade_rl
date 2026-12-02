"""Native-float admission preserves the original finite-Real contract."""

from __future__ import annotations

import builtins
import math
import warnings
from decimal import Decimal
from fractions import Fraction
from numbers import Real

import numpy as np
import pytest

from trade_rl.strategies import portfolio


class _ConvertedFloat(float):
    def __float__(self) -> float:
        return math.inf


class _OverflowFloat(float):
    def __float__(self) -> float:
        raise OverflowError("conversion overflow")


class _WarningFloat(float):
    def __float__(self) -> float:
        warnings.warn("foreign conversion", RuntimeWarning, stacklevel=2)
        return 1.0


class _InvalidFloat(float):
    def __float__(self) -> float:
        raise RuntimeError("foreign conversion failed")


def _original(value: object, *, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real numeric value")
    try:
        numeric = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite") from error
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite")


@pytest.mark.parametrize(
    "value",
    [
        0.0,
        -0.0,
        1.5,
        -1.5,
        math.nextafter(0.0, 1.0),
        -math.nextafter(0.0, 1.0),
        float.fromhex("0x1.fffffffffffffp1023"),
        -float.fromhex("0x1.fffffffffffffp1023"),
        math.inf,
        -math.inf,
        math.nan,
    ],
)
def test_exact_float_avoids_abstract_numeric_type_dispatch(
    monkeypatch: pytest.MonkeyPatch, value: float
) -> None:
    def unexpected_isinstance(obj: object, cls: object) -> bool:
        if type(obj) is float:
            pytest.fail("native float repeated abstract numeric type admission")
        return builtins.isinstance(obj, cls)  # type: ignore[arg-type]

    monkeypatch.setattr(portfolio, "isinstance", unexpected_isinstance, raising=False)
    if math.isfinite(value):
        assert portfolio._require_finite_real(value, name="features") is None
    else:
        with pytest.raises(ValueError, match="^features must be finite$"):
            portfolio._require_finite_real(value, name="features")


@pytest.mark.parametrize(
    "value",
    [
        0.0,
        -0.0,
        math.nextafter(0.0, 1.0),
        math.inf,
        -math.inf,
        math.nan,
        True,
        False,
        0,
        -17,
        10**500,
        -(10**500),
        Fraction(1, 3),
        Fraction(10**500, 3),
        np.float16(0.5),
        np.float32(-0.5),
        np.float64(0.5),
        np.float32(np.inf),
        np.float64(np.nan),
        np.int64(2),
        np.bool_(True),
        Decimal("1.0"),
        "1.0",
        None,
        complex(1),
        _ConvertedFloat(1.0),
        _OverflowFloat(1.0),
        _WarningFloat(1.0),
        _InvalidFloat(1.0),
    ],
)
@pytest.mark.parametrize("name", ["features", "cash", "target_weights"])
def test_finite_real_preserves_original_value_error_and_warning_behavior(
    value: object, name: str
) -> None:
    def observe(fn):
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            try:
                result = ("return", fn(value, name=name))
            except Exception as error:
                cause = error.__cause__
                result = (
                    "raise",
                    type(error),
                    str(error),
                    None if cause is None else (type(cause), str(cause)),
                )
        return result, tuple((w.category, str(w.message)) for w in recorded)

    assert observe(portfolio._require_finite_real) == observe(_original)
