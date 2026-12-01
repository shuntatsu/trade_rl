from __future__ import annotations

import math
import struct
import warnings
from collections.abc import Callable
from fractions import Fraction

import numpy as np
import pytest

from trade_rl.data.features import numerics


def _result(fn: Callable[..., object], *args: object) -> tuple[object, ...]:
    """Compare binary64 bits (including signed zero), errors, and warnings."""
    with warnings.catch_warnings(record=True) as seen, np.errstate(all="raise"):
        warnings.simplefilter("always")
        try:
            value = fn(*args)
        except Exception as exc:
            outcome = ("exception", type(exc), str(exc))
        else:
            if isinstance(value, np.ndarray):
                outcome = ("array", value.shape, value.dtype.str, value.tobytes())
            else:
                assert type(value) is float
                outcome = ("scalar", struct.pack(">d", value))
    return outcome, tuple((w.category, str(w.message)) for w in seen)


def _scalar_reference(name: str, *args: object) -> float | np.ndarray:
    """Independent pre-batching oracle, with scalar arithmetic in declared order."""
    if name == "log":
        array = np.asarray(args[0], dtype=np.float64)
        if not np.isfinite(array).all():
            raise ValueError("portable log input must contain only finite values")
        if np.any(array <= 0.0):
            raise ValueError("portable log input must contain only positive values")
        return np.array(
            [math.log(float(x)) for x in array.flat], dtype=np.float64
        ).reshape(array.shape)

    def sample(value: object, field: str, nonempty: bool = True) -> np.ndarray:
        array = np.asarray(value, dtype=np.float64)
        if array.ndim != 1:
            raise ValueError(f"{field} must be one-dimensional")
        if not np.isfinite(array).all():
            raise ValueError(f"{field} must contain only finite values")
        if nonempty and array.size == 0:
            raise ValueError(f"{field} must not be empty")
        return array

    def mean(a: np.ndarray) -> float:
        a = sample(a, "portable mean input")
        return math.fsum(float(x) for x in a) / float(a.size)

    def variance(a: np.ndarray) -> float:
        a = sample(a, "portable variance input")
        center = mean(a)
        return math.fsum((float(x) - center) ** 2 for x in a) / float(a.size)

    if name in {"sum", "mean", "variance", "std"}:
        field = "variance" if name == "std" else name
        a = sample(args[0], f"portable {field} input", name != "sum")
        if name == "sum":
            return math.fsum(float(x) for x in a)
        if name == "mean":
            return mean(a)
        v = variance(a)
        return math.sqrt(v) if name == "std" else v

    a = sample(args[0], f"portable {name} left input")
    b = sample(args[1], f"portable {name} right input")
    if a.shape != b.shape:
        raise ValueError(f"portable {name} inputs must have identical shape")
    if name == "dot":
        return math.fsum(float(x) * float(y) for x, y in zip(a, b, strict=True))
    if name == "correlation":
        denom = math.sqrt(variance(a) * variance(b))
        if denom == 0.0:
            raise ValueError("portable correlation requires non-zero variance")
        a = sample(a, "portable covariance left input")
        b = sample(b, "portable covariance right input")
    am, bm = mean(a), mean(b)
    cov = math.fsum(
        (float(x) - am) * (float(y) - bm) for x, y in zip(a, b, strict=True)
    ) / float(a.size)
    return cov / denom if name == "correlation" else cov


def _assert_parity(name: str, *args: object) -> None:
    fn = getattr(numerics, f"portable_{name}")
    assert _result(fn, *args) == _result(_scalar_reference, name, *args)


@pytest.mark.parametrize("size", [0, 1, 24, 255, 256, 257, 4095, 4096, 4097, 16384])
def test_scalar_numerics_batch_boundary_and_strided_values(size: int) -> None:
    rng = np.random.default_rng(1644 + size)
    # Negative strides, native and non-native input dtypes, read-only arrays.
    a = rng.normal(size=2 * size)[::-2]
    b = rng.normal(size=size).astype(">f8")
    a.setflags(write=False)
    before_a, before_b = a.tobytes(), b.tobytes()
    for name in ("sum", "mean", "variance", "std"):
        _assert_parity(name, a)
    for name in ("dot", "covariance", "correlation"):
        _assert_parity(name, a, b)
    _assert_parity("log", np.abs(a) + 1.0)
    assert a.tobytes() == before_a
    assert b.tobytes() == before_b


@pytest.mark.parametrize(
    "a,b",
    [
        ([1e16, 1.0, -1e16, 3.0], [1.0] * 4),
        ([1.0, 2.0**-53, 2.0**-55], [1.0] * 3),
        ([-0.0, 0.0], [1.0, -1.0]),
        ([math.ulp(0.0), math.ulp(0.0)], [0.5, 1.0]),
        ([1e308, 1e308, -1e308], [1.0] * 3),
        ([1e308, -1e308], [2.0, 2.0]),
        ([1e308], [2.0]),
        ([1e16, -1e16, -1e-12], [1.0] * 3),
        ([], []),
        ([], [math.nan]),
        ([math.nan], []),
        ([math.inf], [1.0]),
        ([1.0, 2.0], [1.0]),
        ([["1"]], [1.0]),
        (["bad"], [1.0]),
        (["1.5", "2"], [2.0, 3.0]),
        (np.array([1 + 2j]), [1.0]),
        (np.array([0x7FF0000000000001], dtype=np.uint64).view(np.float64), [1.0]),
        (np.broadcast_to(np.array([2.0]), (5,)), np.arange(5, dtype=np.float64)),
        (np.frombuffer(bytes(41), dtype="f8", count=5, offset=1), np.ones(5)),
    ],
)
def test_scalar_numerics_extreme_and_invalid_inputs(a: object, b: object) -> None:
    for name in ("sum", "mean", "variance", "std", "log"):
        _assert_parity(name, a)
    for name in ("dot", "covariance", "correlation"):
        _assert_parity(name, a, b)


@pytest.mark.parametrize(
    "values",
    [
        np.array(2.0),
        np.empty((0, 3), dtype=np.float64),
        np.array([[1.0, math.e], [math.e**2, math.e**3]], order="F"),
        np.arange(1.0, 13.0).reshape(3, 4)[::-1, ::-2],
        np.array([math.ulp(0.0), 1.0, 1e308]),
        np.array([0.0, -0.0]),
        np.array([-1.0, math.inf]),
    ],
)
def test_log_shape_order_and_error_priority(values: np.ndarray) -> None:
    _assert_parity("log", values)


def test_dot_exact_rational_oracle() -> None:
    rng = np.random.default_rng(1644)
    for size in (1, 2, 24, 257, 4097):
        for _ in range(12):
            a = np.ldexp(rng.uniform(-1, 1, size), rng.integers(-500, 501, size))
            b = np.ldexp(rng.uniform(-1, 1, size), rng.integers(-400, 401, size))
            terms = [
                Fraction.from_float(float(x) * float(y))
                for x, y in zip(a, b, strict=True)
            ]
            exact = float(sum(terms, Fraction()))
            assert struct.pack(">d", numerics.portable_dot(a, b)) == struct.pack(
                ">d", exact
            )


@pytest.mark.parametrize("name", ["dot", "covariance", "correlation"])
@pytest.mark.parametrize("replacement", [3.0, math.inf, math.nan])
def test_paired_conversion_precedes_reading_reduction_values(
    name: str, replacement: float
) -> None:
    # A user-defined array conversion can change the already validated left
    # ndarray. Do not retain stale left values from the validation phase.
    def inputs() -> tuple[np.ndarray, object]:
        left = np.array([1.0, 2.0, 4.0])

        class Right:
            def __array__(self, dtype: object = None) -> np.ndarray:
                left[0] = replacement
                return np.array([1.0, 3.0, 5.0], dtype=np.float64)

        return left, Right()

    fn = getattr(numerics, f"portable_{name}")
    assert _result(fn, *inputs()) == _result(_scalar_reference, name, *inputs())
