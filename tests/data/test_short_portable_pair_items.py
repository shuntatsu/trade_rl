"""Native pair reuse must retain ordered validation and scalar reductions."""

from __future__ import annotations

import math
import operator
from datetime import UTC, datetime
from itertools import starmap

import numpy as np
import pytest

from tests.data.test_complete_96_feature_dataset import CompleteSource
from tests.data.test_short_portable_moment_items import (
    _old_items,
    _old_mean,
    _old_sample,
    _old_variance,
    _outcome,
)
from trade_rl.data.build.builder import MarketDatasetBuilder
from trade_rl.data.contracts import InstrumentContract, MarketBuildConfig
from trade_rl.data.features import numerics
from trade_rl.integrations.binance import binance_multitimeframe_feature_specs

_OPS = ("dot", "covariance", "correlation")


class _ForeignArray(np.ndarray):
    def tolist(self):
        raise AssertionError("foreign ndarray must be normalized before reading")

    @property
    def shape(self):
        raise AssertionError("foreign shape must not be inspected")


def _old_pair(left, right, operation):
    field = f"portable {operation}"
    a = _old_sample(left, f"{field} left input", nonempty=True)
    b = _old_sample(right, f"{field} right input", nonempty=True)
    if a.shape != b.shape:
        raise ValueError(f"{field} inputs must have identical shape")
    return a, b


def _previous(operation, left, right):
    """Original public contract, including nested covariance re-admission."""
    a, b = _old_pair(left, right, operation)
    if operation == "dot":
        return math.fsum(
            starmap(operator.mul, zip(_old_items(a), _old_items(b), strict=True))
        )
    if operation == "correlation":
        av = _old_variance(a)
        bv = _old_variance(b)
        denominator = math.sqrt(av * bv)
        if denominator == 0.0:
            raise ValueError("portable correlation requires non-zero variance")
        return _previous("covariance", a, b) / denominator
    am = _old_mean(a)
    bm = _old_mean(b)
    return math.fsum(
        (x - am) * (y - bm) for x, y in zip(_old_items(a), _old_items(b), strict=True)
    ) / float(a.size)


def _actual(operation, a, b):
    return getattr(numerics, f"portable_{operation}")(a, b)


@pytest.mark.parametrize("operation", _OPS)
@pytest.mark.parametrize("size", [2, 24, 256, 257, 4096, 4097])
def test_admitted_pair_reuses_both_lists_without_revalidation(
    monkeypatch, operation, size
):
    rng = np.random.default_rng(164424 + size)
    a, b = rng.normal(size=size)[::-1], rng.normal(size=size)
    a.setflags(write=False)
    b.setflags(write=False)
    before = a.tobytes(), b.tobytes()
    expected = _previous(operation, a, b)
    asarray = np.asarray
    finite = math.isfinite
    fsum = math.fsum
    covariance = numerics._covariance_sum_from_items
    variance = numerics._variance_from_mean
    multiply = operator.mul
    conversions = []
    checks = []
    sums = []
    products = []
    residuals = []
    covariances = []

    def counted_array(value, *args, **kwargs):
        conversions.append(value)
        return asarray(value, *args, **kwargs)

    def counted_finite(value):
        checks.append(value)
        return finite(value)

    def counted_sum(items):
        sums.append(items)
        return fsum(items)

    def counted_mul(x, y):
        products.append((x, y))
        return multiply(x, y)

    def counted_variance(items, mean, count):
        residuals.append(items)
        return variance(items, mean, count)

    def counted_covariance(left, right, lm, rm):
        covariances.append((left, right))
        return covariance(left, right, lm, rm)

    monkeypatch.setattr(numerics.np, "asarray", counted_array)
    monkeypatch.setattr(numerics.math, "isfinite", counted_finite)
    monkeypatch.setattr(numerics.math, "fsum", counted_sum)
    monkeypatch.setattr(numerics.operator, "mul", counted_mul)
    monkeypatch.setattr(numerics, "_variance_from_mean", counted_variance)
    monkeypatch.setattr(numerics, "_covariance_sum_from_items", counted_covariance)
    actual = _actual(operation, a, b)
    assert _outcome(lambda: actual, "raise") == _outcome(lambda: expected, "raise")
    if size <= 256:
        assert conversions == []
        assert len(checks) == 2 * size
        if operation == "dot":
            assert len(products) == size
            assert all(
                x is checks[i] and y is checks[size + i]
                for i, (x, y) in enumerate(products)
            )
            assert len(sums) == 1
        else:
            assert len(covariances) == 1
            left, right = covariances[0]
            assert isinstance(left, list) and isinstance(right, list)
            assert all(x is y for x, y in zip(left, checks[:size], strict=True))
            assert all(x is y for x, y in zip(right, checks[size:], strict=True))
            if operation == "covariance":
                assert len(sums) == 3
                assert sums[0] is left and sums[1] is right
                assert not residuals
            else:
                assert len(sums) == 5
                assert sums[0] is left and sums[2] is right
                assert len(residuals) == 2
                assert residuals[0] is left and residuals[1] is right
    else:
        assert (
            len(conversions)
            == {"dot": 2, "covariance": 4, "correlation": 10}[operation]
        )
        assert not checks
    assert before == (a.tobytes(), b.tobytes())


@pytest.mark.parametrize("operation", _OPS)
@pytest.mark.parametrize("size", [0, 1, 8, 256, 257, 4097])
@pytest.mark.parametrize(
    "case",
    [
        "ordinary",
        "signed_zero",
        "cancellation",
        "subnormal",
        "flat_left",
        "flat_right",
        "left_nan",
        "right_inf",
        "left_snan",
        "right_snan",
        "both_invalid",
        "left_mean_overflow",
        "right_mean_overflow",
        "variance_overflow",
        "product_overflow",
        "denominator_overflow",
        "unequal",
        "unequal_invalid_right",
        "empty_left",
        "empty_right",
    ],
)
def test_pair_exact_scalar_bits_and_error_priority(operation, size, case):
    rng = np.random.default_rng(164424 + size)
    a, b = rng.normal(size=size), rng.normal(size=size)
    if case == "unequal":
        b = np.ones(size + 1)
    elif case == "unequal_invalid_right":
        b = np.ones(size + 1)
        b[-1] = math.nan
    elif case == "empty_left":
        a = a[:0]
    elif case == "empty_right":
        b = b[:0]
    elif size:
        if case == "signed_zero":
            a[::2] = -0.0
            b[1::2] = 0.0
        elif case == "cancellation":
            a[::3] = 1e16
            a[1::3] = -1e16
        elif case == "subnormal":
            a *= 1e-310
            b *= 1e-310
        elif case == "flat_left":
            a.fill(0.0)
        elif case == "flat_right":
            b.fill(1.0)
        elif case == "left_nan":
            a[-1] = math.nan
        elif case == "right_inf":
            b[-1] = math.inf
        elif case == "left_snan":
            a.view(np.uint64)[-1] = 0x7FF0000000000001
        elif case == "right_snan":
            b.view(np.uint64)[-1] = 0x7FF0000000000001
        elif case == "both_invalid":
            a[-1] = math.nan
            b[0] = math.inf
        elif case == "left_mean_overflow":
            a.fill(1e308)
        elif case == "right_mean_overflow":
            b.fill(1e308)
        elif case == "variance_overflow":
            a.fill(0.0)
            b[0] = 1e308
            b[-1] = -1e308
        elif case == "product_overflow":
            a[0] = b[0] = 1e200
        elif case == "denominator_overflow":
            a *= 1e100
            b *= 1e100
    a.setflags(write=False)
    b.setflags(write=False)
    before = a.tobytes(), b.tobytes()
    for mode in ("raise", "warn", "ignore"):
        assert _outcome(lambda: _actual(operation, a, b), mode) == _outcome(
            lambda: _previous(operation, a, b), mode
        )
    assert before == (a.tobytes(), b.tobytes())


@pytest.mark.parametrize("operation", _OPS)
@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize(
    "case",
    [
        "float32",
        "endian",
        "object",
        "list",
        "tuple",
        "subclass",
        "matrix",
        "scalar",
        "bad_object",
        "complex",
        "unaligned",
        "broadcast",
        "strided",
    ],
)
def test_pair_noncanonical_inputs_preserve_normalization(
    operation, side, case, monkeypatch
):
    pair = [np.array([1.0, 3.0, -2.0, 4.0]), np.array([2.0, -1.0, 4.0, 7.0])]
    a = pair[side]
    if case == "float32":
        a = a.astype(np.float32)
    elif case == "endian":
        a = a.astype(">f8")
    elif case == "object":
        a = a.astype(object)
    elif case == "list":
        a = a.tolist()
    elif case == "tuple":
        a = tuple(a)
    elif case == "subclass":
        a = a.view(_ForeignArray)
    elif case == "matrix":
        a = a.reshape(2, 2)
    elif case == "scalar":
        a = np.array(1.0)
    elif case == "bad_object":
        a = np.array([1.0, "bad"], dtype=object)
    elif case == "complex":
        a = a.astype(np.complex128) + 1j
    elif case == "unaligned":
        buf = bytearray(33)
        arr = np.ndarray((4,), dtype=np.float64, buffer=buf, offset=1)
        arr[:] = a
        a = arr
    elif case == "broadcast":
        a = np.broadcast_to(np.array([3.0]), (4,))
    elif case == "strided":
        a = a[::-1]
    pair[side] = a
    expected = [
        _outcome(lambda: _previous(operation, *pair), mode)
        for mode in ("raise", "warn", "ignore")
    ]
    original = numerics._paired_samples
    calls = []

    def counted(left, right, *, field):
        calls.append((left, right, field))
        return original(left, right, field=field)

    monkeypatch.setattr(numerics, "_paired_samples", counted)
    actual = [
        _outcome(lambda: _actual(operation, *pair), mode)
        for mode in ("raise", "warn", "ignore")
    ]
    assert actual == expected
    if case in {"unaligned", "broadcast", "strided"}:
        assert not calls
    else:
        assert (
            sum(
                x is pair[0] and y is pair[1] and f == f"portable {operation}"
                for x, y, f in calls
            )
            == 3
        )


@pytest.mark.parametrize("operation", _OPS)
@pytest.mark.parametrize(
    "mutation", ["finite", "nan", "resize", "raise", "left_invalid"]
)
def test_foreign_right_conversion_is_not_reordered(operation, mutation):
    def run(fn):
        left = np.array([1.0, 2.0, 4.0])
        calls = []
        if mutation == "left_invalid":
            left[-1] = math.nan

        class Right:
            def __array__(self, dtype=None):
                calls.append("right")
                if mutation == "finite":
                    left[-1] = 5.0
                elif mutation == "nan":
                    left[-1] = math.nan
                elif mutation == "resize":
                    left.resize(2, refcheck=False)
                    return np.array([2.0, 4.0], dtype=dtype)
                elif mutation == "raise":
                    raise RuntimeError("right conversion failed")
                return np.array([2.0, 4.0, 6.0], dtype=dtype)

        result = _outcome(lambda: fn(operation, left, Right()), "raise")
        return result, calls, left.tobytes()

    actual = run(_actual)
    assert actual == run(_previous)
    assert actual[1] == ([] if mutation == "left_invalid" else ["right"])


def test_complete_226_feature_dataset_identity(monkeypatch):
    specs = binance_multitimeframe_feature_specs(
        base_timeframe="1h", feature_timeframes=("15m", "4h", "1d")
    )
    config = MarketBuildConfig(
        base_timeframe="1h", features=specs, cross_asset_reference_symbol="BTCUSDT"
    )
    contracts = (
        InstrumentContract("BTCUSDT", listed_at=datetime(2025, 1, 1, tzinfo=UTC)),
    )
    actual = MarketDatasetBuilder(config).build(CompleteSource(), contracts)
    monkeypatch.setattr(numerics, "_short_paired_items", lambda *args, **kwargs: None)
    expected = MarketDatasetBuilder(config).build(CompleteSource(), contracts)
    assert actual.n_features == expected.n_features == 226
    assert actual.dataset_id == expected.dataset_id
    assert actual.identity_payload_json == expected.identity_payload_json
    assert actual.normalization_digest == expected.normalization_digest
    assert actual.identity_arrays().keys() == expected.identity_arrays().keys()
    for name, a in actual.identity_arrays().items():
        b = expected.identity_arrays()[name]
        assert (a.shape, a.dtype, a.tobytes()) == (b.shape, b.dtype, b.tobytes())
