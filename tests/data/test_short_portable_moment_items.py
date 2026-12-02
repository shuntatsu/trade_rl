"""Short native sample reuse preserves public portable reduction contracts."""

from __future__ import annotations

import math
import struct
import warnings
from datetime import UTC, datetime

import numpy as np
import pytest

from tests.data.test_complete_96_feature_dataset import CompleteSource
from trade_rl.data.build.builder import MarketDatasetBuilder
from trade_rl.data.contracts import InstrumentContract, MarketBuildConfig
from trade_rl.data.features import numerics
from trade_rl.integrations.binance import binance_multitimeframe_feature_specs

_LIMIT = 256
_OPERATIONS = ("sum", "mean", "variance", "std", "mean_first", "variance_first")


class _ArraySubclass(np.ndarray):
    pass


def _old_sample(values, field, *, nonempty):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{field} must be one-dimensional")
    finite = (
        all(map(math.isfinite, array.tolist()))
        if array.size <= _LIMIT
        else np.isfinite(array).all()
    )
    if not finite:
        raise ValueError(f"{field} must contain only finite values")
    if nonempty and not array.size:
        raise ValueError(f"{field} must not be empty")
    return array


def _old_items(array):
    return array.tolist() if array.size <= 4096 else map(float, array)


def _old_sum(values):
    array = _old_sample(values, "portable sum input", nonempty=False)
    return math.fsum(_old_items(array))


def _old_mean(values):
    array = _old_sample(values, "portable mean input", nonempty=True)
    return math.fsum(_old_items(array)) / float(array.size)


def _old_variance(values):
    array = _old_sample(values, "portable variance input", nonempty=True)
    center = _old_mean(array)
    return math.fsum((v - center) ** 2 for v in _old_items(array)) / float(array.size)


def _old_moments(values, *, mean_first):
    field = "portable mean input" if mean_first else "portable variance input"
    array = _old_sample(values, field, nonempty=True)
    items = _old_items(array)
    mean = math.fsum(items) / float(array.size)
    residuals = items if isinstance(items, list) else _old_items(array)
    variance = math.fsum((v - mean) ** 2 for v in residuals) / float(array.size)
    return mean, variance


def _call(operation, values, *, original=False):
    if operation == "sum":
        return (_old_sum if original else numerics.portable_sum)(values)
    if operation == "mean":
        return (_old_mean if original else numerics.portable_mean)(values)
    if operation == "variance":
        return (_old_variance if original else numerics.portable_variance)(values)
    if operation == "std":
        return (
            math.sqrt(_old_variance(values))
            if original
            else numerics.portable_std(values)
        )
    return (_old_moments if original else numerics._mean_and_variance)(
        values, mean_first=operation == "mean_first"
    )


def _outcome(fn, mode):
    with warnings.catch_warnings(record=True) as seen, np.errstate(all=mode):
        warnings.simplefilter("always")
        try:
            result = fn()
            items = result if isinstance(result, tuple) else (result,)
            value = ("value", tuple((type(v), struct.pack(">d", v)) for v in items))
        except Exception as exc:
            value = ("error", type(exc), str(exc))
    return value, tuple((w.category, str(w.message)) for w in seen)


@pytest.mark.parametrize("operation", _OPERATIONS)
@pytest.mark.parametrize("size", [1, 24, 256, 257, 4096, 4097])
def test_short_native_sample_reuses_validation_and_reduction_items(
    monkeypatch, operation, size
):
    values = np.linspace(-2.0, 1.0, size)[::-1]
    values.setflags(write=False)
    before = values.tobytes()
    expected = _call(operation, values, original=True)
    asarray = np.asarray
    finite = math.isfinite
    fsum = math.fsum
    variance = numerics._variance_from_mean
    conversions = []
    validation = []
    sums = []
    residuals = []

    def counted_array(a, *args, **kwargs):
        conversions.append(a)
        return asarray(a, *args, **kwargs)

    def counted_finite(v):
        validation.append(v)
        return finite(v)

    def counted_sum(items):
        sums.append(items)
        return fsum(items)

    def counted_variance(items, center, count):
        residuals.append(items)
        return variance(items, center, count)

    monkeypatch.setattr(numerics.np, "asarray", counted_array)
    monkeypatch.setattr(numerics.math, "isfinite", counted_finite)
    monkeypatch.setattr(numerics.math, "fsum", counted_sum)
    monkeypatch.setattr(numerics, "_variance_from_mean", counted_variance)
    actual = _call(operation, values)
    assert _outcome(lambda: actual, "raise") == _outcome(lambda: expected, "raise")
    if size <= _LIMIT:
        assert conversions == []
        assert len(validation) == size
        assert isinstance(sums[0], list)
        assert all(a is b for a, b in zip(validation, sums[0], strict=True))
        if operation not in {"sum", "mean"}:
            assert len(residuals) == 1
            assert residuals[0] is sums[0]
    else:
        assert len(conversions) == (2 if operation in {"variance", "std"} else 1)
        assert validation == []
    assert len(sums) == (1 if operation in {"sum", "mean"} else 2)
    assert values.tobytes() == before


@pytest.mark.parametrize("operation", _OPERATIONS)
@pytest.mark.parametrize("size", [0, 1, 8, 256, 257, 4097])
@pytest.mark.parametrize(
    "case",
    [
        "ordinary",
        "cancellation",
        "signed_zero",
        "subnormal",
        "sum_overflow",
        "variance_overflow",
        "nan",
        "inf",
        "snan",
    ],
)
def test_portable_moments_exact_original_value_error_and_warning(operation, size, case):
    rng = np.random.default_rng(164423 + size)
    values = rng.normal(size=size)
    if size:
        if case == "cancellation":
            values[::3] = 1e16
            values[1::3] = -1e16
        elif case == "signed_zero":
            values.fill(0.0)
            values[::2] = -0.0
        elif case == "subnormal":
            values *= 1e-310
        elif case == "sum_overflow":
            values.fill(1e308)
        elif case == "variance_overflow":
            values[0] = 1e308
            values[-1] = -1e308
        elif case == "nan":
            values[-1] = math.nan
        elif case == "inf":
            values[-1] = math.inf
        elif case == "snan":
            values.view(np.uint64)[-1] = 0x7FF0000000000001
    values.setflags(write=False)
    before = values.tobytes()
    for mode in ("raise", "warn", "ignore"):
        assert _outcome(lambda: _call(operation, values), mode) == _outcome(
            lambda: _call(operation, values, original=True), mode
        )
    assert values.tobytes() == before


@pytest.mark.parametrize("operation", _OPERATIONS)
@pytest.mark.parametrize(
    "case",
    [
        "float32",
        "endian",
        "int64",
        "object",
        "list",
        "tuple",
        "subclass",
        "matrix",
        "scalar",
        "empty",
        "bad_object",
        "complex",
        "unaligned",
        "broadcast",
    ],
)
def test_noncanonical_and_strided_public_inputs(operation, case, monkeypatch):
    values = np.array([1e5, 2.0, -3.0, 5.0])
    if case == "float32":
        values = values.astype(np.float32)
    elif case == "endian":
        values = values.astype(">f8")
    elif case == "int64":
        values = values.astype(np.int64)
    elif case == "object":
        values = values.astype(object)
    elif case == "list":
        values = values.tolist()
    elif case == "tuple":
        values = tuple(values)
    elif case == "subclass":
        values = values.view(_ArraySubclass)
    elif case == "matrix":
        values = values.reshape(2, 2)
    elif case == "scalar":
        values = np.array(1.0)
    elif case == "empty":
        values = []
    elif case == "bad_object":
        values = np.array([1.0, "bad"], dtype=object)
    elif case == "complex":
        values = values.astype(np.complex128) + 1j
    elif case == "unaligned":
        buf = bytearray(33)
        arr = np.ndarray((4,), dtype=np.float64, buffer=buf, offset=1)
        arr[:] = values
        values = arr
    elif case == "broadcast":
        values = np.broadcast_to(np.array([3.0]), (4,))
    expected = [
        _outcome(lambda: _call(operation, values, original=True), mode)
        for mode in ("raise", "warn", "ignore")
    ]
    asarray = np.asarray
    calls = []

    def counted(a, *args, **kwargs):
        calls.append(a)
        return asarray(a, *args, **kwargs)

    monkeypatch.setattr(numerics.np, "asarray", counted)
    actual = [
        _outcome(lambda: _call(operation, values), mode)
        for mode in ("raise", "warn", "ignore")
    ]
    assert actual == expected
    if case not in {"unaligned", "broadcast"}:
        assert sum(a is values for a in calls) >= 3
    else:
        assert calls == []


@pytest.mark.parametrize("name", ["portable_covariance", "portable_correlation"])
def test_pair_revalidates_left_after_right_custom_conversion(name):
    # Both arrays must be admitted left-before-right; the right conversion can
    # mutate the already-normalized left. Nested reduction must revalidate it.
    left = np.array([1.0, 2.0, 4.0])

    class Right:
        def __array__(self, dtype=None):
            left[-1] = math.nan
            return np.array([2.0, 4.0, 6.0], dtype=dtype)

    label = "mean" if name == "portable_covariance" else "variance"
    with pytest.raises(
        ValueError, match=f"^portable {label} input must contain only finite values$"
    ):
        getattr(numerics, name)(left, Right())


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
    # Patch the sole new admission helper so every production call uses its
    # original scalar path, including aliases already imported by callers.
    monkeypatch.setattr(numerics, "_short_native_items", lambda *args, **kwargs: None)
    expected = MarketDatasetBuilder(config).build(CompleteSource(), contracts)
    assert actual.n_features == expected.n_features == 226
    assert actual.dataset_id == expected.dataset_id
    assert actual.identity_payload_json == expected.identity_payload_json
    assert actual.normalization_digest == expected.normalization_digest
    assert actual.identity_arrays().keys() == expected.identity_arrays().keys()
    for name, a in actual.identity_arrays().items():
        b = expected.identity_arrays()[name]
        assert (a.shape, a.dtype, a.tobytes()) == (b.shape, b.dtype, b.tobytes())
