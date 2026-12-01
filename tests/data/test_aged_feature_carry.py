"""Causal derived-event carry preserves scalar clock and staleness semantics."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from tests.data.test_builder_cross_asset_return_channel import _build
from trade_rl.data.build import builder

_HOUR = 3_600_000_000_000
_T0 = np.datetime64("2024-01-01", "ns")


def _previous(values, valid, ages, active, timestamps, *, max_staleness_hours):
    out = np.zeros_like(values, dtype=np.float64)
    available = np.zeros_like(valid, dtype=np.bool_)
    age = np.full_like(values, max_staleness_hours, dtype=np.float64)
    staleness = np.ones_like(values, dtype=np.float64)
    ticks = timestamps.astype("datetime64[ns]").astype(np.int64)
    last = None
    last_value = 0.0
    initial_age = 0.0
    for i in range(len(values)):
        if not active[i]:
            last = None
            continue
        if valid[i]:
            last = i
            last_value = float(values[i])
            initial_age = float(ages[i])
        if last is None:
            continue
        elapsed = float(ticks[i] - ticks[last]) / _HOUR
        age_hours = initial_age + elapsed
        age[i] = age_hours
        staleness[i] = min(age_hours / max_staleness_hours, 1.0)
        if age_hours <= max_staleness_hours + 1e-12:
            out[i] = last_value
            available[i] = True
    return out, available, age, staleness


def _literal(values, valid, ages, active, timestamps, *, max_staleness_hours):
    """Find the latest event by an independent backward search per row."""
    result = []
    ticks = timestamps.astype(np.int64).tolist()
    for i in range(len(values)):
        j = i
        while j >= 0 and active[j] and not valid[j]:
            j -= 1
        if j < 0 or not active[j]:
            result.append((0.0, False, max_staleness_hours, 1.0))
            continue
        age = float(ages[j]) + float(ticks[i] - ticks[j]) / _HOUR
        available = age <= max_staleness_hours + 1e-12
        result.append(
            (
                float(values[j]) if available else 0.0,
                available,
                age,
                min(age / max_staleness_hours, 1.0),
            )
        )
    return tuple(
        np.array([row[i] for row in result], dtype=dtype)
        for i, dtype in enumerate((np.float64, np.bool_, np.float64, np.float64))
    )


def _input(n=80, seed=1687):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=n)
    valid = rng.random(n) > 0.4
    ages = rng.integers(0, 7, size=n).astype(np.float64) / 4
    active = rng.random(n) > 0.15
    timestamps = _T0 + np.cumsum(
        rng.integers(0, 2 * _HOUR, size=n, dtype=np.int64)
    ).astype("timedelta64[ns]")
    return values, valid, ages, active, timestamps


def _compare(actual, expected):
    for a, b in zip(actual, expected, strict=True):
        assert (a.dtype, a.shape, a.tobytes()) == (b.dtype, b.shape, b.tobytes())


@pytest.mark.parametrize("n", [1, 33, 768])
def test_native_carry_uses_prefix_scan(monkeypatch, n):
    args = _input(n)
    expected = _previous(*args, max_staleness_hours=4.0)
    original = np.arange
    calls = []

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(builder.np, "arange", counted)
    actual = builder._carry_aged_feature(*args, max_staleness_hours=4.0)
    _compare(actual, expected)
    assert calls == [(n,)]


@pytest.mark.parametrize("n", [0, 1, 2, 33, 257])
@pytest.mark.parametrize(
    "pattern",
    [
        "random",
        "none",
        "all",
        "inactive",
        "sparse",
        "signed_zero",
        "strided",
        "threshold",
    ],
)
@pytest.mark.parametrize("limit", [0.125, 4.0, 24.0])
def test_native_carry_bitwise_literal_and_prefix(n, pattern, limit):
    values, valid, ages, active, timestamps = _input(n)
    if pattern == "none":
        valid[:] = False
    elif pattern == "all":
        valid[:] = True
        active[:] = True
    elif pattern == "inactive":
        active[1::2] = False
        valid[:] = True
    elif pattern == "sparse":
        valid[:] = False
        valid[::9] = True
    elif pattern == "signed_zero":
        values[::2] = -0.0
        ages[::2] = -0.0
    elif pattern == "strided":
        values, valid, ages, active, timestamps = (
            np.repeat(a, 2)[::2] for a in (values, valid, ages, active, timestamps)
        )
    elif pattern == "threshold":
        ages[::3] = limit
        ages[1::3] = np.nextafter(limit + 1e-12, np.inf)
        ages[2::3] = np.nextafter(limit + 1e-12, -np.inf)
        timestamps[:] = _T0
    args = (values, valid, ages, active, timestamps)
    for array in args:
        array.setflags(write=False)
    before = tuple(a.tobytes() for a in args)
    actual = builder._carry_aged_feature(*args, max_staleness_hours=limit)
    _compare(actual, _literal(*args, max_staleness_hours=limit))
    _compare(actual, _previous(*args, max_staleness_hours=limit))
    cut = n // 2
    _compare(
        builder._carry_aged_feature(
            *(a[:cut] for a in args), max_staleness_hours=limit
        ),
        tuple(a[:cut] for a in actual),
    )
    assert before == tuple(a.tobytes() for a in args)


class _ArraySubclass(np.ndarray):
    pass


class _FloatSubclass(float):
    pass


def _outcome(fn, args, limit, mode):
    with warnings.catch_warnings(record=True) as seen, np.errstate(all=mode):
        warnings.simplefilter("always")
        try:
            result = fn(*args, max_staleness_hours=limit)
            out = tuple((a.dtype, a.shape, a.tobytes()) for a in result)
        except Exception as exc:
            out = (type(exc), str(exc))
    return out, tuple((w.category, str(w.message)) for w in seen)


@pytest.mark.parametrize(
    "case",
    [
        "float32",
        "endian",
        "bool_int",
        "subclass",
        "clock_unit",
        "clock_reverse",
        "nat",
        "int64_span",
        "nan_age",
        "snan_age",
        "inf_age",
        "negative_age",
        "tiny_age",
        "huge_age",
        "nan_value",
        "snan_value",
        "int_limit",
        "subclass_limit",
        "tiny_limit",
        "huge_limit",
        "zero_limit",
        "nan_limit",
        "mismatched",
        "matrix",
    ],
)
@pytest.mark.parametrize("mode", ["raise", "warn", "ignore"])
def test_noncanonical_carry_retains_previous_outcomes_and_warnings(case, mode):
    values, valid, ages, active, timestamps = _input(6)
    valid[:] = True
    active[:] = True
    limit = 4.0
    if case == "float32":
        values = values.astype(np.float32)
    elif case == "endian":
        ages = ages.astype(">f8")
    elif case == "bool_int":
        active = active.astype(np.int64)
    elif case == "subclass":
        values = values.view(_ArraySubclass)
    elif case == "clock_unit":
        timestamps = timestamps.astype("datetime64[ms]")
    elif case == "clock_reverse":
        timestamps = timestamps[::-1]
    elif case == "nat":
        timestamps[1] = np.datetime64("NaT", "ns")
    elif case == "int64_span":
        timestamps = np.array(
            [-(2**63) + 1, -1, 0, 1, 2, 2**63 - 1], dtype=np.int64
        ).view("datetime64[ns]")
        valid[1:] = False
    elif case == "nan_age":
        ages[0] = np.nan
    elif case == "snan_age":
        ages.view(np.uint64)[0] = 0x7FF0000000000001
    elif case == "inf_age":
        ages[0] = np.inf
    elif case == "negative_age":
        ages[0] = -2.0
    elif case == "tiny_age":
        ages[0] = 5e-324
    elif case == "huge_age":
        ages[0] = 1e308
    elif case == "nan_value":
        values[0] = np.nan
    elif case == "snan_value":
        values.view(np.uint64)[0] = 0x7FF0000000000001
    elif case == "int_limit":
        limit = 4
    elif case == "subclass_limit":
        limit = _FloatSubclass(4.0)
    elif case == "tiny_limit":
        limit = 5e-324
    elif case == "huge_limit":
        limit = 1e308
    elif case == "zero_limit":
        limit = 0.0
    elif case == "nan_limit":
        limit = np.nan
    elif case == "mismatched":
        ages = ages[:1]
    elif case == "matrix":
        values = values.reshape(2, 3)
    args = (values, valid, ages, active, timestamps)
    assert _outcome(builder._carry_aged_feature, args, limit, mode) == _outcome(
        _previous, args, limit, mode
    )


@pytest.mark.parametrize("span", [2**53 - 1, 2**53 + 1, 2**63 - 1])
def test_integer_clock_difference_before_float_conversion(span):
    # Nanosecond differences must be taken before the binary64 conversion.
    ticks = np.array([-100, -99, span - 100], dtype=np.int64)
    values = np.array([0.25, -0.0, 0.0])
    valid = np.array([True, False, False])
    ages = np.array([0.125, 0.0, 0.0])
    active = np.ones(3, dtype=bool)
    args = (values, valid, ages, active, ticks.view("datetime64[ns]"))
    _compare(
        builder._carry_aged_feature(*args, max_staleness_hours=1e8),
        _previous(*args, max_staleness_hours=1e8),
    )


def test_dataset_identity_matches_scalar_carry(monkeypatch):
    actual = _build(())
    monkeypatch.setattr(builder, "_carry_aged_feature", _previous)
    expected = _build(())
    assert actual.dataset_id == expected.dataset_id
    assert actual.identity_payload_json == expected.identity_payload_json
    assert actual.normalization_digest == expected.normalization_digest
    assert actual.identity_arrays().keys() == expected.identity_arrays().keys()
    for key, array in actual.identity_arrays().items():
        other = expected.identity_arrays()[key]
        assert (array.dtype, array.shape, array.tobytes()) == (
            other.dtype,
            other.shape,
            other.tobytes(),
        )


@pytest.mark.parametrize("n,fast", [(65536, True), (65537, False)])
def test_carry_vector_workspace_bound(monkeypatch, n, fast):
    timestamps = _T0 + np.arange(n, dtype=np.int64).astype("timedelta64[ns]")
    values = np.ones(n)
    valid = np.zeros(n, dtype=bool)
    valid[::17] = True
    ages = np.zeros(n)
    active = np.ones(n, dtype=bool)
    active[::31] = False
    args = (values, valid, ages, active, timestamps)
    expected = _previous(*args, max_staleness_hours=4.0)
    original = np.arange
    calls = []

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(builder.np, "arange", counted)
    actual = builder._carry_aged_feature(*args, max_staleness_hours=4.0)
    _compare(actual, expected)
    assert calls == ([(n,)] if fast else [])


@pytest.mark.parametrize("limit", [1e-100, 1e100])
def test_native_carry_arithmetic_bounds_under_raise(limit):
    args = _input(100)
    values, valid, ages, active, timestamps = args
    valid[:] = True
    active[:] = True
    ages[::3] = 1e-100
    ages[1::3] = 1e100
    ages[2::3] = -0.0
    with np.errstate(all="raise"):
        _compare(
            builder._carry_aged_feature(*args, max_staleness_hours=limit),
            _previous(*args, max_staleness_hours=limit),
        )


@pytest.mark.parametrize("seed", [1687, 1688, 1689, 1690])
def test_native_carry_arbitrary_binary64_ages_and_staleness(seed):
    rng = np.random.default_rng(seed)
    n = 1000
    values, valid, ages, active, timestamps = _input(n, seed)
    ages[:] = np.ldexp(rng.uniform(0.5, 1.0, size=n), rng.integers(-325, 326, size=n))
    ages[::7] = -0.0
    values[::5] = np.nextafter(0.0, 1.0)
    for limit in (1e-100, 1e100, float(rng.uniform(0.01, 100.0))):
        args = (values, valid, ages, active, timestamps)
        with np.errstate(all="raise"):
            actual = builder._carry_aged_feature(*args, max_staleness_hours=limit)
            _compare(actual, _previous(*args, max_staleness_hours=limit))
            _compare(actual, _literal(*args, max_staleness_hours=limit))
        cut = n // 2
        changed = tuple(array.copy() for array in args)
        changed[0][cut:] *= -1
        changed[1][cut:] = ~changed[1][cut:]
        changed[2][cut:] = np.nan  # forces the scalar fallback, not a prefix change
        changed[3][cut:] = False
        got = builder._carry_aged_feature(*changed, max_staleness_hours=limit)
        _compare(
            tuple(array[:cut] for array in got), tuple(array[:cut] for array in actual)
        )
