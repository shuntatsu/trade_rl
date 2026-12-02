"""Short owned beta covariance reuses only already admitted scalar samples."""

from __future__ import annotations

import math
import struct
import warnings

import numpy as np
import pytest

from tests.data.test_builder_cross_asset_return_channel import _build
from tests.data.test_pair_history_buffer import (
    _events,
    _exact,
    _inputs,
    _literal,
    _outcome,
)
from trade_rl.data.contracts import FeatureKind
from trade_rl.data.features import cross_asset, numerics

_KIND = FeatureKind.ROLLING_BETA_TO_BTC


def _previous(left, right, right_mean):
    """Previous admission and ordered scalar product reduction, literally."""
    a, b = numerics._paired_samples(left, right, field="portable covariance")
    am = numerics.portable_mean(a)
    return math.fsum(
        (x - am) * (y - right_mean)
        for x, y in zip(
            numerics._float_values(a), numerics._float_values(b), strict=True
        )
    ) / float(a.size)


def _result(fn, mode):
    with warnings.catch_warnings(record=True) as seen, np.errstate(all=mode):
        warnings.simplefilter("always")
        try:
            value = fn()
            result = ("value", type(value), struct.pack(">d", value))
        except Exception as exc:
            result = ("error", type(exc), str(exc))
    return result, tuple((w.category, str(w.message)) for w in seen)


@pytest.mark.parametrize("size", [1, 2, 24, 256, 257, 4097])
def test_short_owned_covariance_avoids_repeated_sample_admission(monkeypatch, size):
    rng = np.random.default_rng(size + 1697)
    left = rng.normal(size=size)[::-1]
    right = rng.normal(size=size)[::-1]
    mean = numerics.portable_mean(right)
    expected = _previous(left, right, mean)
    original = numerics._sample
    calls = []

    def counted(values, *, field):
        calls.append(field)
        return original(values, field=field)

    monkeypatch.setattr(numerics, "_sample", counted)
    actual = numerics._covariance_with_reference_mean(left, right, mean)
    assert struct.pack(">d", actual) == struct.pack(">d", expected)
    assert calls == (
        []
        if size <= 256
        else [
            "portable covariance left input",
            "portable covariance right input",
            "portable mean input",
        ]
    )


class _ArraySubclass(np.ndarray):
    pass


class _FloatSubclass(float):
    def __rsub__(self, left):
        return left - float(self) + 0.25


@pytest.mark.parametrize("size", [1, 2, 24, 256, 257, 4097])
@pytest.mark.parametrize(
    "case",
    [
        "ordinary",
        "cancellation",
        "signed_zero",
        "subnormal",
        "left_nonfinite",
        "right_nonfinite",
        "snan_left",
        "snan_right",
        "mean_overflow",
        "product_overflow",
        "both_invalid",
        "left_overflow_right_invalid",
    ],
)
def test_short_covariance_matches_previous_and_preserves_inputs(size, case):
    rng = np.random.default_rng(size + 1697)
    left = rng.normal(size=size)
    right = rng.normal(size=size)
    right_mean = math.fsum(right.tolist()) / size
    if case == "cancellation":
        left[::3] = 1e16
        left[1::3] = -1e16
    elif case == "signed_zero":
        left[::2] = -0.0
        left[1::2] = 0.0
        right[:] = 0.0
        right_mean = -0.0
    elif case == "subnormal":
        left *= 1e-310
        right *= 1e-310
        right_mean = 0.0
    elif case == "left_nonfinite":
        left[-1] = math.inf
    elif case == "right_nonfinite":
        right[-1] = math.nan
    elif case == "snan_left":
        left.view(np.uint64)[-1] = 0x7FF0000000000001
    elif case == "snan_right":
        right.view(np.uint64)[-1] = 0x7FF0000000000001
    elif case == "mean_overflow":
        left[:] = 1e308
    elif case == "product_overflow":
        left[::2] = 1e308
        left[1::2] = -1e308
        right[:] = 1e308
        right_mean = 0.0
    elif case == "both_invalid":
        left[0] = math.nan
        right[-1] = math.inf
    elif case == "left_overflow_right_invalid":
        left[:] = 1e308
        right[-1] = math.nan
    left = left[::-1]
    right = right[::-1]
    left.setflags(write=False)
    right.setflags(write=False)
    before = (left.tobytes(), right.tobytes())
    for mode in ("raise", "warn", "ignore"):
        assert _result(
            lambda: numerics._covariance_with_reference_mean(left, right, right_mean),
            mode,
        ) == _result(lambda: _previous(left, right, right_mean), mode)
    assert before == (left.tobytes(), right.tobytes())


@pytest.mark.parametrize(
    "case",
    [
        "empty_left",
        "empty_right",
        "matrix_left",
        "matrix_right",
        "shape_mismatch",
        "shape_mismatch_bad_right",
        "float32",
        "endian",
        "subclass",
        "list",
        "int_mean",
        "numpy_mean",
        "subclass_mean",
    ],
)
def test_noncanonical_inputs_use_old_pair_admission(monkeypatch, case):
    a = np.array([1.0, 2.0, -3.0, 4.0])
    b = np.array([2.0, -1.0, 3.0, 5.0])
    mean = 2.25
    if case == "empty_left":
        a = a[:0]
    elif case == "empty_right":
        b = b[:0]
    elif case == "matrix_left":
        a = a.reshape(2, 2)
    elif case == "matrix_right":
        b = b.reshape(2, 2)
    elif case == "shape_mismatch":
        b = b[:2]
    elif case == "shape_mismatch_bad_right":
        b = np.array([math.nan, 0.0])
    elif case == "float32":
        a = a.astype(np.float32)
    elif case == "endian":
        b = b.astype(">f8")
    elif case == "subclass":
        a = a.view(_ArraySubclass)
    elif case == "list":
        a = a.tolist()
    elif case == "int_mean":
        mean = 2
    elif case == "numpy_mean":
        mean = np.float64(mean)
    elif case == "subclass_mean":
        mean = _FloatSubclass(mean)
    original = numerics._paired_samples
    calls = []

    def counted(*args, **kwargs):
        calls.append(kwargs["field"])
        return original(*args, **kwargs)

    expected = _result(lambda: _previous(a, b, mean), "raise")
    monkeypatch.setattr(numerics, "_paired_samples", counted)
    actual = _result(
        lambda: numerics._covariance_with_reference_mean(a, b, mean), "raise"
    )
    assert actual == expected
    assert calls == ["portable covariance"]


@pytest.mark.parametrize(
    "lookback,minimum",
    [(1, 1), (4, 2), (24, 12), (256, 256), (257, 257), (4097, 4097), (10**30, 2)],
)
@pytest.mark.parametrize(
    "case",
    ["sync", "missing", "staggered", "flat_ref", "near_ref", "strided", "float32"],
)
def test_beta_feature_matches_literal_and_legacy_prefix(lookback, minimum, case):
    if 256 <= lookback <= 4097:
        rng = np.random.default_rng(1697)
        r = rng.normal(0, 0.02, (lookback + 4, 3))
        a = np.ones(r.shape, dtype=bool)
        ids = np.broadcast_to(
            np.arange(len(r), dtype=np.int64)[:, None], r.shape
        ).copy()
        ages = np.zeros(r.shape)
    else:
        r, a, ages, ids = _inputs(80)
    if case == "sync":
        a[:] = True
        ids = np.broadcast_to(
            np.arange(len(r), dtype=np.int64)[:, None], r.shape
        ).copy()
    elif case == "missing":
        a[5:9, 1] = False
        a[::17, 0] = False
    elif case == "staggered":
        ids = np.broadcast_to(
            np.arange(len(r), dtype=np.int64)[:, None], r.shape
        ).copy()
        for j in range(r.shape[1]):
            ids[:, j] //= j + 1
            r[:, j] = r[ids[:, j], j]
    elif case == "flat_ref":
        r[:, 0] = 0.01
    elif case == "near_ref":
        r[:, 0] *= 1e-11
    elif case == "strided":
        r, a, ages, ids = (v[:, ::-1] for v in (r, a, ages, ids))
    else:
        r = r.astype(np.float32)
    ids[~a] = -1
    for array in (r, a, ages, ids):
        array.setflags(write=False)
    before = tuple(array.tobytes() for array in (r, a, ages, ids))
    args = (_KIND, r, a, ages, ids, lookback, minimum)
    actual = _events(*args)
    _exact(actual, _literal(*args))
    _exact(actual, _events(*args, legacy=True))
    cut = len(r) - 2
    _exact(
        _events(_KIND, r[:cut], a[:cut], ages[:cut], ids[:cut], lookback, minimum),
        tuple(v[:cut] for v in actual),
    )
    _exact(
        _events(_KIND, r, a, ages, None, lookback, minimum),
        _events(_KIND, r, a, ages, None, lookback, minimum, legacy=True),
    )
    assert before == tuple(array.tobytes() for array in (r, a, ages, ids))


@pytest.mark.parametrize(
    "case",
    [
        "flat_bad_asset",
        "bad_ref",
        "bad_asset",
        "overflow_asset",
        "snan",
        "small_reference",
    ],
)
def test_beta_degenerate_skip_and_error_priority(case):
    r = np.array(
        [
            [0.01, 0.02, 0.03],
            [0.03, 0.05, 0.07],
            [0.04, -0.03, 0.02],
            [0.02, 0.01, 0.02],
        ]
    )
    if case == "flat_bad_asset":
        r[:, 0] = 0.01
        r[1, 2] = math.nan
    elif case == "bad_ref":
        r[1, 0] = math.nan
        r[1, 1] = 1e308
    elif case == "bad_asset":
        r[1, 2] = math.nan
    elif case == "overflow_asset":
        r[:2, 2] = 1e308
    elif case == "snan":
        r.view(np.uint64)[1, 2] = 0x7FF0000000000001
    else:
        r[:, 0] *= 1e-11
    a = np.ones(r.shape, dtype=bool)
    ages = np.zeros(r.shape)
    ids = np.broadcast_to(np.arange(len(r), dtype=np.int64)[:, None], r.shape).copy()
    args = (_KIND, r, a, ages, ids, 3, 2)
    for mode in ("raise", "warn", "ignore"):
        actual = _outcome(lambda: _events(*args), mode)
        expected = _outcome(lambda: _events(*args, legacy=True), mode)
        assert actual == expected


def test_beta_dataset_identity_matches_previous_covariance(monkeypatch):
    actual = _build(())
    monkeypatch.setattr(cross_asset, "_covariance_with_reference_mean", _previous)
    expected = _build(())
    assert actual.dataset_id == expected.dataset_id
    assert actual.identity_payload_json == expected.identity_payload_json
    assert actual.normalization_digest == expected.normalization_digest
    assert actual.identity_arrays().keys() == expected.identity_arrays().keys()
    for name, array in actual.identity_arrays().items():
        other = expected.identity_arrays()[name]
        assert (array.dtype, array.shape, array.tobytes()) == (
            other.dtype,
            other.shape,
            other.tobytes(),
        )


def test_special_reference_mean_retains_fallback_evaluation_order():
    # The short path is restricted to native float means. A special scalar can
    # invoke a subtraction hook; the fallback must retain the original order,
    # including reading the divisor after the ordered reduction.
    def run(fn):
        left = np.array([1.0, 2.0, 3.0, 4.0])
        right = np.array([0.0, 1.0, 2.0, 3.0])

        class _ResizingMean(float):
            def __rsub__(self, value):
                if left.size == 4:
                    left.resize(5, refcheck=False)
                return value - float(self)

        value = fn(left, right, _ResizingMean(1.5))
        return struct.pack(">d", value), left.tobytes()

    assert run(numerics._covariance_with_reference_mean) == run(_previous)
