"""Owned cross-asset moments share only the current admitted sample."""

from __future__ import annotations

import math
import struct
import warnings

import numpy as np
import pytest

from tests.data.test_pair_history_buffer import (
    _events,
    _exact,
    _inputs,
    _literal,
    _outcome,
)
from trade_rl.data.contracts import FeatureKind
from trade_rl.data.features import numerics

_KINDS = (FeatureKind.ROLLING_CORRELATION_TO_BTC, FeatureKind.ROLLING_BETA_TO_BTC)


@pytest.mark.parametrize("kind,per_window", [(_KINDS[0], 5), (_KINDS[1], 4)])
@pytest.mark.parametrize("synchronized", [False, True])
def test_reuse_same_window_mean_reductions(kind, per_window, synchronized, monkeypatch):
    if synchronized:
        returns = np.array([[0.01, 0.02], [0.03, 0.04], [0.05, -0.03], [0.02, 0.01]])
        available = np.ones_like(returns, dtype=bool)
        # Three rows each have two identical reference windows.
        shared_reference_windows = 3
    else:
        returns = np.array(
            [
                [0.01, 0.02],
                [0.03, 0.04],
                [0.05, -0.03],
                [0.02, 0.01],
                [0.03, 0.03],
                [-0.04, 0.06],
            ]
        )
        available = np.ones_like(returns, dtype=bool)
        available[[1, 3, 4, 5], 1] = False
        # Five admitted reference samples and one nonconsecutive asset sample.
        # Preserve the original per-pair reduction oracle without sharing.
        shared_reference_windows = 0
    indices = np.broadcast_to(
        np.arange(len(returns), dtype=np.int64)[:, None], returns.shape
    ).copy()
    indices[~available] = -1
    ages = np.zeros_like(returns)
    original = math.fsum
    calls = 0

    def counted(items):
        nonlocal calls
        calls += 1
        return original(items)

    monkeypatch.setattr(math, "fsum", counted)
    actual = _events(kind, returns, available, ages, indices, 3, 2)
    assert actual[1].sum() == 6
    assert calls == 6 * per_window - 2 * shared_reference_windows
    calls = 0
    expected = _events(kind, returns, available, ages, indices, 3, 2, legacy=True)
    assert calls == 6 * (7 if kind is _KINDS[0] else 5)
    _exact(actual, expected)


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize(
    "lookback,minimum", [(1, 1), (2, 2), (24, 8), (96, 8), (257, 257), (4097, 4097)]
)
def test_owned_pair_moments_against_literal_and_original(kind, lookback, minimum):
    n = 4112 if lookback > 4096 else 290
    if lookback > 256:
        rng = np.random.default_rng(1679)
        r = rng.normal(0.0, 0.02, (n, 2))
        available = np.ones_like(r, dtype=bool)
        ages = np.zeros_like(r)
        ids = np.broadcast_to(np.arange(n, dtype=np.int64)[:, None], r.shape).copy()
    else:
        r, available, ages, ids = _inputs(n)
    for a in (r, available, ages, ids):
        a.setflags(write=False)
    before = tuple(a.tobytes() for a in (r, available, ages, ids))
    actual = _events(kind, r, available, ages, ids, lookback, minimum)
    _exact(actual, _literal(kind, r, available, ages, ids, lookback, minimum))
    _exact(
        actual, _events(kind, r, available, ages, ids, lookback, minimum, legacy=True)
    )
    cut = n - 2
    _exact(
        _events(
            kind, r[:cut], available[:cut], ages[:cut], ids[:cut], lookback, minimum
        ),
        tuple(a[:cut] for a in actual),
    )
    assert before == tuple(a.tobytes() for a in (r, available, ages, ids))


@pytest.mark.parametrize(
    "case",
    [
        "bad_reference",
        "bad_asset",
        "flat_reference",
        "flat_asset",
        "overflow_reference",
        "overflow_asset",
        "mean_overflow",
        "both_bad",
        "tiny_variance",
        "signed_zero",
        "snan",
    ],
)
@pytest.mark.parametrize("kind", _KINDS)
def test_moment_reuse_preserves_validation_and_degenerate_order(case, kind):
    r = np.array([[0.01, 0.02], [0.03, 0.04], [0.05, 0.07], [0.02, 0.01]])
    if case == "bad_reference":
        r[1, 0] = math.inf
    elif case == "bad_asset":
        r[1, 1] = math.nan
    elif case == "flat_reference":
        r[:, 0] = 0.01
        r[1, 1] = math.nan  # beta must not validate asset on degenerate reference
    elif case == "flat_asset":
        r[:, 1] = 0.0
        r[1, 0] = math.nan
    elif case == "overflow_reference":
        r[1, 0] = 1e308
    elif case == "overflow_asset":
        r[1, 1] = 1e308
    elif case == "mean_overflow":
        r[:2, 0] = 1e308
    elif case == "both_bad":
        r[1, 0] = math.nan
        r[1, 1] = 1e308
    elif case == "tiny_variance":
        r *= 1e-10
    elif case == "signed_zero":
        r[:, 1] = [-0.0, 0.0, -0.0, 0.0]
    else:
        r.view(np.uint64)[1, 1] = 0x7FF0000000000001
    available = np.ones_like(r, dtype=bool)
    ids = np.broadcast_to(np.arange(len(r), dtype=np.int64)[:, None], r.shape).copy()
    ages = np.zeros_like(r)
    for mode in ("raise", "warn", "ignore"):
        for missing in (False, True):
            mask = available.copy()
            if missing:
                mask[1] = False
            indices = ids.copy()
            indices[~mask] = -1
            assert _outcome(
                lambda: _events(kind, r, mask, ages, indices, 3, 2), mode
            ) == _outcome(
                lambda: _events(kind, r, mask, ages, indices, 3, 2, legacy=True), mode
            )


@pytest.mark.parametrize("size", [0, 1, 2, 24, 256, 257, 4096, 4097])
@pytest.mark.parametrize(
    "case", ["ordinary", "cancellation", "nonfinite", "overflow", "subnormal"]
)
def test_mean_and_variance_scalar_bits_and_exception_priority(size, case):
    rng = np.random.default_rng(1679 + size)
    a = rng.normal(size=size)[::-1]
    if size:
        if case == "cancellation":
            a[::3] = 1e16
            a[1::3] = -1e16
        elif case == "nonfinite":
            a[-1] = math.nan
        elif case == "overflow":
            a[0] = 1e308
        elif case == "subnormal":
            a *= 1e-310
    a.setflags(write=False)

    def result(fn):
        with warnings.catch_warnings(record=True) as seen, np.errstate(all="raise"):
            warnings.simplefilter("always")
            try:
                mean, variance = fn()
                out = ("value", struct.pack(">dd", mean, variance))
            except Exception as exc:
                out = ("error", type(exc), str(exc))
        return out, tuple((w.category, str(w.message)) for w in seen)

    def original():
        variance = numerics.portable_variance(a)
        return numerics.portable_mean(a), variance

    assert result(lambda: numerics._mean_and_variance(a, mean_first=False)) == result(
        original
    )
