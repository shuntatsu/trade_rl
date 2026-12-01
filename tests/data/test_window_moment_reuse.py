"""Exact same-window moment reuse; scalar oracle and read-order regressions."""

from __future__ import annotations

import math
import struct
import warnings

import numpy as np
import pytest

from trade_rl.data.contracts import FeatureKind, FeatureSpec
from trade_rl.data.features import core, numerics


def _moments(values):
    sample = [float(v) for v in values]
    mean = math.fsum(sample) / len(sample)
    std = math.sqrt(math.fsum((v - mean) ** 2 for v in sample) / len(sample))
    return mean, std


def _exact(a, b):
    for x, y in zip(a, b, strict=True):
        assert x.dtype == y.dtype and x.shape == y.shape
        assert x.tobytes() == y.tobytes()


def _normalize_oracle(values, valid, starts, window, minimum):
    out = np.zeros_like(values, dtype=np.float64)
    mask = np.zeros_like(valid, dtype=bool)
    source = np.full_like(starts, -1)
    for row in range(len(values)):
        if not valid[row]:
            continue
        selected = [j for j in range(max(0, row - window + 1), row + 1) if valid[j]]
        if len(selected) < minimum:
            continue
        mean, std = _moments([values[j] for j in selected])
        out[row] = 0.0 if std <= 1e-12 else (values[row] - mean) / std
        mask[row] = True
        source[row] = min(int(starts[j]) for j in selected)
    return out, mask, source


@pytest.mark.parametrize("window", [1, 2, 24, 96, 257, 4097])
@pytest.mark.parametrize("case", ["ordinary", "flat", "near", "strided", "float32"])
def test_rolling_normalization_exact_and_causal(window, case):
    n = 4104 if window == 4097 else 181
    values = 1.0 + np.sin(np.arange(n) / 9)
    if case == "flat":
        values.fill(-0.0)
    elif case == "near":
        values = 1.0 + 1e-12 * values
    elif case == "strided":
        values = np.repeat(values, 2)[::-2]
    elif case == "float32":
        values = values.astype(np.float32)
    valid = np.ones(n, dtype=bool)
    if window != 4097:
        valid[7::19] = False
    starts = np.maximum(0, np.arange(n, dtype=np.int64) - 3)
    # Deliberately not monotone dependency starts.
    starts[15::31] = 0
    starts[~valid] = -1
    minimum = window if window == 4097 else min(2, window)
    full = core._rolling_normalize(
        values, valid, starts, window=window, min_periods=minimum
    )
    _exact(full, _normalize_oracle(values, valid, starts, window, minimum))
    cut = n - 2
    _exact(
        core._rolling_normalize(
            values[:cut], valid[:cut], starts[:cut], window=window, min_periods=minimum
        ),
        tuple(a[:cut] for a in full),
    )


_KINDS = (
    FeatureKind.BOLLINGER_POSITION,
    FeatureKind.BOLLINGER_BANDWIDTH,
    FeatureKind.VOLUME_ZSCORE,
    FeatureKind.FUNDING_ZSCORE,
)


def _events(kind, close, volume, funding, present, active, available, window, minimum):
    return core.calculate_feature_events(
        FeatureSpec(kind.value, kind, lookback=window, min_periods=minimum),
        open_price=close,
        high=close,
        low=close,
        close=close,
        volume=volume,
        funding_rate=funding,
        funding_available=available,
        row_present=present,
        active=active,
    )


def _event_oracle(
    kind, close, volume, funding, present, active, available, window, minimum
):
    n = len(close)
    out = np.zeros(n)
    valid = np.zeros(n, dtype=bool)
    starts = np.full(n, -1, dtype=np.int64)
    usable = present & active
    history = []
    for i in range(n):
        if not usable[i]:
            history.clear()
            continue
        start = max(0, i - window + 1)
        if kind is FeatureKind.FUNDING_ZSCORE:
            if not available[i]:
                continue
            history.append(i)
            selected = history[-window:]
            if len(selected) < min(4, window):
                continue
            sample = funding[selected]
            start = selected[0]
            current = funding[i]
        elif kind is FeatureKind.VOLUME_ZSCORE:
            sample = volume[start : i + 1][usable[start : i + 1]]
            if len(sample) < minimum:
                continue
            current = volume[i]
        else:
            if i + 1 < window or not all(usable[start : i + 1]):
                continue
            sample = close[start : i + 1]
            current = close[i]
        mean, std = _moments(sample)
        if kind is FeatureKind.BOLLINGER_POSITION:
            value = 0.0 if std <= 1e-12 else (current - mean) / (2.0 * std)
        elif kind is FeatureKind.BOLLINGER_BANDWIDTH:
            value = 0.0 if abs(mean) <= 1e-12 else 4.0 * std / mean
        else:
            value = 0.0 if std <= 1e-12 else (current - mean) / std
        out[i] = value
        valid[i] = True
        starts[i] = start
    return out, valid, starts


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("window", [1, 3, 24, 96])
@pytest.mark.parametrize("dtype", ["float64", "float32", ">f8"])
def test_feature_moments_match_independent_windows(kind, window, dtype):
    n = 223
    t = np.arange(n)
    close = (100 + np.sin(t / 7)).astype(dtype)[::-1]
    volume = (10 + np.sin(t / 11)).astype(dtype)
    funding = (0.0001 * np.cos(t / 13)).astype(dtype)
    present = np.ones(n, dtype=bool)
    active = present.copy()
    present[15] = False
    active[51] = False
    available = t % 3 == 0
    minimum = min(window, 2)
    for flat in (False, True):
        if flat:
            close.fill(100)
            volume.fill(0)
            funding.fill(-0.0)
        inputs = (close, volume, funding, present, active, available)
        full = _events(kind, *inputs, window, minimum)
        _exact(full, _event_oracle(kind, *inputs, window, minimum))
        _exact(
            _events(kind, *(v[:173] for v in inputs), window, minimum),
            tuple(a[:173] for a in full),
        )


def test_reuse_eliminates_repeated_mean_reductions(monkeypatch):
    original = math.fsum
    calls = 0

    def counted(items):
        nonlocal calls
        calls += 1
        return original(items)

    monkeypatch.setattr(math, "fsum", counted)
    v = np.array([1.0, 2.0, 4.0, 8.0])
    valid = np.ones(4, dtype=bool)
    actual = core._rolling_normalize(v, valid, np.arange(4), window=2, min_periods=2)
    assert actual[1].sum() == 3
    assert calls == 6


@pytest.mark.parametrize(
    "sample",
    [
        [],
        [math.nan],
        [math.inf],
        [1e308, 1e308],
        [1e308, -1e308],
        [0.0, -0.0],
        [math.ulp(0.0), 2 * math.ulp(0.0)],
        [1e16, 1.0, -1e16, 3.0],
    ],
)
@pytest.mark.parametrize("mean_first", [False, True])
def test_native_moment_error_and_bits_match_original(sample, mean_first):
    a = np.array(sample, dtype=np.float64)

    def original():
        if mean_first:
            return numerics.portable_mean(a), numerics.portable_std(a)
        std = numerics.portable_std(a)
        return numerics.portable_mean(a), std

    def result(fn):
        with warnings.catch_warnings(record=True) as seen, np.errstate(all="raise"):
            warnings.simplefilter("always")
            try:
                mean, std = fn()
                out = ("value", struct.pack(">dd", mean, std))
            except Exception as exc:
                out = ("error", type(exc), str(exc))
        return out, tuple((w.category, str(w.message)) for w in seen)

    assert result(lambda: numerics._mean_and_std(a, mean_first=mean_first)) == result(
        original
    )


def test_custom_current_scalar_read_still_precedes_recomputed_mean():
    sample = np.array([1.0, 3.0])

    class ChangingArray(np.ndarray):
        def __getitem__(self, index):
            if index == 0:
                sample[0] = 5.0
            return super().__getitem__(index)

    current = np.array([4.0]).view(ChangingArray)
    result = core._window_zscore(current, 0, sample)
    assert result == 0.0  # old std=1, current=4, newly read mean=4
    assert sample[0] == 5.0


def test_degenerate_fallback_does_not_read_current_scalar():
    class NoRead(np.ndarray):
        def __getitem__(self, index):
            raise AssertionError("degenerate window must not read current scalar")

    values = np.array([1.0]).view(NoRead)
    assert core._window_zscore(values, 0, np.array([2.0, 2.0])) == 0.0
