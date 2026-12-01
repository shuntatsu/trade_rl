"""Exact causal trailing extrema for stochastic K and Williams R."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from trade_rl.data.contracts import FeatureKind, FeatureSpec, NormalizationMode
from trade_rl.data.features import core

_KINDS = (FeatureKind.STOCHASTIC_K, FeatureKind.WILLIAMS_R)


class _LegacySpec(FeatureSpec):
    pass


class _ArraySubclass(np.ndarray):
    pass


class _Lookback(int):
    pass


def _events(
    kind, high, low, close, present, active, lookback, *, normalized=False, legacy=False
):
    cls = _LegacySpec if legacy else FeatureSpec
    n = len(close)
    return core.calculate_feature_events(
        cls(
            kind.value,
            kind,
            lookback=lookback,
            normalization=NormalizationMode.ROLLING_ZSCORE
            if normalized
            else NormalizationMode.NONE,
            normalization_window=11,
            min_periods=2,
        ),
        open_price=close,
        high=high,
        low=low,
        close=close,
        volume=np.ones(n),
        funding_rate=np.zeros(n),
        funding_available=np.zeros(n, dtype=bool),
        row_present=present,
        active=active,
    )


def _literal(kind, high, low, close, present, active, lookback):
    n = len(close)
    values = np.zeros(n)
    valid = np.zeros(n, dtype=bool)
    starts = np.full(n, -1, dtype=np.int64)
    for i in range(lookback - 1, n):
        start = i - lookback + 1
        if not all(present[start : i + 1] & active[start : i + 1]):
            continue
        highest = max(float(x) for x in high[start : i + 1])
        lowest = min(float(x) for x in low[start : i + 1])
        spread = highest - lowest
        ratio = 0.5 if spread <= 1e-12 else (close[i] - lowest) / spread
        values[i] = (
            2.0 * ratio - 1.0 if kind is FeatureKind.STOCHASTIC_K else ratio - 1.0
        )
        valid[i] = True
        starts[i] = start
    return values, valid, starts


def _exact(a, b):
    for x, y in zip(a, b, strict=True):
        assert x.shape == y.shape and x.dtype == y.dtype
        assert x.tobytes() == y.tobytes()


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("lookback", [1, 14, 52, 96, 4097])
@pytest.mark.parametrize(
    "case", ["ordinary", "flat", "tied", "strided", "float32", "endian"]
)
def test_exact_trailing_extrema_and_prefix(kind, lookback, case):
    n = lookback + 8 if lookback > 4096 else 260
    x = np.arange(n, dtype=np.float64)
    close = 100.0 + np.sin(x / 7)
    high, low = close + 0.25, close - 0.25
    if case == "flat":
        high = low = close = np.full(n, 100.0)
    elif case == "tied":
        high = np.round(high, 0)
        low = np.round(low, 0)
    elif case == "strided":
        high, low, close = (np.repeat(a, 2)[::-2] for a in (high, low, close))
    elif case in ("float32", "endian"):
        high, low, close = (
            a.astype("float32" if case == "float32" else ">f8")
            for a in (high, low, close)
        )
    present = np.ones(n, dtype=bool)
    active = present.copy()
    if lookback < 4097:
        present[9] = False
        active[149] = False
    for a in (high, low, close):
        a.setflags(write=False)
    before = tuple(a.tobytes() for a in (high, low, close))
    for normalized in (False, True):
        actual = _events(
            kind, high, low, close, present, active, lookback, normalized=normalized
        )
        _exact(
            actual,
            _events(
                kind,
                high,
                low,
                close,
                present,
                active,
                lookback,
                normalized=normalized,
                legacy=True,
            ),
        )
        if not normalized:
            _exact(actual, _literal(kind, high, low, close, present, active, lookback))
        for cut in (0, min(n, lookback - 1), min(n, lookback), n - 2):
            prefix = _events(
                kind,
                high[:cut],
                low[:cut],
                close[:cut],
                present[:cut],
                active[:cut],
                lookback,
                normalized=normalized,
            )
            _exact(prefix, tuple(a[:cut] for a in actual))
    assert tuple(a.tobytes() for a in (high, low, close)) == before


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("lookback", [1, 17, 52])
def test_extrema_iterator_consumes_only_current_admitted_window(
    kind, lookback, monkeypatch
):
    close = np.arange(100.0, 320.0)
    high, low = close + 0.25, close - 0.25
    present = np.ones(220, dtype=bool)
    active = present.copy()
    present[85] = False
    active[155] = False
    original = core._rolling_extrema
    consumed = []

    def tracked(h, lo, period):
        entry = [period, int(float(h[0]) - 0.25 - 100), 0]
        consumed.append(entry)
        for item in original(h, lo, period):
            entry[2] += 1
            yield item

    monkeypatch.setattr(core, "_rolling_extrema", tracked)
    actual = _events(kind, high, low, close, present, active, lookback)
    expected = [
        (lookback, start, stop - start - lookback + 1)
        for start, stop in ((0, 85), (86, 155), (156, 220))
        if stop - start >= lookback
    ]
    assert [tuple(e) for e in consumed] == expected
    _exact(actual, _literal(kind, high, low, close, present, active, lookback))
    consumed.clear()
    _events(kind, high, low, close, present, active, 221)
    assert not consumed


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize(
    "case",
    [
        "high_subclass",
        "low_subclass",
        "close_subclass",
        "spec_subclass",
        "lookback_subclass",
        "high_zero",
        "low_negative",
        "high_nan",
        "close_float32",
    ],
)
def test_original_reduction_retained_outside_native_domain(kind, case, monkeypatch):
    close = np.arange(100.0, 180.0)
    high, low = close + 0.25, close - 0.25
    mask = np.ones(len(close), dtype=bool)
    lookback = 17
    if case == "high_subclass":
        high = high.view(_ArraySubclass)
    elif case == "low_subclass":
        low = low.view(_ArraySubclass)
    elif case == "close_subclass":
        close = close.view(_ArraySubclass)
    elif case == "lookback_subclass":
        lookback = _Lookback(17)
    elif case == "high_zero":
        high[-1] = 0.0
    elif case == "low_negative":
        low[-1] = -1.0
    elif case == "high_nan":
        high[-1] = math.nan
    elif case == "close_float32":
        close = close.astype("float32")

    def forbidden(*args):
        raise AssertionError("noncanonical input must use original reduction")

    monkeypatch.setattr(core, "_rolling_extrema", forbidden)
    actual = _events(
        kind, high, low, close, mask, mask, lookback, legacy=case == "spec_subclass"
    )
    _exact(actual, _events(kind, high, low, close, mask, mask, lookback, legacy=True))


def _outcome(fn, mode):
    with warnings.catch_warnings(record=True) as seen, np.errstate(all=mode):
        warnings.simplefilter("always")
        try:
            out = fn()
        except Exception as exc:
            result = ("error", type(exc), str(exc))
        else:
            result = ("value", tuple((a.dtype.str, a.shape, a.tobytes()) for a in out))
    return result, tuple((w.category, str(w.message)) for w in seen)


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize(
    "bad",
    [
        0.0,
        -0.0,
        -1.0,
        math.ulp(0.0),
        math.inf,
        -math.inf,
        math.nan,
        np.finfo(float).max,
        "snan",
    ],
)
def test_nonfinite_and_extreme_original_outcomes(kind, bad):
    close = 100.0 + np.sin(np.arange(80) / 7)
    high, low = close + 0.5, close - 0.5
    active = np.ones(80, dtype=bool)
    for field in range(3):
        h, lo, c = (a.copy() for a in (high, low, close))
        target = (h, lo, c)[field]
        if bad == "snan":
            target.view(np.uint64)[60] = 0x7FF0000000000001
        else:
            target[60] = bad
        for missing in (False, True):
            present = active.copy()
            present[60] = not missing
            for mode in ("raise", "warn", "ignore"):
                assert _outcome(
                    lambda: _events(kind, h, lo, c, present, active, 17), mode
                ) == _outcome(
                    lambda: _events(kind, h, lo, c, present, active, 17, legacy=True),
                    mode,
                )
