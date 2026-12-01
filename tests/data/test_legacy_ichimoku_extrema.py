"""Legacy (implicit-profile) Ichimoku extrema: exact causal windows."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from trade_rl.data.contracts import FeatureKind, FeatureSpec, NormalizationMode
from trade_rl.data.features import core

_KINDS = (
    FeatureKind.ICHIMOKU_TENKAN_DISTANCE,
    FeatureKind.ICHIMOKU_KIJUN_DISTANCE,
    FeatureKind.ICHIMOKU_CLOUD_POSITION,
    FeatureKind.ICHIMOKU_CLOUD_THICKNESS,
    FeatureKind.ICHIMOKU_CLOUD_EDGE_DISTANCE,
    FeatureKind.ICHIMOKU_CLOUD_TWIST,
)


class _OriginalSpec(FeatureSpec):
    pass


class _ArraySubclass(np.ndarray):
    pass


def _events(
    kind, high, low, close, present, active, *, normalized=False, original=False
):
    cls = _OriginalSpec if original else FeatureSpec
    n = len(close)
    return core.calculate_feature_events(
        cls(
            kind.value,
            kind,
            lookback=52 if kind in _KINDS[4:] else 1,
            normalization=NormalizationMode.ROLLING_ZSCORE
            if normalized
            else NormalizationMode.NONE,
            normalization_window=7,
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


def _literal(kind, high, low, close, present, active):
    n = len(close)
    values = np.zeros(n, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    starts = np.full(n, -1, dtype=np.int64)
    required = 9 if kind is _KINDS[0] else 26 if kind is _KINDS[1] else 52

    def midpoint(i, period):
        return 0.5 * (
            max(float(x) for x in high[i - period + 1 : i + 1])
            + min(float(x) for x in low[i - period + 1 : i + 1])
        )

    for i in range(required - 1, n):
        start = i - required + 1
        if not all(present[start : i + 1] & active[start : i + 1]):
            continue
        c = close[i]
        a = midpoint(i, 9)
        if kind is _KINDS[0]:
            v = (c - a) / c
        else:
            b = midpoint(i, 26)
            if kind is _KINDS[1]:
                v = (c - b) / c
            else:
                a = 0.5 * (a + b)
                b = midpoint(i, 52)
                if kind is _KINDS[2]:
                    v = (c - 0.5 * (a + b)) / c
                elif kind is _KINDS[3]:
                    v = abs(a - b) / c
                elif kind is _KINDS[4]:
                    top, bottom = max(a, b), min(a, b)
                    v = (
                        (float(c) - top) / float(c)
                        if c > top
                        else (float(c) - bottom) / float(c)
                        if c < bottom
                        else 0.0
                    )
                else:
                    v = (a - b) / float(c)
        values[i] = v
        valid[i] = True
        starts[i] = start
    return values, valid, starts


def _exact(a, b):
    for x, y in zip(a, b, strict=True):
        assert x.shape == y.shape and x.dtype == y.dtype
        assert x.tobytes() == y.tobytes()


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("case", ["ordinary", "ties", "strided", "float32", "endian"])
def test_exact_legacy_windows_and_prefix(kind, case):
    n = 240
    t = np.arange(n, dtype=np.float64)
    close = 100 + np.sin(t / 7)
    high = close + 0.5
    low = close - 0.5
    if case == "ties":
        high.fill(102.0)
        low.fill(98.0)
    elif case == "strided":
        high, low, close = (np.repeat(x, 2)[::-2] for x in (high, low, close))
    elif case in ("float32", "endian"):
        high, low, close = (
            x.astype("float32" if case == "float32" else ">f8")
            for x in (high, low, close)
        )
    present = np.ones(n, dtype=bool)
    active = present.copy()
    present[8:10] = False
    active[119] = False
    for x in (high, low, close):
        x.setflags(write=False)
    before = [x.tobytes() for x in (high, low, close)]
    for normalized in (False, True):
        actual = _events(kind, high, low, close, present, active, normalized=normalized)
        _exact(
            actual,
            _events(
                kind,
                high,
                low,
                close,
                present,
                active,
                normalized=normalized,
                original=True,
            ),
        )
        if not normalized:
            _exact(actual, _literal(kind, high, low, close, present, active))
        for cut in (0, 9, 26, 52, 119, 175, 239):
            prefix = _events(
                kind,
                high[:cut],
                low[:cut],
                close[:cut],
                present[:cut],
                active[:cut],
                normalized=normalized,
            )
            _exact(prefix, tuple(v[:cut] for v in actual))
    assert before == [x.tobytes() for x in (high, low, close)]


@pytest.mark.parametrize("kind", _KINDS)
def test_extrema_iterators_reset_and_only_consume_admitted_rows(kind, monkeypatch):
    n = 220
    close = np.arange(100.0, 100.0 + n)
    high, low = close + 0.25, close - 0.25
    present = np.ones(n, dtype=bool)
    active = present.copy()
    present[85] = False
    active[155] = False
    periods = (
        (9,) if kind is _KINDS[0] else (9, 26) if kind is _KINDS[1] else (9, 26, 52)
    )
    required = periods[-1]
    starts = (0, 86, 156)
    stops = (85, 155, 220)
    expected = [
        (period, start + required - period, stop - start - required + 1)
        for start, stop in zip(starts, stops, strict=True)
        if stop - start >= required
        for period in periods
    ]
    original = core._rolling_extrema
    consumed = []

    def tracked(h, lo, period):
        entry = [period, int(float(h[0]) - 0.25 - 100), 0]
        consumed.append(entry)
        for item in original(h, lo, period):
            entry[2] += 1
            yield item

    monkeypatch.setattr(core, "_rolling_extrema", tracked)
    actual = _events(kind, high, low, close, present, active)
    assert [tuple(x) for x in consumed] == expected
    _exact(actual, _literal(kind, high, low, close, present, active))
    consumed.clear()
    _events(
        kind,
        high[: required - 1],
        low[: required - 1],
        close[: required - 1],
        present[: required - 1],
        active[: required - 1],
    )
    assert not consumed


@pytest.mark.parametrize(
    "case",
    [
        "high_subclass",
        "low_subclass",
        "close_subclass",
        "spec_subclass",
        "high_zero",
        "low_negative",
        "high_nan",
        "close_float32",
    ],
)
def test_noncanonical_input_retains_window_reductions(case, monkeypatch):
    close = np.arange(100.0, 180.0)
    high, low = close + 0.25, close - 0.25
    mask = np.ones(len(close), dtype=bool)
    if case == "high_subclass":
        high = high.view(_ArraySubclass)
    elif case == "low_subclass":
        low = low.view(_ArraySubclass)
    elif case == "close_subclass":
        close = close.view(_ArraySubclass)
    elif case == "high_zero":
        high[-1] = 0.0
    elif case == "low_negative":
        low[-1] = -1.0
    elif case == "high_nan":
        high[-1] = math.nan
    elif case == "close_float32":
        close = close.astype("float32")

    def forbidden(*args):
        raise AssertionError("fallback must not use an extrema iterator")

    monkeypatch.setattr(core, "_rolling_extrema", forbidden)
    actual = _events(
        _KINDS[0], high, low, close, mask, mask, original=case == "spec_subclass"
    )
    _exact(actual, _events(_KINDS[0], high, low, close, mask, mask, original=True))


def _outcome(fn, mode):
    with warnings.catch_warnings(record=True) as seen, np.errstate(all=mode):
        warnings.simplefilter("always")
        try:
            out = fn()
        except Exception as exc:
            result = ("error", type(exc), str(exc))
        else:
            result = ("values", tuple((a.dtype.str, a.shape, a.tobytes()) for a in out))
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
def test_original_exception_warning_and_extreme_midpoint_order(kind, bad):
    close = 100.0 + np.sin(np.arange(75) / 7)
    high, low = close + 0.5, close - 0.5
    active = np.ones(75, dtype=bool)
    for field in range(3):
        h, lo, c = high.copy(), low.copy(), close.copy()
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
                    lambda: _events(kind, h, lo, c, present, active), mode
                ) == _outcome(
                    lambda: _events(kind, h, lo, c, present, active, original=True),
                    mode,
                )
