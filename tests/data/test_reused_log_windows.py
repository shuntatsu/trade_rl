"""Exact current-window logarithms and bounded, invocation-local reuse."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from trade_rl.data.contracts import FeatureKind, FeatureSpec, NormalizationMode
from trade_rl.data.features import core

_KINDS = (
    FeatureKind.LINEAR_REGRESSION_SLOPE,
    FeatureKind.TREND_R2,
    FeatureKind.REALIZED_VOLATILITY,
    FeatureKind.DOWNSIDE_VOLATILITY,
    FeatureKind.UPSIDE_VOLATILITY,
    FeatureKind.VOLATILITY_OF_VOLATILITY,
)
_TREND = (FeatureKind.LINEAR_REGRESSION_SLOPE, FeatureKind.TREND_R2)


class _OriginalSpec(FeatureSpec):
    """A subclass retains ordinary per-window conversion and validation."""


def _events(
    kind: FeatureKind,
    close: np.ndarray,
    lookback: int,
    present: np.ndarray,
    active: np.ndarray,
    *,
    normalized: bool = False,
    original: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    spec_class = _OriginalSpec if original else FeatureSpec
    return core.calculate_feature_events(
        spec_class(
            kind.value,
            kind,
            lookback=lookback,
            normalization=(
                NormalizationMode.ROLLING_ZSCORE
                if normalized
                else NormalizationMode.NONE
            ),
            normalization_window=11,
            min_periods=2,
        ),
        open_price=close,
        high=close,
        low=close,
        close=close,
        volume=np.ones(len(close)),
        funding_rate=np.zeros(len(close)),
        funding_available=np.zeros(len(close), dtype=bool),
        row_present=present,
        active=active,
    )


def _exact(a: tuple[np.ndarray, ...], b: tuple[np.ndarray, ...]) -> None:
    for left, right in zip(a, b, strict=True):
        assert left.shape == right.shape and left.dtype == right.dtype
        assert left.tobytes() == right.tobytes()


def _literal(
    kind: FeatureKind,
    close: np.ndarray,
    lookback: int,
    present: np.ndarray,
    active: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent scalar-log and fixed-order naive-window oracle."""
    values = np.zeros(len(close), dtype=np.float64)
    valid = np.zeros(len(close), dtype=bool)
    starts = np.full(len(close), -1, dtype=np.int64)
    for row in range(len(close)):
        start = row - lookback + (1 if kind in _TREND else 0)
        if start < 0 or not all(
            bool(present[i]) and bool(active[i]) for i in range(start, row + 1)
        ):
            continue
        logged = [math.log(float(close[i])) for i in range(start, row + 1)]
        if kind in _TREND:
            size = len(logged)
            x_mean = math.fsum(float(i) for i in range(size)) / size
            y_mean = math.fsum(logged) / size
            x = [i - x_mean for i in range(size)]
            y = [v - y_mean for v in logged]
            den = math.fsum(v * v for v in x)
            slope = (
                0.0
                if den <= 1e-12
                else math.fsum(a * b for a, b in zip(x, y, strict=True)) / den
            )
            if kind is FeatureKind.LINEAR_REGRESSION_SLOPE:
                value = slope
            else:
                total = math.fsum(v * v for v in y)
                residual = math.fsum(
                    float(np.square(np.float64(v - (y_mean + slope * u))))
                    for v, u in zip(logged, x, strict=True)
                )
                value = (
                    0.0
                    if total <= 1e-12
                    else min(1.0, max(0.0, 1.0 - residual / total))
                )
        else:
            returns = [b - a for a, b in zip(logged[:-1], logged[1:], strict=True)]
            if kind is FeatureKind.DOWNSIDE_VOLATILITY:
                returns = [x for x in returns if x < 0.0]
            elif kind is FeatureKind.UPSIDE_VOLATILITY:
                returns = [x for x in returns if x > 0.0]
            if kind is FeatureKind.VOLATILITY_OF_VOLATILITY:
                absolute = [abs(x) for x in returns]
                center = math.fsum(absolute) / len(absolute)
                value = math.sqrt(
                    math.fsum((x - center) ** 2 for x in absolute) / len(absolute)
                )
            else:
                value = (
                    0.0
                    if not returns
                    else math.sqrt(
                        math.fsum(float(np.square(np.float64(x))) for x in returns)
                        / len(returns)
                    )
                )
        values[row] = value
        valid[row] = True
        starts[row] = start
    return values, valid, starts


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("lookback", [1, 2, 24, 96, 5000])
@pytest.mark.parametrize("dtype", ["float64", "float32", ">f8"])
def test_log_window_naive_prefix_and_original_path(
    kind: FeatureKind, lookback: int, dtype: str
) -> None:
    phase = np.arange(322, dtype=np.float64)
    close = (100.0 * np.exp(0.001 * phase + 0.02 * np.sin(phase / 7.0))).astype(dtype)[
        ::-1
    ]
    present = np.ones(len(close), dtype=bool)
    active = present.copy()
    present[[0, 10, 150]] = False
    active[[19, 20]] = False
    close.setflags(write=False)
    before = close.tobytes()
    for normalized in (False, True):
        actual = _events(kind, close, lookback, present, active, normalized=normalized)
        expected = _events(
            kind, close, lookback, present, active, normalized=normalized, original=True
        )
        _exact(actual, expected)
        if not normalized:
            _exact(actual, _literal(kind, close, lookback, present, active))
        for cut in (0, 1, 20, 151, 300):
            prefix = _events(
                kind,
                close[:cut],
                lookback,
                present[:cut],
                active[:cut],
                normalized=normalized,
            )
            _exact(prefix, tuple(x[:cut] for x in actual))
    assert close.tobytes() == before


@pytest.mark.parametrize("kind", _KINDS)
def test_extreme_positive_logs_and_flat_windows(kind: FeatureKind) -> None:
    tiny = math.ulp(0.0)
    close = np.array(
        [tiny, 1.0, np.finfo(np.float64).max, 0.5, 0.5, 1.0, 1.0, 1.0, tiny, 2.0]
    )
    mask = np.ones(len(close), dtype=bool)
    with np.errstate(all="raise"):
        _exact(
            _events(kind, close, 3, mask, mask), _literal(kind, close, 3, mask, mask)
        )


def _outcome(fn, mode):
    with warnings.catch_warnings(record=True) as seen, np.errstate(all=mode):
        warnings.simplefilter("always")
        try:
            arrays = fn()
        except Exception as exc:
            result = ("exception", type(exc), str(exc))
        else:
            result = (
                "values",
                tuple((a.shape, a.dtype.str, a.tobytes()) for a in arrays),
            )
    return result, tuple((w.category, str(w.message)) for w in seen)


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, math.nan])
def test_new_invalid_row_retains_original_exception(
    kind: FeatureKind, bad: float
) -> None:
    close = np.linspace(1.0, 2.0, 12)
    close[7] = bad
    present = np.ones(len(close), dtype=bool)
    active = present.copy()
    for mode in ("raise", "warn", "ignore"):
        for unavailable in (False, True):
            present[7] = not unavailable
            a = _outcome(lambda: _events(kind, close, 3, present, active), mode)
            b = _outcome(
                lambda: _events(kind, close, 3, present, active, original=True), mode
            )
            assert a == b


@pytest.mark.parametrize("kind", _KINDS)
def test_log_reuse_reads_each_used_close_once_and_resets_after_gaps(
    monkeypatch: pytest.MonkeyPatch, kind: FeatureKind
) -> None:
    close = np.arange(1.0, 13.0)
    present = np.ones(len(close), dtype=bool)
    active = present.copy()
    present[5] = False
    active[10] = False
    original = math.log
    seen = []

    def counted(x):
        seen.append(float(x))
        return original(x)

    monkeypatch.setattr(math, "log", counted)
    # Independent window roster: trend windows span lookback rows,
    # volatility windows span lookback + 1 rows. The baseline must log
    # every element of every admitted window, including overlaps.
    window = 3 if kind in _TREND else 4
    windows = [
        list(range(start, start + window))
        for start in range(len(close) - window + 1)
        if all(present[i] and active[i] for i in range(start, start + window))
    ]
    full_calls = [float(close[i]) for indices in windows for i in indices]
    reused_calls = [
        float(close[i]) for i in sorted({i for row in windows for i in row})
    ]
    assert len(full_calls) > len(reused_calls) == 9

    out = _events(kind, close, 3, present, active)
    assert out[1].any()
    assert seen == reused_calls

    seen.clear()
    _events(kind, close, 99, present, active)
    assert seen == []

    seen.clear()
    _exact(out, _events(kind, close, 3, present, active))
    assert seen == reused_calls

    # Prove the subclass control really executes the original path,
    # rather than silently becoming a self-comparison of two fast paths.
    seen.clear()
    _exact(out, _events(kind, close, 3, present, active, original=True))
    assert seen == full_calls

    seen.clear()
    _exact(out, _events(kind, close.astype("float32"), 3, present, active))
    assert seen == full_calls


@pytest.mark.parametrize("kind", _KINDS)
def test_large_actual_window_reuse(kind: FeatureKind) -> None:
    phase = np.arange(4105, dtype=np.float64)
    close = 100.0 + phase / 1000 + np.sin(phase / 7)
    mask = np.ones(len(close), dtype=bool)
    _exact(
        _events(kind, close, 4097, mask, mask),
        _literal(kind, close, 4097, mask, mask),
    )


def test_non_native_array_subclass_keeps_full_window_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CloseArray(np.ndarray):
        pass

    close = np.arange(1.0, 13.0).view(CloseArray)
    mask = np.ones(len(close), dtype=bool)
    original = math.log
    calls = 0

    def counted(x):
        nonlocal calls
        calls += 1
        return original(x)

    monkeypatch.setattr(math, "log", counted)
    actual = _events(FeatureKind.TREND_R2, close, 3, mask, mask)
    assert calls == 30
    expected = _events(FeatureKind.TREND_R2, np.asarray(close), 3, mask, mask)
    _exact(actual, expected)
    assert calls == 42


@pytest.mark.parametrize("kind", _KINDS)
def test_signaling_nan_keeps_exception_and_warning_order(kind: FeatureKind) -> None:
    close = np.linspace(1.0, 2.0, 12)
    close.view(np.uint64)[7] = 0x7FF0000000000001
    present = np.ones(len(close), dtype=bool)
    active = present.copy()
    for mode in ("raise", "warn", "ignore"):
        for unavailable in (False, True):
            present[7] = not unavailable
            actual = _outcome(lambda: _events(kind, close, 3, present, active), mode)
            expected = _outcome(
                lambda: _events(kind, close, 3, present, active, original=True), mode
            )
            assert actual == expected
