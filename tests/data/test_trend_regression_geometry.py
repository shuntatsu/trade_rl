"""Exact causal-window oracle and lazy regression geometry reuse."""

from __future__ import annotations

import math

import numpy as np
import pytest

from trade_rl.data.contracts import FeatureKind, FeatureSpec, NormalizationMode
from trade_rl.data.features import core

_KINDS = (FeatureKind.LINEAR_REGRESSION_SLOPE, FeatureKind.TREND_R2)


def _events(
    kind: FeatureKind,
    close: np.ndarray,
    lookback: int,
    present: np.ndarray,
    active: np.ndarray,
    *,
    normalized: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(close)
    return core.calculate_feature_events(
        FeatureSpec(
            kind.value,
            kind,
            lookback=lookback,
            normalization=(
                NormalizationMode.ROLLING_ZSCORE
                if normalized
                else NormalizationMode.NONE
            ),
            normalization_window=7,
            min_periods=2,
        ),
        open_price=close,
        high=close,
        low=close,
        close=close,
        volume=np.ones(n),
        funding_rate=np.zeros(n),
        funding_available=np.zeros(n, dtype=bool),
        row_present=present,
        active=active,
    )


def _reference(
    kind: FeatureKind,
    close: np.ndarray,
    lookback: int,
    present: np.ndarray,
    active: np.ndarray,
    *,
    normalized: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rebuild each full dependency window independently, with no shared state."""
    n = len(close)
    values = np.zeros(n, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    starts = np.full(n, -1, dtype=np.int64)
    for t in range(lookback - 1, n):
        start = t - lookback + 1
        if not all(bool(present[i]) and bool(active[i]) for i in range(start, t + 1)):
            continue
        sample = [math.log(float(close[i])) for i in range(start, t + 1)]
        x_mean = math.fsum(float(i) for i in range(lookback)) / lookback
        y_mean = math.fsum(sample) / lookback
        x = [float(i) - x_mean for i in range(lookback)]
        y = [v - y_mean for v in sample]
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
            # Preserve separately rounded fitted multiplication, addition and
            # NumPy square of the residual (not a power or an FMA).
            residual = math.fsum(
                float(np.square(np.float64(v - (y_mean + slope * u))))
                for v, u in zip(sample, x, strict=True)
            )
            value = (
                0.0 if total <= 1e-12 else min(1.0, max(0.0, 1.0 - residual / total))
            )
        values[t] = value
        valid[t] = True
        starts[t] = start
    if not normalized:
        return values, valid, starts
    out = np.zeros_like(values)
    available = np.zeros_like(valid)
    source = np.full_like(starts, -1)
    for t in range(n):
        if not valid[t]:
            continue
        selected = [i for i in range(max(0, t - 6), t + 1) if valid[i]]
        if len(selected) < 2:
            continue
        sample = [float(values[i]) for i in selected]
        center = math.fsum(sample) / len(sample)
        std = math.sqrt(math.fsum((v - center) ** 2 for v in sample) / len(sample))
        out[t] = 0.0 if std <= 1e-12 else (values[t] - center) / std
        available[t] = True
        source[t] = min(int(starts[i]) for i in selected)
    return out, available, source


def _exact(actual: tuple[np.ndarray, ...], expected: tuple[np.ndarray, ...]) -> None:
    for a, b in zip(actual, expected, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("lookback", [1, 2, 3, 24, 96, 257, 5000])
@pytest.mark.parametrize("normalized", [False, True])
def test_trend_geometry_matches_independent_window_oracle(
    kind: FeatureKind, lookback: int, normalized: bool
) -> None:
    n = 322
    x = np.arange(n, dtype=np.float64)
    close = (100.0 * np.exp(0.001 * x + 0.01 * np.sin(x / 5.0)))[::-1]
    present = np.ones(n, dtype=bool)
    active = np.ones(n, dtype=bool)
    present[9] = False
    active[15] = False
    # Also retain a 306-row contiguous segment, sufficient for lookback 257.
    full = _events(kind, close, lookback, present, active, normalized=normalized)
    expected = _reference(kind, close, lookback, present, active, normalized=normalized)
    _exact(full, expected)
    for cut in (0, 1, 16, 100, 280):
        prefix = _events(
            kind,
            close[:cut],
            lookback,
            present[:cut],
            active[:cut],
            normalized=normalized,
        )
        _exact(prefix, tuple(v[:cut] for v in full))
    if lookback <= n - 16:
        assert full[1].any()
    else:
        assert not full[1].any()


@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("dtype", ["float32", "float64", ">f8"])
@pytest.mark.parametrize("case", ["flat", "near_flat", "nonlinear", "extreme"])
def test_trend_geometry_preserves_precision_and_layout(
    kind: FeatureKind, dtype: str, case: str
) -> None:
    x = np.arange(43, dtype=np.float64)
    if case == "flat":
        close = np.full_like(x, 0.5)
    elif case == "near_flat":
        close = np.exp(1e-7 * x)
    elif case == "nonlinear":
        close = np.exp(0.3 * np.sin(x / 2.0))
    else:
        # Finite and positive even in float32; broad log dynamic range.
        close = np.exp(80.0 * np.sin(x))
    close = close.astype(dtype)[::-2]
    present = np.ones(len(close), dtype=bool)
    active = present.copy()
    close.setflags(write=False)
    original = close.tobytes()
    _exact(
        _events(kind, close, 7, present, active),
        _reference(kind, close, 7, present, active),
    )
    assert close.tobytes() == original


@pytest.mark.parametrize("kind", _KINDS)
def test_geometry_is_lazy_and_reused_only_within_one_call(
    kind: FeatureKind, monkeypatch: pytest.MonkeyPatch
) -> None:
    close = np.linspace(2.0, 11.0, 32)
    present = np.ones(len(close), dtype=bool)
    present[16] = False
    active = np.ones_like(present)
    original = np.arange
    calls: list[int] = []

    def count(*args: object, **kwargs: object) -> np.ndarray:
        calls.append(int(args[0]))
        return original(*args, **kwargs)

    monkeypatch.setattr(core.np, "arange", count)
    no_window = _events(kind, close, 5000, present, active)
    assert not no_window[1].any() and calls == []
    first = _events(kind, close, 4, present, active)
    assert int(first[1].sum()) > 1 and calls == [4]
    second = _events(kind, close * 2.0, 7, present, active)
    assert int(second[1].sum()) > 1 and calls == [4, 7]
    third = _events(kind, close, 4, present, active)
    _exact(first, third)
    assert calls == [4, 7, 4]


@pytest.mark.parametrize("kind", _KINDS)
def test_geometry_does_not_admit_invalid_or_unusable_windows(
    kind: FeatureKind, monkeypatch: pytest.MonkeyPatch
) -> None:
    close = np.ones(10)
    close[0] = -1.0
    present = np.ones(10, dtype=bool)
    active = present.copy()
    original = np.arange
    calls: list[int] = []

    def count(*args: object, **kwargs: object) -> np.ndarray:
        calls.append(int(args[0]))
        return original(*args, **kwargs)

    monkeypatch.setattr(core.np, "arange", count)
    with pytest.raises(ValueError, match="only positive values"):
        _events(kind, close, 3, present, active)
    assert calls == []  # Keep input validation before geometry construction.
    present[0] = False
    actual = _events(kind, close, 3, present, active)
    _exact(actual, _reference(kind, close, 3, present, active))
    assert calls == [3]
