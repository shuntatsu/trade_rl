"""Causal technical-indicator feature calculations shared by all clocks."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np

from trade_rl.data.contracts import (
    ICHIMOKU_LEGACY_CHIKOU_LAG,
    FeatureKind,
    FeatureSpec,
    MACDPeriods,
    NormalizationMode,
)
from trade_rl.data.features.indicators._ichimoku_windows import (
    _chikou_value,
    _cloud_value,
    _configured_ichimoku_events,
    _rolling_extrema,
)
from trade_rl.data.features.numerics import (
    _correlation_from_variances,
    _mean_and_std,
    portable_dot,
    portable_log,
    portable_mean,
    portable_std,
    portable_sum,
    portable_variance,
)

_EPSILON = 1e-12
_MACD_FAST = 12
_MACD_SLOW = 26
_MACD_SIGNAL = 9
_STOCHASTIC_SMOOTH = 3
_ICHIMOKU_TENKAN = 9
_ICHIMOKU_KIJUN = 26
_ICHIMOKU_SENKOU_B = 52


def _contiguous_segments(mask: np.ndarray) -> tuple[tuple[int, int], ...]:
    padded = np.concatenate((np.array([False]), mask, np.array([False])))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return tuple(
        (int(edges[index]), int(edges[index + 1])) for index in range(0, len(edges), 2)
    )


def _window_is_valid(
    mask: np.ndarray, start: int, stop: int, *, usable_start: int
) -> bool:
    # The caller is on a usable row and tracks the start of its contiguous
    # usable run. Non-native slice indices retain the original slice semantics.
    if type(start) is int:
        return start >= usable_start
    return start >= 0 and bool(np.all(mask[start:stop]))


def _ema(values: np.ndarray, start: int, stop: int, period: int) -> np.ndarray:
    result = np.zeros_like(values, dtype=np.float64)
    alpha = 2.0 / (period + 1.0)
    result[start] = values[start]
    for index in range(start + 1, stop):
        result[index] = alpha * values[index] + (1.0 - alpha) * result[index - 1]
    return result


def _window_zscore(values: np.ndarray, index: int, sample: np.ndarray) -> float:
    # Only native stable arrays can reuse the mean before reading the current
    # scalar. Preserve the original read/conversion order for custom inputs.
    if (
        type(values) is np.ndarray
        and values.dtype == np.dtype(np.float64)
        and type(sample) is np.ndarray
        and sample.dtype == np.dtype(np.float64)
    ):
        mean, std = _mean_and_std(sample, mean_first=False)
        return 0.0 if std <= _EPSILON else (values[index] - mean) / std
    std = float(portable_std(sample))
    return (
        0.0 if std <= _EPSILON else (values[index] - float(portable_mean(sample))) / std
    )


def _window_mean_std(sample: np.ndarray) -> tuple[float, float]:
    if type(sample) is np.ndarray and sample.dtype == np.dtype(np.float64):
        return _mean_and_std(sample, mean_first=True)
    return float(portable_mean(sample)), float(portable_std(sample))


def _rolling_normalize(
    values: np.ndarray,
    valid: np.ndarray,
    source_start: np.ndarray,
    *,
    window: int,
    min_periods: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    normalized = np.zeros_like(values, dtype=np.float64)
    normalized_valid = np.zeros_like(valid, dtype=np.bool_)
    normalized_start = np.full_like(source_start, -1)
    for index in range(len(values)):
        if not valid[index]:
            continue
        start = max(0, index - window + 1)
        sample_mask = valid[start : index + 1]
        sample = values[start : index + 1][sample_mask]
        if sample.size < min_periods:
            continue
        normalized[index] = _window_zscore(values, index, sample)
        normalized_valid[index] = True
        normalized_start[index] = int(
            np.min(source_start[start : index + 1][sample_mask])
        )
    return normalized, normalized_valid, normalized_start


def _true_range(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    start: int,
    stop: int,
) -> np.ndarray:
    result = np.zeros_like(close, dtype=np.float64)
    result[start] = high[start] - low[start]
    if (
        type(start) is int
        and type(stop) is int
        and type(close) is np.ndarray
        and 0 <= start < stop <= len(close)
        and 8 <= stop - start <= 65_536
        and all(
            type(a) is np.ndarray
            and a.ndim == 1
            and a.shape == close.shape
            and _native_ratio_prices_safe(a[start:stop])
            for a in (high, low, close)
        )
    ):
        # Positive native operands in the admitted envelope have finite
        # normal differences (or exact zero), so operation reordering
        # cannot change floating-point warning or exception priority.
        span = high[start + 1 : stop] - low[start + 1 : stop]
        upper = np.abs(high[start + 1 : stop] - close[start : stop - 1])
        lower = np.abs(low[start + 1 : stop] - close[start : stop - 1])
        # Python max selects the first equal element. Preserve it exactly.
        span = np.where(upper > span, upper, span)
        result[start + 1 : stop] = np.where(lower > span, lower, span)
        return result
    for index in range(start + 1, stop):
        result[index] = max(
            high[index] - low[index],
            abs(high[index] - close[index - 1]),
            abs(low[index] - close[index - 1]),
        )
    return result


def _wilder_average(
    values: np.ndarray, start: int, stop: int, period: int
) -> np.ndarray:
    result = np.zeros_like(values, dtype=np.float64)
    first = start + period - 1
    if first >= stop:
        return result
    result[first] = float(portable_mean(values[start : first + 1]))
    if (
        type(start) is int
        and type(stop) is int
        and type(period) is int
        and type(values) is np.ndarray
        and values.ndim == 1
        and values.dtype == np.dtype(np.float64)
        and 0 <= start <= first < stop <= len(values)
        and 1 <= period <= 65_536
        and 8 <= stop - first - 1 <= 65_536
    ):
        for begin in range(first + 1, stop, 256):
            end = min(begin + 256, stop)
            previous = float(result[begin - 1])
            sample = values[begin:end]
            if (
                (previous == 0.0 or 1e-100 <= previous <= 1e100)
                and np.isfinite(sample).all()
                and np.all((sample == 0.0) | ((sample >= 1e-100) & (sample <= 1e100)))
            ):
                # Nonnegative operands prevent cancellation. For period >= 2,
                # even allowing a factor-four loss per rounded update, a
                # positive mean stays above 1e-106 * 4**-256 (> 1e-261)
                # within this block. A new positive input starts above 1e-106;
                # period 1 simply replaces the previous value. Conversely,
                # a factor-two growth bound per step keeps the product and
                # sum below 1e183. No exceptional arithmetic is skipped.
                # Keep each multiply, add, and divide in its original order,
                # using native binary64 scalars; never combine the recurrence.
                output: list[float] = []
                for value in sample.tolist():
                    previous = ((period - 1) * previous + value) / period
                    output.append(previous)
                result[begin:end] = output
            else:
                for index in range(begin, end):
                    result[index] = (
                        (period - 1) * result[index - 1] + values[index]
                    ) / period
        return result
    for index in range(first + 1, stop):
        result[index] = ((period - 1) * result[index - 1] + values[index]) / period
    return result


def _rsi(
    close: np.ndarray,
    usable: np.ndarray,
    period: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.zeros_like(close, dtype=np.float64)
    valid = np.zeros_like(usable, dtype=np.bool_)
    source_start = np.full(len(close), -1, dtype=np.int64)
    for start, stop in _contiguous_segments(usable):
        if stop - start <= period:
            continue
        # Scratch belongs only to this contiguous segment. Allocating the
        # entire history per segment makes fragmented histories quadratic.
        changes = np.asarray(np.diff(close[start:stop]), dtype=np.float64)
        gains = np.maximum(changes, 0.0)
        losses = np.maximum(-changes, 0.0)
        first = start + period
        avg_gain = float(portable_mean(gains[:period]))
        avg_loss = float(portable_mean(losses[:period]))
        for index in range(first, stop):
            if index > first:
                offset = index - start - 1
                avg_gain = ((period - 1) * avg_gain + gains[offset]) / period
                avg_loss = ((period - 1) * avg_loss + losses[offset]) / period
            if avg_loss <= _EPSILON:
                rsi = 100.0 if avg_gain > _EPSILON else 50.0
            else:
                relative_strength = avg_gain / avg_loss
                rsi = 100.0 - 100.0 / (1.0 + relative_strength)
            values[index] = (rsi - 50.0) / 50.0
            valid[index] = True
            source_start[index] = start
    return values, valid, source_start


def _macd(
    close: np.ndarray,
    usable: np.ndarray,
    kind: FeatureKind,
    periods: MACDPeriods | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.zeros_like(close, dtype=np.float64)
    valid = np.zeros_like(usable, dtype=np.bool_)
    source_start = np.full(len(close), -1, dtype=np.int64)
    fast_period, slow_period, signal_period = (
        (_MACD_FAST, _MACD_SLOW, _MACD_SIGNAL)
        if periods is None
        else (periods.fast_period, periods.slow_period, periods.signal_period)
    )
    line_only = kind is FeatureKind.MACD_LINE
    required = slow_period if line_only else slow_period + signal_period - 1
    for start, stop in _contiguous_segments(usable):
        size = stop - start
        if size < required:
            continue
        # Segment-sized scratch avoids quadratic allocation on fragmented
        # histories. Recurrence and seeds are the original MACD arithmetic.
        segment = close[start:stop]
        if periods is not None and (
            not np.isfinite(segment).all() or np.any(segment <= 0.0)
        ):
            raise ValueError("MACD requires positive finite closes")
        fast = _ema(segment, 0, size, fast_period)
        slow = _ema(segment, 0, size, slow_period)
        line = fast - slow
        if line_only:
            selected = line
        else:
            signal = _ema(line, slow_period - 1, size, signal_period)
            selected = signal if kind is FeatureKind.MACD_SIGNAL else line - signal
        for offset in range(required - 1, size):
            value = selected[offset] / segment[offset]
            if periods is not None and not math.isfinite(value):
                raise ValueError("MACD feature must be finite")
            index = start + offset
            values[index] = value
            valid[index] = True
            source_start[index] = start
    return values, valid, source_start


def _stochastic_d(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    usable: np.ndarray,
    lookback: int,
    smoothing: int,
    *,
    linear_extrema: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.zeros_like(close, dtype=np.float64)
    valid = np.zeros_like(usable, dtype=np.bool_)
    starts = np.full(len(close), -1, dtype=np.int64)
    required = lookback + smoothing - 1
    for start, stop in _contiguous_segments(usable):
        size = stop - start
        if size < required:
            continue
        # Compute each trailing K once, then keep the same portable fsum
        # mean for every D window. No repeated K computation per D event.
        ks = np.empty(size - lookback + 1, dtype=np.float64)
        segment_high, segment_low = high[start:stop], low[start:stop]
        # Only ordinary finite positive price arrays use the shared monotonic
        # window. Keep the legacy reduction for implicit profiles and inputs
        # outside that domain (including signed zero and nonfinite values).
        if (
            linear_extrema
            and type(high) is np.ndarray
            and type(low) is np.ndarray
            and high.dtype in (np.dtype("float32"), np.dtype("float64"))
            and low.dtype in (np.dtype("float32"), np.dtype("float64"))
            and np.isfinite(segment_high).all()
            and np.isfinite(segment_low).all()
            and np.all(segment_high > 0.0)
            and np.all(segment_low > 0.0)
        ):
            extrema = (
                (start + index, highest, lowest)
                for index, highest, lowest in _rolling_extrema(
                    segment_high, segment_low, lookback
                )
            )
        else:
            extrema = (
                (
                    index,
                    float(np.max(high[index - lookback + 1 : index + 1])),
                    float(np.min(low[index - lookback + 1 : index + 1])),
                )
                for index in range(start + lookback - 1, stop)
            )
        for offset, (index, highest, lowest) in enumerate(extrema):
            spread = highest - lowest
            ratio = 0.5 if spread <= _EPSILON else (close[index] - lowest) / spread
            ks[offset] = 2.0 * ratio - 1.0
        for offset in range(smoothing - 1, len(ks)):
            index = start + lookback - 1 + offset
            values[index] = float(
                portable_mean(ks[offset - smoothing + 1 : offset + 1])
            )
            valid[index] = True
            starts[index] = index - required + 1
    return values, valid, starts


def _atr(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    usable: np.ndarray,
    period: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.zeros_like(close, dtype=np.float64)
    valid = np.zeros_like(usable, dtype=np.bool_)
    source_start = np.full(len(close), -1, dtype=np.int64)
    for start, stop in _contiguous_segments(usable):
        size = stop - start
        # A gap starts a new Wilder seed. Allocate only that segment, not
        # another full history for every gap.
        tr = _true_range(high[start:stop], low[start:stop], close[start:stop], 0, size)
        average = _wilder_average(tr, 0, size, period)
        for offset in range(period - 1, size):
            index = start + offset
            values[index] = average[offset] / close[index]
            valid[index] = True
            source_start[index] = start
    return values, valid, source_start


def _directional_wilder(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the original TR and directional Wilder seeds within one segment."""
    size = len(close)
    tr = _true_range(high, low, close, 0, size)
    plus_dm = np.zeros_like(close, dtype=np.float64)
    minus_dm = np.zeros_like(close, dtype=np.float64)
    if (
        type(period) is int
        and period > 0
        and type(close) is np.ndarray
        and close.ndim == 1
        and close.dtype == np.dtype(np.float64)
        and 8 <= size <= 65_536
        and all(
            type(a) is np.ndarray
            and a.ndim == 1
            and a.shape == close.shape
            and _native_ratio_prices_safe(a)
            for a in (high, low)
        )
    ):
        # Preserve strict directional comparisons, including tied moves.
        # The scalar Wilder seed and recurrence below remain unchanged.
        up = high[1:] - high[:-1]
        down = low[:-1] - low[1:]
        plus_dm[1:] = np.where((up > down) & (up > 0.0), up, 0.0)
        minus_dm[1:] = np.where((down > up) & (down > 0.0), down, 0.0)
    else:
        for offset in range(1, size):
            up = high[offset] - high[offset - 1]
            down = low[offset - 1] - low[offset]
            plus_dm[offset] = up if up > down and up > 0.0 else 0.0
            minus_dm[offset] = down if down > up and down > 0.0 else 0.0
    return (
        _wilder_average(tr, 0, size, period),
        _wilder_average(plus_dm, 0, size, period),
        _wilder_average(minus_dm, 0, size, period),
    )


def _adx(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    usable: np.ndarray,
    period: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.zeros_like(close, dtype=np.float64)
    valid = np.zeros_like(usable, dtype=np.bool_)
    source_start = np.full(len(close), -1, dtype=np.int64)
    for start, stop in _contiguous_segments(usable):
        size = stop - start
        # DI starts at offset period - 1 and the ADX seed averages the first
        # period DX values, so the first ADX row is offset 2 * period - 2 and
        # needs exactly 2 * period - 1 rows. Requiring one more row made this
        # row's availability depend on a later row existing (#1567 fuzz). Both
        # adx and adx_causal_v1 use this seed (owner decision 2026-11-28: no
        # legacy-compatible mode); they differ only in tradable-row resets.
        if size < 2 * period - 1:
            continue
        atr, plus_avg, minus_avg = _directional_wilder(
            high[start:stop], low[start:stop], close[start:stop], period
        )
        dx = np.zeros(size, dtype=np.float64)
        dx_valid = np.zeros(size, dtype=np.bool_)
        di_first = period - 1
        for offset in range(di_first, size):
            if atr[offset] <= _EPSILON:
                continue
            plus_di = 100.0 * plus_avg[offset] / atr[offset]
            minus_di = 100.0 * minus_avg[offset] / atr[offset]
            denominator = plus_di + minus_di
            dx[offset] = (
                0.0
                if denominator <= _EPSILON
                else 100.0 * abs(plus_di - minus_di) / denominator
            )
            dx_valid[offset] = True
        first = di_first + period - 1
        if first >= size or not np.all(dx_valid[di_first : first + 1]):
            continue
        adx = float(portable_mean(dx[di_first : first + 1]))
        index = start + first
        values[index] = adx / 100.0
        valid[index] = True
        source_start[index] = start
        for offset in range(first + 1, size):
            if not dx_valid[offset]:
                break
            adx = ((period - 1) * adx + dx[offset]) / period
            index = start + offset
            values[index] = adx / 100.0
            valid[index] = True
            source_start[index] = start
    return values, valid, source_start


def _directional_indices(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    usable: np.ndarray,
    period: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    plus_values = np.zeros_like(close, dtype=np.float64)
    minus_values = np.zeros_like(close, dtype=np.float64)
    valid = np.zeros_like(usable, dtype=np.bool_)
    source_start = np.full(len(close), -1, dtype=np.int64)
    native = (
        type(period) is int
        and period > 0
        and type(close) is np.ndarray
        and all(
            type(a) is np.ndarray
            and a.dtype == np.dtype(np.float64)
            and a.ndim == 1
            and a.shape == close.shape
            for a in (high, low, close)
        )
        and type(usable) is np.ndarray
        and usable.dtype == np.dtype(np.bool_)
        and usable.shape == close.shape
    )
    for start, stop in _contiguous_segments(usable):
        size = stop - start
        if size < period:
            continue
        atr, plus_avg, minus_avg = _directional_wilder(
            high[start:stop], low[start:stop], close[start:stop], period
        )
        # Keep short/very long segments on the scalar route. Only the
        # independent output ratios are batched; Wilder's recurrence is intact.
        if native and 8 <= size - period + 1 and size <= 65_536:
            atr_tail = atr[period - 1 :]
            plus_tail = plus_avg[period - 1 :]
            minus_tail = minus_avg[period - 1 :]
            if (
                np.isfinite(atr_tail).all()
                and np.all(atr_tail <= 1e100)
                and all(
                    np.isfinite(a).all()
                    and np.all((a == 0.0) | ((a >= 1e-100) & (a <= 1e100)))
                    for a in (plus_tail, minus_tail)
                )
            ):
                # All admitted divisions are normal binary64 or exact zero.
                # No arithmetic is performed for rows the old loop skips.
                # Finite admission also makes > the complement of <= here.
                eligible = atr_tail > _EPSILON
                rows = start + period - 1 + np.flatnonzero(eligible)
                plus_values[rows] = np.clip(
                    plus_tail[eligible] / atr_tail[eligible], 0.0, 1.0
                )
                minus_values[rows] = np.clip(
                    minus_tail[eligible] / atr_tail[eligible], 0.0, 1.0
                )
                valid[rows] = True
                source_start[rows] = start
                continue
        for offset in range(period - 1, size):
            if atr[offset] <= _EPSILON:
                continue
            index = start + offset
            plus_values[index] = float(
                np.clip(plus_avg[offset] / atr[offset], 0.0, 1.0)
            )
            minus_values[index] = float(
                np.clip(minus_avg[offset] / atr[offset], 0.0, 1.0)
            )
            valid[index] = True
            source_start[index] = start
    return plus_values, minus_values, valid, source_start


def _ema_feature(
    close: np.ndarray,
    usable: np.ndarray,
    period: int,
    *,
    slope: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.zeros_like(close, dtype=np.float64)
    valid = np.zeros_like(usable, dtype=np.bool_)
    source_start = np.full(len(close), -1, dtype=np.int64)
    for start, stop in _contiguous_segments(usable):
        size = stop - start
        if size < period:
            continue
        segment = close[start:stop]
        slow = _ema(segment, 0, size, period)
        first = period - 1
        if slope:
            for offset in range(max(first, 1), size):
                index = start + offset
                values[index] = (slow[offset] - slow[offset - 1]) / close[index]
                valid[index] = True
                source_start[index] = start
        else:
            fast_period = max(2, period // 2)
            fast = _ema(segment, 0, size, fast_period)
            for offset in range(first, size):
                index = start + offset
                values[index] = (fast[offset] - slow[offset]) / close[index]
                valid[index] = True
                source_start[index] = start
    return values, valid, source_start


def _atr_change(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    usable: np.ndarray,
    period: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    atr_values, atr_valid, atr_start = _atr(high, low, close, usable, period)
    values = np.zeros_like(close, dtype=np.float64)
    valid = np.zeros_like(usable, dtype=np.bool_)
    source_start = np.full(len(close), -1, dtype=np.int64)
    for index in range(1, len(close)):
        if not atr_valid[index] or not atr_valid[index - 1]:
            continue
        previous = atr_values[index - 1]
        current = atr_values[index]
        values[index] = (
            0.0 if previous <= _EPSILON else math.log(max(current, _EPSILON) / previous)
        )
        valid[index] = True
        source_start[index] = min(int(atr_start[index - 1]), int(atr_start[index]))
    return values, valid, source_start


def _funding_feature(
    funding_rate: np.ndarray,
    funding_available: np.ndarray,
    usable: np.ndarray,
    lookback: int,
    *,
    zscore: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.zeros_like(funding_rate, dtype=np.float64)
    valid = np.zeros_like(usable, dtype=np.bool_)
    source_start = np.full(len(funding_rate), -1, dtype=np.int64)
    history: list[int] = []
    for index in range(len(funding_rate)):
        if not usable[index]:
            history.clear()
            continue
        if not funding_available[index]:
            continue
        history.append(index)
        sample_indices = history[-lookback:]
        if zscore:
            if len(sample_indices) < min(4, lookback):
                continue
            sample = funding_rate[sample_indices]
            values[index] = _window_zscore(funding_rate, index, sample)
            source_start[index] = sample_indices[0]
        else:
            if len(history) < 2:
                continue
            previous = history[-2]
            values[index] = (funding_rate[index] - funding_rate[previous]) * 10_000.0
            source_start[index] = previous
        valid[index] = True
    return values, valid, source_start


def _ichimoku_line(high: np.ndarray, low: np.ndarray, start: int, stop: int) -> float:
    return 0.5 * (float(np.max(high[start:stop])) + float(np.min(low[start:stop])))


def _obv_flow_required(
    kind: FeatureKind, close: np.ndarray, volume: np.ndarray
) -> bool:
    """Retain the legacy pass unless unused and arithmetically safe.

    Two finite nonnegative binary64 closes have a representable difference
    (including exact tiny differences). The subsequent sign is -1, 0 or 1,
    so multiplication by a finite binary64 volume cannot overflow or erase
    a nonzero product. Other input types and values keep the original pass
    and its warning/error behavior. Eligibility changes no feature formula.
    """
    return kind in {
        FeatureKind.OBV_SLOPE,
        FeatureKind.OBV_CHANGE,
        FeatureKind.OBV_ACCELERATION,
    } or not (
        type(close) is np.ndarray
        and type(volume) is np.ndarray
        and close.dtype == np.dtype(np.float64)
        and volume.dtype == np.dtype(np.float64)
        and np.isfinite(close).all()
        and not np.any(close < 0.0)
        and np.isfinite(volume).all()
    )


def _native_ratio_prices_safe(prices: np.ndarray) -> bool:
    """Admit safe native positive price ratios/differences with bounded scans."""
    if (
        type(prices) is not np.ndarray
        or prices.dtype != np.dtype(np.float64)
        or prices.ndim != 1
    ):
        return False
    # Positive finite operands within this conservative envelope produce
    # normal finite ratios (1e-200 to 1e200). Admission alone uses all rows;
    # no ratio or log is computed until its window is causally usable.
    for begin in range(0, len(prices), 8192):
        sample = prices[begin : begin + 8192]
        if (
            not np.isfinite(sample).all()
            or np.any(sample < 1e-100)
            or np.any(sample > 1e100)
        ):
            return False
    return True


def calculate_feature_events(
    spec: FeatureSpec,
    *,
    open_price: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    funding_rate: np.ndarray,
    funding_available: np.ndarray,
    row_present: np.ndarray,
    active: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return feature events, validity and earliest source index for each event.

    Callers must keep input arrays and their aliases stable for the duration of
    this synchronous calculation. This function neither synchronizes external
    writers nor snapshots mutable input storage.
    """

    arrays = (
        open_price,
        high,
        low,
        close,
        volume,
        funding_rate,
        funding_available,
        row_present,
        active,
    )
    n_bars = len(close)
    if any(np.asarray(value).shape != (n_bars,) for value in arrays):
        raise ValueError(
            "feature input arrays must have identical one-dimensional shape"
        )
    usable = np.asarray(row_present, dtype=np.bool_) & np.asarray(
        active, dtype=np.bool_
    )
    values = np.zeros(n_bars, dtype=np.float64)
    valid = np.zeros(n_bars, dtype=np.bool_)
    source_start = np.full(n_bars, -1, dtype=np.int64)
    kind = FeatureKind(spec.kind)

    if spec.ichimoku_periods is not None:
        values, valid, source_start = _configured_ichimoku_events(
            kind, spec.ichimoku_periods, high, low, close, usable
        )
    elif kind is FeatureKind.FUNDING_BPS:
        valid = np.asarray(funding_available, dtype=np.bool_) & usable
        values[valid] = np.asarray(funding_rate, dtype=np.float64)[valid] * 10_000.0
        source_start[valid] = np.flatnonzero(valid)
    elif kind in {FeatureKind.FUNDING_CHANGE, FeatureKind.FUNDING_ZSCORE}:
        values, valid, source_start = _funding_feature(
            funding_rate,
            np.asarray(funding_available, dtype=np.bool_),
            usable,
            spec.lookback,
            zscore=kind is FeatureKind.FUNDING_ZSCORE,
        )
    elif kind is FeatureKind.RSI:
        values, valid, source_start = _rsi(close, usable, spec.lookback)
    elif kind in {
        FeatureKind.MACD_LINE,
        FeatureKind.MACD_SIGNAL,
        FeatureKind.MACD_HISTOGRAM,
    }:
        values, valid, source_start = _macd(close, usable, kind, spec.macd_periods)
    elif kind is FeatureKind.STOCHASTIC_D:
        values, valid, source_start = _stochastic_d(
            high,
            low,
            close,
            usable,
            spec.lookback,
            _STOCHASTIC_SMOOTH
            if spec.stochastic_smoothing_period is None
            else spec.stochastic_smoothing_period,
            linear_extrema=spec.stochastic_smoothing_period is not None,
        )
    elif kind is FeatureKind.ATR_PCT:
        values, valid, source_start = _atr(high, low, close, usable, spec.lookback)
    elif kind is FeatureKind.ATR_CHANGE:
        values, valid, source_start = _atr_change(
            high, low, close, usable, spec.lookback
        )
    elif kind in {FeatureKind.ADX, FeatureKind.ADX_CAUSAL}:
        values, valid, source_start = _adx(high, low, close, usable, spec.lookback)
    elif kind in {FeatureKind.PLUS_DI, FeatureKind.MINUS_DI, FeatureKind.DI_SPREAD}:
        plus_di, minus_di, valid, source_start = _directional_indices(
            high, low, close, usable, spec.lookback
        )
        if kind is FeatureKind.PLUS_DI:
            values = plus_di
        elif kind is FeatureKind.MINUS_DI:
            values = minus_di
        else:
            values = plus_di - minus_di
    elif kind in {FeatureKind.EMA_DISTANCE, FeatureKind.EMA_SLOPE}:
        values, valid, source_start = _ema_feature(
            close,
            usable,
            spec.lookback,
            slope=kind is FeatureKind.EMA_SLOPE,
        )
    else:
        # Signed OBV flow of each row relative to its predecessor.  OBV kinds
        # sum these flows over their declared window only, so the value at t
        # never depends on rows before ``source_start[t]`` (not even at ulp
        # level, as a segment-wide running total would).
        needs_obv = _obv_flow_required(kind, close, volume)
        obv_flow = np.zeros(n_bars if needs_obv else 0, dtype=np.float64)
        if needs_obv:
            for segment_start, segment_stop in _contiguous_segments(usable):
                for index in range(segment_start + 1, segment_stop):
                    direction = float(np.sign(close[index] - close[index - 1]))
                    obv_flow[index] = direction * volume[index]
        # Only the fixed regression axis depends on the window length alone.
        # Build it after the first usable log window, not during warm-up, and
        # retain at most one geometry for this invocation.
        trend_geometry: tuple[np.ndarray, float] | None = None
        # Only ordinary stable native inputs use the rolling log window.
        # No custom slicing/conversion or lookback arithmetic is bypassed.
        reuse_close_log = (
            type(spec) is FeatureSpec
            and type(spec.lookback) is int
            and type(close) is np.ndarray
            and close.dtype == np.dtype(np.float64)
        )
        reuse_pv_log = (
            kind is FeatureKind.PRICE_VOLUME_CORRELATION
            and reuse_close_log
            and type(volume) is np.ndarray
            and volume.dtype == np.dtype(np.float64)
        )
        logged_start = -1
        logged_close: np.ndarray | None = None
        volume_log_start = -1
        logged_volume: np.ndarray | None = None

        def volume_log(start: int, stop: int) -> np.ndarray:
            """Borrow one floored-volume log window for this iteration."""
            nonlocal volume_log_start, logged_volume
            if (
                reuse_pv_log
                and logged_volume is not None
                and start == volume_log_start + 1
                and logged_volume.size == stop - start
            ):
                newest = float(volume[stop - 1])
                if math.isfinite(newest):
                    logged_volume[:-1] = logged_volume[1:]
                    logged_volume[-1] = math.log(max(newest, _EPSILON))
                    volume_log_start = start
                    return logged_volume
            # Keep the original floor, whole-window validation and warning
            # order for first/gapped windows and any nonfinite entering value.
            # In particular, negative infinity is floored, not rejected here.
            sample = portable_log(np.maximum(volume[start:stop], _EPSILON))
            if reuse_pv_log:
                logged_volume = sample
                volume_log_start = start
            return sample

        def close_log(start: int, stop: int) -> np.ndarray:
            """Borrow one log window for read-only use in this iteration."""
            nonlocal logged_start, logged_close
            if not reuse_close_log:
                return portable_log(close[start:stop])
            if (
                logged_close is not None
                and start == logged_start + 1
                and logged_close.size == stop - start
            ):
                newest = float(close[stop - 1])
                if math.isfinite(newest) and newest > 0.0:
                    # Shift only this invocation's already validated window.
                    # The same scalar libm evaluates the newly entering row.
                    logged_close[:-1] = logged_close[1:]
                    logged_close[-1] = math.log(newest)
                    logged_start = start
                    return logged_close
            # First window, a gap, or invalid newest value: retain the original
            # full-window validation, order and exception semantics.
            logged_close = portable_log(close[start:stop])
            logged_start = start
            return logged_close

        # Admit only stable native normal price ratios, with a conservative
        # magnitude envelope excluding exceptional division in every row.
        reuse_ratio_log = (
            kind
            in {
                FeatureKind.PARKINSON_VOLATILITY,
                FeatureKind.GARMAN_KLASS_VOLATILITY,
            }
            and type(spec) is FeatureSpec
            and type(spec.lookback) is int
            and 0 < spec.lookback <= n_bars
            and all(
                _native_ratio_prices_safe(a)
                for a in (
                    (high, low)
                    if kind is FeatureKind.PARKINSON_VOLATILITY
                    else (high, low, close, open_price)
                )
            )
        )
        ratio_windows: dict[str, tuple[int, np.ndarray]] = {}

        def ratio_log(
            key: str,
            numerator: np.ndarray,
            denominator: np.ndarray,
            start: int,
            stop: int,
        ) -> np.ndarray:
            """Borrow only this invocation's last admitted ratio-log window."""
            prior = ratio_windows.get(key) if reuse_ratio_log else None
            if (
                prior is not None
                and start == prior[0] + 1
                and prior[1].size == stop - start
            ):
                sample = prior[1]
                sample[:-1] = sample[1:]
                sample[-1] = math.log(
                    float(numerator[stop - 1] / denominator[stop - 1])
                )
                ratio_windows[key] = (start, sample)
                return sample
            sample = portable_log(numerator[start:stop] / denominator[start:stop])
            if reuse_ratio_log:
                ratio_windows[key] = (start, sample)
            return sample

        # Only ordinary finite positive price extrema are interchangeable
        # with the legacy NumPy reductions. The stable-input contract allows
        # native scalar iteration; custom input paths retain their old reads.
        linear_trailing = (
            kind
            in {
                FeatureKind.ICHIMOKU_TENKAN_DISTANCE,
                FeatureKind.ICHIMOKU_KIJUN_DISTANCE,
                FeatureKind.ICHIMOKU_CLOUD_POSITION,
                FeatureKind.ICHIMOKU_CLOUD_THICKNESS,
                FeatureKind.ICHIMOKU_CLOUD_EDGE_DISTANCE,
                FeatureKind.ICHIMOKU_CLOUD_TWIST,
                FeatureKind.STOCHASTIC_K,
                FeatureKind.WILLIAMS_R,
            }
            and type(spec) is FeatureSpec
            and (
                kind not in {FeatureKind.STOCHASTIC_K, FeatureKind.WILLIAMS_R}
                or type(spec.lookback) is int
            )
            and type(close) is np.ndarray
            and close.dtype == np.dtype(np.float64)
            and type(high) is np.ndarray
            and type(low) is np.ndarray
            and high.dtype == np.dtype(np.float64)
            and low.dtype == np.dtype(np.float64)
            and np.isfinite(high).all()
            and np.isfinite(low).all()
            and np.all(high > 0.0)
            and np.all(low > 0.0)
        )
        trailing_iterators: dict[
            int, tuple[int, Iterator[tuple[int, float, float]]]
        ] = {}

        def native_extrema(period: int, index: int) -> tuple[float, float]:
            start = index - period + 1
            prior = trailing_iterators.get(period)
            if prior is None or prior[0] != index - 1:
                # The iterator is lazy: read only up to the admitted row.
                # A gap restarts exactly at the first required dependency.
                iterator = _rolling_extrema(high[start:], low[start:], period)
            else:
                iterator = prior[1]
            _, highest, lowest = next(iterator)
            trailing_iterators[period] = (index, iterator)
            return highest, lowest

        def legacy_line(period: int, index: int) -> float:
            if not linear_trailing:
                return _ichimoku_line(high, low, index - period + 1, index + 1)
            highest, lowest = native_extrema(period, index)
            # Keep the legacy sum-before-half, not the explicit profile's
            # overflow-safe midpoint. These are distinct numeric contracts.
            return 0.5 * (highest + lowest)

        usable_start = 0
        for index in range(n_bars):
            if not usable[index]:
                usable_start = index + 1
                continue
            if kind is FeatureKind.BODY_RETURN:
                values[index] = math.log(close[index] / open_price[index])
                valid[index] = True
                source_start[index] = index
            elif kind is FeatureKind.HIGH_LOW_RANGE:
                values[index] = (high[index] - low[index]) / close[index]
                valid[index] = True
                source_start[index] = index
            elif kind in {
                FeatureKind.UPPER_WICK_RATIO,
                FeatureKind.LOWER_WICK_RATIO,
                FeatureKind.CLOSE_LOCATION_VALUE,
            }:
                spread = high[index] - low[index]
                if spread <= _EPSILON:
                    values[index] = 0.0
                elif kind is FeatureKind.UPPER_WICK_RATIO:
                    values[index] = (
                        high[index] - max(open_price[index], close[index])
                    ) / spread
                elif kind is FeatureKind.LOWER_WICK_RATIO:
                    values[index] = (
                        min(open_price[index], close[index]) - low[index]
                    ) / spread
                else:
                    values[index] = (
                        2.0 * close[index] - high[index] - low[index]
                    ) / spread
                valid[index] = True
                source_start[index] = index
            elif kind in {FeatureKind.GAP_RETURN, FeatureKind.VOLUME_LOG_CHANGE}:
                start = index - 1
                if _window_is_valid(
                    usable, start, index + 1, usable_start=usable_start
                ):
                    if kind is FeatureKind.GAP_RETURN:
                        values[index] = math.log(open_price[index] / close[start])
                    else:
                        previous = volume[start]
                        current = volume[index]
                        values[index] = (
                            0.0
                            if previous <= _EPSILON or current <= _EPSILON
                            else math.log(current / previous)
                        )
                    valid[index] = True
                    source_start[index] = start
            elif kind in {
                FeatureKind.PARKINSON_VOLATILITY,
                FeatureKind.GARMAN_KLASS_VOLATILITY,
            }:
                start = index - spec.lookback + 1
                if _window_is_valid(
                    usable, start, index + 1, usable_start=usable_start
                ):
                    log_range = ratio_log("range", high, low, start, index + 1)
                    if kind is FeatureKind.PARKINSON_VOLATILITY:
                        variance = float(portable_mean(np.square(log_range))) / (
                            4.0 * math.log(2.0)
                        )
                    else:
                        log_body = ratio_log(
                            "body", close, open_price, start, index + 1
                        )
                        terms = 0.5 * np.square(log_range) - (
                            2.0 * math.log(2.0) - 1.0
                        ) * np.square(log_body)
                        variance = max(float(portable_mean(terms)), 0.0)
                    values[index] = math.sqrt(max(variance, 0.0))
                    valid[index] = True
                    source_start[index] = start
            elif kind in {
                FeatureKind.DOWNSIDE_VOLATILITY,
                FeatureKind.UPSIDE_VOLATILITY,
                FeatureKind.VOLATILITY_OF_VOLATILITY,
            }:
                start = index - spec.lookback
                if _window_is_valid(
                    usable, start, index + 1, usable_start=usable_start
                ):
                    returns = np.diff(close_log(start, index + 1))
                    if kind is FeatureKind.DOWNSIDE_VOLATILITY:
                        sample = returns[returns < 0.0]
                        values[index] = (
                            0.0
                            if sample.size == 0
                            else float(math.sqrt(portable_mean(np.square(sample))))
                        )
                    elif kind is FeatureKind.UPSIDE_VOLATILITY:
                        sample = returns[returns > 0.0]
                        values[index] = (
                            0.0
                            if sample.size == 0
                            else float(math.sqrt(portable_mean(np.square(sample))))
                        )
                    else:
                        values[index] = float(portable_std(np.abs(returns)))
                    valid[index] = True
                    source_start[index] = start
            elif kind is FeatureKind.RANGE_EXPANSION:
                start = index - spec.lookback
                if _window_is_valid(
                    usable, start, index + 1, usable_start=usable_start
                ):
                    prior = (high[start:index] - low[start:index]) / close[start:index]
                    current = (high[index] - low[index]) / close[index]
                    mean = float(portable_mean(prior))
                    values[index] = 0.0 if mean <= _EPSILON else current / mean - 1.0
                    valid[index] = True
                    source_start[index] = start
            elif kind in {
                FeatureKind.LINEAR_REGRESSION_SLOPE,
                FeatureKind.TREND_R2,
            }:
                start = index - spec.lookback + 1
                if _window_is_valid(
                    usable, start, index + 1, usable_start=usable_start
                ):
                    sample = close_log(start, index + 1)
                    if trend_geometry is None or trend_geometry[0].size != sample.size:
                        x = np.arange(sample.size, dtype=np.float64)
                        x_centered = x - float(portable_mean(x))
                        trend_geometry = None
                    else:
                        x_centered = trend_geometry[0]
                    y_mean = float(portable_mean(sample))
                    y_centered = sample - y_mean
                    if trend_geometry is None:
                        trend_geometry = (
                            x_centered,
                            float(portable_dot(x_centered, x_centered)),
                        )
                    denominator = trend_geometry[1]
                    slope = (
                        0.0
                        if denominator <= _EPSILON
                        else float(portable_dot(x_centered, y_centered) / denominator)
                    )
                    if kind is FeatureKind.LINEAR_REGRESSION_SLOPE:
                        values[index] = slope
                    else:
                        fitted = y_mean + slope * x_centered
                        total = float(portable_dot(y_centered, y_centered))
                        residual = float(portable_sum(np.square(sample - fitted)))
                        values[index] = (
                            0.0
                            if total <= _EPSILON
                            else float(np.clip(1.0 - residual / total, 0.0, 1.0))
                        )
                    valid[index] = True
                    source_start[index] = start
            elif kind is FeatureKind.MFI:
                start = index - spec.lookback
                if _window_is_valid(
                    usable, start, index + 1, usable_start=usable_start
                ):
                    typical = (
                        high[start : index + 1]
                        + low[start : index + 1]
                        + close[start : index + 1]
                    ) / 3.0
                    flow = typical * volume[start : index + 1]
                    changes = np.diff(typical)
                    positive = float(portable_sum(flow[1:][changes > 0.0]))
                    negative = float(portable_sum(flow[1:][changes < 0.0]))
                    if negative <= _EPSILON:
                        mfi = 100.0 if positive > _EPSILON else 50.0
                    else:
                        ratio = positive / negative
                        mfi = 100.0 - 100.0 / (1.0 + ratio)
                    values[index] = (mfi - 50.0) / 50.0
                    valid[index] = True
                    source_start[index] = start
            elif kind is FeatureKind.CMF:
                start = index - spec.lookback + 1
                if _window_is_valid(
                    usable, start, index + 1, usable_start=usable_start
                ):
                    spread = high[start : index + 1] - low[start : index + 1]
                    multiplier = np.divide(
                        2.0 * close[start : index + 1]
                        - high[start : index + 1]
                        - low[start : index + 1],
                        spread,
                        out=np.zeros_like(spread),
                        where=spread > _EPSILON,
                    )
                    denominator = float(portable_sum(volume[start : index + 1]))
                    values[index] = (
                        0.0
                        if denominator <= _EPSILON
                        else float(
                            portable_sum(multiplier * volume[start : index + 1])
                            / denominator
                        )
                    )
                    valid[index] = True
                    source_start[index] = start
            elif kind is FeatureKind.VWAP_DISTANCE:
                start = index - spec.lookback + 1
                if _window_is_valid(
                    usable, start, index + 1, usable_start=usable_start
                ):
                    typical = (
                        high[start : index + 1]
                        + low[start : index + 1]
                        + close[start : index + 1]
                    ) / 3.0
                    denominator = float(portable_sum(volume[start : index + 1]))
                    vwap = (
                        close[index]
                        if denominator <= _EPSILON
                        else float(
                            portable_sum(typical * volume[start : index + 1])
                            / denominator
                        )
                    )
                    values[index] = (close[index] - vwap) / close[index]
                    valid[index] = True
                    source_start[index] = start
            elif kind is FeatureKind.PRICE_VOLUME_CORRELATION:
                start = index - spec.lookback
                if _window_is_valid(
                    usable, start, index + 1, usable_start=usable_start
                ):
                    price_returns = np.diff(
                        close_log(start, index + 1)
                        if reuse_pv_log
                        else portable_log(close[start : index + 1])
                    )
                    volume_changes = np.diff(volume_log(start, index + 1))
                    price_variance = portable_variance(price_returns)
                    if math.sqrt(price_variance) <= _EPSILON:
                        values[index] = 0.0
                    else:
                        volume_variance = portable_variance(volume_changes)
                        values[index] = (
                            0.0
                            if math.sqrt(volume_variance) <= _EPSILON
                            else float(
                                np.clip(
                                    _correlation_from_variances(
                                        price_returns,
                                        volume_changes,
                                        price_variance,
                                        volume_variance,
                                    ),
                                    -1.0,
                                    1.0,
                                )
                            )
                        )
                    valid[index] = True
                    source_start[index] = start
            elif kind in {FeatureKind.OBV_CHANGE, FeatureKind.OBV_ACCELERATION}:
                if kind is FeatureKind.OBV_CHANGE:
                    start = index - spec.lookback
                    middle = start
                else:
                    start = index - 2 * spec.lookback
                    middle = index - spec.lookback
                if _window_is_valid(
                    usable, start, index + 1, usable_start=usable_start
                ):
                    denominator = float(portable_sum(volume[start + 1 : index + 1]))
                    if denominator <= _EPSILON:
                        values[index] = 0.0
                    elif kind is FeatureKind.OBV_CHANGE:
                        change = float(portable_sum(obv_flow[start + 1 : index + 1]))
                        values[index] = float(np.clip(change / denominator, -1.0, 1.0))
                    else:
                        # (recent - previous) as one correctly rounded sum.
                        acceleration = float(
                            portable_sum(
                                np.concatenate(
                                    (
                                        obv_flow[middle + 1 : index + 1],
                                        -obv_flow[start + 1 : middle + 1],
                                    )
                                )
                            )
                        )
                        values[index] = float(
                            np.clip(acceleration / denominator, -1.0, 1.0)
                        )
                    valid[index] = True
                    source_start[index] = start
            elif kind is FeatureKind.RELATIVE_VOLUME:
                start = index - spec.lookback + 1
                if _window_is_valid(
                    usable, start, index + 1, usable_start=usable_start
                ):
                    mean = float(portable_mean(volume[start : index + 1]))
                    relative = 0.0 if mean <= _EPSILON else volume[index] / mean - 1.0
                    values[index] = math.tanh(relative)
                    valid[index] = True
                    source_start[index] = start
            elif kind is FeatureKind.LOG_RETURN:
                start = index - spec.lookback
                if _window_is_valid(
                    usable, start, index + 1, usable_start=usable_start
                ):
                    values[index] = math.log(close[index] / close[start])
                    valid[index] = True
                    source_start[index] = start
            elif kind is FeatureKind.REALIZED_VOLATILITY:
                start = index - spec.lookback
                if _window_is_valid(
                    usable, start, index + 1, usable_start=usable_start
                ):
                    returns = np.diff(close_log(start, index + 1))
                    values[index] = float(math.sqrt(portable_mean(np.square(returns))))
                    valid[index] = True
                    source_start[index] = start
            elif kind is FeatureKind.VOLUME_ZSCORE:
                start = max(0, index - spec.lookback + 1)
                mask = usable[start : index + 1]
                sample = volume[start : index + 1][mask]
                if sample.size >= spec.min_periods:
                    values[index] = _window_zscore(volume, index, sample)
                    valid[index] = True
                    source_start[index] = start
            elif kind in {
                FeatureKind.BOLLINGER_POSITION,
                FeatureKind.BOLLINGER_BANDWIDTH,
            }:
                start = index - spec.lookback + 1
                if _window_is_valid(
                    usable, start, index + 1, usable_start=usable_start
                ):
                    sample = close[start : index + 1]
                    mean, std = _window_mean_std(sample)
                    if kind is FeatureKind.BOLLINGER_POSITION:
                        values[index] = (
                            0.0
                            if std <= _EPSILON
                            else (close[index] - mean) / (2.0 * std)
                        )
                    else:
                        values[index] = (
                            0.0 if abs(mean) <= _EPSILON else 4.0 * std / mean
                        )
                    valid[index] = True
                    source_start[index] = start
            elif kind in {FeatureKind.STOCHASTIC_K, FeatureKind.WILLIAMS_R}:
                start = index - spec.lookback + 1
                if _window_is_valid(
                    usable, start, index + 1, usable_start=usable_start
                ):
                    if linear_trailing:
                        highest, lowest = native_extrema(spec.lookback, index)
                    else:
                        highest = float(np.max(high[start : index + 1]))
                        lowest = float(np.min(low[start : index + 1]))
                    spread = highest - lowest
                    ratio = (
                        0.5 if spread <= _EPSILON else (close[index] - lowest) / spread
                    )
                    values[index] = (
                        2.0 * ratio - 1.0
                        if kind is FeatureKind.STOCHASTIC_K
                        else ratio - 1.0
                    )
                    valid[index] = True
                    source_start[index] = start
            elif kind is FeatureKind.CCI:
                start = index - spec.lookback + 1
                if _window_is_valid(
                    usable, start, index + 1, usable_start=usable_start
                ):
                    typical = (
                        high[start : index + 1]
                        + low[start : index + 1]
                        + close[start : index + 1]
                    ) / 3.0
                    mean = float(portable_mean(typical))
                    deviation = float(portable_mean(np.abs(typical - mean)))
                    raw = (
                        0.0
                        if deviation <= _EPSILON
                        else (typical[-1] - mean) / (0.015 * deviation)
                    )
                    values[index] = math.tanh(raw / 100.0)
                    valid[index] = True
                    source_start[index] = start
            elif kind is FeatureKind.OBV_SLOPE:
                start = index - spec.lookback
                if _window_is_valid(
                    usable, start, index + 1, usable_start=usable_start
                ):
                    denominator = float(portable_sum(volume[start + 1 : index + 1]))
                    values[index] = (
                        0.0
                        if denominator <= _EPSILON
                        else float(
                            np.clip(
                                portable_sum(obv_flow[start + 1 : index + 1])
                                / denominator,
                                -1.0,
                                1.0,
                            )
                        )
                    )
                    valid[index] = True
                    source_start[index] = start
            elif kind is FeatureKind.ICHIMOKU_CHIKOU_DISTANCE:
                # Causal lagging-span comparison with the close 26 rows ago;
                # the whole window [t - 26, t] must be usable (no bridging).
                start = index - ICHIMOKU_LEGACY_CHIKOU_LAG
                if _window_is_valid(
                    usable, start, index + 1, usable_start=usable_start
                ):
                    values[index] = _chikou_value(
                        float(close[index]), float(close[start])
                    )
                    valid[index] = True
                    source_start[index] = start
            elif kind in {
                FeatureKind.ICHIMOKU_TENKAN_DISTANCE,
                FeatureKind.ICHIMOKU_KIJUN_DISTANCE,
                FeatureKind.ICHIMOKU_CLOUD_POSITION,
                FeatureKind.ICHIMOKU_CLOUD_THICKNESS,
                FeatureKind.ICHIMOKU_CLOUD_EDGE_DISTANCE,
                FeatureKind.ICHIMOKU_CLOUD_TWIST,
            }:
                required = {
                    FeatureKind.ICHIMOKU_TENKAN_DISTANCE: _ICHIMOKU_TENKAN,
                    FeatureKind.ICHIMOKU_KIJUN_DISTANCE: _ICHIMOKU_KIJUN,
                }.get(kind, _ICHIMOKU_SENKOU_B)
                start = index - required + 1
                if not _window_is_valid(
                    usable, start, index + 1, usable_start=usable_start
                ):
                    continue
                tenkan = legacy_line(_ICHIMOKU_TENKAN, index)
                if kind is FeatureKind.ICHIMOKU_TENKAN_DISTANCE:
                    values[index] = (close[index] - tenkan) / close[index]
                else:
                    kijun = legacy_line(_ICHIMOKU_KIJUN, index)
                    if kind is FeatureKind.ICHIMOKU_KIJUN_DISTANCE:
                        values[index] = (close[index] - kijun) / close[index]
                    else:
                        span_a = 0.5 * (tenkan + kijun)
                        span_b = legacy_line(_ICHIMOKU_SENKOU_B, index)
                        if kind is FeatureKind.ICHIMOKU_CLOUD_POSITION:
                            values[index] = (
                                close[index] - 0.5 * (span_a + span_b)
                            ) / close[index]
                        elif kind is FeatureKind.ICHIMOKU_CLOUD_THICKNESS:
                            values[index] = abs(span_a - span_b) / close[index]
                        else:
                            values[index] = _cloud_value(
                                kind, span_a, span_b, float(close[index])
                            )
                valid[index] = True
                source_start[index] = start
            else:
                raise ValueError(f"unsupported feature kind: {kind}")

    if spec.normalization is NormalizationMode.ROLLING_ZSCORE:
        return _rolling_normalize(
            values,
            valid,
            source_start,
            window=spec.normalization_window,
            min_periods=spec.min_periods,
        )
    return values, valid, source_start


__all__ = ["calculate_feature_events"]
