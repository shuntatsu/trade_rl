"""Causal cross-asset features computed from aligned native return events."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from trade_rl.data.contracts import FeatureKind, FeatureSpec
from trade_rl.data.features.numerics import (
    _correlation_from_variances,
    _covariance_with_reference_mean,
    _mean_and_variance,
    _sum_owned_float_history,
    portable_covariance,
    portable_mean,
    portable_std,
    portable_sum,
    portable_variance,
)

_EPSILON = 1e-12

CROSS_ASSET_FEATURE_KINDS = frozenset(
    {
        FeatureKind.RELATIVE_RETURN_TO_BTC,
        FeatureKind.ROLLING_CORRELATION_TO_BTC,
        FeatureKind.ROLLING_BETA_TO_BTC,
        FeatureKind.CROSS_SECTIONAL_MOMENTUM_RANK,
        FeatureKind.CROSS_ASSET_DISPERSION,
    }
)


@dataclass(frozen=True, slots=True)
class CrossAssetFeatureEvents:
    values: np.ndarray
    valid: np.ndarray
    source_age_hours: np.ndarray


def _new_event_mask(
    available: np.ndarray,
    age_hours: np.ndarray,
    event_indices: np.ndarray | None = None,
) -> np.ndarray:
    if available.shape != age_hours.shape or available.ndim != 2:
        raise ValueError("aligned return availability and age must be [time, asset]")
    result = np.zeros_like(available, dtype=np.bool_)
    if event_indices is None:
        # Keep the existing direct-call contract for callers without indices.
        # The builder always supplies exact selected native event identities.
        if len(available):
            result[0] = available[0]
            result[1:] = available[1:] & (
                (age_hours[1:] <= _EPSILON)
                | ~available[:-1]
                | (age_hours[1:] < age_hours[:-1] - _EPSILON)
            )
        return result
    indices = np.asarray(event_indices)
    if indices.shape != available.shape or indices.dtype != np.dtype(np.int64):
        raise ValueError("aligned return event indices must be int64 [time, asset]")
    if np.any(indices[available] < 0) or np.any(indices[~available] != -1):
        raise ValueError("aligned return event indices disagree with availability")
    if not len(available):
        return result
    # A selected native close cannot retreat. Remember the latest consumed
    # index across unavailable decisions, not the rounded elapsed age.
    seen = np.maximum.accumulate(indices, axis=0)
    if np.any(available[1:] & (indices[1:] < seen[:-1])):
        raise ValueError("aligned return event indices cannot move backwards")
    result[0] = available[0]
    result[1:] = available[1:] & (indices[1:] > seen[:-1])
    return result


def _normalized_ranks(values: np.ndarray) -> np.ndarray:
    count = values.size
    if count <= 1:
        return np.zeros(count, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(count, dtype=np.float64)
    ranks[order] = np.arange(count, dtype=np.float64)
    # A stable sort already places equal finite binary64 values next to one
    # another and retains input order within a tie. Only visit actual ties.
    if (
        type(values) is np.ndarray
        and values.ndim == 1
        and values.dtype == np.dtype(np.float64)
        and np.isfinite(values).all()
    ):
        sorted_values = values[order]
        same = sorted_values[1:] == sorted_values[:-1]
        if np.any(same):
            edges = np.flatnonzero(np.diff(np.concatenate(([False], same, [False]))))
            for start, stop in zip(edges[::2], edges[1::2], strict=True):
                members = order[start : stop + 1]
                ranks[members] = float(portable_mean(ranks[members]))
        return 2.0 * ranks / float(count - 1) - 1.0

    # Average ranks for exact ties to avoid encoding symbol order.
    unique, inverse = np.unique(values, return_inverse=True)
    for group in range(unique.size):
        members = np.flatnonzero(inverse == group)
        if members.size > 1:
            ranks[members] = float(portable_mean(ranks[members]))
    return 2.0 * ranks / float(count - 1) - 1.0


class _PairWindow:
    """Owned ordered native-float pairs, growing only with consumed events."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._size = 0
        self._pairs = np.empty((0, 2), dtype=np.float64)

    def append(self, asset: float, reference: float) -> None:
        size = self._size
        if size == self._limit:
            self._pairs[: size - 1] = self._pairs[1:size]
            row = size - 1
        else:
            if size == len(self._pairs):
                grown = np.empty(
                    (min(self._limit, max(1, 2 * size)), 2), dtype=np.float64
                )
                grown[:size] = self._pairs[:size]
                self._pairs = grown
            row = size
            self._size += 1
        self._pairs[row, 0] = asset
        self._pairs[row, 1] = reference

    def __len__(self) -> int:
        return self._size

    def sample(self) -> np.ndarray:
        """Borrow only the initialized prefix until the next append."""
        return self._pairs[: self._size]


def calculate_cross_asset_feature_events(
    spec: FeatureSpec,
    *,
    aligned_returns: np.ndarray,
    return_available: np.ndarray,
    return_age_hours: np.ndarray,
    symbols: tuple[str, ...],
    reference_symbol: str,
    return_event_indices: np.ndarray | None = None,
) -> CrossAssetFeatureEvents:
    """Calculate one feature using only native return events available by each row.

    With exact per-symbol native event indices, consume each newly selected
    close once; unavailable rows have index -1. Direct callers that omit the
    indices retain the older age-based inference, which cannot distinguish
    every delayed publication.
    """

    if spec.kind not in CROSS_ASSET_FEATURE_KINDS:
        raise ValueError("feature is not a maintained cross-asset kind")
    returns = np.asarray(aligned_returns, dtype=np.float64)
    available = np.asarray(return_available, dtype=np.bool_)
    ages = np.asarray(return_age_hours, dtype=np.float64)
    if returns.shape != available.shape or returns.shape != ages.shape:
        raise ValueError("aligned cross-asset inputs must share a shape")
    if returns.ndim != 2 or returns.shape[1] != len(symbols):
        raise ValueError("aligned cross-asset inputs must be [time, symbol]")
    if not reference_symbol:
        raise ValueError("cross-asset reference symbol must be explicit")
    reference_matches = [
        index for index, symbol in enumerate(symbols) if symbol == reference_symbol
    ]
    if len(reference_matches) != 1:
        raise ValueError(
            "cross-asset reference symbol must occur exactly once in the universe"
        )
    btc_index = reference_matches[0]
    event_mask = _new_event_mask(available, ages, return_event_indices)
    n_bars, n_symbols = returns.shape
    values = np.zeros((n_bars, n_symbols), dtype=np.float64)
    valid = np.zeros((n_bars, n_symbols), dtype=np.bool_)
    source_age_hours = np.zeros((n_bars, n_symbols), dtype=np.float64)

    if spec.kind is FeatureKind.RELATIVE_RETURN_TO_BTC:
        for index in range(n_bars):
            current = event_mask[index]
            if not current[btc_index]:
                continue
            valid[index, current] = True
            values[index, current] = returns[index, current] - returns[index, btc_index]
            source_age_hours[index, current] = np.maximum(
                ages[index, current], ages[index, btc_index]
            )
        return CrossAssetFeatureEvents(
            values=values, valid=valid, source_age_hours=source_age_hours
        )

    if spec.kind is FeatureKind.CROSS_ASSET_DISPERSION:
        for index in range(n_bars):
            current = event_mask[index]
            if not np.any(current):
                continue
            dispersion = float(portable_std(returns[index, current]))
            values[index, current] = dispersion
            valid[index, current] = True
            source_age_hours[index, current] = float(np.max(ages[index, current]))
        return CrossAssetFeatureEvents(
            values=values, valid=valid, source_age_hours=source_age_hours
        )

    if spec.kind in {
        FeatureKind.ROLLING_CORRELATION_TO_BTC,
        FeatureKind.ROLLING_BETA_TO_BTC,
    }:
        native_history = (
            type(spec) is FeatureSpec
            and type(spec.lookback) is int
            and type(spec.min_periods) is int
        )
        pair_histories: list[list[tuple[float, float]]] = (
            [] if native_history else [[] for _ in range(n_symbols)]
        )
        native_histories: dict[int, _PairWindow] = {}
        last_reference_events = [-1] * n_symbols if native_history else []
        streaks = [0] * n_symbols if native_history else []
        reference_event = -1
        for index in range(n_bars):
            if not event_mask[index, btc_index]:
                continue
            # Cache only successfully evaluated moments at this reference event.
            reference_event += 1
            reference_moments: dict[int, tuple[float, float]] = {}
            reference = float(returns[index, btc_index])
            for symbol_index in range(n_symbols):
                if not event_mask[index, symbol_index]:
                    continue
                asset = float(returns[index, symbol_index])
                if native_history:
                    history = native_histories.get(symbol_index)
                    if history is None:
                        history = _PairWindow(spec.lookback)
                        native_histories[symbol_index] = history
                    history.append(asset, reference)
                    streaks[symbol_index] = (
                        streaks[symbol_index] + 1
                        if last_reference_events[symbol_index] == reference_event - 1
                        else 1
                    )
                    last_reference_events[symbol_index] = reference_event
                    size = len(history)
                    if size < spec.min_periods:
                        continue
                    sample = history.sample()
                else:
                    pair_history = pair_histories[symbol_index]
                    pair_history.append((asset, reference))
                    if len(pair_history) > spec.lookback:
                        del pair_history[0]
                    if len(pair_history) < spec.min_periods:
                        continue
                    sample = np.asarray(pair_history, dtype=np.float64)
                asset_sample = sample[:, 0]
                btc_sample = sample[:, 1]
                if native_history:
                    # A full consecutive suffix proves the exact same ordered
                    # reference observations for this event and sample size.
                    # A gap invalidates sharing until it leaves the window.
                    if streaks[symbol_index] >= size:
                        moments = reference_moments.get(size)
                        if moments is None:
                            moments = _mean_and_variance(btc_sample, mean_first=False)
                            reference_moments[size] = moments
                        btc_mean, btc_variance = moments
                    else:
                        btc_mean, btc_variance = _mean_and_variance(
                            btc_sample, mean_first=False
                        )
                else:
                    btc_mean = 0.0
                    btc_variance = float(portable_variance(btc_sample))
                if spec.kind is FeatureKind.ROLLING_BETA_TO_BTC:
                    if btc_variance <= _EPSILON:
                        continue
                    covariance = (
                        _covariance_with_reference_mean(
                            asset_sample, btc_sample, btc_mean
                        )
                        if native_history
                        else portable_covariance(asset_sample, btc_sample)
                    )
                    value = covariance / btc_variance
                else:
                    if native_history:
                        asset_mean, asset_variance = _mean_and_variance(
                            asset_sample, mean_first=False
                        )
                    else:
                        asset_mean = 0.0
                        asset_variance = portable_variance(asset_sample)
                    asset_std = math.sqrt(asset_variance)
                    btc_std = math.sqrt(btc_variance)
                    if asset_std <= _EPSILON or btc_std <= _EPSILON:
                        continue
                    value = _correlation_from_variances(
                        asset_sample,
                        btc_sample,
                        asset_variance,
                        btc_variance,
                        means=(asset_mean, btc_mean) if native_history else None,
                    )
                    value = float(np.clip(value, -1.0, 1.0))
                values[index, symbol_index] = value
                valid[index, symbol_index] = True
                source_age_hours[index, symbol_index] = max(
                    float(ages[index, symbol_index]),
                    float(ages[index, btc_index]),
                )
        return CrossAssetFeatureEvents(
            values=values, valid=valid, source_age_hours=source_age_hours
        )

    # Cross-sectional momentum rank. Histories are advanced only on each asset's
    # newly available native event, then ranked at rows with at least one event.
    histories: list[list[float]] = [[] for _ in range(n_symbols)]
    native_history = (
        type(spec) is FeatureSpec
        and type(spec.lookback) is int
        and type(spec.min_periods) is int
    )
    sum_history = _sum_owned_float_history if native_history else portable_sum
    for index in range(n_bars):
        current = event_mask[index]
        for symbol_index in np.flatnonzero(current):
            momentum_history = histories[int(symbol_index)]
            momentum_history.append(float(returns[index, symbol_index]))
            if len(momentum_history) > spec.lookback:
                del momentum_history[0]
        eligible = np.asarray(
            [len(history) >= spec.min_periods for history in histories], dtype=np.bool_
        )
        eligible &= current
        indices = np.flatnonzero(eligible)
        if indices.size == 0:
            continue
        momentum = np.asarray(
            [sum_history(histories[int(symbol_index)]) for symbol_index in indices],
            dtype=np.float64,
        )
        values[index, indices] = _normalized_ranks(momentum)
        valid[index, indices] = True
        source_age_hours[index, indices] = float(np.max(ages[index, indices]))
    return CrossAssetFeatureEvents(
        values=values, valid=valid, source_age_hours=source_age_hours
    )


__all__ = [
    "CROSS_ASSET_FEATURE_KINDS",
    "CrossAssetFeatureEvents",
    "calculate_cross_asset_feature_events",
]
