"""Causal native-timeframe feature calculation and base-clock alignment."""

from __future__ import annotations

from collections import deque
from datetime import datetime

import numpy as np

from trade_rl.data._timestamps import _datetime64_values_to_ns_exact
from trade_rl.data.contracts import (
    FeatureKind,
    FeatureSpec,
    InstrumentContract,
    timeframe_hours,
)
from trade_rl.data.features import calculate_feature_events
from trade_rl.data.native_clock import NativeBarClock, _native_unmasked_array
from trade_rl.data.source import NEVER_PUBLISHED_AT, RawMarketSeries
from trade_rl.data.timestamps import utc_timestamp_ns

_NS_PER_HOUR = 3_600_000_000_000
# Smallest valid ``datetime64[ns]`` (``NaT`` is the int64 minimum): an absent
# row never raises the dependency availability of an event.
_NO_DEPENDENCY_AT = np.datetime64(np.iinfo(np.int64).min + 1, "ns")
# Bound temporary base-row arrays independently of the history length.
_ALIGNMENT_BATCH_ROWS = 8192
_AlignedFeatureColumns = tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None
]


def _utc_datetime64(value: datetime) -> np.datetime64:
    return np.datetime64(utc_timestamp_ns(value), "ns")


def _validate_regular_native_series(raw: RawMarketSeries, timeframe: str) -> None:
    expected_step = int(round(timeframe_hours(timeframe) * _NS_PER_HOUR))
    # RawMarketSeries stores exact, immutable native-endian datetime64[ns].
    # Check the stored invariant instead of casting potentially corrupted data.
    stored = raw.timestamps
    if (
        type(stored) is not np.ndarray
        or stored.dtype != np.dtype("datetime64[ns]")
        or stored.ndim != 1
        or not stored.size
        or np.any(np.isnat(stored))
    ):
        raise ValueError(
            "native market timestamps must be finite, nonempty datetime64[ns]"
        )
    timestamps = stored.view(np.int64)
    if np.any(timestamps[1:] <= timestamps[:-1]) or np.any(
        np.diff(timestamps) != expected_step
    ):
        raise ValueError(
            f"native {timeframe} market series must be complete and exactly regular"
        )


def _active_mask(raw: RawMarketSeries, contract: InstrumentContract) -> np.ndarray:
    active = raw.timestamps >= _utc_datetime64(contract.listed_at)
    if contract.delisted_at is not None:
        active &= raw.timestamps < _utc_datetime64(contract.delisted_at)
    return active


def _native_events(
    spec: FeatureSpec,
    raw: RawMarketSeries,
    contract: InstrumentContract,
    *,
    active: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    assert raw.available_at is not None
    # Sentinel consistency is an input invariant, even during warm-up.
    if np.any(raw.tradable & (raw.available_at == NEVER_PUBLISHED_AT)):
        raise ValueError("tradable native row is never-published")
    if active is None:
        active = _active_mask(raw, contract)
    assert raw.funding_available is not None
    values, valid, source_start = calculate_feature_events(
        spec,
        open_price=raw.open,
        high=raw.high,
        low=raw.low,
        close=raw.close,
        volume=raw.volume,
        funding_rate=raw.funding_rate,
        funding_available=raw.funding_available,
        # A native row has no separate presence field: ``tradable=False`` is a
        # placeholder for a missing native bar. Every spec treats it as absent,
        # exactly like a missing base row, so no window bridges the gap and
        # warm-up restarts on the next present bar.
        row_present=raw.tradable,
        active=active,
    )
    # An absent native row contributes to no value: gap-tolerant kinds (e.g. the
    # volume z-score) sample only present rows inside a window that may still
    # contain the placeholder. Its (never-published) availability must therefore
    # not enter the dependency maximum of an event that did not use it.
    contributing = np.where(raw.tradable, raw.available_at, _NO_DEPENDENCY_AT)
    available_at = _dependency_available_at(contributing, valid, source_start)
    if np.any(available_at[valid] == NEVER_PUBLISHED_AT):
        raise ValueError("native feature event depends on a never-published row")
    return values, valid, available_at


def _nondecreasing_publications(raw_ns: np.ndarray) -> bool:
    """Check all adjacent signed-ns pairs with bounded temporary storage."""
    for begin in range(1, len(raw_ns), _ALIGNMENT_BATCH_ROWS):
        end = min(begin + _ALIGNMENT_BATCH_ROWS, len(raw_ns))
        if np.any(raw_ns[begin:end] < raw_ns[begin - 1 : end - 1]):
            return False
    return True


def _dependency_available_at(
    raw_available_at: np.ndarray,
    valid: np.ndarray,
    source_start: np.ndarray,
) -> np.ndarray:
    """Exact range maxima; linear for the maintained nondecreasing starts.

    RawMarketSeries has already excluded NaT and normalized timestamps to ns.
    Compare integer timestamps to avoid repeated datetime conversion. For a
    nondecreasing publication prefix, select each valid event's own publication
    after checking its start. Otherwise use the exact deque maximum; a decreasing
    dependency start requires rebuilding the queue, not forgetting older bars.
    """

    available_at = np.full(
        len(raw_available_at), np.datetime64("NaT", "ns"), dtype="datetime64[ns]"
    )
    raw_ns = raw_available_at.view(np.int64)
    result_ns = available_at.view(np.int64)
    events = np.flatnonzero(valid)
    if not events.size:
        return available_at
    # In a nondecreasing publication clock the last member is the exact
    # maximum of every nonempty dependency range, even with backward starts.
    # Check all adjacent pairs, including chunk boundaries; late publications
    # and absent-row sentinels may violate monotonicity. Keep the deque path.
    if (
        type(raw_available_at) is np.ndarray
        and raw_available_at.dtype == np.dtype("datetime64[ns]")
        and raw_available_at.ndim == 1
        and type(valid) is np.ndarray
        and valid.dtype == np.dtype(np.bool_)
        and valid.shape == raw_available_at.shape
        and type(source_start) is np.ndarray
        and source_start.dtype == np.dtype(np.int64)
        and source_start.shape == raw_available_at.shape
        and _nondecreasing_publications(raw_ns[: int(events[-1]) + 1])
    ):
        for begin in range(0, len(events), _ALIGNMENT_BATCH_ROWS):
            indices = events[begin : begin + _ALIGNMENT_BATCH_ROWS]
            starts = source_start[indices]
            if np.any(starts < 0) or np.any(starts > indices):
                raise ValueError("feature source range is invalid")
            result_ns[indices] = raw_ns[indices]
        return available_at

    candidates: deque[int] = deque()
    cursor = 0
    previous_start = 0
    for event in events:
        index = int(event)
        start = int(source_start[index])
        if start < 0 or start > index:
            raise ValueError("feature source range is invalid")
        if start < previous_start:
            candidates.clear()
            cursor = start
        while candidates and candidates[0] < start:
            candidates.popleft()
        cursor = max(cursor, start)
        while cursor <= index:
            while candidates and raw_ns[candidates[-1]] <= raw_ns[cursor]:
                candidates.pop()
            candidates.append(cursor)
            cursor += 1
        result_ns[index] = raw_ns[candidates[0]]
        previous_start = start
    return available_at


def align_native_feature(
    spec: FeatureSpec,
    raw: RawMarketSeries,
    contract: InstrumentContract,
    base_timestamps: np.ndarray,
    base_active: np.ndarray,
    *,
    timeframe: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calculate on the native clock and causally align to the base clock.

    The direct caller supplies an ordered decision grid and boolean activity
    mask. Instrument lifetime additionally limits all decision rows.
    """

    base, active = _decision_grid(base_timestamps, base_active)
    listed, delisted = _clocked_lifetime(contract)
    decision_active = active & (base >= listed)
    if delisted is not None:
        decision_active &= base < delisted
    values, available, ages, staleness, _ = _align_native_feature_events(
        spec, raw, contract, base, decision_active, timeframe=timeframe
    )
    return values, available, ages, staleness


def _align_native_feature_events(
    spec: FeatureSpec,
    raw: RawMarketSeries,
    contract: InstrumentContract,
    base_timestamps: np.ndarray,
    base_active: np.ndarray,
    *,
    timeframe: str,
    include_event_indices: bool = False,
) -> _AlignedFeatureColumns:
    _validate_regular_native_series(raw, timeframe)
    return _align_published_events(
        spec.max_staleness_hours,
        raw.timestamps,
        _native_events(spec, raw, contract),
        base_timestamps,
        base_active,
        include_event_indices=include_event_indices,
    )


def align_clocked_native_feature(
    spec: FeatureSpec,
    raw: RawMarketSeries,
    contract: InstrumentContract,
    base_timestamps: np.ndarray,
    base_active: np.ndarray,
    *,
    clock: NativeBarClock,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Align price/volume features from an explicit complete native close grid.

    The clock is supplied separately: no legacy FeatureSpec timeframe or
    Dataset identity is changed. Bar-index windows keep their existing meaning;
    age and staleness are elapsed hours. A bar crossing the listing boundary
    cannot contribute to warm-up, and a decision at or after delisting cannot
    use stale features. Source identity, complete publication evidence and
    the clock must be bound externally before persisting or using a feature.
    This is not provider finality, cross-asset or funding-event admission.
    """
    if type(clock) is not NativeBarClock:
        raise ValueError("clock must be a NativeBarClock")
    if spec.timeframe is not None:
        raise ValueError("explicit clock requires no legacy feature timeframe")
    if spec.kind in {
        FeatureKind.FUNDING_BPS,
        FeatureKind.FUNDING_CHANGE,
        FeatureKind.FUNDING_ZSCORE,
        FeatureKind.RELATIVE_RETURN_TO_BTC,
        FeatureKind.ROLLING_CORRELATION_TO_BTC,
        FeatureKind.ROLLING_BETA_TO_BTC,
        FeatureKind.CROSS_SECTIONAL_MOMENTUM_RANK,
        FeatureKind.CROSS_ASSET_DISPERSION,
    }:
        raise ValueError(
            "explicit native clock supports only single-instrument price/volume features"
        )
    starts, closes = clock.interval_bounds(raw.timestamps)
    base, active = _decision_grid(base_timestamps, base_active)
    listed, delisted = _clocked_lifetime(contract)
    native_active = _complete_lifetime_mask(starts, closes, listed, delisted)
    decision_active = active & (base >= listed)
    if delisted is not None:
        decision_active &= base < delisted
    return _align_events(
        spec,
        raw,
        _native_events(spec, raw, contract, active=native_active),
        base,
        decision_active,
    )


def _decision_grid(
    timestamps: np.ndarray, active_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    base = _datetime64_values_to_ns_exact(
        _native_unmasked_array(timestamps, field_name="base timestamps")
    )
    active = _native_unmasked_array(active_mask, field_name="base active")
    if base.ndim != 1 or not base.size or np.any(base[1:] <= base[:-1]):
        raise ValueError("base timestamps must be nonempty and strictly increasing")
    if active.dtype != np.dtype(np.bool_) or active.shape != base.shape:
        raise ValueError("base active must be a matching boolean array")
    return base, active


def _clocked_lifetime(
    contract: InstrumentContract,
) -> tuple[np.datetime64, np.datetime64 | None]:
    return (
        _utc_datetime64(contract.listed_at),
        None if contract.delisted_at is None else _utc_datetime64(contract.delisted_at),
    )


def _complete_lifetime_mask(
    starts: np.ndarray,
    closes: np.ndarray,
    listed: np.datetime64,
    delisted: np.datetime64 | None,
) -> np.ndarray:
    active = starts >= listed
    if delisted is not None:
        active &= closes < delisted
    return active


def _align_events(
    spec: FeatureSpec,
    raw: RawMarketSeries,
    events: tuple[np.ndarray, np.ndarray, np.ndarray],
    base_timestamps: np.ndarray,
    base_active: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return _align_event_values(
        spec.max_staleness_hours, raw, events, base_timestamps, base_active
    )


def _align_event_values(
    max_staleness_hours: float,
    raw: RawMarketSeries,
    events: tuple[np.ndarray, np.ndarray, np.ndarray],
    base_timestamps: np.ndarray,
    base_active: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    values, available, ages, staleness, _ = _align_published_events(
        max_staleness_hours, raw.timestamps, events, base_timestamps, base_active
    )
    return values, available, ages, staleness


def _align_published_events(
    max_staleness_hours: float,
    event_timestamps: np.ndarray,
    events: tuple[np.ndarray, np.ndarray, np.ndarray],
    base_timestamps: np.ndarray,
    base_active: np.ndarray,
    *,
    include_event_indices: bool = False,
) -> _AlignedFeatureColumns:
    """As-of align events by publication time; age is measured from event close.

    ``event_timestamps`` must be strictly increasing event close times. The
    base builder passes its own decision clock here so a late-published base
    row is used from its publication onward, exactly as on the native path.
    """
    # Multiple columns from a single native event share one publication frontier.
    event_values, event_valid, event_available_at = events
    values = np.zeros((len(base_timestamps), *event_values.shape[1:]), dtype=np.float64)
    available = np.zeros(len(base_timestamps), dtype=np.bool_)
    age_hours = np.full(len(base_timestamps), max_staleness_hours, dtype=np.float64)
    staleness = np.ones(len(base_timestamps), dtype=np.float64)
    # Only the private cross-asset return channel needs the exact identity.
    event_indices = (
        np.full(len(base_timestamps), -1, dtype=np.int64)
        if include_event_indices
        else None
    )

    valid_indices = np.flatnonzero(event_valid)
    if valid_indices.size == 0:
        return values, available, age_hours, staleness, event_indices

    event_time_ns = event_timestamps.astype("datetime64[ns]", copy=False).view(np.int64)
    availability_ns = event_available_at.astype("datetime64[ns]", copy=False).view(
        np.int64
    )
    order = valid_indices[np.argsort(availability_ns[valid_indices], kind="stable")]
    publication_ns = availability_ns[order]
    # RawMarketSeries close times are strictly increasing, so the largest
    # event index among the published prefix is the latest *close*, not
    # necessarily the most recently received event.
    latest_by_publication = np.maximum.accumulate(order)
    base_ns = base_timestamps.astype("datetime64[ns]", copy=False).view(np.int64)

    previous_frontier = np.iinfo(np.int64).min
    for begin in range(0, len(base_ns), _ALIGNMENT_BATCH_ROWS):
        end = min(begin + _ALIGNMENT_BATCH_ROWS, len(base_ns))
        times = base_ns[begin:end]
        # The legacy cursor never retreats, even for an inactive row.
        # Explicit-clock callers already validate strictly increasing times.
        frontier = np.maximum.accumulate(times)
        np.maximum(frontier, previous_frontier, out=frontier)
        previous_frontier = frontier[-1]
        ranks = np.searchsorted(publication_ns, frontier, side="right")
        active_rows = np.flatnonzero(
            (ranks > 0) & np.asarray(base_active[begin:end], dtype=np.bool_)
        )
        if not active_rows.size:
            continue
        selected = latest_by_publication[ranks[active_rows] - 1]
        observed = times[active_rows]
        event_close = event_time_ns[selected]
        # Subtract ordered signed timestamps in uint64: the mathematical
        # magnitude may exceed int64, including across the Unix epoch.
        # Convert that exact magnitude to float only after the subtraction.
        age = (
            np.maximum(observed, event_close).view(np.uint64)
            - np.minimum(observed, event_close).view(np.uint64)
        ).astype(np.float64)
        age[observed < event_close] *= -1.0
        age /= _NS_PER_HOUR
        if np.any(age < -1e-12):
            raise ValueError("native feature event appears before its event timestamp")
        rows = begin + active_rows
        age_hours[rows] = age
        with np.errstate(over="ignore"):
            staleness[rows] = np.minimum(age / max_staleness_hours, 1.0)
        fresh = age <= max_staleness_hours + 1e-12
        values[rows[fresh]] = event_values[selected[fresh]]
        available[rows[fresh]] = True
        if event_indices is not None:
            event_indices[rows[fresh]] = selected[fresh]

    return values, available, age_hours, staleness, event_indices


__all__ = ["align_clocked_native_feature", "align_native_feature"]
