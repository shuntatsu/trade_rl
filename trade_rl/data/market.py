"""Validated in-memory market dataset used by research and simulation."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from fractions import Fraction
from numbers import Integral

import numpy as np

from trade_rl._validation import require_sha256, require_unique_non_empty
from trade_rl.data._array_owners import require_unmasked_array_owners
from trade_rl.data._timestamps import _datetime64_values_to_ns_exact
from trade_rl.data.contracts import MarketCalendarKind, VolumeUnit
from trade_rl.data.identity import (
    MARKET_DATASET_IDENTITY_SCHEMA,
    MARKET_DATASET_IDENTITY_SCHEMA_V7,
    MARKET_DATASET_IDENTITY_SCHEMA_V8,
    MARKET_DATASET_IDENTITY_SCHEMA_V9,
    MARKET_DATASET_IDENTITY_SCHEMA_V10,
    canonical_identity_json,
    compute_market_dataset_id,
    parse_identity_json,
)
from trade_rl.data.native_clock import NativeBarClock, NativeClockKind
from trade_rl.data.native_execution_clock import (
    calendar_month_clock_payload,
    calendar_month_execution_frequency,
    execution_clock_payload,
    fixed_execution_frequency,
    frequency_payload,
)

_HOURS_PER_YEAR = 365.0 * 24.0
_NS_PER_HOUR = 3_600_000_000_000
_ZERO_DIGEST = "0" * 64


_CROSS_ASSET_GLOBAL_PREFIX = "xa_"  # Reserved for external market-context features.
_CROSS_ASSET_VINTAGE_BASIS = "latest_vintage_at_capture_not_first_release"
_CROSS_ASSET_OVERLAY_SCHEMA = "cross_asset_global_overlay_v3"
_CROSS_ASSET_RECEIPT_FIELDS = frozenset(
    {
        "schema",
        "feature_set",
        "definitions_digest",
        "input_digest",
        "names",
        "normalizer_digest",
        "series_present",
        "opt_in_series",
        "vintage_basis",
        "strict_point_in_time_verified",
        "latest_vintage_series",
        "accept_revision_hindsight",
        "revision_hindsight_series",
    }
)


def _elapsed_search_duration_ns(hours: float) -> int:
    """Round as before, capping only beyond every representable timestamp span."""
    scaled = float(hours) * _NS_PER_HOUR
    # A distance of 2**64 ns exceeds the entire signed-ns timestamp domain.
    # It suffices for a search bound and also avoids rounding positive infinity.
    if scaled >= 1 << 64:
        return 1 << 64
    return round(scaled)


def _validate_cross_asset_global_provenance(
    names: Sequence[str], payload: Mapping[str, object]
) -> None:
    # Dataset identity is a content digest, not source authentication. A
    # truncated or forged receipt must not turn retrospective inputs into PIT.
    selected_names = [
        name[len(_CROSS_ASSET_GLOBAL_PREFIX) :]
        for name in names
        if name.startswith(_CROSS_ASSET_GLOBAL_PREFIX)
    ]
    if not selected_names:
        return

    overlay = payload.get("cross_asset_overlay")
    if not isinstance(overlay, dict) or set(overlay) != _CROSS_ASSET_RECEIPT_FIELDS:
        raise ValueError("cross-asset source provenance must be complete")
    if (
        overlay["schema"] != _CROSS_ASSET_OVERLAY_SCHEMA
        or overlay["vintage_basis"] != _CROSS_ASSET_VINTAGE_BASIS
        or overlay["strict_point_in_time_verified"] is not False
        or overlay["accept_revision_hindsight"] is not True
        or type(overlay["names"]) is not list
        or overlay["names"] != selected_names
        or not all(isinstance(name, str) and name for name in selected_names)
    ):
        raise ValueError("cross-asset source provenance cannot claim verified PIT")
    if (
        not isinstance(overlay["feature_set"], str)
        or not overlay["feature_set"]
        or not all(
            isinstance(overlay[field], str)
            and len(overlay[field]) == 64
            and all(character in "0123456789abcdef" for character in overlay[field])
            for field in ("definitions_digest", "input_digest")
        )
    ):
        raise ValueError("cross-asset source provenance requires source digests")
    normalizer_digest = overlay["normalizer_digest"]
    if normalizer_digest is not None and (
        not isinstance(normalizer_digest, str)
        or len(normalizer_digest) != 64
        or any(character not in "0123456789abcdef" for character in normalizer_digest)
    ):
        raise ValueError("cross-asset source provenance has invalid normalizer digest")
    for series_field in (
        "series_present",
        "opt_in_series",
        "latest_vintage_series",
        "revision_hindsight_series",
    ):
        series = overlay[series_field]
        if (
            not isinstance(series, list)
            or any(not isinstance(name, str) or not name for name in series)
            or len(set(series)) != len(series)
        ):
            raise ValueError("cross-asset source provenance has invalid series")
    if not overlay["latest_vintage_series"] or not set(
        overlay["revision_hindsight_series"]
    ).issubset(set(overlay["latest_vintage_series"])):
        raise ValueError("cross-asset source provenance has mismatched series")


def _readonly_array(
    value: np.ndarray,
    *,
    dtype: np.dtype[np.generic] | None = None,
) -> np.ndarray:
    contiguous = np.ascontiguousarray(np.asarray(value, dtype=dtype))
    return np.frombuffer(
        contiguous.tobytes(order="C"),
        dtype=contiguous.dtype,
    ).reshape(contiguous.shape)


def _datetime64_ns_array(value: np.ndarray, *, field_name: str) -> np.ndarray:
    source = np.asarray(value)
    if not np.issubdtype(source.dtype, np.datetime64):
        raise ValueError(f"{field_name} must use a datetime64 dtype")
    if np.isnat(source).any():
        raise ValueError(f"{field_name} must not contain NaT")
    try:
        normalized = _datetime64_values_to_ns_exact(source)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(
            f"{field_name} must be exactly representable as datetime64[ns]"
        ) from error
    return _readonly_array(normalized, dtype=np.dtype("datetime64[ns]"))


def _session_close_frequency(timestamp_ns: np.ndarray) -> Fraction:
    """Observed ACT/365F frequency from a validated ordered close grid."""
    return Fraction(
        (len(timestamp_ns) - 1) * 365 * 24 * _NS_PER_HOUR,
        int(timestamp_ns[-1]) - int(timestamp_ns[0]),
    )


def _optional_array(
    value: np.ndarray | None,
    *,
    shape: tuple[int, ...],
    dtype: np.dtype[np.generic],
    default: float | bool,
    field_name: str,
) -> np.ndarray:
    if value is None:
        array = np.full(shape, default, dtype=dtype)
    else:
        array = np.asarray(value, dtype=dtype)
        if array.shape != shape:
            raise ValueError(f"{field_name} shape does not match the dataset")
    return _readonly_array(array, dtype=dtype)


@dataclass(frozen=True, slots=True)
class MarketDataset:
    """Shape-checked market arrays bound to one content identity.

    Timestamps represent bar close times. A decision made from row ``t`` may first
    execute at the open stored in row ``t + 1``. Continuous datasets require an
    exactly regular cadence. Session datasets may contain overnight, weekend and
    holiday gaps while preserving strictly increasing timestamps. An explicit
    native_clock selects the distinct v8 fixed-grid or v9 UTC-month contract.
    Explicit session_open_at selects v10 with variable processing durations.
    All three bind an exact rational frequency.
    No legacy calendar or integer cadence is reinterpreted.
    """

    dataset_id: str
    symbols: tuple[str, ...]
    timestamps: np.ndarray
    features: np.ndarray
    global_features: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    funding_rate: np.ndarray
    tradable: np.ndarray
    feature_available: np.ndarray
    feature_names: tuple[str, ...]
    global_feature_names: tuple[str, ...]
    periods_per_year: int | Fraction
    calendar_kind: MarketCalendarKind | str = MarketCalendarKind.CONTINUOUS
    nominal_bar_hours: float | None = None
    funding_event_count: np.ndarray | None = None
    feature_staleness_hours: np.ndarray | None = None
    feature_missing_reason: np.ndarray | None = None
    global_feature_available: np.ndarray | None = None
    global_feature_staleness_hours: np.ndarray | None = None
    global_feature_missing_reason: np.ndarray | None = None
    fee_rate: np.ndarray | None = None
    maker_fee_rate: np.ndarray | None = None
    taker_fee_rate: np.ndarray | None = None
    spread_rate: np.ndarray | None = None
    max_participation_rate: np.ndarray | None = None
    minimum_notional: np.ndarray | None = None
    lot_size: np.ndarray | None = None
    tick_size: np.ndarray | None = None
    borrow_available: np.ndarray | None = None
    borrow_rate: np.ndarray | None = None
    funding_due: np.ndarray | None = None
    asset_active: np.ndarray | None = None
    buy_allowed: np.ndarray | None = None
    sell_allowed: np.ndarray | None = None
    mark_price: np.ndarray | None = None
    index_price: np.ndarray | None = None
    dividend: np.ndarray | None = None
    split_factor: np.ndarray | None = None
    delisting_recovery: np.ndarray | None = None
    cash_rate: np.ndarray | None = None
    # Point-in-time dataset identity and volume semantics. ``symbol_active`` is
    # the causal-data name for ``asset_active``; both are resolved to the same
    # immutable mask.
    symbol_active: np.ndarray | None = None
    information_available: np.ndarray | None = None
    available_at: np.ndarray | None = None
    feature_staleness: np.ndarray | None = None
    volume_units: tuple[VolumeUnit, ...] = ()
    contract_multipliers: np.ndarray | None = None
    feature_config_digest: str = _ZERO_DIGEST
    normalization_digest: str = _ZERO_DIGEST
    identity_payload_json: str | None = None
    # Present only for identity v7 datasets that bind event-price funding
    # economics separately from the legacy rate-at-bar-mark calculation.
    funding_price_rate: np.ndarray | None = None
    native_clock: NativeBarClock | None = None
    session_open_at: np.ndarray | None = None
    _timestamp_ns: np.ndarray = field(init=False, repr=False)
    _bar_duration_ns: int | None = field(init=False, repr=False)
    _nominal_bar_hours: float | None = field(init=False, repr=False)
    _information_is_immediate: bool = field(init=False, repr=False)
    _eligibility_invalid_prefix: np.ndarray = field(init=False, repr=False)
    _feature_invalid_prefix: np.ndarray = field(init=False, repr=False)
    _eligibility_active_source: np.ndarray = field(init=False, repr=False)
    _eligibility_tradable_source: np.ndarray = field(init=False, repr=False)
    _eligibility_available_source: np.ndarray = field(init=False, repr=False)
    _eligibility_feature_source: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Check all constructor arrays, including optional economics and aliases,
        # before any conversion or comparison can discard explicit missingness.
        # Only inspect native owner links; existing non-array coercions remain.
        for descriptor in fields(self):
            if descriptor.init:
                value = getattr(self, descriptor.name)
                if issubclass(type(value), np.ndarray) or type(value) is memoryview:
                    require_unmasked_array_owners(value, field_name=descriptor.name)
        require_sha256(self.dataset_id, field="dataset_id")
        require_sha256(self.feature_config_digest, field="feature_config_digest")
        require_sha256(self.normalization_digest, field="normalization_digest")
        symbols = require_unique_non_empty(self.symbols, field="symbols")
        feature_names = require_unique_non_empty(
            self.feature_names,
            field="feature_names",
        )
        global_names = require_unique_non_empty(
            self.global_feature_names,
            field="global_feature_names",
        )
        periods_per_year: object = self.periods_per_year
        if self.native_variable_session:
            if type(periods_per_year) is not Fraction or periods_per_year <= 0:
                raise ValueError(
                    "variable session requires exact rational annual frequency"
                )
        elif self.native_clock is None:
            if (
                isinstance(periods_per_year, bool)
                or not isinstance(periods_per_year, Integral)
                or periods_per_year <= 0
            ):
                raise ValueError("periods_per_year must be a positive integer")
            object.__setattr__(self, "periods_per_year", int(periods_per_year))
        else:
            if type(self.native_clock) is not NativeBarClock:
                raise ValueError("expected a native execution clock")
            expected_frequency = (
                None
                if self.native_calendar_month
                else fixed_execution_frequency(self.native_clock)
            )
            if (
                type(periods_per_year) is not Fraction
                or periods_per_year <= 0
                or (
                    expected_frequency is not None
                    and periods_per_year != expected_frequency
                )
            ):
                raise ValueError(
                    "native clock requires its exact rational annual frequency"
                )
            if (
                self.available_at is None
                or self.funding_price_rate is None
                or self.funding_due is None
                or self.funding_event_count is None
            ):
                raise ValueError(
                    "native clock requires explicit availability and funding evidence"
                )
        try:
            calendar_kind = MarketCalendarKind(self.calendar_kind)
        except ValueError as error:
            raise ValueError("calendar_kind is not supported") from error
        if self.native_variable_session:
            if (
                calendar_kind is not MarketCalendarKind.SESSION
                or self.native_clock is not None
                or self.nominal_bar_hours is not None
            ):
                raise ValueError(
                    "variable session excludes a native clock or nominal bar duration"
                )
            if (
                self.available_at is None
                or self.funding_price_rate is None
                or self.funding_due is None
                or self.funding_event_count is None
            ):
                raise ValueError(
                    "variable session requires explicit availability and funding evidence"
                )
        if self.native_clock is not None or (
            calendar_kind is MarketCalendarKind.SESSION
            and self.funding_price_rate is not None
        ):
            # Event-priced sessions use the same strict supplied evidence as
            # native clocks. NaN and numeric masks must not become true.
            for name in (
                "tradable",
                "feature_available",
                "global_feature_available",
                "borrow_available",
                "asset_active",
                "symbol_active",
                "buy_allowed",
                "sell_allowed",
                "information_available",
            ):
                mask = getattr(self, name)
                if mask is None and name not in ("tradable", "feature_available"):
                    continue
                if type(mask) is not np.ndarray or mask.dtype != np.dtype(np.bool_):
                    raise ValueError(
                        f"native clock requires boolean {name} evidence"
                        if self.native_clock is not None
                        else f"event-priced session requires boolean {name} evidence"
                    )
            # Validate supplied funding evidence before the int32/bool coercion.
            if (
                self.funding_event_count is not None
                and (
                    type(self.funding_event_count) is not np.ndarray
                    or self.funding_event_count.dtype.kind not in "iu"
                    or np.any(self.funding_event_count < 0)
                    or np.any(self.funding_event_count > np.iinfo(np.int32).max)
                )
            ) or (
                self.funding_due is not None
                and (
                    type(self.funding_due) is not np.ndarray
                    or self.funding_due.dtype != np.dtype(np.bool_)
                )
            ):
                raise ValueError(
                    "native clock requires exact integer funding counts and boolean due flags"
                    if self.native_clock is not None
                    else "event-priced session requires exact integer funding counts and boolean due flags"
                )

        timestamps = _readonly_array(self.timestamps)
        features = _readonly_array(self.features, dtype=np.dtype(np.float32))
        global_features = _readonly_array(
            self.global_features,
            dtype=np.dtype(np.float32),
        )
        open_price = _readonly_array(self.open, dtype=np.dtype(np.float64))
        high = _readonly_array(self.high, dtype=np.dtype(np.float64))
        low = _readonly_array(self.low, dtype=np.dtype(np.float64))
        close = _readonly_array(self.close, dtype=np.dtype(np.float64))
        volume = _readonly_array(self.volume, dtype=np.dtype(np.float64))
        funding = _readonly_array(self.funding_rate, dtype=np.dtype(np.float64))
        tradable = _readonly_array(self.tradable, dtype=np.dtype(np.bool_))
        feature_available = _readonly_array(
            self.feature_available,
            dtype=np.dtype(np.bool_),
        )

        if timestamps.ndim != 1:
            raise ValueError("timestamps must be one-dimensional")
        if not np.issubdtype(timestamps.dtype, np.datetime64):
            raise ValueError("timestamps must use a datetime64 dtype")
        normalized_timestamps = _datetime64_ns_array(
            timestamps,
            field_name="timestamps",
        )
        timestamp_ns = _readonly_array(
            normalized_timestamps.astype(np.int64),
            dtype=np.dtype(np.int64),
        )
        n_bars = timestamp_ns.shape[0]
        n_symbols = len(symbols)
        if n_bars < 3:
            raise ValueError("market dataset requires at least three bars")
        if np.any(timestamp_ns[1:] <= timestamp_ns[:-1]):
            raise ValueError("timestamps must be strictly increasing")
        deltas = np.diff(timestamp_ns)
        if np.any(deltas <= 0):
            raise ValueError(
                "timestamp intervals must be representable as positive nanoseconds"
            )

        bar_duration_ns: int | None
        session_open_at = self.session_open_at
        if session_open_at is not None:
            if type(session_open_at) is not np.ndarray or session_open_at.shape != (
                n_bars,
            ):
                raise ValueError(
                    "session open times must be a one-dimensional datetime64 array"
                )
            session_open_at = _datetime64_ns_array(
                session_open_at, field_name="session_open_at"
            )
            open_ns = session_open_at.view(np.int64)
            if np.any(open_ns % 1_000_000_000) or np.any(timestamp_ns % 1_000_000_000):
                raise ValueError(
                    "variable session requires whole-second opens and closes"
                )
            for index, (opened, closed) in enumerate(
                zip(open_ns, timestamp_ns, strict=True)
            ):
                duration = int(closed) - int(opened)
                if not 0 < duration <= 2**63 - 1:
                    raise ValueError(
                        "session open must precede its close by a representable duration"
                    )
                if index and int(opened) < int(timestamp_ns[index - 1]):
                    raise ValueError("session open overlaps the preceding bar")
            expected_frequency = _session_close_frequency(timestamp_ns)
            if periods_per_year != expected_frequency:
                raise ValueError(
                    "variable session frequency must match observed close-to-close elapsed time"
                )
            bar_duration_ns = None
            nominal_bar_hours = None
        elif self.native_clock is not None:
            if calendar_kind is not MarketCalendarKind.CONTINUOUS:
                raise ValueError("native fixed execution requires a continuous market")
            starts, ends = self.native_clock.interval_bounds(normalized_timestamps)
            if self.native_calendar_month:
                if (
                    self.nominal_bar_hours is not None
                    or self.periods_per_year
                    != calendar_month_execution_frequency(self.native_clock, ends)
                ):
                    raise ValueError(
                        "calendar month requires its exact observed frequency and no nominal bar hours"
                    )
                bar_duration_ns = None
                nominal_bar_hours = None
            else:
                bar_duration_ns = int(ends[0].astype(np.int64)) - int(
                    starts[0].astype(np.int64)
                )
                nominal_bar_hours = bar_duration_ns / _NS_PER_HOUR
                if (
                    self.nominal_bar_hours is not None
                    and self.nominal_bar_hours != nominal_bar_hours
                ):
                    raise ValueError(
                        "nominal_bar_hours differs from explicit native clock"
                    )
        elif calendar_kind is MarketCalendarKind.CONTINUOUS:
            if not np.all(deltas == deltas[0]):
                raise ValueError(
                    "continuous timestamps must use an exactly regular cadence"
                )
            bar_duration_ns = int(deltas[0])
            # The legacy frequency is an integer contract, not an approximate
            # annualization of a native calendar clock. Check exact ns before
            # converting any duration to floating-point hours.
            expected_periods, remainder = divmod(
                365 * 24 * _NS_PER_HOUR, bar_duration_ns
            )
            if remainder:
                raise ValueError("timestamp cadence does not resolve to annual periods")
            if self.periods_per_year != expected_periods:
                raise ValueError("periods_per_year does not match timestamp cadence")
            nominal_bar_hours = bar_duration_ns / _NS_PER_HOUR
        else:
            bar_duration_ns = None
            if self.nominal_bar_hours is None:
                nominal_bar_hours = float(np.min(deltas)) / _NS_PER_HOUR
            else:
                nominal_bar_hours = float(self.nominal_bar_hours)
            if not math.isfinite(nominal_bar_hours) or nominal_bar_hours <= 0.0:
                raise ValueError("nominal_bar_hours must be finite and positive")

        if features.shape != (n_bars, n_symbols, len(feature_names)):
            raise ValueError("features shape does not match bars, symbols, and names")
        if global_features.shape != (n_bars, len(global_names)):
            raise ValueError("global_features shape does not match bars and names")
        price_shape = (n_bars, n_symbols)
        for field_name, array in (
            ("open", open_price),
            ("high", high),
            ("low", low),
            ("close", close),
            ("volume", volume),
            ("funding_rate", funding),
        ):
            if array.shape != price_shape:
                raise ValueError(f"{field_name} shape does not match bars and symbols")
        if tradable.shape != price_shape:
            raise ValueError("tradable shape does not match bars and symbols")
        funding_event_count = _optional_array(
            self.funding_event_count,
            shape=price_shape,
            dtype=np.dtype(np.int32),
            default=0,
            field_name="funding_event_count",
        )
        if np.any(funding_event_count < 0):
            raise ValueError("funding_event_count must be non-negative")
        if np.any((funding_event_count > 0) & ~np.isfinite(funding)):
            raise ValueError("funding events require finite funding rates")
        if feature_available.shape != features.shape:
            raise ValueError("feature_available shape does not match features")

        event_times = np.broadcast_to(normalized_timestamps[:, None], price_shape)
        if self.available_at is None:
            available_at = _readonly_array(
                event_times,
                dtype=np.dtype("datetime64[ns]"),
            )
        else:
            available_source = np.asarray(self.available_at)
            if available_source.shape != price_shape:
                raise ValueError("available_at shape does not match bars and symbols")
            available_at = _datetime64_ns_array(
                available_source,
                field_name="available_at",
            )
        if available_at.shape != price_shape:
            raise ValueError("available_at shape does not match bars and symbols")
        available_ns = available_at.astype("datetime64[ns]").astype(np.int64)
        if np.any(available_ns == np.iinfo(np.int64).min):
            raise ValueError("available_at must not contain NaT")
        if np.any(available_at < event_times):
            raise ValueError("available_at cannot precede the event timestamp")

        for field_name, array in (
            ("features", features),
            ("global_features", global_features),
            ("open", open_price),
            ("high", high),
            ("low", low),
            ("close", close),
            ("volume", volume),
            ("funding_rate", funding),
        ):
            if not np.isfinite(array).all():
                raise ValueError(f"{field_name} must contain only finite values")
        if any(np.any(price <= 0.0) for price in (open_price, high, low, close)):
            raise ValueError("OHLC prices must be strictly positive")
        if np.any(volume < 0.0):
            raise ValueError("volume must be non-negative")
        if (
            np.any(low > high)
            or np.any(low > open_price)
            or np.any(low > close)
            or np.any(high < open_price)
            or np.any(high < close)
        ):
            raise ValueError("OHLC values violate bar price invariants")

        staleness = _optional_array(
            self.feature_staleness_hours,
            shape=features.shape,
            dtype=np.dtype(np.float32),
            default=0.0,
            field_name="feature_staleness_hours",
        )
        if not np.isfinite(staleness).all() or np.any(staleness < 0.0):
            raise ValueError("feature_staleness_hours must be finite and non-negative")
        feature_missing_reason = _optional_array(
            self.feature_missing_reason,
            shape=features.shape,
            dtype=np.dtype(np.int16),
            default=0,
            field_name="feature_missing_reason",
        )
        if np.any(feature_missing_reason < 0):
            raise ValueError("feature_missing_reason must be non-negative")
        global_available = _optional_array(
            self.global_feature_available,
            shape=global_features.shape,
            dtype=np.dtype(np.bool_),
            default=True,
            field_name="global_feature_available",
        )
        global_staleness = _optional_array(
            self.global_feature_staleness_hours,
            shape=global_features.shape,
            dtype=np.dtype(np.float32),
            default=0.0,
            field_name="global_feature_staleness_hours",
        )
        if not np.isfinite(global_staleness).all() or np.any(global_staleness < 0.0):
            raise ValueError(
                "global_feature_staleness_hours must be finite and non-negative"
            )
        global_missing_reason = _optional_array(
            self.global_feature_missing_reason,
            shape=global_features.shape,
            dtype=np.dtype(np.int16),
            default=0,
            field_name="global_feature_missing_reason",
        )
        if np.any(global_missing_reason < 0):
            raise ValueError("global_feature_missing_reason must be non-negative")
        fee_rate = _optional_array(
            self.fee_rate,
            shape=price_shape,
            dtype=np.dtype(np.float64),
            default=0.0,
            field_name="fee_rate",
        )
        maker_fee_rate = _optional_array(
            self.maker_fee_rate,
            shape=price_shape,
            dtype=np.dtype(np.float64),
            default=0.0,
            field_name="maker_fee_rate",
        )
        taker_fee_rate = _optional_array(
            self.taker_fee_rate,
            shape=price_shape,
            dtype=np.dtype(np.float64),
            default=0.0,
            field_name="taker_fee_rate",
        )
        spread_rate = _optional_array(
            self.spread_rate,
            shape=price_shape,
            dtype=np.dtype(np.float64),
            default=0.0,
            field_name="spread_rate",
        )
        participation = _optional_array(
            self.max_participation_rate,
            shape=price_shape,
            dtype=np.dtype(np.float64),
            default=1.0,
            field_name="max_participation_rate",
        )
        minimum_notional = _optional_array(
            self.minimum_notional,
            shape=price_shape,
            dtype=np.dtype(np.float64),
            default=0.0,
            field_name="minimum_notional",
        )
        lot_size = _optional_array(
            self.lot_size,
            shape=price_shape,
            dtype=np.dtype(np.float64),
            default=0.0,
            field_name="lot_size",
        )
        tick_size = _optional_array(
            self.tick_size,
            shape=price_shape,
            dtype=np.dtype(np.float64),
            default=0.0,
            field_name="tick_size",
        )
        borrow_available = _optional_array(
            self.borrow_available,
            shape=price_shape,
            dtype=np.dtype(np.bool_),
            default=True,
            field_name="borrow_available",
        )
        borrow_rate = _optional_array(
            self.borrow_rate,
            shape=price_shape,
            dtype=np.dtype(np.float64),
            default=0.0,
            field_name="borrow_rate",
        )
        funding_due = _optional_array(
            self.funding_due,
            shape=price_shape,
            dtype=np.dtype(np.bool_),
            default=True,
            field_name="funding_due",
        )
        if self.asset_active is not None and self.symbol_active is not None:
            if not np.array_equal(self.asset_active, self.symbol_active):
                raise ValueError("asset_active and symbol_active must match")
        active_source = (
            self.asset_active if self.asset_active is not None else self.symbol_active
        )
        asset_active = _optional_array(
            active_source,
            shape=price_shape,
            dtype=np.dtype(np.bool_),
            default=True,
            field_name="asset_active",
        )
        information_available = _optional_array(
            self.information_available,
            shape=price_shape,
            dtype=np.dtype(np.bool_),
            default=False,
            field_name="information_available",
        )
        if self.information_available is None:
            information_available = _readonly_array(
                asset_active & (available_at <= event_times),
                dtype=np.dtype(np.bool_),
            )
        if np.any(tradable & ~asset_active):
            raise ValueError("tradable symbols must be active")
        if np.any(information_available & ~asset_active):
            raise ValueError("information cannot be available for inactive symbols")
        if np.any(information_available & (available_at > event_times)):
            raise ValueError("delayed information cannot be marked available on time")
        buy_allowed = _optional_array(
            self.buy_allowed,
            shape=price_shape,
            dtype=np.dtype(np.bool_),
            default=True,
            field_name="buy_allowed",
        )
        sell_allowed = _optional_array(
            self.sell_allowed,
            shape=price_shape,
            dtype=np.dtype(np.bool_),
            default=True,
            field_name="sell_allowed",
        )
        mark_price = (
            _optional_array(
                self.mark_price,
                shape=price_shape,
                dtype=np.dtype(np.float64),
                default=1.0,
                field_name="mark_price",
            )
            if self.mark_price is not None
            else close
        )
        funding_price_rate = (
            _optional_array(
                self.funding_price_rate,
                shape=price_shape,
                dtype=np.dtype(np.float64),
                default=0.0,
                field_name="funding_price_rate",
            )
            if self.funding_price_rate is not None
            else None
        )
        index_price = (
            _optional_array(
                self.index_price,
                shape=price_shape,
                dtype=np.dtype(np.float64),
                default=1.0,
                field_name="index_price",
            )
            if self.index_price is not None
            else close
        )
        dividend = _optional_array(
            self.dividend,
            shape=price_shape,
            dtype=np.dtype(np.float64),
            default=0.0,
            field_name="dividend",
        )
        split_factor = _optional_array(
            self.split_factor,
            shape=price_shape,
            dtype=np.dtype(np.float64),
            default=1.0,
            field_name="split_factor",
        )
        delisting_recovery = _optional_array(
            self.delisting_recovery,
            shape=price_shape,
            dtype=np.dtype(np.float64),
            default=1.0,
            field_name="delisting_recovery",
        )
        cash_rate = _optional_array(
            self.cash_rate,
            shape=(n_bars,),
            dtype=np.dtype(np.float64),
            default=0.0,
            field_name="cash_rate",
        )
        feature_staleness = _optional_array(
            self.feature_staleness,
            shape=features.shape,
            dtype=np.dtype(np.float32),
            default=0.0,
            field_name="feature_staleness",
        )
        if self.feature_staleness is None:
            feature_staleness = _readonly_array(
                np.where(feature_available, 0.0, 1.0),
                dtype=np.dtype(np.float32),
            )
        if (
            not np.isfinite(feature_staleness).all()
            or np.any(feature_staleness < 0.0)
            or np.any(feature_staleness > 1.0)
        ):
            raise ValueError("feature_staleness must be finite and within [0, 1]")
        if np.any((~feature_available) & (feature_staleness < 1.0)):
            raise ValueError("unavailable features must have maximum staleness")
        volume_units = (
            tuple(VolumeUnit.BASE_ASSET for _ in symbols)
            if not self.volume_units
            else tuple(VolumeUnit(value) for value in self.volume_units)
        )
        if len(volume_units) != n_symbols:
            raise ValueError("volume_units must match dataset symbols")
        contract_multipliers = _optional_array(
            self.contract_multipliers,
            shape=(n_symbols,),
            dtype=np.dtype(np.float64),
            default=1.0,
            field_name="contract_multipliers",
        )
        if not np.isfinite(contract_multipliers).all() or np.any(
            contract_multipliers <= 0.0
        ):
            raise ValueError("contract_multipliers must be finite and positive")
        for field_name, array in (
            ("fee_rate", fee_rate),
            ("maker_fee_rate", maker_fee_rate),
            ("taker_fee_rate", taker_fee_rate),
            ("spread_rate", spread_rate),
            ("minimum_notional", minimum_notional),
            ("lot_size", lot_size),
            ("tick_size", tick_size),
            ("borrow_rate", borrow_rate),
        ):
            if not np.isfinite(array).all() or np.any(array < 0.0):
                raise ValueError(f"{field_name} must be finite and non-negative")
        if (
            not np.isfinite(participation).all()
            or np.any(participation <= 0.0)
            or np.any(participation > 1.0)
        ):
            raise ValueError("max_participation_rate must be within (0, 1]")
        if any(
            not np.isfinite(price).all() or np.any(price <= 0.0)
            for price in (mark_price, index_price)
        ):
            raise ValueError("mark_price and index_price must be finite and positive")
        if not np.isfinite(dividend).all():
            raise ValueError("dividend must be finite")
        if not np.isfinite(split_factor).all() or np.any(split_factor <= 0.0):
            raise ValueError("split_factor must be finite and positive")
        if (
            not np.isfinite(delisting_recovery).all()
            or np.any(delisting_recovery < 0.0)
            or np.any(delisting_recovery > 1.0)
        ):
            raise ValueError("delisting_recovery must be within [0, 1]")
        if not np.isfinite(cash_rate).all():
            raise ValueError("cash_rate must be finite")
        if funding_price_rate is not None and not np.isfinite(funding_price_rate).all():
            raise ValueError("funding_price_rate must be finite")
        if self.native_clock is not None or self.native_variable_session:
            assert funding_price_rate is not None
            if np.any(funding_due != (funding_event_count > 0)) or np.any(
                (funding_event_count == 0)
                & ((funding != 0.0) | (funding_price_rate != 0.0))
            ):
                raise ValueError(
                    "native funding count, rate and event price evidence disagree"
                )

        information_is_immediate = bool(np.array_equal(available_at, event_times))
        eligibility_invalid_prefix = _readonly_array(
            np.vstack(
                (
                    np.zeros((1, n_symbols), dtype=np.int32),
                    np.cumsum(
                        ~(asset_active & tradable),
                        axis=0,
                        dtype=np.int32,
                    ),
                )
            ),
            dtype=np.dtype(np.int32),
        )
        feature_invalid_prefix = _readonly_array(
            np.vstack(
                (
                    np.zeros((1, n_symbols), dtype=np.int32),
                    np.cumsum(
                        ~np.all(feature_available, axis=2),
                        axis=0,
                        dtype=np.int32,
                    ),
                )
            ),
            dtype=np.dtype(np.int32),
        )

        identity_payload_json = self.identity_payload_json

        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "feature_names", feature_names)
        object.__setattr__(self, "global_feature_names", global_names)
        object.__setattr__(self, "calendar_kind", calendar_kind)
        object.__setattr__(self, "timestamps", timestamps)
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "global_features", global_features)
        object.__setattr__(self, "open", open_price)
        object.__setattr__(self, "high", high)
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "close", close)
        object.__setattr__(self, "volume", volume)
        object.__setattr__(self, "funding_rate", funding)
        object.__setattr__(self, "funding_event_count", funding_event_count)
        object.__setattr__(self, "tradable", tradable)
        object.__setattr__(self, "feature_available", feature_available)
        object.__setattr__(self, "feature_staleness_hours", staleness)
        object.__setattr__(self, "feature_missing_reason", feature_missing_reason)
        object.__setattr__(self, "global_feature_available", global_available)
        object.__setattr__(self, "global_feature_staleness_hours", global_staleness)
        object.__setattr__(self, "global_feature_missing_reason", global_missing_reason)
        object.__setattr__(self, "fee_rate", fee_rate)
        object.__setattr__(self, "maker_fee_rate", maker_fee_rate)
        object.__setattr__(self, "taker_fee_rate", taker_fee_rate)
        object.__setattr__(self, "spread_rate", spread_rate)
        object.__setattr__(self, "max_participation_rate", participation)
        object.__setattr__(self, "minimum_notional", minimum_notional)
        object.__setattr__(self, "lot_size", lot_size)
        object.__setattr__(self, "tick_size", tick_size)
        object.__setattr__(self, "borrow_available", borrow_available)
        object.__setattr__(self, "borrow_rate", borrow_rate)
        object.__setattr__(self, "funding_due", funding_due)
        object.__setattr__(self, "asset_active", asset_active)
        object.__setattr__(self, "symbol_active", asset_active)
        object.__setattr__(self, "information_available", information_available)
        object.__setattr__(self, "available_at", available_at)
        object.__setattr__(self, "feature_staleness", feature_staleness)
        object.__setattr__(self, "volume_units", volume_units)
        object.__setattr__(self, "contract_multipliers", contract_multipliers)
        object.__setattr__(self, "buy_allowed", buy_allowed)
        object.__setattr__(self, "sell_allowed", sell_allowed)
        object.__setattr__(self, "mark_price", mark_price)
        object.__setattr__(self, "funding_price_rate", funding_price_rate)
        object.__setattr__(self, "index_price", index_price)
        object.__setattr__(self, "dividend", dividend)
        object.__setattr__(self, "split_factor", split_factor)
        object.__setattr__(self, "delisting_recovery", delisting_recovery)
        object.__setattr__(self, "cash_rate", cash_rate)
        object.__setattr__(self, "session_open_at", session_open_at)
        object.__setattr__(self, "_timestamp_ns", timestamp_ns)
        object.__setattr__(self, "_bar_duration_ns", bar_duration_ns)
        object.__setattr__(self, "_nominal_bar_hours", nominal_bar_hours)
        object.__setattr__(
            self,
            "_information_is_immediate",
            information_is_immediate,
        )
        object.__setattr__(
            self,
            "_eligibility_invalid_prefix",
            eligibility_invalid_prefix,
        )
        object.__setattr__(
            self,
            "_feature_invalid_prefix",
            feature_invalid_prefix,
        )
        object.__setattr__(self, "_eligibility_active_source", asset_active)
        object.__setattr__(self, "_eligibility_tradable_source", tradable)
        object.__setattr__(self, "_eligibility_available_source", available_at)
        object.__setattr__(self, "_eligibility_feature_source", feature_available)
        if identity_payload_json is not None:
            payload = parse_identity_json(identity_payload_json)
            _validate_cross_asset_global_provenance(global_names, payload)
            canonical_payload_json = canonical_identity_json(payload)
            identity_schema = payload.get("schema")
            expected_native_schema = (
                MARKET_DATASET_IDENTITY_SCHEMA_V9
                if self.native_calendar_month
                else MARKET_DATASET_IDENTITY_SCHEMA_V8
            )
            if (
                self.native_clock is not None
                and identity_schema != expected_native_schema
            ) or (
                self.native_clock is None
                and identity_schema
                in (
                    MARKET_DATASET_IDENTITY_SCHEMA_V8,
                    MARKET_DATASET_IDENTITY_SCHEMA_V9,
                )
            ):
                raise ValueError("native clock and identity schema do not match")
            if self.native_variable_session != (
                identity_schema == MARKET_DATASET_IDENTITY_SCHEMA_V10
            ):
                raise ValueError(
                    "variable session opens and identity schema do not match"
                )
            if (
                identity_schema == MARKET_DATASET_IDENTITY_SCHEMA
                and funding_price_rate is not None
            ):
                raise ValueError(
                    "identity v6 cannot bind funding_price_rate; use identity v7"
                )
            if (
                identity_schema == MARKET_DATASET_IDENTITY_SCHEMA_V7
                and funding_price_rate is None
            ):
                raise ValueError("identity v7 requires funding_price_rate")
            if identity_schema in (
                MARKET_DATASET_IDENTITY_SCHEMA_V7,
                MARKET_DATASET_IDENTITY_SCHEMA_V8,
                MARKET_DATASET_IDENTITY_SCHEMA_V9,
                MARKET_DATASET_IDENTITY_SCHEMA_V10,
            ):
                stored_contract = payload.get("dataset_contract")
                if not isinstance(stored_contract, dict) or canonical_identity_json(
                    stored_contract
                ) != canonical_identity_json(self.identity_contract_payload()):
                    raise ValueError(
                        "dataset_id does not match the current dataset contract"
                    )
            resolved_id = compute_market_dataset_id(payload, self.identity_arrays())
            if resolved_id != self.dataset_id:
                raise ValueError(
                    "dataset_id does not match identity payload and arrays"
                )
            identity_payload_json = canonical_payload_json
        object.__setattr__(self, "identity_payload_json", identity_payload_json)

    def recomputed_dataset_id(self) -> str:
        if self.identity_payload_json is None:
            raise ValueError("dataset has no canonical identity payload")
        return compute_market_dataset_id(
            parse_identity_json(self.identity_payload_json),
            self.identity_arrays(),
        )

    @property
    def identity_verified(self) -> bool:
        return (
            self.identity_payload_json is not None
            and self.recomputed_dataset_id() == self.dataset_id
        )

    def identity_contract_payload(self) -> dict[str, object]:
        arrays: dict[str, object] = {
            "calendar_kind": MarketCalendarKind(self.calendar_kind).value,
            "feature_config_digest": self.feature_config_digest,
            "feature_names": self.feature_names,
            "global_feature_names": self.global_feature_names,
            "nominal_bar_hours": self._nominal_bar_hours,
            "normalization_digest": self.normalization_digest,
            "periods_per_year": self.periods_per_year,
            "symbols": self.symbols,
            "volume_units": tuple(value.value for value in self.volume_units),
        }
        if self.native_variable_session:
            assert isinstance(self.periods_per_year, Fraction)
            arrays["periods_per_year"] = frequency_payload(self.periods_per_year)
            arrays["session_open_semantics"] = "explicit_utc_session_open_v1"
        elif self.native_clock is not None:
            assert isinstance(self.periods_per_year, Fraction)
            arrays["periods_per_year"] = frequency_payload(self.periods_per_year)
            arrays["native_clock"] = (
                calendar_month_clock_payload(self.native_clock)
                if self.native_calendar_month
                else execution_clock_payload(self.native_clock)
            )
        return arrays

    def identity_arrays(self) -> dict[str, np.ndarray]:
        arrays = {
            "timestamps": self.timestamps,
            "available_at": self.resolved_array("available_at"),
            "information_available": self.resolved_array("information_available"),
            "features": self.features,
            "feature_available": self.feature_available,
            "feature_staleness": self.resolved_array("feature_staleness"),
            "feature_staleness_hours": self.resolved_array("feature_staleness_hours"),
            "feature_missing_reason": self.resolved_array("feature_missing_reason"),
            "global_features": self.global_features,
            "global_feature_available": self.resolved_array("global_feature_available"),
            "global_feature_staleness_hours": self.resolved_array(
                "global_feature_staleness_hours"
            ),
            "global_feature_missing_reason": self.resolved_array(
                "global_feature_missing_reason"
            ),
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "funding_rate": self.funding_rate,
            "funding_event_count": self.resolved_array("funding_event_count"),
            "tradable": self.tradable,
            "symbol_active": self.resolved_array("symbol_active"),
            "fee_rate": self.resolved_array("fee_rate"),
            "maker_fee_rate": self.resolved_array("maker_fee_rate"),
            "taker_fee_rate": self.resolved_array("taker_fee_rate"),
            "spread_rate": self.resolved_array("spread_rate"),
            "max_participation_rate": self.resolved_array("max_participation_rate"),
            "minimum_notional": self.resolved_array("minimum_notional"),
            "lot_size": self.resolved_array("lot_size"),
            "tick_size": self.resolved_array("tick_size"),
            "borrow_available": self.resolved_array("borrow_available"),
            "borrow_rate": self.resolved_array("borrow_rate"),
            "funding_due": self.resolved_array("funding_due"),
            "buy_allowed": self.resolved_array("buy_allowed"),
            "sell_allowed": self.resolved_array("sell_allowed"),
            "mark_price": self.resolved_array("mark_price"),
            "index_price": self.resolved_array("index_price"),
            "dividend": self.resolved_array("dividend"),
            "split_factor": self.resolved_array("split_factor"),
            "delisting_recovery": self.resolved_array("delisting_recovery"),
            "cash_rate": self.resolved_array("cash_rate"),
            "contract_multipliers": self.resolved_array("contract_multipliers"),
        }
        if self.funding_price_rate is not None:
            arrays["funding_price_rate"] = self.funding_price_rate
        if self.session_open_at is not None:
            arrays["session_open_at"] = self.session_open_at
        return arrays

    def with_content_identity(
        self,
        provenance: Mapping[str, object] | None = None,
    ) -> MarketDataset:
        payload = dict(provenance or {})
        # An already constructed cross-asset Dataset must never be reidentified
        # by this generic public API. The explicit overlay builder uses zero-ID
        # staging with a complete retrospective receipt; content IDs do not
        # authenticate a caller deliberately fabricating source evidence.
        if any(
            name.startswith(_CROSS_ASSET_GLOBAL_PREFIX)
            for name in self.global_feature_names
        ) and (
            self.identity_payload_json is not None or self.dataset_id != _ZERO_DIGEST
        ):
            raise ValueError(
                "cross-asset source provenance cannot be rebound through generic identity"
            )
        _validate_cross_asset_global_provenance(self.global_feature_names, payload)
        if self.native_variable_session:
            payload["schema"] = MARKET_DATASET_IDENTITY_SCHEMA_V10
        elif self.native_clock is not None:
            payload["schema"] = (
                MARKET_DATASET_IDENTITY_SCHEMA_V9
                if self.native_calendar_month
                else MARKET_DATASET_IDENTITY_SCHEMA_V8
            )
        else:
            payload["schema"] = (
                MARKET_DATASET_IDENTITY_SCHEMA_V7
                if self.funding_price_rate is not None
                else MARKET_DATASET_IDENTITY_SCHEMA
            )
        payload["dataset_contract"] = self.identity_contract_payload()
        dataset_id = compute_market_dataset_id(payload, self.identity_arrays())
        return replace(
            self,
            dataset_id=dataset_id,
            identity_payload_json=canonical_identity_json(payload),
        )

    def resolved_array(self, field_name: str) -> np.ndarray:
        """Return an optional input array after post-init normalization."""

        value = getattr(self, field_name, None)
        if not isinstance(value, np.ndarray):
            raise RuntimeError(f"dataset array was not resolved: {field_name}")
        return value

    @property
    def n_bars(self) -> int:
        return int(self.timestamps.shape[0])

    @property
    def n_symbols(self) -> int:
        return len(self.symbols)

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    @property
    def native_calendar_month(self) -> bool:
        return (
            self.native_clock is not None
            and self.native_clock.kind is NativeClockKind.UTC_MONTH
        )

    @property
    def native_variable_session(self) -> bool:
        """An explicit per-row open, never a nominal or inferred duration."""
        return self.session_open_at is not None

    def session_gap_processing_ns(self, processing_index: int) -> tuple[int, int]:
        """Return exact gap and processing durations for a declared open."""
        if self.session_open_at is None:
            raise ValueError("variable session open times are required")
        if type(processing_index) is not int or not 1 <= processing_index < self.n_bars:
            raise ValueError("session processing index is outside the dataset")
        opened = int(self.session_open_at[processing_index].astype(np.int64))
        return (
            opened - int(self._timestamp_ns[processing_index - 1]),
            int(self._timestamp_ns[processing_index]) - opened,
        )

    @property
    def regular_cadence(self) -> bool:
        return self._bar_duration_ns is not None

    @property
    def bar_hours(self) -> float:
        if self._nominal_bar_hours is None:
            raise ValueError(
                "variable session has no fixed bar hours"
                if self.native_variable_session
                else "calendar month has no fixed bar hours"
            )
        return self._nominal_bar_hours

    def elapsed_hours(self, start_index: int, end_index: int) -> float:
        if not 0 <= start_index < end_index < self.n_bars:
            raise ValueError("elapsed-hour indices are outside the dataset")
        delta_ns = int(self._timestamp_ns[end_index])
        delta_ns -= int(self._timestamp_ns[start_index])
        return float(delta_ns / _NS_PER_HOUR)

    def bars_for_hours(self, hours: float) -> int:
        if not math.isfinite(hours) or hours <= 0.0:
            raise ValueError("hours must be finite and positive")
        if not self.regular_cadence:
            raise ValueError("irregular session data does not have a fixed bar count")
        raw = hours / self.bar_hours
        resolved = int(round(raw))
        if resolved <= 0 or not math.isclose(raw, resolved, abs_tol=1e-9):
            raise ValueError("hours must resolve to an integral number of bars")
        return resolved

    def lookback_index(self, index: int, hours: float) -> int:
        if not 0 <= index < self.n_bars:
            raise ValueError("lookback index is outside the dataset")
        if not math.isfinite(hours) or hours <= 0.0:
            raise ValueError("hours must be finite and positive")
        target_ns = int(self._timestamp_ns[index]) - _elapsed_search_duration_ns(hours)
        if target_ns < int(self._timestamp_ns[0]):
            raise ValueError("insufficient history for requested hours")
        result = int(
            np.searchsorted(self._timestamp_ns, np.int64(target_ns), side="right") - 1
        )
        if result < 0 or result >= index:
            raise ValueError("insufficient history for requested hours")
        return result

    def minimum_index_for_history(self, hours: float) -> int:
        if not math.isfinite(hours) or hours <= 0.0:
            raise ValueError("hours must be finite and positive")
        target_ns = int(self._timestamp_ns[0]) + _elapsed_search_duration_ns(hours)
        if target_ns > int(self._timestamp_ns[-1]):
            raise ValueError("dataset is too short for requested history")
        result = int(
            np.searchsorted(self._timestamp_ns, np.int64(target_ns), side="left")
        )
        if result >= self.n_bars:
            raise ValueError("dataset is too short for requested history")
        return result

    def forward_index(
        self,
        start_index: int,
        hours: float,
        *,
        maximum_index: int | None = None,
    ) -> int:
        if not 0 <= start_index < self.n_bars - 1:
            raise ValueError("forward start index is outside the dataset")
        if not math.isfinite(hours) or hours <= 0.0:
            raise ValueError("hours must be finite and positive")
        maximum = self.n_bars - 1 if maximum_index is None else maximum_index
        if not start_index < maximum < self.n_bars:
            raise ValueError("maximum_index is outside the forward range")
        target_ns = int(self._timestamp_ns[start_index]) + _elapsed_search_duration_ns(
            hours
        )
        if target_ns >= int(self._timestamp_ns[maximum]):
            return maximum
        result = int(
            np.searchsorted(self._timestamp_ns, np.int64(target_ns), side="left")
        )
        return min(maximum, max(start_index + 1, result))

    def bars_until(
        self,
        start_index: int,
        hours: float,
        *,
        maximum_index: int | None = None,
    ) -> int:
        return (
            self.forward_index(
                start_index,
                hours,
                maximum_index=maximum_index,
            )
            - start_index
        )

    def observable_tradable(self, index: int) -> np.ndarray:
        """Return tradability visible at the decision timestamp."""

        if not 0 <= index < self.n_bars:
            raise IndexError("observable tradability index is outside the dataset")
        information_available = self.information_available
        assert information_available is not None
        return (self.tradable[index] & information_available[index]).copy()

    def eligibility_mask(
        self,
        index: int,
        *,
        lookback: int = 0,
        require_features: bool = False,
    ) -> np.ndarray:
        """Return symbols causally eligible over a trailing closed interval."""

        if not 0 <= index < self.n_bars:
            raise IndexError("eligibility index is outside the dataset")
        if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 0:
            raise ValueError("lookback must be a non-negative integer")
        start = index - lookback
        if start < 0:
            raise ValueError("eligibility lookback exceeds available history")
        cache_matches = (
            self.asset_active is self._eligibility_active_source
            and self.tradable is self._eligibility_tradable_source
            and self.available_at is self._eligibility_available_source
            and (
                not require_features
                or self.feature_available is self._eligibility_feature_source
            )
        )
        if self._information_is_immediate and cache_matches:
            invalid = (
                self._eligibility_invalid_prefix[index + 1]
                - self._eligibility_invalid_prefix[start]
            )
            eligible = invalid == 0
            if require_features:
                feature_invalid = (
                    self._feature_invalid_prefix[index + 1]
                    - self._feature_invalid_prefix[start]
                )
                eligible &= feature_invalid == 0
        else:
            active = self.asset_active
            available_at = self.available_at
            assert active is not None
            assert available_at is not None
            available_by_decision = (
                available_at[start : index + 1] <= self.timestamps[index]
            )
            eligible = np.all(
                active[start : index + 1]
                & self.tradable[start : index + 1]
                & available_by_decision,
                axis=0,
            )
            if require_features:
                eligible &= np.all(
                    self.feature_available[start : index + 1],
                    axis=(0, 2),
                )
        return eligible

    def elapsed_year_fraction(self, start_index: int, end_index: int) -> float:
        return self.elapsed_hours(start_index, end_index) / _HOURS_PER_YEAR

    def quantity_notional(
        self,
        index: int,
        quantities: np.ndarray,
        prices: np.ndarray | None = None,
    ) -> np.ndarray:
        if not 0 <= index < self.n_bars:
            raise IndexError("quantity-notional index is outside the dataset")
        quantity_vector = np.asarray(quantities, dtype=np.float64).reshape(-1)
        price_vector = (
            self.resolved_array("mark_price")[index]
            if prices is None
            else np.asarray(prices, dtype=np.float64).reshape(-1)
        )
        if (
            quantity_vector.shape != (self.n_symbols,)
            or price_vector.shape != (self.n_symbols,)
            or not np.isfinite(quantity_vector).all()
            or not np.isfinite(price_vector).all()
            or np.any(price_vector <= 0.0)
        ):
            raise ValueError("quantities and prices must match symbols and be finite")
        multipliers = self.resolved_array("contract_multipliers")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            result = quantity_vector * price_vector * multipliers
        if not np.isfinite(result).all():
            raise ValueError("quantity notional must be finite")
        if np.any((quantity_vector != 0.0) & (result == 0.0)):
            raise ValueError("nonzero quantity notional cannot be represented")
        return result

    def notional_to_quantity(
        self,
        index: int,
        notionals: np.ndarray,
        prices: np.ndarray | None = None,
    ) -> np.ndarray:
        notional_vector = np.asarray(notionals, dtype=np.float64).reshape(-1)
        price_vector = (
            self.open[index]
            if prices is None
            else np.asarray(prices, dtype=np.float64).reshape(-1)
        )
        if (
            not 0 <= index < self.n_bars
            or notional_vector.shape != (self.n_symbols,)
            or price_vector.shape != (self.n_symbols,)
            or not np.isfinite(notional_vector).all()
            or not np.isfinite(price_vector).all()
            or np.any(price_vector <= 0.0)
        ):
            raise ValueError("notionals and prices must match symbols and be finite")
        multipliers = self.resolved_array("contract_multipliers")
        with np.errstate(
            over="ignore", under="ignore", invalid="ignore", divide="ignore"
        ):
            denominator = price_vector * multipliers
        # A genuine zero target does not need a representable unit price.
        # Reject unsafe nonzero conversions without poisoning other symbols.
        active = notional_vector != 0.0
        if np.any(active & (~np.isfinite(denominator) | (denominator <= 0.0))):
            raise ValueError("notional-to-quantity price multiplier must be finite")
        result = np.zeros_like(notional_vector)
        with np.errstate(
            over="ignore", under="ignore", invalid="ignore", divide="ignore"
        ):
            result[active] = notional_vector[active] / denominator[active]
        if not np.isfinite(result).all():
            raise ValueError("notional-to-quantity result must be finite")
        if np.any(active & (result == 0.0)):
            raise ValueError(
                "nonzero notional-to-quantity result cannot be represented"
            )
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            roundtrip = result * price_vector * multipliers
        if np.any(active & (~np.isfinite(roundtrip) | (roundtrip == 0.0))):
            raise ValueError(
                "notional-to-quantity result cannot be represented in the book"
            )
        return result

    def market_notional(
        self,
        index: int,
        prices: np.ndarray | None = None,
        *,
        volume: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return quote-notional liquidity under explicit volume-unit semantics."""

        if not 0 <= index < self.n_bars:
            raise IndexError("market notional index is outside the dataset")
        price_vector = (
            self.open[index] if prices is None else np.asarray(prices, dtype=np.float64)
        )
        price_vector = np.asarray(price_vector, dtype=np.float64).reshape(-1)
        if (
            price_vector.shape != (self.n_symbols,)
            or not np.isfinite(price_vector).all()
            or np.any(price_vector <= 0.0)
        ):
            raise ValueError("market notional prices must be finite and positive")
        multipliers = self.contract_multipliers
        assert multipliers is not None
        raw_volume = (
            self.volume[index]
            if volume is None
            else np.asarray(volume, dtype=np.float64).reshape(-1)
        )
        if (
            raw_volume.shape != (self.n_symbols,)
            or not np.isfinite(raw_volume).all()
            or np.any(raw_volume < 0.0)
        ):
            raise ValueError("market volume must match symbols and be non-negative")
        result = np.empty(self.n_symbols, dtype=np.float64)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            for symbol_index, unit in enumerate(self.volume_units):
                raw = raw_volume[symbol_index]
                if unit is VolumeUnit.QUOTE_NOTIONAL:
                    result[symbol_index] = raw
                elif unit is VolumeUnit.BASE_ASSET:
                    result[symbol_index] = raw * price_vector[symbol_index]
                else:
                    result[symbol_index] = (
                        raw * price_vector[symbol_index] * multipliers[symbol_index]
                    )
        if not np.isfinite(result).all():
            raise ValueError("market notional must be finite")
        if np.any((raw_volume != 0.0) & (result == 0.0)):
            raise ValueError("nonzero market notional cannot be represented")
        return result


def _require_available_marks_at_row(
    dataset: MarketDataset,
    *,
    row_index: int,
    selected_symbol_indices: Sequence[int],
    held_quantities: np.ndarray | None = None,
) -> None:
    """Reject declared-late row marks before a named consumer processes them."""

    if isinstance(row_index, bool) or not isinstance(row_index, int):
        raise ValueError("decision-time mark row index must be an integer")
    if not 0 <= row_index < dataset.n_bars:
        raise ValueError("decision-time mark row index is outside the dataset")
    if held_quantities is not None and held_quantities.shape != (dataset.n_symbols,):
        raise ValueError("held quantities do not match market symbols")

    relevant_symbols = set(selected_symbol_indices)
    if held_quantities is not None:
        relevant_symbols.update(
            int(symbol_index) for symbol_index in np.flatnonzero(held_quantities != 0.0)
        )
    available_at = dataset.available_at
    assert available_at is not None
    timestamp = dataset.timestamps[row_index]
    late_symbols = sorted(
        symbol_index
        for symbol_index in relevant_symbols
        if available_at[row_index, symbol_index] > timestamp
    )
    if late_symbols:
        names = ", ".join(dataset.symbols[index] for index in late_symbols)
        raise ValueError(
            "decision-time mark unavailable for "
            f"{names} at row {row_index}: "
            f"available_at={available_at[row_index, late_symbols[0]]}, "
            f"timestamp={timestamp}"
        )

    if dataset.native_clock is not None or dataset.native_variable_session:
        information = dataset.resolved_array("information_available")
        unavailable_symbols = sorted(
            symbol_index
            for symbol_index in relevant_symbols
            if not information[row_index, symbol_index]
        )
        if unavailable_symbols:
            names = ", ".join(dataset.symbols[index] for index in unavailable_symbols)
            raise ValueError(
                f"native decision-time mark unavailable for {names} at row {row_index}"
            )
