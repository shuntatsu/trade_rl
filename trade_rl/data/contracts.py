"""Immutable contracts for causal market data construction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum, StrEnum
from typing import ClassVar

import numpy as np

from trade_rl._validation import require_non_empty
from trade_rl.data._timestamps import _datetime64_values_to_ns_exact
from trade_rl.data.timestamps import utc_timestamp_ns


class MarketCalendarKind(str, Enum):
    """Timestamp contract shared by market build and dataset boundaries."""

    CONTINUOUS = "continuous_24_7"
    SESSION = "session_calendar"


class VolumeUnit(StrEnum):
    """Meaning of the raw volume column for one instrument."""

    BASE_ASSET = "base_asset"
    QUOTE_NOTIONAL = "quote_notional"
    CONTRACTS = "contracts"


class FeatureKind(StrEnum):
    """Maintained causal feature implementations."""

    LOG_RETURN = "log_return"
    REALIZED_VOLATILITY = "realized_volatility"
    VOLUME_ZSCORE = "volume_zscore"
    FUNDING_BPS = "funding_bps"
    RSI = "rsi"
    MACD_LINE = "macd_line"
    MACD_SIGNAL = "macd_signal"
    MACD_HISTOGRAM = "macd_histogram"
    BOLLINGER_POSITION = "bollinger_position"
    BOLLINGER_BANDWIDTH = "bollinger_bandwidth"
    ATR_PCT = "atr_pct"
    ADX = "adx"
    STOCHASTIC_K = "stochastic_k"
    STOCHASTIC_D = "stochastic_d"
    CCI = "cci"
    WILLIAMS_R = "williams_r"
    OBV_SLOPE = "obv_slope"
    ICHIMOKU_TENKAN_DISTANCE = "ichimoku_tenkan_distance"
    ICHIMOKU_KIJUN_DISTANCE = "ichimoku_kijun_distance"
    ICHIMOKU_CLOUD_POSITION = "ichimoku_cloud_position"
    ICHIMOKU_CLOUD_THICKNESS = "ichimoku_cloud_thickness"
    ICHIMOKU_CLOUD_EDGE_DISTANCE = "ichimoku_cloud_edge_distance"
    ICHIMOKU_CLOUD_TWIST = "ichimoku_cloud_twist"
    ICHIMOKU_CHIKOU_DISTANCE = "ichimoku_chikou_distance"
    BODY_RETURN = "body_return"
    HIGH_LOW_RANGE = "high_low_range"
    UPPER_WICK_RATIO = "upper_wick_ratio"
    LOWER_WICK_RATIO = "lower_wick_ratio"
    CLOSE_LOCATION_VALUE = "close_location_value"
    GAP_RETURN = "gap_return"
    VOLUME_LOG_CHANGE = "volume_log_change"
    PARKINSON_VOLATILITY = "parkinson_volatility"
    GARMAN_KLASS_VOLATILITY = "garman_klass_volatility"
    DOWNSIDE_VOLATILITY = "downside_volatility"
    UPSIDE_VOLATILITY = "upside_volatility"
    VOLATILITY_OF_VOLATILITY = "volatility_of_volatility"
    RANGE_EXPANSION = "range_expansion"
    ATR_CHANGE = "atr_change"
    PLUS_DI = "plus_di"
    MINUS_DI = "minus_di"
    DI_SPREAD = "di_spread"
    EMA_DISTANCE = "ema_distance"
    EMA_SLOPE = "ema_slope"
    LINEAR_REGRESSION_SLOPE = "linear_regression_slope"
    TREND_R2 = "trend_r2"
    MFI = "mfi"
    CMF = "cmf"
    VWAP_DISTANCE = "vwap_distance"
    PRICE_VOLUME_CORRELATION = "price_volume_correlation"
    OBV_CHANGE = "obv_change"
    OBV_ACCELERATION = "obv_acceleration"
    RELATIVE_VOLUME = "relative_volume"
    FUNDING_CHANGE = "funding_change"
    FUNDING_ZSCORE = "funding_zscore"
    RELATIVE_RETURN_TO_BTC = "relative_return_to_btc"
    ROLLING_CORRELATION_TO_BTC = "rolling_correlation_to_btc"
    ROLLING_BETA_TO_BTC = "rolling_beta_to_btc"
    CROSS_SECTIONAL_MOMENTUM_RANK = "cross_sectional_momentum_rank"
    CROSS_ASSET_DISPERSION = "cross_asset_dispersion"
    ADX_CAUSAL = "adx_causal_v1"


class NormalizationMode(StrEnum):
    NONE = "none"
    ROLLING_ZSCORE = "rolling_zscore"


class FeatureAlignment(StrEnum):
    """Semantic placement of one feature on the decision-time axis."""

    UNSHIFTED_DECISION_TIME = "unshifted_decision_time"
    VISIBLE_DISPLACED_CLOUD = "visible_displaced_cloud"


ICHIMOKU_LEGACY_CHIKOU_LAG = 26
ICHIMOKU_LEGACY_SPAN_B_PERIOD = 52

_ICHIMOKU_CLOUD_KINDS = frozenset(
    {
        FeatureKind.ICHIMOKU_CLOUD_POSITION,
        FeatureKind.ICHIMOKU_CLOUD_THICKNESS,
        FeatureKind.ICHIMOKU_CLOUD_EDGE_DISTANCE,
        FeatureKind.ICHIMOKU_CLOUD_TWIST,
    }
)
_ICHIMOKU_VISIBLE_KINDS = _ICHIMOKU_CLOUD_KINDS | {FeatureKind.ICHIMOKU_CHIKOU_DISTANCE}
_ICHIMOKU_KINDS = _ICHIMOKU_VISIBLE_KINDS | {
    FeatureKind.ICHIMOKU_TENKAN_DISTANCE,
    FeatureKind.ICHIMOKU_KIJUN_DISTANCE,
}

PORTABLE_FEATURE_NUMERICS_SCHEMA = "portable_feature_numerics_v1"

_TIMEFRAME_HOURS = {
    "15m": 0.25,
    "30m": 0.5,
    "1h": 1.0,
    "2h": 2.0,
    "4h": 4.0,
    "6h": 6.0,
    "8h": 8.0,
    "12h": 12.0,
    "1d": 24.0,
}


def timeframe_hours(value: str) -> float:
    """Return the maintained duration for one canonical timeframe."""

    try:
        return _TIMEFRAME_HOURS[value]
    except KeyError as error:
        raise ValueError(f"unsupported timeframe: {value}") from error


def _instrument_timestamp_ns(value: datetime, *, field: str) -> int:
    """Validate native instrument datetimes on the exact UTC clock."""
    if type(value) is not datetime:
        raise ValueError(f"{field} must be a native timezone-aware datetime")
    return utc_timestamp_ns(value)


@dataclass(frozen=True, slots=True)
class InstrumentExecutionRule:
    """Execution filters that become effective at one point in time."""

    effective_at: datetime
    tick_size: float
    lot_size: float
    minimum_notional: float

    def __post_init__(self) -> None:
        _instrument_timestamp_ns(self.effective_at, field="effective_at")
        for name, value in (
            ("tick_size", self.tick_size),
            ("lot_size", self.lot_size),
            ("minimum_notional", self.minimum_notional),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")

    def canonical_payload(self) -> dict[str, object]:
        return {
            "effective_at": self.effective_at.isoformat(),
            "lot_size": self.lot_size,
            "minimum_notional": self.minimum_notional,
            "tick_size": self.tick_size,
        }


@dataclass(frozen=True, slots=True)
class InstrumentContract:
    """Point-in-time instrument lifetime and execution-volume semantics."""

    symbol: str
    listed_at: datetime = datetime(1970, 1, 1, tzinfo=timezone.utc)
    delisted_at: datetime | None = None
    volume_unit: VolumeUnit = VolumeUnit.BASE_ASSET
    contract_multiplier: float = 1.0
    tick_size: float = 0.0
    lot_size: float = 0.0
    minimum_notional: float = 0.0
    execution_rules: tuple[InstrumentExecutionRule, ...] = ()

    def __post_init__(self) -> None:
        require_non_empty(self.symbol, field="symbol")
        listed_ns = _instrument_timestamp_ns(self.listed_at, field="listed_at")
        if self.delisted_at is not None:
            delisted_ns = _instrument_timestamp_ns(
                self.delisted_at, field="delisted_at"
            )
            if delisted_ns <= listed_ns:
                raise ValueError("delisted_at must be later than listed_at")
        if (
            not math.isfinite(self.contract_multiplier)
            or self.contract_multiplier <= 0.0
        ):
            raise ValueError("contract_multiplier must be finite and positive")
        for field_name, value in (
            ("tick_size", self.tick_size),
            ("lot_size", self.lot_size),
            ("minimum_notional", self.minimum_notional),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{field_name} must be finite and non-negative")
        # Sort and detect duplicates by the UTC instant, not DST wall time.
        # Preserve the timestamp representation in the canonical payload.
        timed_rules = [
            (_instrument_timestamp_ns(item.effective_at, field="effective_at"), item)
            for item in self.execution_rules
        ]
        if len({instant for instant, _ in timed_rules}) != len(timed_rules):
            raise ValueError("execution rule effective_at values must be unique")
        rules = tuple(item for _, item in sorted(timed_rules, key=lambda pair: pair[0]))
        object.__setattr__(self, "execution_rules", rules)

    def execution_rule_arrays(
        self, timestamps: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values = np.asarray(timestamps)
        if values.ndim != 1 or not np.issubdtype(values.dtype, np.datetime64):
            raise ValueError(
                "execution rule timestamps must be one-dimensional datetime64"
            )
        # Validate before even static rules are broadcast on a caller clock.
        timestamp_ns = _datetime64_values_to_ns_exact(values).view(np.int64)
        if not self.execution_rules:
            shape = values.shape
            return (
                np.full(shape, self.tick_size, dtype=np.float64),
                np.full(shape, self.lot_size, dtype=np.float64),
                np.full(shape, self.minimum_notional, dtype=np.float64),
            )
        effective_ns = np.asarray(
            [utc_timestamp_ns(item.effective_at) for item in self.execution_rules],
            dtype=np.int64,
        )
        # Revalidate UTC order at use; never reinterpret a changed history.
        if np.any(effective_ns[1:] <= effective_ns[:-1]):
            raise ValueError(
                "execution rule effective_at UTC order must be strictly increasing"
            )
        indices = np.searchsorted(effective_ns, timestamp_ns, side="right") - 1
        if np.any(indices < 0):
            raise ValueError("execution rule history does not cover all timestamps")
        return (
            np.asarray(
                [self.execution_rules[index].tick_size for index in indices],
                dtype=np.float64,
            ),
            np.asarray(
                [self.execution_rules[index].lot_size for index in indices],
                dtype=np.float64,
            ),
            np.asarray(
                [self.execution_rules[index].minimum_notional for index in indices],
                dtype=np.float64,
            ),
        )

    def canonical_payload(self) -> dict[str, object]:
        return {
            "symbol": self.symbol,
            "listed_at": self.listed_at.isoformat(),
            "delisted_at": (
                self.delisted_at.isoformat() if self.delisted_at is not None else None
            ),
            "volume_unit": self.volume_unit.value,
            "contract_multiplier": self.contract_multiplier,
            "tick_size": self.tick_size,
            "lot_size": self.lot_size,
            "minimum_notional": self.minimum_notional,
            "execution_rules": tuple(
                item.canonical_payload() for item in self.execution_rules
            ),
        }


@dataclass(frozen=True, slots=True)
class IchimokuPeriods:
    """An explicit versioned Ichimoku profile; all lengths are native bars.

    Zero displacement denotes the unshifted decision-time calculation.
    Positive displacement requires explicit visible-cloud feature alignment.

    Displacement convention: a visible row t uses the spans calculated at
    source row t - displacement, the full shift drawn by MT4. TradingView's
    built-in Ichimoku plots the spans at offset displacement - 1 and the
    lagging span at -(displacement - 1), so its default 26 chart equals
    ``IchimokuPeriods(9, 26, 52, displacement=25)``, whose chikou lag is 25.
    The chikou distance uses lag = displacement; its value ignores the three
    periods, which remain configuration provenance. No default is changed.
    """

    tenkan_period: int = 9
    kijun_period: int = 26
    span_b_period: int = 52
    displacement: int = 0

    def __post_init__(self) -> None:
        for value in (self.tenkan_period, self.kijun_period, self.span_b_period):
            if type(value) is not int or value < 1:
                raise ValueError("Ichimoku periods must be positive native integers")
        if type(self.displacement) is not int or self.displacement < 0:
            raise ValueError(
                "Ichimoku displacement must be a non-negative native integer"
            )

    def canonical_payload(self) -> dict[str, object]:
        return {
            "schema_version": "ichimoku_periods_v1",
            "tenkan_period": self.tenkan_period,
            "kijun_period": self.kijun_period,
            "span_b_period": self.span_b_period,
            "displacement": self.displacement,
        }


@dataclass(frozen=True, slots=True)
class MACDPeriods:
    """Explicit EMA horizons in native bars; the fast period precedes slow."""

    fast_period: int = 12
    slow_period: int = 26
    signal_period: int = 9

    def __post_init__(self) -> None:
        for value in (self.fast_period, self.slow_period, self.signal_period):
            if type(value) is not int or value < 1:
                raise ValueError("MACD periods must be positive native integers")
        if self.fast_period >= self.slow_period:
            raise ValueError("MACD fast period must be shorter than slow period")

    def canonical_payload(self) -> dict[str, object]:
        return {
            "schema_version": "macd_periods_v1",
            "fast_period": self.fast_period,
            "slow_period": self.slow_period,
            "signal_period": self.signal_period,
        }


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """One causal feature and its native-timeframe normalization contract."""

    name: str
    kind: FeatureKind
    lookback: int = 1
    normalization: NormalizationMode = NormalizationMode.NONE
    normalization_window: int = 1
    min_periods: int = 1
    max_staleness_hours: float = 24.0
    timeframe: str | None = None
    alignment: FeatureAlignment | None = None
    ichimoku_periods: IchimokuPeriods | None = None
    macd_periods: MACDPeriods | None = None
    stochastic_smoothing_period: int | None = None

    def __post_init__(self) -> None:
        require_non_empty(self.name, field="feature name")
        if self.kind == FeatureKind.ADX_CAUSAL and (
            type(self.kind) is not FeatureKind or type(self.lookback) is not int
        ):
            raise ValueError(
                "causal ADX requires its native feature kind and integer lookback"
            )
        if self.timeframe is not None:
            require_non_empty(self.timeframe, field="feature timeframe")
            timeframe_hours(self.timeframe)
        if self.alignment is not None:
            try:
                resolved_alignment = FeatureAlignment(
                    getattr(self.alignment, "value", self.alignment)
                )
            except ValueError as error:
                raise ValueError("feature alignment is unsupported") from error
            object.__setattr__(self, "alignment", resolved_alignment)
        if self.macd_periods is not None:
            if type(self.macd_periods) is not MACDPeriods:
                raise ValueError("expected an explicit MACD periods profile")
            if self.kind not in {
                FeatureKind.MACD_LINE,
                FeatureKind.MACD_SIGNAL,
                FeatureKind.MACD_HISTOGRAM,
            }:
                raise ValueError("MACD periods require a MACD feature kind")
            if self.lookback != 1:
                raise ValueError("explicit MACD periods require the default lookback")
        smoothing = self.stochastic_smoothing_period
        if smoothing is not None:
            if self.kind is not FeatureKind.STOCHASTIC_D:
                raise ValueError("stochastic smoothing requires a stochastic D feature")
            if type(smoothing) is not int or smoothing <= 0:
                raise ValueError(
                    "stochastic smoothing period must be a positive native integer"
                )
            if type(self.lookback) is not int:
                raise ValueError(
                    "explicit stochastic lookback must be a native integer"
                )
        periods = self.ichimoku_periods
        # The implicit 9/26/52 calculation ignores lookback. The new kinds do
        # not inherit that silence: they must declare the fixed dependency.
        if periods is None:
            if (
                self.kind is FeatureKind.ICHIMOKU_CHIKOU_DISTANCE
                and self.lookback != ICHIMOKU_LEGACY_CHIKOU_LAG
            ):
                raise ValueError(
                    "implicit Ichimoku chikou distance uses a fixed 26-bar lag; "
                    "declare lookback=26"
                )
            if (
                self.kind
                in {
                    FeatureKind.ICHIMOKU_CLOUD_EDGE_DISTANCE,
                    FeatureKind.ICHIMOKU_CLOUD_TWIST,
                }
                and self.lookback != ICHIMOKU_LEGACY_SPAN_B_PERIOD
            ):
                raise ValueError(
                    "implicit Ichimoku cloud edge distance and twist use the "
                    "fixed 52-bar span B window; declare lookback=52"
                )
        visible = self.alignment is FeatureAlignment.VISIBLE_DISPLACED_CLOUD
        if periods is None:
            if visible:
                raise ValueError("visible cloud requires explicit Ichimoku periods")
        else:
            if type(periods) is not IchimokuPeriods:
                raise ValueError("expected an explicit Ichimoku periods profile")
            if self.lookback != 1:
                raise ValueError(
                    "explicit Ichimoku periods require the default lookback"
                )
            if self.kind not in _ICHIMOKU_KINDS:
                raise ValueError("Ichimoku periods require an Ichimoku feature kind")
            if visible and self.kind not in _ICHIMOKU_VISIBLE_KINDS:
                raise ValueError(
                    "visible alignment is only for cloud and chikou features"
                )
            if (
                self.kind is FeatureKind.ICHIMOKU_CHIKOU_DISTANCE
                and periods.displacement == 0
            ):
                raise ValueError(
                    "Ichimoku chikou distance requires a positive displacement lag"
                )
            if visible != (periods.displacement > 0):
                raise ValueError("Ichimoku displacement and feature alignment disagree")
        if (
            isinstance(self.lookback, bool)
            or not isinstance(self.lookback, int)
            or self.lookback <= 0
        ):
            raise ValueError("lookback must be a positive integer")
        if (
            isinstance(self.normalization_window, bool)
            or not isinstance(self.normalization_window, int)
            or self.normalization_window <= 0
        ):
            raise ValueError("normalization_window must be a positive integer")
        if (
            isinstance(self.min_periods, bool)
            or not isinstance(self.min_periods, int)
            or self.min_periods <= 0
        ):
            raise ValueError("min_periods must be a positive integer")
        if (
            self.normalization is NormalizationMode.ROLLING_ZSCORE
            and self.min_periods > self.normalization_window
        ):
            raise ValueError("min_periods cannot exceed normalization_window")
        if (
            not math.isfinite(self.max_staleness_hours)
            or self.max_staleness_hours <= 0.0
        ):
            raise ValueError("max_staleness_hours must be finite and positive")

    @property
    def requires_complete_native_rows(self) -> bool:
        """Explicit causal contracts reset warm-up on unavailable tradable rows."""
        return (
            self.kind is FeatureKind.ADX_CAUSAL
            or self.ichimoku_periods is not None
            or self.macd_periods is not None
            or self.stochastic_smoothing_period is not None
        )

    def resolved_timeframe(self, base_timeframe: str) -> str:
        timeframe_hours(base_timeframe)
        return base_timeframe if self.timeframe is None else self.timeframe

    def canonical_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "name": self.name,
            "kind": self.kind.value,
            "lookback": self.lookback,
            "normalization": self.normalization.value,
            "normalization_window": self.normalization_window,
            "min_periods": self.min_periods,
            "max_staleness_hours": self.max_staleness_hours,
        }
        if self.timeframe is not None:
            payload["timeframe"] = self.timeframe
        if self.alignment is not None:
            payload["alignment"] = self.alignment.value
        if self.ichimoku_periods is not None:
            payload["ichimoku_periods"] = self.ichimoku_periods.canonical_payload()
        if self.macd_periods is not None:
            payload["macd_periods"] = self.macd_periods.canonical_payload()
        if self.stochastic_smoothing_period is not None:
            payload["stochastic_smoothing_period"] = self.stochastic_smoothing_period
        return payload


@dataclass(frozen=True, slots=True)
class MarketBuildConfig:
    """Complete deterministic configuration for one market dataset build."""

    JSON_FIELDS: ClassVar[tuple[str, ...]] = (
        "base_timeframe",
        "features",
        "calendar_kind",
        "session_periods_per_year",
        "cross_asset_reference_symbol",
    )

    base_timeframe: str
    features: tuple[FeatureSpec, ...]
    calendar_kind: str = "continuous_24_7"
    session_periods_per_year: int | None = None
    cross_asset_reference_symbol: str | None = None
    schema_version: str = "market_build_v3"

    def __post_init__(self) -> None:
        require_non_empty(self.base_timeframe, field="base_timeframe")
        timeframe_hours(self.base_timeframe)
        raw_calendar = getattr(self.calendar_kind, "value", self.calendar_kind)
        try:
            calendar_kind = MarketCalendarKind(raw_calendar)
        except (TypeError, ValueError):
            raise ValueError("calendar_kind is not supported") from None
        object.__setattr__(self, "calendar_kind", calendar_kind.value)
        if calendar_kind is MarketCalendarKind.SESSION:
            if (
                isinstance(self.session_periods_per_year, bool)
                or not isinstance(self.session_periods_per_year, int)
                or self.session_periods_per_year <= 0
            ):
                raise ValueError(
                    "session_periods_per_year must be a positive integer for session data"
                )
        elif self.session_periods_per_year is not None:
            raise ValueError(
                "session_periods_per_year is valid only for session calendar data"
            )
        if self.cross_asset_reference_symbol is not None:
            require_non_empty(
                self.cross_asset_reference_symbol, field="cross_asset_reference_symbol"
            )
        if not self.features:
            raise ValueError("features must not be empty")
        names = tuple(spec.name for spec in self.features)
        if len(set(names)) != len(names):
            raise ValueError("feature names must be unique")
        if any(spec.timeframe == self.base_timeframe for spec in self.features):
            raise ValueError(
                "base timeframe features must omit timeframe instead of repeating it"
            )
        require_non_empty(self.schema_version, field="schema_version")
        if self.schema_version != "market_build_v3":
            raise ValueError("unsupported market build schema")

    @property
    def bar_hours(self) -> float:
        return timeframe_hours(self.base_timeframe)

    @property
    def native_timeframes(self) -> tuple[str, ...]:
        ordered: list[str] = []
        for spec in self.features:
            resolved = spec.resolved_timeframe(self.base_timeframe)
            if resolved not in ordered:
                ordered.append(resolved)
        return tuple(sorted(ordered, key=timeframe_hours))

    @property
    def global_feature_names(self) -> tuple[str, ...]:
        return (
            "active_fraction",
            "tradable_fraction",
            "market_return_mean",
            "market_return_dispersion",
        )

    def canonical_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "base_timeframe": self.base_timeframe,
            "bar_hours": self.bar_hours,
            "calendar_kind": self.calendar_kind,
            "session_periods_per_year": self.session_periods_per_year,
            "cross_asset_reference_symbol": self.cross_asset_reference_symbol,
            "features": tuple(spec.canonical_payload() for spec in self.features),
            "global_feature_names": self.global_feature_names,
            "feature_numerics_schema": PORTABLE_FEATURE_NUMERICS_SCHEMA,
            "schema_version": self.schema_version,
        }
        if any(spec.timeframe is not None for spec in self.features):
            payload["native_timeframes"] = self.native_timeframes
        return payload
