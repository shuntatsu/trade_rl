"""Deterministic causal construction of :class:`MarketDataset`."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone

import numpy as np

from trade_rl.artifacts.hashing import content_digest
from trade_rl.data.build.economics import ExecutionEconomicsProfile
from trade_rl.data.contracts import (
    FeatureKind,
    FeatureSpec,
    InstrumentContract,
    MarketBuildConfig,
    MarketCalendarKind,
    NormalizationMode,
)
from trade_rl.data.features.core import calculate_feature_events
from trade_rl.data.features.cross_asset import (
    CROSS_ASSET_FEATURE_KINDS,
    calculate_cross_asset_feature_events,
)
from trade_rl.data.features.economic import build_market_economic_semantics
from trade_rl.data.features.multitimeframe import (
    _align_native_feature_events,
    _align_published_events,
    _dependency_available_at,
)
from trade_rl.data.features.numerics import (
    portable_log,
    portable_mean,
    portable_std,
)
from trade_rl.data.identity import (
    MARKET_DATASET_IDENTITY_SCHEMA,
    content_and_arrays_digest,
)
from trade_rl.data.market import MarketDataset
from trade_rl.data.source import (
    MarketDataSource,
    MultiTimeframeMarketDataSource,
    RawMarketSeries,
)

_NS_PER_HOUR = 3_600_000_000_000
# Bound the extra vector workspace per derived feature column.
_CARRY_VECTOR_LIMIT = 65_536


def _utc_datetime64(value: datetime) -> np.datetime64:
    resolved = value.astimezone(timezone.utc).replace(tzinfo=None)
    return np.datetime64(resolved, "ns")


def _contiguous_window(mask: np.ndarray, start: int, stop: int) -> bool:
    return bool(np.all(mask[start:stop]))


def _calculate_one_bar_returns(
    *,
    close: np.ndarray,
    causal_row_present: np.ndarray,
    symbol_active: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate contiguous one-bar returns without per-bar mask rebuilding."""

    close_values = np.asarray(close, dtype=np.float64)
    row_present = np.asarray(causal_row_present, dtype=np.bool_)
    active = np.asarray(symbol_active, dtype=np.bool_)
    if (
        close_values.ndim != 2
        or row_present.shape != close_values.shape
        or active.shape != close_values.shape
    ):
        raise ValueError("one-bar return inputs must share a two-dimensional shape")
    valid = row_present & active
    available = np.zeros_like(valid)
    available[1:] = valid[1:] & valid[:-1]
    returns = np.zeros_like(close_values)
    ratios = np.ones_like(close_values[1:])
    np.divide(
        close_values[1:],
        close_values[:-1],
        out=ratios,
        where=available[1:],
    )
    returns[1:] = np.where(available[1:], portable_log(ratios), 0.0)
    return returns, available


def _carry_aged_feature(
    event_values: np.ndarray,
    event_valid: np.ndarray,
    event_age_hours: np.ndarray,
    active: np.ndarray,
    timestamps: np.ndarray,
    *,
    max_staleness_hours: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Carry derived events while retaining the native source event age."""

    values = np.zeros_like(event_values, dtype=np.float64)
    available = np.zeros_like(event_valid, dtype=np.bool_)
    age = np.full_like(event_values, max_staleness_hours, dtype=np.float64)
    staleness = np.ones_like(event_values, dtype=np.float64)
    timestamp_ns = timestamps.astype("datetime64[ns]").astype(np.int64)
    if (
        type(event_values) is np.ndarray
        and type(event_valid) is np.ndarray
        and type(event_age_hours) is np.ndarray
        and type(active) is np.ndarray
        and type(timestamps) is np.ndarray
        and event_values.ndim == 1
        and event_values.shape
        == event_valid.shape
        == event_age_hours.shape
        == active.shape
        == timestamps.shape
        and event_values.dtype == event_age_hours.dtype == np.dtype(np.float64)
        and event_valid.dtype == active.dtype == np.dtype(np.bool_)
        and timestamps.dtype == np.dtype("datetime64[ns]")
        and type(max_staleness_hours) is float
        # Dispatch only when all floating operations stay in the normal
        # binary64 range, including under np.errstate(all='raise').
        and 1e-100 <= max_staleness_hours <= 1e100
        and 0 < len(timestamp_ns) <= _CARRY_VECTOR_LIMIT
        and timestamp_ns[0] != np.iinfo(np.int64).min
        and np.all(timestamp_ns[1:] >= timestamp_ns[:-1])
        and int(timestamp_ns[-1]) - int(timestamp_ns[0]) <= np.iinfo(np.int64).max
        and np.isfinite(event_values).all()
        and np.isfinite(event_age_hours).all()
        and np.all(
            (event_age_hours == 0.0)
            | ((event_age_hours >= 1e-100) & (event_age_hours <= 1e100))
        )
    ):
        # The most recent reset/event can only come from the current prefix.
        # Inactive rows erase the previous owner, even when marked valid.
        rows = np.arange(len(event_values), dtype=np.intp)
        events = event_valid & active
        last = np.maximum.accumulate(np.where(events | ~active, rows, -1))
        selected = (last >= 0) & active & events[np.maximum(last, 0)]
        idx = rows[selected]
        owners = last[selected]
        # Subtract exact integer clocks before rounding to binary64.
        elapsed = (timestamp_ns[idx] - timestamp_ns[owners]).astype(
            np.float64
        ) / _NS_PER_HOUR
        carried_age = event_age_hours[owners] + elapsed
        age[idx] = carried_age
        staleness[idx] = np.minimum(carried_age / max_staleness_hours, 1.0)
        fresh = carried_age <= max_staleness_hours + 1e-12
        available[idx[fresh]] = True
        values[idx[fresh]] = event_values[owners[fresh]]
        return values, available, age, staleness

    last_index: int | None = None
    last_value = 0.0
    initial_age = 0.0
    for index in range(len(event_values)):
        if not active[index]:
            last_index = None
            continue
        if event_valid[index]:
            last_index = index
            last_value = float(event_values[index])
            initial_age = float(event_age_hours[index])
        if last_index is None:
            continue
        elapsed = float(timestamp_ns[index] - timestamp_ns[last_index]) / _NS_PER_HOUR
        age_hours = initial_age + elapsed
        age[index] = age_hours
        staleness[index] = min(age_hours / max_staleness_hours, 1.0)
        if age_hours <= max_staleness_hours + 1e-12:
            values[index] = last_value
            available[index] = True
    return values, available, age, staleness


def _regular_clock(
    series: tuple[RawMarketSeries, ...],
    *,
    step_ns: int,
) -> np.ndarray:
    first = min(
        int(value.timestamps[0].astype("datetime64[ns]").astype(np.int64))
        for value in series
    )
    last = max(
        int(value.timestamps[-1].astype("datetime64[ns]").astype(np.int64))
        for value in series
    )
    if last <= first:
        raise ValueError("market source does not contain a usable time range")
    count, remainder = divmod(last - first, step_ns)
    if remainder != 0:
        raise ValueError("market source endpoints do not align to base timeframe")
    return (first + np.arange(count + 1, dtype=np.int64) * step_ns).astype(
        "datetime64[ns]"
    )


def _session_clock(series: tuple[RawMarketSeries, ...]) -> np.ndarray:
    values = np.concatenate(
        tuple(item.timestamps.astype("datetime64[ns]") for item in series)
    )
    timestamps = np.unique(values)
    if timestamps.size < 3:
        raise ValueError("market source does not contain a usable session range")
    return timestamps


def _align_series(
    raw: RawMarketSeries,
    timestamps: np.ndarray,
    *,
    step_ns: int | None,
) -> dict[str, np.ndarray]:
    n_bars = len(timestamps)
    raw_ns = raw.timestamps.astype("datetime64[ns]").astype(np.int64)
    clock_ns = timestamps.astype("datetime64[ns]").astype(np.int64)
    if step_ns is None:
        indices = np.searchsorted(clock_ns, raw_ns)
        if np.any(indices >= n_bars) or np.any(clock_ns[indices] != raw_ns):
            raise ValueError("raw timestamps fall outside the resolved session clock")
    else:
        first = int(clock_ns[0])
        offsets = raw_ns - first
        if np.any(offsets < 0) or np.any(offsets % step_ns != 0):
            raise ValueError(
                "raw timestamps do not align to the configured base timeframe"
            )
        indices = offsets // step_ns
        if np.any(indices >= n_bars):
            raise ValueError("raw timestamps fall outside the resolved market clock")

    result = {
        "open": np.ones(n_bars, dtype=np.float64),
        "high": np.ones(n_bars, dtype=np.float64),
        "low": np.ones(n_bars, dtype=np.float64),
        "close": np.ones(n_bars, dtype=np.float64),
        "volume": np.zeros(n_bars, dtype=np.float64),
        "funding_rate": np.zeros(n_bars, dtype=np.float64),
        "tradable": np.zeros(n_bars, dtype=np.bool_),
        "funding_available": np.zeros(n_bars, dtype=np.bool_),
        "funding_event_count": np.zeros(n_bars, dtype=np.int32),
        "row_present": np.zeros(n_bars, dtype=np.bool_),
        "information_available": np.zeros(n_bars, dtype=np.bool_),
        "available_at": timestamps.copy(),
    }
    for field_name in ("open", "high", "low", "close", "volume", "funding_rate"):
        result[field_name][indices] = getattr(raw, field_name)
    result["tradable"][indices] = raw.tradable
    assert raw.funding_available is not None
    assert raw.available_at is not None
    result["funding_available"][indices] = raw.funding_available
    assert raw.funding_event_count is not None
    result["funding_event_count"][indices] = raw.funding_event_count
    result["row_present"][indices] = True
    result["available_at"][indices] = raw.available_at
    result["information_available"][indices] = raw.available_at <= raw.timestamps

    last_close = 1.0
    has_close = False
    for index in range(n_bars):
        if result["row_present"][index]:
            last_close = float(result["close"][index])
            has_close = True
        elif has_close:
            result["open"][index] = last_close
            result["high"][index] = last_close
            result["low"][index] = last_close
            result["close"][index] = last_close
    return result


class MarketDatasetBuilder:
    """Build one causal and content-addressed market dataset."""

    def __init__(self, config: MarketBuildConfig) -> None:
        self.config = config

    def build(
        self,
        source: MarketDataSource,
        instruments: tuple[InstrumentContract, ...],
        *,
        identity_provenance: Mapping[str, object] | None = None,
        execution_economics: ExecutionEconomicsProfile | None = None,
    ) -> MarketDataset:
        if not instruments:
            raise ValueError("instruments must not be empty")
        symbols = tuple(contract.symbol for contract in instruments)
        if len(set(symbols)) != len(symbols):
            raise ValueError("instrument symbols must be unique")
        raw_series = tuple(source.load(symbol) for symbol in symbols)
        step_ns = int(round(self.config.bar_hours * _NS_PER_HOUR))
        if self.config.calendar_kind == MarketCalendarKind.SESSION.value:
            timestamps = _session_clock(raw_series)
            alignment_step: int | None = None
        else:
            timestamps = _regular_clock(raw_series, step_ns=step_ns)
            alignment_step = step_ns
        n_bars = len(timestamps)
        n_symbols = len(symbols)
        n_features = len(self.config.features)

        open_price = np.ones((n_bars, n_symbols), dtype=np.float64)
        high = np.ones_like(open_price)
        low = np.ones_like(open_price)
        close = np.ones_like(open_price)
        volume = np.zeros_like(open_price)
        funding_rate = np.zeros_like(open_price)
        row_present = np.zeros((n_bars, n_symbols), dtype=np.bool_)
        raw_tradable = np.zeros_like(row_present)
        funding_available = np.zeros_like(row_present)
        funding_event_count = np.zeros_like(row_present, dtype=np.int32)
        information_available = np.zeros_like(row_present)
        available_at = np.broadcast_to(timestamps[:, None], row_present.shape).copy()
        symbol_active = np.zeros_like(row_present)

        for symbol_index, (contract, raw) in enumerate(zip(instruments, raw_series)):
            aligned = _align_series(raw, timestamps, step_ns=alignment_step)
            open_price[:, symbol_index] = aligned["open"]
            high[:, symbol_index] = aligned["high"]
            low[:, symbol_index] = aligned["low"]
            close[:, symbol_index] = aligned["close"]
            volume[:, symbol_index] = aligned["volume"]
            funding_rate[:, symbol_index] = aligned["funding_rate"]
            row_present[:, symbol_index] = aligned["row_present"]
            raw_tradable[:, symbol_index] = aligned["tradable"]
            funding_available[:, symbol_index] = aligned["funding_available"]
            funding_event_count[:, symbol_index] = aligned["funding_event_count"]
            information_available[:, symbol_index] = aligned["information_available"]
            available_at[:, symbol_index] = aligned["available_at"]

        if execution_economics is None:
            economics = build_market_economic_semantics(
                timestamps=timestamps,
                instruments=instruments,
                row_present=row_present,
                raw_tradable=raw_tradable,
                source_information_available=information_available,
                available_at=available_at,
                close=close,
                funding_event_count=funding_event_count,
            )
        else:
            economics = build_market_economic_semantics(
                timestamps=timestamps,
                instruments=instruments,
                row_present=row_present,
                raw_tradable=raw_tradable,
                source_information_available=information_available,
                available_at=available_at,
                close=close,
                funding_event_count=funding_event_count,
                fee_rate=execution_economics.fee_rate,
                maker_fee_rate=execution_economics.maker_fee_rate,
                taker_fee_rate=execution_economics.taker_fee_rate,
                spread_rate=execution_economics.spread_rate,
                max_participation_rate=(execution_economics.max_participation_rate),
                borrow_available=execution_economics.borrow_available,
                borrow_rate=execution_economics.borrow_rate,
            )
        symbol_active = economics.symbol_active
        information_available = economics.information_available
        available_at = economics.available_at
        causal_row_present = row_present & information_available
        tradable = economics.tradable
        features = np.zeros((n_bars, n_symbols, n_features), dtype=np.float64)
        feature_available = np.zeros_like(features, dtype=np.bool_)
        feature_age_hours = np.ones_like(features, dtype=np.float64)
        feature_staleness = np.ones_like(features, dtype=np.float64)
        native_cache: dict[tuple[str, str], RawMarketSeries] = {}

        def feature_column(
            spec: FeatureSpec,
            symbol_index: int,
            contract: InstrumentContract,
            *,
            include_event_indices: bool = False,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
            native_timeframe = spec.resolved_timeframe(self.config.base_timeframe)
            if native_timeframe == self.config.base_timeframe:
                # Events are computed on every physically present row, then
                # published at the latest available_at of their source rows
                # and as-of aligned to the decision clock, as on the native
                # path. A late row is therefore hidden from every decision
                # before its available_at (directly and through any window),
                # and usable by later decisions instead of a permanent gap.
                event_values, event_valid, source_start = calculate_feature_events(
                    spec,
                    open_price=open_price[:, symbol_index],
                    high=high[:, symbol_index],
                    low=low[:, symbol_index],
                    close=close[:, symbol_index],
                    volume=volume[:, symbol_index],
                    funding_rate=funding_rate[:, symbol_index],
                    funding_available=funding_available[:, symbol_index],
                    row_present=(
                        row_present[:, symbol_index] & tradable[:, symbol_index]
                        if spec.requires_complete_native_rows
                        else row_present[:, symbol_index]
                    ),
                    active=symbol_active[:, symbol_index],
                )
                event_available_at = _dependency_available_at(
                    available_at[:, symbol_index], event_valid, source_start
                )
                return _align_published_events(
                    spec.max_staleness_hours,
                    timestamps,
                    (event_values, event_valid, event_available_at),
                    timestamps,
                    symbol_active[:, symbol_index],
                    include_event_indices=include_event_indices,
                )
            if not isinstance(source, MultiTimeframeMarketDataSource):
                raise ValueError(
                    "native multi-timeframe features require a "
                    "MultiTimeframeMarketDataSource"
                )
            key = (contract.symbol, native_timeframe)
            native = native_cache.get(key)
            if native is None:
                native = source.load_timeframe(contract.symbol, native_timeframe)
                native_cache[key] = native
            return _align_native_feature_events(
                spec,
                native,
                contract,
                timestamps,
                symbol_active[:, symbol_index],
                timeframe=native_timeframe,
                include_event_indices=include_event_indices,
            )

        for symbol_index, contract in enumerate(instruments):
            for feature_index, spec in enumerate(self.config.features):
                if spec.kind in CROSS_ASSET_FEATURE_KINDS:
                    continue
                values, available, age_hours, staleness, _ = feature_column(
                    spec, symbol_index, contract
                )
                features[:, symbol_index, feature_index] = values
                feature_available[:, symbol_index, feature_index] = available
                feature_age_hours[:, symbol_index, feature_index] = age_hours
                feature_staleness[:, symbol_index, feature_index] = staleness

        # Cross-asset channels are derived only after every symbol's native
        # one-bar return has been causally aligned to the base decision clock.
        # This prevents symbol-order dependence and keeps rolling windows on
        # completed native events rather than repeated carried values.
        #
        # The aligned return channel is private: an unnormalized one-bar log
        # return on the feature's native timeframe, computed through the same
        # point-in-time path as a public feature of that timeframe. At a
        # decision row it holds the latest return whose source rows were all
        # published by that row; it is available only while that return's age
        # (hours since its close) is within the cross-asset spec's
        # max_staleness_hours. Exact selected native row indices distinguish
        # newly published events from carried values even at equal ages.
        # Neither the return channel nor its indices are public feature columns.
        return_channels: dict[
            tuple[str, float], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        for feature_index, spec in enumerate(self.config.features):
            if spec.kind not in CROSS_ASSET_FEATURE_KINDS:
                continue
            native_timeframe = spec.resolved_timeframe(self.config.base_timeframe)
            # Invalid reference authority must fail before any additional
            # sub-base source is loaded (possibly over a remote provider).
            reference_symbol = self.config.cross_asset_reference_symbol
            if reference_symbol is None:
                raise ValueError(
                    "cross-asset features require cross_asset_reference_symbol"
                )
            # The return channel is private, unnormalized and independent of
            # every public FeatureSpec: a public log_return column may be
            # z-scored, clipped by a short staleness or duplicated, none of
            # which may change what "return" means for cross-asset statistics.
            channel_key = (native_timeframe, spec.max_staleness_hours)
            channel = return_channels.get(channel_key)
            if channel is None:
                channel_spec = FeatureSpec(
                    name="implicit_one_bar_log_return",
                    kind=FeatureKind.LOG_RETURN,
                    lookback=1,
                    normalization=NormalizationMode.NONE,
                    timeframe=(
                        None
                        if native_timeframe == self.config.base_timeframe
                        else native_timeframe
                    ),
                    max_staleness_hours=spec.max_staleness_hours,
                )
                aligned_returns = np.zeros((n_bars, n_symbols), dtype=np.float64)
                aligned_available = np.zeros((n_bars, n_symbols), dtype=np.bool_)
                aligned_ages = np.zeros((n_bars, n_symbols), dtype=np.float64)
                aligned_indices = np.full((n_bars, n_symbols), -1, dtype=np.int64)
                for symbol_index, contract in enumerate(instruments):
                    values, available, age_hours, _, indices = feature_column(
                        channel_spec,
                        symbol_index,
                        contract,
                        include_event_indices=True,
                    )
                    if indices is None:
                        raise RuntimeError("private return channel lacks event indices")
                    aligned_returns[:, symbol_index] = values
                    aligned_available[:, symbol_index] = available
                    aligned_ages[:, symbol_index] = age_hours
                    aligned_indices[:, symbol_index] = indices
                channel = (
                    aligned_returns,
                    aligned_available,
                    aligned_ages,
                    aligned_indices,
                )
                return_channels[channel_key] = channel
            aligned_returns, aligned_available, aligned_ages, aligned_indices = channel
            events = calculate_cross_asset_feature_events(
                spec,
                aligned_returns=aligned_returns,
                return_available=aligned_available,
                return_age_hours=aligned_ages,
                symbols=symbols,
                reference_symbol=reference_symbol,
                return_event_indices=aligned_indices,
            )
            for symbol_index in range(n_symbols):
                values, available, age_hours, staleness = _carry_aged_feature(
                    events.values[:, symbol_index],
                    events.valid[:, symbol_index],
                    events.source_age_hours[:, symbol_index],
                    symbol_active[:, symbol_index],
                    timestamps,
                    max_staleness_hours=spec.max_staleness_hours,
                )
                features[:, symbol_index, feature_index] = values
                feature_available[:, symbol_index, feature_index] = available
                feature_age_hours[:, symbol_index, feature_index] = age_hours
                feature_staleness[:, symbol_index, feature_index] = staleness

        one_bar_returns, one_bar_available = _calculate_one_bar_returns(
            close=close,
            causal_row_present=causal_row_present,
            symbol_active=symbol_active,
        )

        global_features = np.zeros(
            (n_bars, len(self.config.global_feature_names)), dtype=np.float64
        )
        global_feature_available = np.ones_like(global_features, dtype=np.bool_)
        global_feature_staleness = np.zeros_like(global_features, dtype=np.float32)
        global_feature_missing_reason = np.zeros_like(global_features, dtype=np.int16)
        global_features[:, 0] = np.count_nonzero(symbol_active, axis=1) / float(
            n_symbols
        )
        observable_tradable = tradable & information_available
        global_features[:, 1] = np.count_nonzero(observable_tradable, axis=1) / float(
            n_symbols
        )
        for index in range(n_bars):
            sample = one_bar_returns[index, one_bar_available[index]]
            if sample.size:
                global_features[index, 2] = portable_mean(sample)
                global_features[index, 3] = portable_std(sample)
            else:
                global_feature_available[index, 2:4] = False
                # A missing same-bar return sample has no elapsed age. Keep
                # the numeric placeholder at zero; the availability and
                # missing-reason arrays carry the actual absence semantics.
                global_feature_missing_reason[index, 2:4] = 1

        features = features.astype(np.float32)
        global_features = global_features.astype(np.float32)
        feature_age_hours = feature_age_hours.astype(np.float32)
        feature_staleness = feature_staleness.astype(np.float32)
        feature_names = tuple(spec.name for spec in self.config.features)
        feature_config_digest = content_digest(self.config.canonical_payload())
        normalization_digest = content_and_arrays_digest(
            {
                "schema": "normalization_state_v1",
                "feature_config_digest": feature_config_digest,
            },
            (
                ("features", features),
                ("feature_available", feature_available),
                ("feature_age_hours", feature_age_hours),
                ("feature_staleness", feature_staleness),
            ),
        )
        metadata = {
            "schema": MARKET_DATASET_IDENTITY_SCHEMA,
            "config": self.config.canonical_payload(),
            "feature_config_digest": feature_config_digest,
            "normalization_digest": normalization_digest,
            "symbols": symbols,
            "instruments": tuple(
                contract.canonical_payload() for contract in instruments
            ),
            "feature_names": feature_names,
            "global_feature_names": self.config.global_feature_names,
        }
        if identity_provenance is not None:
            metadata["metadata_evidence"] = identity_provenance
        if execution_economics is not None:
            metadata["execution_economics"] = execution_economics.to_payload()
        periods_per_year = (
            int(round(365.0 * 24.0 / self.config.bar_hours))
            if self.config.calendar_kind == MarketCalendarKind.CONTINUOUS.value
            else int(self.config.session_periods_per_year or 0)
        )
        return MarketDataset(
            dataset_id="0" * 64,
            symbols=symbols,
            timestamps=timestamps,
            features=features,
            global_features=global_features,
            global_feature_available=global_feature_available,
            global_feature_staleness_hours=global_feature_staleness,
            global_feature_missing_reason=global_feature_missing_reason,
            open=open_price,
            high=high,
            low=low,
            close=close,
            volume=volume,
            funding_rate=funding_rate,
            funding_event_count=funding_event_count,
            symbol_active=economics.symbol_active,
            asset_active=economics.asset_active,
            tradable=economics.tradable,
            information_available=economics.information_available,
            available_at=economics.available_at,
            fee_rate=economics.fee_rate,
            maker_fee_rate=economics.maker_fee_rate,
            taker_fee_rate=economics.taker_fee_rate,
            spread_rate=economics.spread_rate,
            max_participation_rate=economics.max_participation_rate,
            minimum_notional=economics.minimum_notional,
            lot_size=economics.lot_size,
            tick_size=economics.tick_size,
            borrow_available=economics.borrow_available,
            borrow_rate=economics.borrow_rate,
            funding_due=economics.funding_due,
            buy_allowed=economics.buy_allowed,
            sell_allowed=economics.sell_allowed,
            mark_price=economics.mark_price,
            index_price=economics.index_price,
            feature_available=feature_available,
            feature_staleness_hours=feature_age_hours,
            feature_staleness=feature_staleness,
            feature_names=feature_names,
            global_feature_names=self.config.global_feature_names,
            volume_units=tuple(contract.volume_unit for contract in instruments),
            contract_multipliers=np.asarray(
                [contract.contract_multiplier for contract in instruments],
                dtype=np.float64,
            ),
            feature_config_digest=feature_config_digest,
            normalization_digest=normalization_digest,
            periods_per_year=periods_per_year,
            calendar_kind=self.config.calendar_kind,
            nominal_bar_hours=self.config.bar_hours,
        ).with_content_identity(metadata)
