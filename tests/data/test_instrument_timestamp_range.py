"""Causal instrument timestamps must not wrap at the nanosecond boundary."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from tests.data.test_long_native_alignment import _source
from trade_rl.data.contracts import (
    FeatureKind,
    FeatureSpec,
    InstrumentContract,
    InstrumentExecutionRule,
)
from trade_rl.data.features.economic import build_market_economic_semantics
from trade_rl.data.features.multitimeframe import (
    align_clocked_native_feature,
    align_native_feature,
)
from trade_rl.data.native_clock import NativeBarClock, NativeClockKind


def _timestamps():
    return np.arange("2024-01-01T01", "2024-01-01T04", dtype="datetime64[h]").astype(
        "datetime64[ns]"
    )


def _economics(timestamps, contract, *, available_at=None):
    shape = (len(timestamps), 1)
    return build_market_economic_semantics(
        timestamps=timestamps,
        instruments=(contract,),
        row_present=np.ones(shape, dtype=bool),
        raw_tradable=np.ones(shape, dtype=bool),
        source_information_available=np.ones(shape, dtype=bool),
        available_at=timestamps[:, None] if available_at is None else available_at,
        close=np.full(shape, 100.0),
        funding_event_count=np.zeros(shape, dtype=np.int32),
    )


def _feature(timestamps, contract, *, clocked=False):
    raw = _source(timestamps, timestamps)
    spec = FeatureSpec("body", FeatureKind.BODY_RETURN)
    active = np.ones(len(timestamps), dtype=bool)
    if clocked:
        return align_clocked_native_feature(
            spec,
            raw,
            contract,
            timestamps,
            active,
            clock=NativeBarClock(NativeClockKind.FIXED_ELAPSED, 3600, timestamps[0]),
        )
    return align_native_feature(spec, raw, contract, timestamps, active, timeframe="1h")


_BAD_INSTANTS = (
    datetime(2500, 1, 1, tzinfo=UTC),
    datetime(1500, 1, 1, tzinfo=UTC),
    datetime(2262, 4, 11, 23, 47, 16, 854776, tzinfo=UTC),
    datetime(1677, 9, 21, 0, 12, 43, 145224, tzinfo=UTC),
)


@pytest.mark.parametrize("instant", _BAD_INSTANTS)
@pytest.mark.parametrize("field", ("listed_at", "delisted_at", "effective_at"))
def test_unrepresentable_instrument_time_rejected_at_construction(instant, field):
    with pytest.raises(ValueError, match="finite nanosecond range"):
        if field == "effective_at":
            InstrumentExecutionRule(instant, 0.25, 0.125, 50.0)
        else:
            InstrumentContract("SYNTH", **{field: instant})


@pytest.mark.parametrize("instant", _BAD_INSTANTS)
@pytest.mark.parametrize("field", ("listed_at", "delisted_at"))
@pytest.mark.parametrize("path", ("legacy_feature", "clocked_feature", "economic"))
def test_use_time_rejects_bypassed_invalid_instrument_lifetime(instant, field, path):
    # Explicit fault injection: constructor validation must not mask the
    # separate use-time range check. No untrusted object is used in production.
    contract = InstrumentContract("SYNTH")
    object.__setattr__(contract, field, instant)
    timestamps = _timestamps()
    with pytest.raises(ValueError, match="finite nanosecond range"):
        if path == "economic":
            _economics(timestamps, contract)
        else:
            _feature(timestamps, contract, clocked=path == "clocked_feature")


@pytest.mark.parametrize("instant", _BAD_INSTANTS)
@pytest.mark.parametrize("path", ("direct", "economic"))
def test_use_time_rejects_bypassed_invalid_rule_time(instant, path):
    rule = InstrumentExecutionRule(datetime(2020, 1, 1, tzinfo=UTC), 0.25, 0.125, 50.0)
    contract = InstrumentContract("SYNTH", execution_rules=(rule,))
    object.__setattr__(rule, "effective_at", instant)
    with pytest.raises(ValueError, match="finite nanosecond range"):
        if path == "direct":
            contract.execution_rule_arrays(_timestamps())
        else:
            _economics(_timestamps(), contract)


@pytest.mark.parametrize(
    "clock",
    [
        np.array(["2500-01-01", "2500-01-02"], dtype="datetime64[D]"),
        np.array([1, 1001], dtype="datetime64[ps]"),
        np.array(["NaT", "2024-01-01"], dtype="datetime64[ns]"),
    ],
)
@pytest.mark.parametrize("dynamic", [False, True])
def test_execution_rule_observation_clock_cannot_wrap_or_round(clock, dynamic):
    rules = (
        (InstrumentExecutionRule(datetime(1700, 1, 1, tzinfo=UTC), 0.25, 0.125, 50.0),)
        if dynamic
        else ()
    )
    contract = InstrumentContract("SYNTH", execution_rules=rules)
    with pytest.raises(ValueError, match="finite nanosecond range|sub-nanosecond|NaT"):
        contract.execution_rule_arrays(clock)


def test_representable_non_utc_lifetime_and_rule_boundaries_remain_exact():
    jst = timezone(timedelta(hours=9))
    timestamps = _timestamps()
    listed = datetime(2024, 1, 1, 10, tzinfo=jst)
    delisted = datetime(2024, 1, 1, 12, tzinfo=jst)
    contract = InstrumentContract(
        "SYNTH",
        listed_at=listed,
        delisted_at=delisted,
        execution_rules=(
            InstrumentExecutionRule(datetime(2024, 1, 1, tzinfo=UTC), 0.1, 0.01, 1.0),
            InstrumentExecutionRule(
                datetime(2024, 1, 1, 11, tzinfo=jst), 0.2, 0.02, 2.0
            ),
        ),
    )
    economics = _economics(timestamps, contract)
    np.testing.assert_array_equal(economics.symbol_active[:, 0], [True, True, False])
    np.testing.assert_array_equal(economics.tradable[:, 0], [True, True, False])
    np.testing.assert_array_equal(economics.tick_size[:, 0], [0.1, 0.2, 0.2])
    np.testing.assert_array_equal(economics.lot_size[:, 0], [0.01, 0.02, 0.02])
    np.testing.assert_array_equal(economics.minimum_notional[:, 0], [1.0, 2.0, 2.0])
    np.testing.assert_array_equal(
        _feature(timestamps, contract)[1], [True, True, False]
    )
    np.testing.assert_array_equal(
        _feature(timestamps, contract, clocked=True)[1], [False, True, False]
    )


@pytest.mark.parametrize("path", ["market_clock", "publication"])
@pytest.mark.parametrize(
    "bad",
    [
        np.array(["2500-01-01", "2500-01-02", "2500-01-03"], dtype="datetime64[D]"),
        np.array([1, 1001, 2001], dtype="datetime64[ps]"),
        np.array(["NaT", "2024-01-01", "2024-01-02"], dtype="datetime64[ns]"),
    ],
)
def test_economic_clock_never_rounds_or_wraps_before_causal_mask(path, bad):
    contract = InstrumentContract("SYNTH")
    with pytest.raises(ValueError, match="finite nanosecond range|sub-nanosecond|NaT"):
        if path == "market_clock":
            _economics(bad, contract)
        else:
            _economics(_timestamps(), contract, available_at=bad[:, None])


def test_execution_rule_history_orders_by_utc_across_dst_fold():
    # Same ZoneInfo wall-time order is not actual chronological order.
    eastern = ZoneInfo("America/New_York")
    rules = (
        InstrumentExecutionRule(
            datetime(2024, 11, 3, 0, 0, tzinfo=eastern), 1, 0.1, 10
        ),
        InstrumentExecutionRule(
            datetime(2024, 11, 3, 1, 45, tzinfo=eastern, fold=0), 2, 0.2, 20
        ),
        InstrumentExecutionRule(
            datetime(2024, 11, 3, 1, 15, tzinfo=eastern, fold=1), 3, 0.3, 30
        ),
    )
    clock = np.array(
        [
            "2024-11-03T05:30",
            "2024-11-03T05:45",
            "2024-11-03T06:00",
            "2024-11-03T06:15",
            "2024-11-03T06:30",
        ],
        dtype="datetime64[m]",
    )
    # Input order is deliberately reversed; construction is the canonical sorter.
    contract = InstrumentContract("SYNTH", execution_rules=rules[::-1])
    assert [item.tick_size for item in contract.execution_rules] == [1, 2, 3]
    assert [
        item["effective_at"] for item in contract.canonical_payload()["execution_rules"]
    ] == [
        "2024-11-03T00:00:00-04:00",
        "2024-11-03T01:45:00-04:00",
        "2024-11-03T01:15:00-05:00",
    ]
    for array, expected in zip(
        contract.execution_rule_arrays(clock),
        ([1, 2, 2, 3, 3], [0.1, 0.2, 0.2, 0.3, 0.3], [10, 20, 20, 30, 30]),
        strict=True,
    ):
        np.testing.assert_array_equal(array, expected)
    with pytest.raises(ValueError, match="history does not cover all timestamps"):
        contract.execution_rule_arrays(
            np.array(["2024-11-03T03:59"], dtype="datetime64[m]")
        )


def test_distinct_fold_instants_are_not_duplicate_rules():
    eastern = ZoneInfo("America/New_York")
    earlier = datetime(2024, 11, 3, 1, 30, tzinfo=eastern, fold=0)
    later = datetime(2024, 11, 3, 1, 30, tzinfo=eastern, fold=1)
    first = InstrumentExecutionRule(earlier, 1, 0.1, 10)
    second = InstrumentExecutionRule(later, 2, 0.2, 20)
    contract = InstrumentContract("SYNTH", execution_rules=(second, first))
    clock = np.array(
        ["2024-11-03T05:30", "2024-11-03T06:29", "2024-11-03T06:30"],
        dtype="datetime64[m]",
    )
    for array, expected in zip(
        contract.execution_rule_arrays(clock),
        ([1, 1, 2], [0.1, 0.1, 0.2], [10, 10, 20]),
        strict=True,
    ):
        np.testing.assert_array_equal(array, expected)
    # Different local representations of the SAME instant are duplicates.
    duplicate = InstrumentExecutionRule(
        datetime(2024, 11, 3, 5, 30, tzinfo=UTC), 3, 3, 3
    )
    with pytest.raises(ValueError, match="effective_at values must be unique"):
        InstrumentContract("SYNTH", execution_rules=(first, duplicate))


def test_instrument_lifetime_is_ordered_by_utc_not_wall_time():
    eastern = ZoneInfo("America/New_York")
    listed = datetime(2024, 11, 3, 1, 45, tzinfo=eastern, fold=0)
    delisted = datetime(2024, 11, 3, 1, 15, tzinfo=eastern, fold=1)
    contract = InstrumentContract("SYNTH", listed_at=listed, delisted_at=delisted)
    clock = np.array(
        [
            "2024-11-03T05:30",
            "2024-11-03T05:45",
            "2024-11-03T06:14",
            "2024-11-03T06:15",
        ],
        dtype="datetime64[m]",
    )
    np.testing.assert_array_equal(
        _economics(clock, contract).symbol_active[:, 0], [False, True, True, False]
    )
    with pytest.raises(ValueError, match="delisted_at"):
        InstrumentContract("SYNTH", listed_at=delisted, delisted_at=listed)


def test_legacy_decision_clock_rejects_reverse_order_and_masks_delisting():
    clock = _timestamps()
    raw = _source(clock, clock)
    contract = InstrumentContract(
        "SYNTH", delisted_at=datetime(2024, 1, 1, 3, tzinfo=UTC)
    )
    spec = FeatureSpec("body", FeatureKind.BODY_RETURN)
    active = np.ones(len(clock), dtype=bool)
    result = align_native_feature(spec, raw, contract, clock, active, timeframe="1h")
    np.testing.assert_array_equal(result[1], [True, True, False])
    np.testing.assert_array_equal(
        result[0],
        [
            math.log(float(raw.close[0] / raw.open[0])),
            math.log(float(raw.close[1] / raw.open[1])),
            0.0,
        ],
    )
    with pytest.raises(
        ValueError, match="base timestamps must be nonempty and strictly increasing"
    ):
        align_native_feature(spec, raw, contract, clock[::-1], active, timeframe="1h")


def test_exact_representable_instrument_datetime_boundaries():
    earliest = datetime(1677, 9, 21, 0, 12, 43, 145225, tzinfo=UTC)
    latest = datetime(2262, 4, 11, 23, 47, 16, 854775, tzinfo=UTC)
    contract = InstrumentContract(
        "SYNTH",
        listed_at=earliest,
        delisted_at=latest,
        execution_rules=(
            InstrumentExecutionRule(latest, 2, 0.2, 20),
            InstrumentExecutionRule(earliest, 1, 0.1, 10),
        ),
    )
    clock = np.array(
        [-9223372036854775000, 9223372036854774999, 9223372036854775000],
        dtype="datetime64[ns]",
    )
    np.testing.assert_array_equal(
        _economics(clock, contract).symbol_active[:, 0], [True, True, False]
    )
    for array, expected in zip(
        contract.execution_rule_arrays(clock),
        ([1, 1, 2], [0.1, 0.1, 0.2], [10, 10, 20]),
        strict=True,
    ):
        np.testing.assert_array_equal(array, expected)


@pytest.mark.parametrize(
    ("clock", "message"),
    [
        (np.array(["2500-01-01"], dtype="datetime64[D]"), "finite nanosecond range"),
        (np.array([1], dtype="datetime64[ps]"), "sub-nanosecond"),
        (np.array(["NaT"], dtype="datetime64[ns]"), "NaT"),
    ],
)
def test_legacy_decision_clock_rejects_lossy_time_before_alignment(clock, message):
    timestamps = _timestamps()
    raw = _source(timestamps, timestamps)
    with pytest.raises(ValueError, match=message):
        align_native_feature(
            FeatureSpec("body", FeatureKind.BODY_RETURN),
            raw,
            InstrumentContract("SYNTH"),
            clock,
            np.ones(len(clock), dtype=bool),
            timeframe="1h",
        )


def test_economic_availability_scalar_broadcast_preserves_exact_timestamp():
    clock = _timestamps()
    instant = np.datetime64("2024-01-01T02:00", "m")
    result = _economics(clock, InstrumentContract("SYNTH"), available_at=instant)
    np.testing.assert_array_equal(
        result.information_available[:, 0], [False, True, True]
    )
    assert result.available_at.dtype == np.dtype("datetime64[ns]")
    assert np.all(result.available_at == instant)


@pytest.mark.parametrize("duplicate", [False, True])
def test_use_time_rejects_bypassed_rule_order_or_duplicate(duplicate):
    first = InstrumentExecutionRule(datetime(2020, 1, 1, tzinfo=UTC), 1, 0.1, 10)
    second = InstrumentExecutionRule(datetime(2021, 1, 1, tzinfo=UTC), 2, 0.2, 20)
    contract = InstrumentContract("SYNTH", execution_rules=(first, second))
    object.__setattr__(
        contract, "execution_rules", (first, first) if duplicate else (second, first)
    )
    with pytest.raises(
        ValueError, match="effective_at UTC order must be strictly increasing"
    ):
        contract.execution_rule_arrays(_timestamps())


@pytest.mark.parametrize(
    "bad",
    [
        np.array(["NaT"], dtype="datetime64[ns]"),
        np.array(["2500-01-01"], dtype="datetime64[D]"),
        np.array([1], dtype="datetime64[ps]"),
        np.array([], dtype="datetime64[ns]"),
    ],
)
def test_legacy_alignment_rejects_corrupted_raw_timestamp_storage(bad):
    # A normally constructed RawMarketSeries rejects these; simulate broken
    # storage to exercise the legacy regularity guard independently.
    clock = _timestamps()
    raw = _source(clock[:1], clock[:1])
    object.__setattr__(raw, "timestamps", bad)
    with pytest.raises(
        ValueError, match="native market timestamps must be finite, nonempty datetime64"
    ):
        align_native_feature(
            FeatureSpec("body", FeatureKind.BODY_RETURN),
            raw,
            InstrumentContract("SYNTH"),
            clock,
            np.ones(len(clock), dtype=bool),
            timeframe="1h",
        )


@pytest.mark.parametrize(
    ("instant", "message"),
    [
        (np.datetime64("2500-01-01", "D"), "finite nanosecond range"),
        (np.datetime64(1, "ps"), "sub-nanosecond"),
        (np.datetime64("NaT", "ns"), "NaT"),
    ],
)
@pytest.mark.parametrize("scalar", [True, False])
def test_economic_availability_rejects_invalid_scalar_or_zero_dimensional(
    instant, message, scalar
):
    with pytest.raises(ValueError, match=message):
        _economics(
            _timestamps(),
            InstrumentContract("SYNTH"),
            available_at=instant if scalar else np.asarray(instant),
        )


@pytest.mark.parametrize("unit", ["ns", "m"])
def test_byteswapped_clock_preserves_rules_and_economic_publication(unit):
    clock = _timestamps().astype(f"datetime64[{unit}]")
    nonnative = clock.astype(clock.dtype.newbyteorder("S"))
    assert not nonnative.dtype.isnative
    contract = InstrumentContract(
        "SYNTH",
        execution_rules=(
            InstrumentExecutionRule(datetime(2024, 1, 1, tzinfo=UTC), 1, 0.1, 10),
            InstrumentExecutionRule(datetime(2024, 1, 1, 2, tzinfo=UTC), 2, 0.2, 20),
        ),
    )
    for actual, expected in zip(
        contract.execution_rule_arrays(nonnative),
        ([1, 2, 2], [0.1, 0.2, 0.2], [10, 20, 20]),
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)
    publication = np.array(
        ["2024-01-01T02:00", "2024-01-01T02:00", "2024-01-01T04:00"],
        dtype=f"datetime64[{unit}]",
    )
    publication = publication.astype(publication.dtype.newbyteorder("S"))
    for available_at, expected in (
        (publication[:, None], [False, True, False]),
        (publication[0:1].reshape(()), [False, True, True]),
    ):
        result = _economics(nonnative, contract, available_at=available_at)
        np.testing.assert_array_equal(result.tick_size[:, 0], [1, 2, 2])
        np.testing.assert_array_equal(result.information_available[:, 0], expected)
        assert result.available_at.dtype == np.dtype("datetime64[ns]")
        np.testing.assert_array_equal(
            result.available_at,
            np.broadcast_to(available_at, (3, 1)),
        )
