"""Causal instrument timestamps must not wrap at the nanosecond boundary."""

from __future__ import annotations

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


@pytest.mark.parametrize(
    "lifetime",
    [
        {"listed_at": datetime(2500, 1, 1, tzinfo=UTC)},
        {"listed_at": datetime(1500, 1, 1, tzinfo=UTC)},
        {"delisted_at": datetime(2500, 1, 1, tzinfo=UTC)},
        {"listed_at": datetime(2262, 4, 11, 23, 47, 16, 854776, tzinfo=UTC)},
        {"listed_at": datetime(1677, 9, 21, 0, 12, 43, 145224, tzinfo=UTC)},
    ],
)
@pytest.mark.parametrize("path", ["legacy_feature", "clocked_feature", "economic"])
def test_unrepresentable_instrument_lifetime_is_rejected(lifetime, path):
    contract = InstrumentContract("SYNTH", **lifetime)
    timestamps = _timestamps()
    with pytest.raises(ValueError, match="finite nanosecond range"):
        if path == "economic":
            _economics(timestamps, contract)
        else:
            _feature(timestamps, contract, clocked=path == "clocked_feature")


@pytest.mark.parametrize(
    "instant",
    [
        datetime(2500, 1, 1, tzinfo=UTC),
        datetime(1500, 1, 1, tzinfo=UTC),
        datetime(2262, 4, 11, 23, 47, 16, 854776, tzinfo=UTC),
        datetime(1677, 9, 21, 0, 12, 43, 145224, tzinfo=UTC),
    ],
)
@pytest.mark.parametrize("path", ["direct", "economic"])
def test_unrepresentable_execution_rule_is_rejected_before_resolution(instant, path):
    contract = InstrumentContract(
        "SYNTH",
        execution_rules=(InstrumentExecutionRule(instant, 0.25, 0.125, 50.0),),
    )
    timestamps = _timestamps()
    with pytest.raises(ValueError, match="finite nanosecond range"):
        if path == "direct":
            contract.execution_rule_arrays(timestamps)
        else:
            _economics(timestamps, contract)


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
    np.testing.assert_array_equal(_feature(timestamps, contract)[1][:2], [True, True])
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


def test_execution_rule_history_rejects_nonmonotonic_utc_order():
    # During DST fall-back Python sorts datetimes with the same tzinfo by
    # local wall time, even if their UTC instants occur in the opposite order.
    eastern = ZoneInfo("America/New_York")
    rules = (
        InstrumentExecutionRule(datetime(2024, 11, 3, 0, 0, tzinfo=eastern), 1, 1, 1),
        InstrumentExecutionRule(
            datetime(2024, 11, 3, 1, 45, tzinfo=eastern, fold=0), 2, 2, 2
        ),
        InstrumentExecutionRule(
            datetime(2024, 11, 3, 1, 15, tzinfo=eastern, fold=1), 3, 3, 3
        ),
    )
    clock = np.array(
        ["2024-11-03T05:30", "2024-11-03T06:00", "2024-11-03T06:30"],
        dtype="datetime64[m]",
    )
    invalid = InstrumentContract("SYNTH", execution_rules=rules)
    with pytest.raises(ValueError, match="execution rule effective_at UTC order"):
        invalid.execution_rule_arrays(clock)

    # A UTC-normalized schedule has an unambiguous canonical order.
    normalized = tuple(
        InstrumentExecutionRule(
            rule.effective_at.astimezone(UTC),
            rule.tick_size,
            rule.lot_size,
            rule.minimum_notional,
        )
        for rule in rules
    )
    valid = InstrumentContract("SYNTH", execution_rules=normalized)
    for array in valid.execution_rule_arrays(clock):
        np.testing.assert_array_equal(array, [1, 2, 3])
