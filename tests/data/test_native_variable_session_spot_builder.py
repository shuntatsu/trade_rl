"""Pinned explicit session bars through causal features, Dataset and replay."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from fractions import Fraction

import numpy as np
import pytest

from tests.data.test_native_execution_dataset import native_cost
from tests.evaluation.test_native_fixed_linear_carry import _HoldAfterEntry
from trade_rl.data.artifacts.codec import load_dataset_files, write_market_dataset_files
from trade_rl.data.build import native_spot
from trade_rl.data.contracts import (
    FeatureKind,
    FeatureSpec,
    InstrumentContract,
    VolumeUnit,
)
from trade_rl.data.features.clocked_overlay import ClockedNativeSource
from trade_rl.data.source import NativeRawMarketSeries
from trade_rl.evaluation.series import SessionElapsedReturnSeries
from trade_rl.evaluation.session_returns import run_session_elapsed_portfolio_replay


def _grid():
    closes = np.array(
        [
            "2026-01-02T15:00:00",
            "2026-01-02T16:00:00",
            "2026-01-05T09:00:00",
            "2026-01-05T10:00:00",
            "2026-01-06T08:00:00",
            "2026-01-09T01:00:00",
        ],
        dtype="datetime64[s]",
    )
    opens = closes - np.array([30, 45, 15, 60, 120, 30]) * np.timedelta64(1, "m")
    return opens, closes


def _raw(closes, *, late=False, bump=0.0, flat=False):
    prices = np.full(6, 100.0) if flat else np.arange(100.0, 106.0)
    prices[4:] += bump
    receipts = closes.astype("datetime64[ns]")
    if late:
        receipts[2] += np.timedelta64(1, "s")
    return NativeRawMarketSeries(
        timestamps=closes,
        available_at=receipts,
        open=prices,
        high=prices + 0.5,
        low=prices - 0.5,
        close=prices,
        volume=np.full(6, 10000.0),
        tradable=np.ones(6, dtype=bool),
        funding_rate=np.zeros(6),
        funding_available=np.zeros(6, dtype=bool),
        funding_event_count=np.zeros(6, dtype=np.int32),
    )


def _pin(raw, contract, opens):
    return ClockedNativeSource(
        contract,
        raw,
        native_spot.variable_session_spot_source_digest(
            raw, contract=contract, session_open_at=opens
        ),
    )


def _args(*, late=False, bump=0.0, flat=False):
    opens, closes = _grid()
    raw = _raw(closes, late=late, bump=bump, flat=flat)
    contract = InstrumentContract("SYNTH", volume_unit=VolumeUnit.BASE_ASSET)
    return dict(
        session_open_at=opens,
        closes=closes,
        sources=(_pin(raw, contract, opens),),
        feature_specs=(
            FeatureSpec("ret2", FeatureKind.LOG_RETURN, lookback=2),
            FeatureSpec("body", FeatureKind.BODY_RETURN),
        ),
        as_of=closes[-1] + np.timedelta64(1, "s"),
    )


def _ns(v):
    return tuple(int(x) for x in v.astype("datetime64[ns]").view(np.int64))


def test_explicit_session_builder_preserves_exact_grid_and_features(tmp_path):
    args = _args()
    dataset = native_spot.build_native_variable_session_spot_dataset(**args)
    opens, closes = _grid()
    assert dataset.identity_verified and dataset.native_variable_session
    assert dataset.nominal_bar_hours is None
    assert dataset.periods_per_year == Fraction(5 * 8760, 154)
    np.testing.assert_array_equal(dataset.timestamps, closes)
    np.testing.assert_array_equal(dataset.session_open_at, opens)
    assert not dataset.session_open_at.flags.writeable
    np.testing.assert_array_equal(
        dataset.feature_available[:, 0, 0], [False, False, True, True, True, True]
    )
    np.testing.assert_allclose(
        dataset.features[2:, 0, 0],
        np.log(np.arange(102.0, 106.0) / np.arange(100.0, 104.0)),
        rtol=1e-6,
    )
    np.testing.assert_array_equal(dataset.features[:, 0, 1], np.zeros(6))
    assert dataset.feature_available[:, 0, 1].all()
    identity = json.loads(dataset.identity_payload_json)
    assert identity["schema"] == "market_dataset_identity_v10"
    assert identity["execution_source_digests"] == [
        args["sources"][0].expected_source_digest
    ]
    files = write_market_dataset_files(tmp_path, dataset)
    assert files.schema_version == "market_dataset_artifact_v7"
    loaded = load_dataset_files(tmp_path)
    assert loaded.dataset_id == dataset.dataset_id
    np.testing.assert_array_equal(loaded.session_open_at, opens)


def test_variable_session_source_pins_bind_open_grid():
    args = _args()
    old = args["sources"][0]
    opens = args["session_open_at"].copy()
    opens[2] += np.timedelta64(1, "m")
    args["session_open_at"] = opens
    assert (
        _pin(old.raw, old.contract, opens).expected_source_digest
        != old.expected_source_digest
    )
    with pytest.raises(ValueError, match="digest"):
        native_spot.build_native_variable_session_spot_dataset(**args)
    args["sources"] = (_pin(old.raw, old.contract, opens),)
    d = native_spot.build_native_variable_session_spot_dataset(**args)
    assert (
        d.dataset_id
        != native_spot.build_native_variable_session_spot_dataset(**_args()).dataset_id
    )


def test_late_and_future_mutation_remain_causal():
    a = native_spot.build_native_variable_session_spot_dataset(**_args(late=True))
    b = native_spot.build_native_variable_session_spot_dataset(
        **_args(late=True, bump=30)
    )
    assert a.dataset_id != b.dataset_id
    assert not a.information_available[2, 0]
    assert not a.feature_available[2, 0].any()
    for field in (
        "features",
        "feature_available",
        "feature_staleness_hours",
        "global_features",
        "global_feature_available",
    ):
        np.testing.assert_array_equal(getattr(a, field)[:4], getattr(b, field)[:4])
    with pytest.raises(ValueError, match="complete available Spot rows"):
        run_session_elapsed_portfolio_replay(
            a,
            _HoldAfterEntry(),
            start_index=0,
            stop_index=5,
            expected_boundaries_ns=_ns(a.timestamps),
            expected_session_open_ns=_ns(a.session_open_at),
            initial_capital=1000.0,
            execution_cost=native_cost(),
        )


def test_variable_session_built_artifact_replays_literal_fees(tmp_path):
    d = native_spot.build_native_variable_session_spot_dataset(**_args(flat=True))
    write_market_dataset_files(tmp_path, d)
    restored = load_dataset_files(tmp_path)
    opens, closes = _grid()
    result = run_session_elapsed_portfolio_replay(
        restored,
        _HoldAfterEntry(),
        start_index=0,
        stop_index=5,
        expected_boundaries_ns=_ns(closes),
        expected_session_open_ns=_ns(opens),
        initial_capital=1000.0,
        execution_cost=native_cost(fee_rate=0.001),
    )
    assert isinstance(result.returns, SessionElapsedReturnSeries)
    assert result.returns.exact_elapsed_years == Fraction(154, 8760)
    assert result.book.exact_quantities == (0,)
    assert result.book.cash == pytest.approx(999.5)


@pytest.mark.parametrize(
    "bad",
    [
        "overlap",
        "fractional",
        "nat",
        "masked",
        "wrong_shape",
        "missing_close",
        "receipt_cutoff",
        "funding",
        "absent",
        "derivative",
        "listing",
        "duplicates",
        "timeframe",
        "unsupported",
    ],
)
def test_invalid_session_builder_input_rejected(bad):
    args = _args()
    source = args["sources"][0]
    if bad == "overlap":
        args["session_open_at"][2] = args["closes"][1] - np.timedelta64(1, "s")
    elif bad == "fractional":
        args["session_open_at"] = args["session_open_at"].astype("datetime64[ms]")
        args["session_open_at"][2] += np.timedelta64(1, "ms")
    elif bad == "nat":
        args["session_open_at"][0] = np.datetime64("NaT")
    elif bad == "masked":
        args["session_open_at"] = np.ma.array(
            args["session_open_at"], mask=[True, False, False, False, False, False]
        )
    elif bad == "wrong_shape":
        args["session_open_at"] = args["session_open_at"][:-1]
    elif bad == "missing_close":
        args["closes"] = np.delete(args["closes"], 2)
        args["session_open_at"] = np.delete(args["session_open_at"], 2)
    elif bad == "receipt_cutoff":
        args["as_of"] = args["closes"][-2]
    elif bad == "funding":
        counts = np.zeros(6, dtype=np.int32)
        counts[2] = 1
        raw = replace(
            source.raw, funding_event_count=counts, funding_available=counts > 0
        )
        args["sources"] = (replace(source, raw=raw),)
    elif bad == "absent":
        present = np.ones(6, dtype=bool)
        present[3] = False
        args["sources"] = (replace(source, raw=replace(source.raw, tradable=present)),)
    elif bad == "derivative":
        args["sources"] = (
            replace(
                source,
                contract=replace(source.contract, volume_unit=VolumeUnit.CONTRACTS),
            ),
        )
    elif bad == "listing":
        args["sources"] = (
            replace(
                source,
                contract=replace(
                    source.contract, listed_at=datetime(2026, 1, 2, 14, 45, tzinfo=UTC)
                ),
            ),
        )
    elif bad == "duplicates":
        args["sources"] = (source, source)
    elif bad == "timeframe":
        args["feature_specs"] = (
            FeatureSpec("ret", FeatureKind.LOG_RETURN, timeframe="1h"),
        )
    else:
        args["feature_specs"] = (FeatureSpec("funding", FeatureKind.FUNDING_BPS),)
    with pytest.raises(ValueError):
        native_spot.build_native_variable_session_spot_dataset(**args)


def test_multi_symbol_and_pin_validation_precedes_features(monkeypatch):
    args = _args()
    first = args["sources"][0]
    other = _pin(
        replace(first.raw, volume=first.raw.volume * 3),
        replace(first.contract, symbol="SYNTH2", volume_unit=VolumeUnit.QUOTE_NOTIONAL),
        args["session_open_at"],
    )
    args["sources"] = (first, other)
    d = native_spot.build_native_variable_session_spot_dataset(**args)
    assert d.symbols == ("SYNTH", "SYNTH2")
    assert d.volume_units == (VolumeUnit.BASE_ASSET, VolumeUnit.QUOTE_NOTIONAL)
    np.testing.assert_array_equal(d.volume[:, 1], d.volume[:, 0] * 3)
    assert d.identity_verified
    args["session_open_at"][0] -= np.timedelta64(1, "s")
    assert d.session_open_at[0] != args["session_open_at"][0]
    args["session_open_at"][0] += np.timedelta64(1, "s")
    args["sources"] = (first, replace(other, expected_source_digest="a" * 64))

    def should_not_calculate(*args, **kwargs):
        raise AssertionError(
            "all source pins must be verified before feature calculation"
        )

    monkeypatch.setattr(native_spot, "_native_events", should_not_calculate)
    with pytest.raises(ValueError, match="digest"):
        native_spot.build_native_variable_session_spot_dataset(**args)


def test_source_pin_is_lossless_and_binds_raw_publication_and_volume():
    args = _args()
    source = args["sources"][0]
    opens = args["session_open_at"]
    pin = source.expected_source_digest
    assert (
        _pin(
            source.raw, source.contract, opens.astype("datetime64[ns]")
        ).expected_source_digest
        == pin
    )
    receipts = source.raw.available_at.copy()
    receipts[-1] += np.timedelta64(1, "s")
    late = _pin(replace(source.raw, available_at=receipts), source.contract, opens)
    changed = _pin(
        replace(source.raw, volume=source.raw.volume * 2), source.contract, opens
    )
    assert len({pin, late.expected_source_digest, changed.expected_source_digest}) == 3
    args["sources"] = (late,)
    args["as_of"] = args["closes"][-1]
    with pytest.raises(ValueError, match="as_of"):
        native_spot.build_native_variable_session_spot_dataset(**args)


def test_late_dependency_is_not_available_before_publication():
    args = _args()
    source = args["sources"][0]
    receipts = source.raw.available_at.copy()
    receipts[2] = args["closes"][3] + np.timedelta64(1, "s")
    args["sources"] = (
        _pin(
            replace(source.raw, available_at=receipts),
            source.contract,
            args["session_open_at"],
        ),
    )
    d = native_spot.build_native_variable_session_spot_dataset(**args)
    assert not d.feature_available[:4, 0, 0].any()
    assert d.feature_available[4, 0, 0]
    assert d.features[4, 0, 0] == pytest.approx(np.log(104 / 102), rel=1e-6)


@pytest.mark.parametrize(
    ("days", "late", "digest"),
    [
        (3, False, "04d7936675496823f79918eab1a725400b65d577f778783fca33792f46503581"),
        (3, True, "145a711feff75abab98e7cf714ad01af8ddb2827585d147e39136249d50b52f4"),
        (7, False, "86b28c62a7b606c0aff0296dffc8f32518a99e41d35c8912efbf17cff0fdc04a"),
        (7, True, "e0d17539770dcecdd26a653f4700245f1aea806c8a34b4869560db1b7fd5d8f6"),
        (0, False, "b37f97210b242339b400ebbc996836e5318dbea2f921af95824e7346e3e3d6ea"),
        (0, True, "5a02810602102f3dad423184bc012e6a8802c47785f1ce51309cb7e24dda81d2"),
    ],
)
def test_existing_spot_build_identities_are_unchanged(days, late, digest):
    # Captured by executing the previous actual builder at ce03a45e.
    from tests.data.test_native_calendar_month_execution import _args as month_args
    from tests.data.test_native_spot_builder import _fixture

    if days:
        d = native_spot.build_native_fixed_spot_dataset(
            **_fixture(days=days, late=late)[0]
        )
    else:
        d = native_spot.build_native_calendar_month_spot_dataset(
            **month_args(late=late)
        )
    assert d.dataset_id == digest


def test_public_session_pin_rejects_legacy_raw_and_never_published_row():
    from dataclasses import fields

    from trade_rl.data.source import NEVER_PUBLISHED_AT, RawMarketSeries

    args = _args()
    source = args["sources"][0]
    legacy = RawMarketSeries(
        **{
            field.name: getattr(source.raw, field.name)
            for field in fields(RawMarketSeries)
        }
    )
    with pytest.raises(ValueError, match="strict native raw"):
        _pin(legacy, source.contract, args["session_open_at"])
    receipts = source.raw.available_at.copy()
    receipts[-1] = NEVER_PUBLISHED_AT
    with pytest.raises(ValueError, match="published"):
        _pin(
            replace(source.raw, available_at=receipts),
            source.contract,
            args["session_open_at"],
        )


def test_built_session_spot_artifact_enters_existing_gym_contract(tmp_path):
    from tests.strategies.rl.test_portfolio_variable_session import _env
    from trade_rl.strategies.rl.portfolio_env import (
        ACTION_FLAT,
        ACTION_HOLD,
        ACTION_LONG,
    )
    from trade_rl.strategies.rl.portfolio_transform import (
        fit_portfolio_observation_transform,
    )

    args = _args(flat=True)
    source = args["sources"][0]
    args["sources"] = (
        source,
        _pin(
            source.raw,
            replace(source.contract, symbol="SYNTH2"),
            args["session_open_at"],
        ),
    )
    d = native_spot.build_native_variable_session_spot_dataset(**args)
    write_market_dataset_files(tmp_path, d)
    env = _env(load_dataset_files(tmp_path))
    transform = fit_portfolio_observation_transform(env)
    assert transform.session_open_ns == _ns(args["session_open_at"])
    env.reset(seed=42)
    _, reward, done, truncated, _ = env.step(np.array([ACTION_LONG, ACTION_FLAT]))
    rewards = [reward]
    while not done:
        _, reward, done, truncated, info = env.step(
            np.array([ACTION_HOLD, ACTION_HOLD])
        )
        rewards.append(reward)
    assert not truncated and info["objective_endpoint_valid"]
    assert env._session.book.exact_quantities == (0, 0)
    assert sum(rewards) == pytest.approx(-0.0005)
