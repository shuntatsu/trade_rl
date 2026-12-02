from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from trade_rl.data.market import MarketDataset
from trade_rl.evaluation.runs.config import (
    CandidateRunConfig,
    load_candidate_run_config,
    parse_candidate_run_config,
    resolve_candidate_run_spec,
)
from trade_rl.risk import PreTradeRiskConfig
from trade_rl.strategies.rl.intent import PPO_OBSERVATION_SCHEMA_V3


def raw_config() -> dict[str, object]:
    return {
        "signal_name": "signal",
        "feature_names": ["signal", "f1"],
        "fit_symbol_names": ["BTCUSDT", "ETHUSDT"],
        "fit_cutoff": "2026-01-01T04:00:00",
        "evaluation_start": "2026-01-01T04:00:00",
        "evaluation_stop_exclusive": "2026-01-01T07:00:00",
        "rule_entry_threshold": 0.10,
        "rule_exit_threshold": 0.02,
        "forecast_entry_threshold": 0.01,
        "forecast_exit_threshold": 0.002,
        "ppo_total_timesteps": 256,
        "ppo_seed": 7,
        "gross_budget": 0.5,
        "initial_capital": 1_000.0,
    }


def market(*, bar_hours: int = 1) -> MarketDataset:
    n = 8
    close = np.full((n, 2), 100.0, dtype=np.float64)
    features = np.zeros((n, 2, 2), dtype=np.float32)
    return MarketDataset(
        dataset_id="b" * 64,
        symbols=("BTCUSDT", "ETHUSDT"),
        timestamps=np.datetime64("2026-01-01", "ns")
        + np.arange(n) * np.timedelta64(bar_hours, "h"),
        features=features,
        global_features=np.zeros((n, 1), dtype=np.float32),
        open=close.copy(),
        high=close.copy(),
        low=close.copy(),
        close=close,
        volume=np.full((n, 2), 1_000_000.0),
        funding_rate=np.zeros((n, 2), dtype=np.float64),
        tradable=np.ones((n, 2), dtype=np.bool_),
        feature_available=np.ones((n, 2, 2), dtype=np.bool_),
        feature_names=("signal", "f1"),
        global_feature_names=("regime",),
        periods_per_year=8_760 // bar_hours,
    )


def _nanosecond_wrap_alias(timestamp: str) -> str:
    wrapped_ns = int(np.datetime64(timestamp, "ns").astype(np.int64)) - (1 << 64)
    seconds, nanoseconds = divmod(wrapped_ns, 1_000_000_000)
    wall_time = datetime(1970, 1, 1) + timedelta(seconds=seconds)
    return f"{wall_time:%Y-%m-%dT%H:%M:%S}.{nanoseconds:09d}"


def _large_hour_ticks(ticks: tuple[int, ...]) -> np.ndarray:
    return np.asarray(ticks, dtype=np.int64).view(np.dtype("datetime64[1000000h]"))


def test_parse_candidate_run_config_returns_frozen_semantic_config() -> None:
    config = parse_candidate_run_config(raw_config())

    assert isinstance(config, CandidateRunConfig)
    assert config.feature_names == ("signal", "f1")
    assert config.fit_symbol_names == ("BTCUSDT", "ETHUSDT")
    assert config.ppo_seed == 7
    assert config.fit_cutoff == np.datetime64("2026-01-01T04:00:00", "ns")
    assert config.supervised_forecast_horizon_hours == 24
    assert config.to_json_payload()["supervised_forecast_horizon_hours"] == 24


@pytest.mark.parametrize(
    ("field", "timestamp"),
    (
        ("fit_cutoff", "2026-01-01T04:00:00"),
        ("evaluation_start", "2026-01-01T04:00:00"),
        ("evaluation_stop_exclusive", "2026-01-01T07:00:00"),
    ),
)
def test_candidate_run_rejects_original_iso_time_that_wraps_into_dataset(
    field: str,
    timestamp: str,
) -> None:
    ancient_alias = _nanosecond_wrap_alias(timestamp)
    assert np.datetime64(ancient_alias, "ns") == np.datetime64(timestamp, "ns")

    raw = raw_config()
    raw[field] = ancient_alias
    with pytest.raises(ValueError, match=f"{field}.*losslessly representable"):
        resolve_candidate_run_spec(
            market(),
            dataset_artifact_schema="market_dataset_artifact_v3",
            dataset_artifact_digest="d" * 64,
            config=parse_candidate_run_config(raw),
        )


@pytest.mark.parametrize(
    "field",
    ("fit_cutoff", "evaluation_start", "evaluation_stop_exclusive"),
)
def test_candidate_run_rejects_nonzero_fraction_beyond_nanoseconds(field: str) -> None:
    raw = raw_config()
    raw[field] = "2026-01-01T04:00:00.0000000001"
    assert np.datetime64(raw[field], "ns") == np.datetime64("2026-01-01T04:00:00", "ns")

    with pytest.raises(ValueError, match=f"{field}.*losslessly representable"):
        parse_candidate_run_config(raw)


@pytest.mark.parametrize(
    ("field", "timestamp"),
    tuple(
        (field, timestamp)
        for field in ("fit_cutoff", "evaluation_start", "evaluation_stop_exclusive")
        for timestamp in (
            "2024-01-01T04:00.0000000001",
            "2024-01-01T04:00:00+00:00.0000000001",
        )
    ),
)
def test_candidate_run_rejects_nonstandard_fractional_iso_components(
    field: str,
    timestamp: str,
) -> None:
    with pytest.raises(ValueError, match=f"{field} must be an ISO datetime"):
        parse_candidate_run_config({**raw_config(), field: timestamp})


@pytest.mark.parametrize(
    "field",
    ("fit_cutoff", "evaluation_start", "evaluation_stop_exclusive"),
)
def test_candidate_run_rejects_coarse_typed_timestamp_that_wraps(field: str) -> None:
    value = np.datetime64("1439-07-22T23:34:33", "s")
    wrapped = value.astype("datetime64[ns]")
    assert not np.isnat(wrapped)

    config = parse_candidate_run_config(raw_config())
    with pytest.raises(ValueError, match=f"{field}.*losslessly representable"):
        replace(config, **{field: value})


@pytest.mark.parametrize(
    "field",
    ("fit_cutoff", "evaluation_start", "evaluation_stop_exclusive"),
)
def test_candidate_run_rejects_large_week_multiplier_typed_timestamp(
    field: str,
) -> None:
    config = parse_candidate_run_config(raw_config())
    wrapped_value = np.asarray((-1,), dtype=np.int64).view(
        np.dtype("datetime64[1000000W]")
    )[0]
    changes = {
        "fit_cutoff": np.datetime64("1900-01-01", "ns"),
        "evaluation_start": np.datetime64("1950-01-01", "ns"),
        "evaluation_stop_exclusive": np.datetime64("2200-01-01", "ns"),
    }
    if field == "fit_cutoff":
        changes["evaluation_start"] = np.datetime64("2100-01-01", "ns")
        changes["evaluation_stop_exclusive"] = np.datetime64("2200-01-01", "ns")
    changes[field] = wrapped_value

    with pytest.raises(
        ValueError,
        match=rf"{field} must be losslessly representable as datetime64\[ns\]",
    ):
        replace(config, **changes)


def test_candidate_run_accepts_exact_large_multiplier_hour_chronological_window() -> (
    None
):
    config = parse_candidate_run_config(raw_config())
    fit_cutoff, evaluation_start, evaluation_stop = _large_hour_ticks((-2, -1, 0))

    normalized = replace(
        config,
        fit_cutoff=fit_cutoff,
        evaluation_start=evaluation_start,
        evaluation_stop_exclusive=evaluation_stop,
    )

    assert normalized.fit_cutoff == np.datetime64(-7_200_000_000_000_000_000, "ns")
    assert normalized.evaluation_start == np.datetime64(
        -3_600_000_000_000_000_000, "ns"
    )
    assert normalized.evaluation_stop_exclusive == np.datetime64(0, "ns")


@pytest.mark.parametrize(
    ("field", "unit", "ticks"),
    (
        pytest.param(
            "fit_cutoff",
            "h",
            (-2, 1, 2),
            id="fit-cutoff-zero-hour-multiplier",
        ),
        pytest.param(
            "evaluation_start",
            "Y",
            (-2, 0, 1),
            id="evaluation-start-zero-year-multiplier",
        ),
        pytest.param(
            "evaluation_stop_exclusive",
            "h",
            (-2, -1, 0),
            id="evaluation-stop-zero-hour-multiplier",
        ),
    ),
)
def test_candidate_run_rejects_zero_multiplier_typed_timestamp(
    field: str,
    unit: str,
    ticks: tuple[int, ...],
) -> None:
    config = parse_candidate_run_config(raw_config())
    fit_cutoff, evaluation_start, evaluation_stop = _large_hour_ticks(ticks)
    valid_window = replace(
        config,
        fit_cutoff=fit_cutoff,
        evaluation_start=evaluation_start,
        evaluation_stop_exclusive=evaluation_stop,
    )
    invalid_timestamp = np.asarray((0,), dtype=np.int64).view(
        np.dtype(f"datetime64[0{unit}]")
    )[0]

    with pytest.raises(
        ValueError,
        match=rf"{field} must be losslessly representable as datetime64\[ns\]",
    ):
        replace(valid_window, **{field: invalid_timestamp})


@pytest.mark.parametrize(
    ("field", "timestamp"),
    (
        ("fit_cutoff", "1677-09-21T00:12:43.145224193"),
        ("evaluation_start", "2262-04-11T23:47:16.854775807"),
        ("evaluation_stop_exclusive", "1677-09-21T00:12:43.145224193"),
    ),
)
def test_candidate_run_accepts_nanosecond_range_endpoints(
    field: str,
    timestamp: str,
) -> None:
    raw = raw_config()
    raw[field] = timestamp

    config = parse_candidate_run_config(raw)

    assert getattr(config, field) == np.datetime64(timestamp, "ns")


def test_candidate_run_accepts_exact_fine_precision_and_coarse_typed_timestamps() -> (
    None
):
    raw = raw_config()
    raw["fit_cutoff"] = "2026-01-01T04:00:00.1234567890"
    config = parse_candidate_run_config(raw)
    assert config.fit_cutoff == np.datetime64("2026-01-01T04:00:00.123456789", "ns")

    coarse = replace(
        config,
        fit_cutoff=np.datetime64("2026-01-01T04", "h"),
    )
    assert coarse.fit_cutoff == np.datetime64("2026-01-01T04:00:00", "ns")

    exact_picoseconds = replace(
        config,
        fit_cutoff=np.datetime64("1969-12-31T23:59:59.999999999000", "ps"),
    )
    assert exact_picoseconds.fit_cutoff == np.datetime64(
        "1969-12-31T23:59:59.999999999", "ns"
    )


@pytest.mark.parametrize("timestamp", ("2026", "2026-01", "2026-01-01"))
def test_candidate_run_preserves_coarse_iso_calendar_inputs(timestamp: str) -> None:
    raw = raw_config()
    raw["fit_cutoff"] = timestamp

    config = parse_candidate_run_config(raw)

    assert config.fit_cutoff == np.datetime64("2026-01-01T00:00:00", "ns")


@pytest.mark.parametrize("timestamp", ("1439", "1439-07"))
def test_candidate_run_rejects_out_of_range_coarse_iso_calendar_inputs(
    timestamp: str,
) -> None:
    raw = raw_config()
    raw["fit_cutoff"] = timestamp

    with pytest.raises(ValueError, match="fit_cutoff.*losslessly representable"):
        parse_candidate_run_config(raw)


def test_candidate_run_preserves_negative_epoch_nanosecond_timestamp() -> None:
    raw = raw_config()
    raw["fit_cutoff"] = "1969-12-31T23:59:59.999999999"

    config = parse_candidate_run_config(raw)

    assert config.fit_cutoff == np.datetime64("1969-12-31T23:59:59.999999999", "ns")


@pytest.mark.parametrize(
    "field",
    ("fit_cutoff", "evaluation_start", "evaluation_stop_exclusive"),
)
def test_candidate_run_rejects_nonzero_subnanosecond_typed_timestamp(
    field: str,
) -> None:
    config = parse_candidate_run_config(raw_config())
    value = np.datetime64("1969-12-31T23:59:59.999999999001", "ps")

    with pytest.raises(ValueError, match=f"{field}.*losslessly representable"):
        replace(config, **{field: value})


@pytest.mark.parametrize("offset", ("+01", "+01:00"))
def test_candidate_run_keeps_timezone_equivalent_semantic_identity(offset: str) -> None:
    base = parse_candidate_run_config(raw_config())
    raw = raw_config()
    raw["fit_cutoff"] = f"2026-01-01T05:00:00{offset}"
    raw["evaluation_start"] = f"2026-01-01T05:00:00{offset}"
    raw["evaluation_stop_exclusive"] = f"2026-01-01T08:00:00{offset}"

    config = parse_candidate_run_config(raw)
    spec = resolve_candidate_run_spec(
        market(),
        dataset_artifact_schema="market_dataset_artifact_v3",
        dataset_artifact_digest="d" * 64,
        config=config,
    )
    base_spec = resolve_candidate_run_spec(
        market(),
        dataset_artifact_schema="market_dataset_artifact_v3",
        dataset_artifact_digest="d" * 64,
        config=base,
    )

    assert config == base
    assert config.to_json_payload() == base.to_json_payload()
    assert spec == base_spec
    assert spec.evaluation_start_index == 4
    assert spec.evaluation_stop_index == 7


@pytest.mark.parametrize(
    "field",
    ("fit_cutoff", "evaluation_start", "evaluation_stop_exclusive"),
)
def test_candidate_run_rejects_nat_for_every_configured_timestamp(field: str) -> None:
    raw = raw_config()
    raw[field] = "NaT"

    with pytest.raises(ValueError, match=f"{field} must not be NaT"):
        parse_candidate_run_config(raw)


@pytest.mark.parametrize(
    "value",
    (np.datetime64("NaT"), np.datetime64("NaT", "ns")),
    ids=("generic-nat", "nanosecond-nat"),
)
@pytest.mark.parametrize(
    "field",
    ("fit_cutoff", "evaluation_start", "evaluation_stop_exclusive"),
)
def test_candidate_run_rejects_typed_nat(
    field: str,
    value: np.datetime64,
) -> None:
    config = parse_candidate_run_config(raw_config())

    with pytest.raises(ValueError, match=f"{field} must not be NaT"):
        replace(config, **{field: value})


def test_candidate_run_config_resolves_nondefault_forecast_horizon() -> None:
    raw = raw_config()
    raw["supervised_forecast_horizon_hours"] = 72

    config = parse_candidate_run_config(raw)
    spec = resolve_candidate_run_spec(
        market(),
        dataset_artifact_schema="market_dataset_artifact_v3",
        dataset_artifact_digest="d" * 64,
        config=config,
    )

    assert config.supervised_forecast_horizon_hours == 72
    assert spec.lean_config.supervised_forecast_horizon_hours == 72


@pytest.mark.parametrize(
    "value",
    (True, 0, -1, 24.0, float("nan")),
    ids=("bool", "zero", "negative", "float", "nan"),
)
def test_candidate_run_config_rejects_nonpositive_or_noninteger_forecast_horizon(
    value: object,
) -> None:
    raw = raw_config()
    raw["supervised_forecast_horizon_hours"] = value

    with pytest.raises(
        ValueError, match="supervised_forecast_horizon_hours.*positive integer"
    ):
        parse_candidate_run_config(raw)


def test_candidate_run_config_rejects_unrepresentable_forecast_horizon() -> None:
    raw = raw_config()
    raw["supervised_forecast_horizon_hours"] = 2_562_048

    with pytest.raises(
        ValueError, match="supervised_forecast_horizon_hours.*representable"
    ):
        parse_candidate_run_config(raw)


def test_candidate_run_config_binds_horizon_observation_and_terminal_semantics() -> (
    None
):
    required_fields = {
        "supervised_forecast_horizon_hours",
        "ppo_minimum_hold_bars",
        "ppo_observation_schema",
        "ppo_settle_terminal_position",
    }
    assert required_fields.issubset(CandidateRunConfig.JSON_FIELDS), (
        "Run identity must bind every PPO horizon and observation treatment"
    )

    raw = raw_config()
    raw.update(
        {
            "ppo_minimum_hold_bars": 168,
            "ppo_observation_schema": PPO_OBSERVATION_SCHEMA_V3,
            "ppo_settle_terminal_position": True,
            "pretrade_risk_config": {
                "max_gross": 0.5,
                "max_abs_weight": 0.1,
                "max_turnover": None,
                "drawdown_start": 0.1,
                "drawdown_stop": 0.2,
                "emergency_turnover_override": True,
                "fail_closed_tolerance": 1e-10,
            },
        }
    )
    config = parse_candidate_run_config(raw)
    spec = resolve_candidate_run_spec(
        market(),
        dataset_artifact_schema="market_dataset_artifact_v3",
        dataset_artifact_digest="d" * 64,
        config=config,
    )

    assert config.ppo_minimum_hold_bars == 168
    assert config.ppo_observation_schema == PPO_OBSERVATION_SCHEMA_V3
    assert config.ppo_settle_terminal_position is True
    assert config.to_json_payload()["ppo_minimum_hold_bars"] == 168
    assert spec.lean_config.ppo_minimum_hold_bars == 168
    assert spec.lean_config.ppo_observation_schema == PPO_OBSERVATION_SCHEMA_V3
    assert spec.lean_config.ppo_settle_terminal_position is True


def test_age_aware_candidate_requires_one_hour_regular_market_clock() -> None:
    raw = raw_config()
    raw.update(
        {
            "ppo_minimum_hold_bars": 168,
            "ppo_observation_schema": PPO_OBSERVATION_SCHEMA_V3,
            "ppo_settle_terminal_position": True,
            "pretrade_risk_config": {
                "max_gross": 0.5,
                "max_abs_weight": 0.1,
                "max_turnover": None,
                "drawdown_start": 0.1,
                "drawdown_stop": 0.2,
                "emergency_turnover_override": True,
                "fail_closed_tolerance": 1e-10,
            },
        }
    )

    with pytest.raises(ValueError, match="exactly regular one-hour bars"):
        resolve_candidate_run_spec(
            market(bar_hours=4),
            dataset_artifact_schema="market_dataset_artifact_v3",
            dataset_artifact_digest="d" * 64,
            config=parse_candidate_run_config(raw),
        )


@pytest.mark.parametrize(
    ("change", "message"),
    (
        ("risk_missing", "explicit.*risk"),
        ("settlement_disabled", "terminal settlement"),
        ("drawdown_above_limit", "20%"),
    ),
)
def test_age_aware_candidate_requires_twenty_percent_risk_and_terminal_settlement(
    change: str,
    message: str,
) -> None:
    raw = raw_config()
    raw.update(
        {
            "ppo_minimum_hold_bars": 168,
            "ppo_observation_schema": PPO_OBSERVATION_SCHEMA_V3,
            "ppo_settle_terminal_position": True,
            "pretrade_risk_config": {
                "max_gross": 0.5,
                "max_abs_weight": 0.1,
                "max_turnover": None,
                "drawdown_start": 0.1,
                "drawdown_stop": 0.2,
                "emergency_turnover_override": True,
                "fail_closed_tolerance": 1e-10,
            },
        }
    )
    if change == "risk_missing":
        raw["pretrade_risk_config"] = None
    elif change == "settlement_disabled":
        raw["ppo_settle_terminal_position"] = False
    else:
        risk_config = raw["pretrade_risk_config"]
        assert isinstance(risk_config, dict)
        risk_config["drawdown_stop"] = 0.25

    with pytest.raises(ValueError, match=message):
        parse_candidate_run_config(raw)


def test_candidate_run_config_requires_age_observation_for_minimum_hold() -> None:
    raw = raw_config()
    raw["ppo_minimum_hold_bars"] = 168

    with pytest.raises(ValueError, match="age-aware observation"):
        parse_candidate_run_config(raw)


def test_candidate_run_config_binds_explicit_twenty_percent_drawdown_risk() -> None:
    raw = raw_config()
    raw["pretrade_risk_config"] = {
        "max_gross": 0.5,
        "max_abs_weight": 0.1,
        "max_turnover": None,
        "drawdown_start": 0.1,
        "drawdown_stop": 0.2,
        "emergency_turnover_override": True,
        "fail_closed_tolerance": 1e-10,
    }

    config = parse_candidate_run_config(raw)

    assert config.pretrade_risk_config == PreTradeRiskConfig(
        max_gross=0.5,
        max_abs_weight=0.1,
        max_turnover=None,
        drawdown_start=0.1,
        drawdown_stop=0.2,
    )
    assert (
        config.to_json_payload()["pretrade_risk_config"] == raw["pretrade_risk_config"]
    )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda raw: raw.__setitem__("hidden_override", 1), "unknown config keys"),
        (
            lambda raw: raw.__setitem__("feature_names", ["signal", "signal"]),
            "feature_names must not contain duplicates",
        ),
        (
            lambda raw: raw.__setitem__("fit_symbol_names", ["BTCUSDT", "BTCUSDT"]),
            "fit_symbol_names must not contain duplicates",
        ),
        (
            lambda raw: raw.__setitem__("rule_exit_threshold", 0.10),
            "rule exit threshold must be below entry threshold",
        ),
        (
            lambda raw: raw.__setitem__("gross_budget", math.inf),
            "gross_budget must be a finite number",
        ),
        (
            lambda raw: raw.__setitem__("fit_cutoff", "not-a-time"),
            "fit_cutoff must be an ISO datetime",
        ),
        (
            lambda raw: raw.__setitem__("ppo_total_timesteps", 0),
            "ppo_total_timesteps must be a positive integer",
        ),
        (
            lambda raw: raw.__setitem__("ppo_seed", -1),
            "ppo_seed must be a non-negative integer",
        ),
    ],
)
def test_parse_candidate_run_config_rejects_invalid_contract(
    mutate,
    message: str,
) -> None:
    raw = raw_config()
    mutate(raw)
    with pytest.raises(ValueError, match=message):
        parse_candidate_run_config(raw)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        pytest.param(
            "gross_budget",
            0.0,
            "gross_budget must be within \\(0, 1\\]",
            id="zero-gross-budget",
        ),
        pytest.param(
            "gross_budget",
            -0.1,
            "gross_budget must be within \\(0, 1\\]",
            id="negative-gross-budget",
        ),
        pytest.param(
            "gross_budget",
            1.0000000000000002,
            "gross_budget must be within \\(0, 1\\]",
            id="gross-budget-above-one",
        ),
        pytest.param(
            "initial_capital",
            0.0,
            "initial_capital must be finite and positive",
            id="zero-initial-capital",
        ),
        pytest.param(
            "initial_capital",
            -1.0,
            "initial_capital must be finite and positive",
            id="negative-initial-capital",
        ),
    ),
)
def test_candidate_run_config_rejects_unexecutable_budget_contract(
    field: str,
    value: float,
    message: str,
) -> None:
    """Preregistered M2 configs must fail before an impossible Study is frozen."""
    raw = raw_config()
    raw[field] = value

    with pytest.raises(ValueError, match=message):
        parse_candidate_run_config(raw)


def test_candidate_run_config_accepts_full_gross_budget_boundary() -> None:
    raw = raw_config()
    raw["gross_budget"] = 1.0

    config = parse_candidate_run_config(raw)

    assert config.gross_budget == 1.0


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        pytest.param(
            "gross_budget",
            0.0,
            "gross_budget must be within \\(0, 1\\]",
            id="direct-zero-gross-budget",
        ),
        pytest.param(
            "gross_budget",
            -0.1,
            "gross_budget must be within \\(0, 1\\]",
            id="direct-negative-gross-budget",
        ),
        pytest.param(
            "gross_budget",
            1.0000000000000002,
            "gross_budget must be within \\(0, 1\\]",
            id="direct-gross-budget-above-one",
        ),
        pytest.param(
            "initial_capital",
            0.0,
            "initial_capital must be finite and positive",
            id="direct-zero-initial-capital",
        ),
        pytest.param(
            "initial_capital",
            -1.0,
            "initial_capital must be finite and positive",
            id="direct-negative-initial-capital",
        ),
    ),
)
def test_candidate_run_config_direct_constructor_enforces_budget_contract(
    field: str,
    value: float,
    message: str,
) -> None:
    config = parse_candidate_run_config(raw_config())

    with pytest.raises(ValueError, match=message):
        replace(config, **{field: value})


def test_resolve_candidate_run_spec_binds_dataset_identity_and_indices() -> None:
    dataset = market()
    spec = resolve_candidate_run_spec(
        dataset,
        dataset_artifact_schema="market_dataset_artifact_v3",
        dataset_artifact_digest="d" * 64,
        config=parse_candidate_run_config(raw_config()),
    )

    assert spec.dataset_id == dataset.dataset_id
    assert spec.dataset_artifact_schema == "market_dataset_artifact_v3"
    assert spec.dataset_artifact_digest == "d" * 64
    assert spec.lean_config.signal_index == 0
    assert spec.lean_config.feature_indices == (0, 1)
    assert spec.lean_config.fit_symbol_indices == (0, 1)
    assert spec.evaluation_start_index == 4
    assert spec.evaluation_stop_index == 7


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("feature_names", ["UNKNOWN"], "unknown feature name: UNKNOWN"),
        ("fit_symbol_names", ["UNKNOWN"], "unknown fit symbol name: UNKNOWN"),
        (
            "evaluation_start",
            "2026-01-01T04:30:00",
            "evaluation_start must exactly match one dataset timestamp",
        ),
        (
            "evaluation_stop_exclusive",
            "2026-01-01T07:30:00",
            "evaluation_stop_exclusive must exactly match one dataset timestamp",
        ),
        (
            "evaluation_start",
            "2026-01-01T03:00:00",
            "evaluation must not start before fit_cutoff",
        ),
    ],
)
def test_resolve_candidate_run_spec_rejects_invalid_dataset_resolution(
    field: str,
    value: object,
    message: str,
) -> None:
    raw = raw_config()
    raw[field] = value
    with pytest.raises(ValueError, match=message):
        resolve_candidate_run_spec(
            market(),
            dataset_artifact_schema="market_dataset_artifact_v3",
            dataset_artifact_digest="d" * 64,
            config=parse_candidate_run_config(raw),
        )


def test_forecast_switch_cost_is_optional_but_canonical_when_declared() -> None:
    baseline = parse_candidate_run_config(raw_config())
    assert baseline.forecast_switch_cost is None
    assert baseline.to_json_payload()["forecast_switch_cost"] is None

    raw = raw_config()
    raw["forecast_switch_cost"] = 0.0007
    candidate = parse_candidate_run_config(raw)
    assert candidate.forecast_switch_cost == pytest.approx(0.0007)
    assert candidate.to_json_payload()["forecast_switch_cost"] == pytest.approx(0.0007)


@pytest.mark.parametrize("value", [True, -0.1, math.inf, -math.inf, math.nan])
def test_forecast_switch_cost_rejects_invalid_values(value: object) -> None:
    raw = raw_config()
    raw["forecast_switch_cost"] = value
    with pytest.raises(ValueError, match="forecast_switch_cost"):
        parse_candidate_run_config(raw)


@pytest.mark.parametrize("field", ("gross_budget", "initial_capital"))
@pytest.mark.parametrize("direct", (False, True), ids=("json-parser", "constructor"))
def test_candidate_run_huge_integer_fails_with_contract_error(
    field: str, direct: bool
) -> None:
    """Invalid 1,000-digit integers must not leak a raw OverflowError."""
    huge = 10**1000
    raw = raw_config()
    with pytest.raises(ValueError, match=f"{field} must be a finite number"):
        if direct:
            replace(parse_candidate_run_config(raw), **{field: huge})
        else:
            raw[field] = huge
            parse_candidate_run_config(raw)


@pytest.mark.parametrize(
    "prefix",
    [
        '"gross_budget":2,',
        r'"\u0067ross_budget":2,',
        '"gross_budget":NaN,',
        '"gross_budget":1e400,',
    ],
)
def test_run_config_file_rejects_ambiguous_json(tmp_path: Path, prefix: str) -> None:
    path = tmp_path / "run.json"
    original = json.dumps(raw_config())
    path.write_text("{" + prefix + original[1:], encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON member|finite"):
        load_candidate_run_config(path)


def test_run_config_file_preserves_valid_noncompact_json(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    path.write_text(json.dumps(raw_config(), indent=2), encoding="utf-8")
    assert load_candidate_run_config(path) == parse_candidate_run_config(raw_config())


@pytest.mark.parametrize("container", ("array", "object"))
def test_run_config_file_classifies_decoder_recursion(
    tmp_path: Path, container: str
) -> None:
    path = tmp_path / "run.json"
    opening, closing = ("[", "]") if container == "array" else ('{"x":', "}")
    malformed = (opening * 10000 + "0" + closing * 10000).encode()
    path.write_bytes(malformed)
    with pytest.raises(ValueError, match="candidate run config.*JSON") as caught:
        load_candidate_run_config(path)
    assert isinstance(caught.value.__cause__, RecursionError)
    assert path.read_bytes() == malformed
    path.write_text(json.dumps(raw_config()), encoding="utf-8")
    assert load_candidate_run_config(path) == parse_candidate_run_config(raw_config())
