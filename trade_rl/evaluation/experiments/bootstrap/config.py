"""Strict pre-registration contract for canonical M2 study bootstrap."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np

from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.artifacts.hashing import content_digest
from trade_rl.data._timestamps import _datetime64_values_to_ns_exact
from trade_rl.data.build import ExecutionEconomicsProfile
from trade_rl.evaluation.experiments.bootstrap._json_reader import _read_json_object
from trade_rl.evaluation.experiments.contracts import (
    ControlledFactor,
    StudyProtocol,
    StudyResearchContext,
)
from trade_rl.evaluation.experiments.contracts.study import (
    PPO_HOLDING_DURATION_HORIZONS,
    PPO_HOLDING_DURATION_RISK_CONFIG,
    PPO_HOLDING_DURATION_SEED_COUNT,
)
from trade_rl.evaluation.runs import (
    CandidateRunConfig,
    parse_candidate_run_config,
)
from trade_rl.integrations.binance import (
    BinanceMarket,
    binance_interval_milliseconds,
)
from trade_rl.strategies.rl.ppo import PPO_OBSERVATION_SCHEMA_V3
from trade_rl.strategies.rl.ppo_training import PPO_TRAINING_LAYOUT_SEQUENTIAL

# datetime.fromisoformat validates syntax but can truncate fractional input.
_CLOCK_FRACTION = re.compile(r"[.,]([0-9]+)")
_OFFSET_FRACTION = re.compile(
    r"[+-][0-9]{2}(?::?[0-9]{2})?(?::?[0-9]{2})?[.,]([0-9]+)\Z"
)


_SCHEMA_VERSION_V1 = "canonical_m2_bootstrap_config_v1"
_SCHEMA_VERSION_V2 = "canonical_m2_bootstrap_config_v2"
_SCHEMA_VERSION_V3 = "canonical_m2_bootstrap_config_v3"
_SCHEMA_VERSION_V4 = "canonical_m2_bootstrap_config_v4"
_SCHEMA_VERSION_V5 = "canonical_m2_bootstrap_config_v5"
_SCHEMA_VERSION_V6 = "canonical_m2_bootstrap_config_v6"
_TOP_LEVEL_KEYS_V1 = frozenset(
    {
        "schema_version",
        "research_question",
        "market",
        "symbols",
        "base_timeframe",
        "feature_timeframes",
        "data_start",
        "data_stop_exclusive",
        "baseline",
        "ppo_seeds",
        "allowed_factors",
        "max_experiments",
        "n_bootstrap",
        "bootstrap_seed",
    }
)
_TOP_LEVEL_KEYS_V2 = frozenset((*_TOP_LEVEL_KEYS_V1, "execution_economics"))
_TOP_LEVEL_KEYS_V3 = frozenset(
    (*_TOP_LEVEL_KEYS_V2, "final_evaluation_start", "final_evaluation_stop_exclusive")
)
_TOP_LEVEL_KEYS_V4 = frozenset((*_TOP_LEVEL_KEYS_V3, "research_context"))
_TOP_LEVEL_KEYS_V5 = frozenset((*_TOP_LEVEL_KEYS_V4, "study_protocol"))
_TOP_LEVEL_KEYS_V6 = _TOP_LEVEL_KEYS_V5
_BASELINE_FIELDS = (
    "signal_name",
    "feature_names",
    "fit_symbol_names",
    "fit_cutoff",
    "evaluation_start",
    "evaluation_stop_exclusive",
    "rule_entry_threshold",
    "rule_exit_threshold",
    "forecast_entry_threshold",
    "forecast_exit_threshold",
    "ppo_total_timesteps",
    "gross_budget",
    "initial_capital",
)
_BASELINE_FIELDS_V5 = frozenset(
    (
        *_BASELINE_FIELDS,
        "ppo_observation_schema",
        "ppo_minimum_hold_bars",
        "ppo_settle_terminal_position",
        "pretrade_risk_config",
    )
)


def _expect_exact_keys(
    raw: Mapping[str, object],
    expected: frozenset[str],
    *,
    field: str,
) -> None:
    keys = set(raw)
    missing = sorted(expected - keys)
    unknown = sorted(keys - expected)
    if missing or unknown:
        raise ValueError(
            f"{field} keys differ from contract: missing={missing}, unknown={unknown}"
        )


def _require_mapping(value: object, *, field: str) -> dict[str, object]:
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ValueError(f"{field} must be a JSON object")
    return cast(dict[str, object], value)


def _require_text(value: object, *, field: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _string_sequence(
    value: object,
    *,
    field: str,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    if type(value) is not list:
        raise ValueError(f"{field} must be a string array")
    values = tuple(_require_text(item, field=field) for item in value)
    if not allow_empty and not values:
        raise ValueError(f"{field} must be non-empty")
    if len(set(values)) != len(values):
        raise ValueError(f"{field} must not contain duplicate values")
    return values


def _string_tuple(
    value: object,
    *,
    field: str,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    if type(value) is not tuple:
        raise ValueError(f"{field} must be a string tuple")
    values = tuple(_require_text(item, field=field) for item in value)
    if not allow_empty and not values:
        raise ValueError(f"{field} must be non-empty")
    if len(set(values)) != len(values):
        raise ValueError(f"{field} must not contain duplicate values")
    return values


def _int_value(value: object, *, field: str, positive: bool = False) -> int:
    if type(value) is not int:
        raise ValueError(f"{field} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{field} must be positive")
    if not positive and value < 0:
        raise ValueError(f"{field} must be non-negative")
    return value


def _canonical_ppo_seed_roster(
    seeds: tuple[int, ...], *, require_ascending: bool = True
) -> tuple[int, ...]:
    """Preserve historical seed order, but enforce StudyPlan order for new runs."""

    if len(seeds) < 2:
        raise ValueError("ppo_seeds must contain at least two seeds")
    if len(set(seeds)) != len(seeds):
        raise ValueError("ppo_seeds must not contain duplicate values")
    if require_ascending and seeds != tuple(sorted(seeds)):
        raise ValueError("ppo_seeds must use canonical ascending order")
    return seeds


def _seed_policy(value: object, *, schema_version: str) -> tuple[int, ...]:
    if type(value) is not list:
        raise ValueError("ppo_seeds must be an integer array")
    seeds = tuple(_int_value(item, field="ppo_seeds") for item in value)
    return _canonical_ppo_seed_roster(
        seeds, require_ascending=schema_version == _SCHEMA_VERSION_V6
    )


def _normalize_source_datetime(value: object, *, field: str) -> datetime:
    # Reject foreign normalization hooks before binding the source clock.
    if type(value) is not datetime:
        raise ValueError(f"{field} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    try:
        normalized = value.astimezone(UTC)
    except OverflowError as error:
        raise ValueError(
            f"{field} must be losslessly representable as datetime64[ns]"
        ) from error
    # Validate all development and final-window fields, including direct
    # constructors, before any comparison or source acquisition can use them.
    _utc_np(normalized, field=field)
    return normalized


def _parse_source_datetime(value: object, *, field: str) -> datetime:
    raw = _require_text(value, field=field)
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{field} must be an ISO datetime") from error

    # Bootstrap persists Python datetimes and requires whole native UTC bars.
    # Reject precision lost by parsing rather than aligning a truncated clock.
    precision_error = f"{field} must be losslessly representable as a UTC datetime"
    if any(
        any(digit != "0" for digit in fraction[6:])
        for fraction in _CLOCK_FRACTION.findall(raw)
    ):
        raise ValueError(precision_error)
    offset_fraction = _OFFSET_FRACTION.search(raw)
    offset = parsed.utcoffset()
    if offset_fraction is not None and offset is not None:
        expected = int(offset_fraction.group(1)[:6].ljust(6, "0"))
        # Python also discards a fractional offset with zero whole seconds.
        if abs(offset).microseconds != expected:
            raise ValueError(precision_error)
    return _normalize_source_datetime(parsed, field=field)


def _utc_np(value: datetime, *, field: str) -> np.datetime64:
    # A direct cast from a Python datetime to ns can wrap outside int64.
    # Start from its original microsecond precision and check before narrowing.
    naive = value.astimezone(UTC).replace(tzinfo=None)
    try:
        resolved = _datetime64_values_to_ns_exact(
            np.asarray(np.datetime64(naive, "us"))
        )
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            f"{field} must be losslessly representable as datetime64[ns]"
        ) from error
    return cast(np.datetime64, resolved[()])


def _require_native_alignment(
    value: datetime,
    *,
    field: str,
    timeframes: Sequence[str],
) -> None:
    if value.microsecond != 0:
        raise ValueError(f"{field} must align to every native clock")
    epoch_ms = int(value.timestamp()) * 1_000
    for timeframe in timeframes:
        interval_ms = binance_interval_milliseconds(timeframe)
        if epoch_ms % interval_ms != 0:
            raise ValueError(
                f"{field} must align to every native clock; failed {timeframe}"
            )


def _baseline_payload(config: CandidateRunConfig) -> dict[str, object]:
    candidate_payload = config.to_json_payload()
    return {field: candidate_payload[field] for field in _BASELINE_FIELDS}


def _validate_time_contract(
    *,
    data_start: datetime,
    data_stop_exclusive: datetime,
    baseline: CandidateRunConfig,
) -> None:
    if not (
        data_stop_exclusive.day == 1
        and data_stop_exclusive.hour == 0
        and data_stop_exclusive.minute == 0
        and data_stop_exclusive.second == 0
        and data_stop_exclusive.microsecond == 0
    ):
        raise ValueError("data_stop_exclusive must be a UTC month boundary")

    start = _utc_np(data_start, field="data_start")
    stop = _utc_np(data_stop_exclusive, field="data_stop_exclusive")
    if not start < baseline.fit_cutoff:
        raise ValueError("data_start must be before fit_cutoff")
    if baseline.fit_cutoff > baseline.evaluation_start:
        raise ValueError("fit_cutoff must not be after evaluation_start")
    if not baseline.evaluation_start < baseline.evaluation_stop_exclusive:
        raise ValueError("evaluation_start must be before evaluation_stop_exclusive")
    if baseline.evaluation_stop_exclusive > stop:
        raise ValueError(
            "evaluation_stop_exclusive must not exceed data_stop_exclusive"
        )


@dataclass(frozen=True, slots=True)
class CanonicalM2BootstrapConfig:
    """Immutable, normalized pre-registration for one canonical M2 bootstrap."""

    research_question: str
    market: BinanceMarket
    symbols: tuple[str, ...]
    base_timeframe: str
    feature_timeframes: tuple[str, ...]
    data_start: datetime
    data_stop_exclusive: datetime
    baseline: CandidateRunConfig
    ppo_seeds: tuple[int, ...]
    allowed_factors: tuple[ControlledFactor, ...]
    max_experiments: int
    n_bootstrap: int
    bootstrap_seed: int
    execution_economics: ExecutionEconomicsProfile | None = None
    final_evaluation_start: datetime | None = None
    final_evaluation_stop_exclusive: datetime | None = None
    research_context: StudyResearchContext | None = None
    schema_version: str = _SCHEMA_VERSION_V1
    study_protocol: StudyProtocol | None = None

    def __post_init__(self) -> None:
        if type(self.schema_version) is not str:
            raise ValueError("schema_version must be a native string")
        if self.schema_version not in {
            _SCHEMA_VERSION_V1,
            _SCHEMA_VERSION_V2,
            _SCHEMA_VERSION_V3,
            _SCHEMA_VERSION_V4,
            _SCHEMA_VERSION_V5,
            _SCHEMA_VERSION_V6,
        }:
            raise ValueError("schema_version does not match canonical M2 contract")
        if self.schema_version == _SCHEMA_VERSION_V1:
            if self.execution_economics is not None:
                raise ValueError(
                    "v1 bootstrap config must not include execution_economics"
                )
            if (
                self.final_evaluation_start is not None
                or self.final_evaluation_stop_exclusive is not None
            ):
                raise ValueError("v1 bootstrap config forbids final evaluation fields")
            if self.research_context is not None:
                raise ValueError("v1 bootstrap config forbids research_context")
        elif self.schema_version == _SCHEMA_VERSION_V2:
            if self.execution_economics is None:
                raise ValueError("v2 bootstrap config requires execution_economics")
            if (
                self.final_evaluation_start is not None
                or self.final_evaluation_stop_exclusive is not None
            ):
                raise ValueError("v2 bootstrap config forbids final evaluation fields")
            if self.research_context is not None:
                raise ValueError("v2 bootstrap config forbids research_context")
        elif self.schema_version == _SCHEMA_VERSION_V3:
            if self.execution_economics is None:
                raise ValueError("v3 bootstrap config requires execution_economics")
            if (
                self.final_evaluation_start is None
                or self.final_evaluation_stop_exclusive is None
            ):
                raise ValueError("v3 bootstrap config requires final evaluation window")
            if self.research_context is not None:
                raise ValueError("v3 bootstrap config forbids research_context")
        elif self.schema_version == _SCHEMA_VERSION_V4:
            if self.execution_economics is None:
                raise ValueError("v4 bootstrap config requires execution_economics")
            if (
                self.final_evaluation_start is None
                or self.final_evaluation_stop_exclusive is None
            ):
                raise ValueError("v4 bootstrap config requires final evaluation window")
            if type(self.research_context) is not StudyResearchContext:
                raise ValueError("v4 bootstrap config requires research_context")
        elif self.schema_version in {_SCHEMA_VERSION_V5, _SCHEMA_VERSION_V6}:
            if self.execution_economics is None:
                raise ValueError("v5 bootstrap config requires execution_economics")
            if (
                self.final_evaluation_start is None
                or self.final_evaluation_stop_exclusive is None
            ):
                raise ValueError("v5 bootstrap config requires final evaluation window")
            if type(self.research_context) is not StudyResearchContext:
                raise ValueError("v5 bootstrap config requires research_context")
            required_protocol = (
                StudyProtocol.PPO_SHARED_CASH_HOLDING_DURATION
                if self.schema_version == _SCHEMA_VERSION_V6
                else StudyProtocol.PPO_HOLDING_DURATION
            )
            if self.study_protocol is not required_protocol:
                raise ValueError(
                    f"{self.schema_version} bootstrap config requires its matching PPO protocol"
                )
        if (
            self.schema_version not in {_SCHEMA_VERSION_V5, _SCHEMA_VERSION_V6}
            and self.study_protocol is not None
        ):
            raise ValueError("study_protocol requires v5 or v6 bootstrap config")
        if (
            self.execution_economics is not None
            and type(self.execution_economics) is not ExecutionEconomicsProfile
        ):
            raise ValueError("execution_economics must be an ExecutionEconomicsProfile")
        if self.market is not BinanceMarket.USDS_M:
            raise ValueError("canonical M2 bootstrap supports only usds-m")
        if type(self.baseline) is not CandidateRunConfig:
            raise ValueError("baseline must be a CandidateRunConfig")
        if (
            self.baseline.ppo_training_layout != PPO_TRAINING_LAYOUT_SEQUENTIAL
            or self.baseline.ppo_rollout_steps_per_env is not None
        ):
            raise ValueError(
                "canonical M2 bootstrap baseline must use the sequential PPO layout"
            )

        research_question = _require_text(
            self.research_question,
            field="research_question",
        )
        symbols = _string_tuple(self.symbols, field="symbols")
        base_timeframe = _require_text(self.base_timeframe, field="base_timeframe")
        binance_interval_milliseconds(base_timeframe)
        feature_timeframes = _string_tuple(
            self.feature_timeframes,
            field="feature_timeframes",
            allow_empty=True,
        )
        if base_timeframe in feature_timeframes:
            raise ValueError("feature_timeframes must not repeat the base timeframe")
        for timeframe in feature_timeframes:
            binance_interval_milliseconds(timeframe)

        data_start = _normalize_source_datetime(self.data_start, field="data_start")
        data_stop = _normalize_source_datetime(
            self.data_stop_exclusive,
            field="data_stop_exclusive",
        )
        _validate_time_contract(
            data_start=data_start,
            data_stop_exclusive=data_stop,
            baseline=self.baseline,
        )
        timeframes = (base_timeframe, *feature_timeframes)
        _require_native_alignment(data_start, field="data_start", timeframes=timeframes)
        _require_native_alignment(
            data_stop,
            field="data_stop_exclusive",
            timeframes=timeframes,
        )

        final_start: datetime | None = None
        final_stop: datetime | None = None
        if self.schema_version in {
            _SCHEMA_VERSION_V3,
            _SCHEMA_VERSION_V4,
            _SCHEMA_VERSION_V5,
            _SCHEMA_VERSION_V6,
        }:
            assert self.final_evaluation_start is not None
            assert self.final_evaluation_stop_exclusive is not None
            final_start = _normalize_source_datetime(
                self.final_evaluation_start,
                field="final_evaluation_start",
            )
            final_stop = _normalize_source_datetime(
                self.final_evaluation_stop_exclusive,
                field="final_evaluation_stop_exclusive",
            )
            _require_native_alignment(
                final_start,
                field="final_evaluation_start",
                timeframes=timeframes,
            )
            _require_native_alignment(
                final_stop,
                field="final_evaluation_stop_exclusive",
                timeframes=timeframes,
            )
            if final_start < data_stop or (
                self.schema_version in {_SCHEMA_VERSION_V5, _SCHEMA_VERSION_V6}
                and final_start == data_stop
            ):
                raise ValueError(
                    "final_evaluation_start must be strictly later than data_stop_exclusive"
                    if self.schema_version in {_SCHEMA_VERSION_V5, _SCHEMA_VERSION_V6}
                    else "final_evaluation_start must not precede data_stop_exclusive"
                )
            if final_stop <= final_start:
                raise ValueError(
                    "final_evaluation_stop_exclusive must be strictly later than start"
                )

        research_context = self.research_context
        if self.schema_version in {
            _SCHEMA_VERSION_V4,
            _SCHEMA_VERSION_V5,
            _SCHEMA_VERSION_V6,
        }:
            assert research_context is not None
            assert final_start is not None
            assert final_stop is not None
            final_start_ns = _utc_np(final_start, field="final_evaluation_start")
            for evidence in research_context.consumed_evidence:
                evidence_stop = np.datetime64(
                    evidence.development_stop_exclusive,
                    "ns",
                )
                if evidence_stop > final_start_ns:
                    raise ValueError(
                        "final evaluation start must not precede consumed development evidence"
                    )

        if not set(self.baseline.fit_symbol_names).issubset(symbols):
            raise ValueError("fit_symbol_names must be a subset of symbols")
        if type(self.ppo_seeds) is not tuple:
            raise ValueError("ppo_seeds must be an integer tuple")
        ppo_seeds = _canonical_ppo_seed_roster(
            tuple(_int_value(seed, field="ppo_seeds") for seed in self.ppo_seeds),
            require_ascending=self.schema_version == _SCHEMA_VERSION_V6,
        )
        if self.baseline.ppo_seed != ppo_seeds[0]:
            raise ValueError("baseline ppo_seed must equal first ppo_seeds value")

        # The bootstrap digest only commits to the projected baseline fields.
        # Reject direct constructors whose omitted fields would change on reload.
        baseline_json = self.baseline.to_json_payload()
        baseline_fields = (
            _BASELINE_FIELDS_V5
            if self.schema_version in {_SCHEMA_VERSION_V5, _SCHEMA_VERSION_V6}
            else _BASELINE_FIELDS
        )
        projected = {name: baseline_json[name] for name in baseline_fields}
        reconstructed = parse_candidate_run_config(
            {**projected, "ppo_seed": ppo_seeds[0]}
        )
        projected_bytes = canonical_json_bytes(reconstructed.to_json_payload())
        baseline_bytes = canonical_json_bytes(baseline_json)
        if projected_bytes != baseline_bytes:
            raise ValueError("baseline differs from canonical bootstrap projection")

        if type(self.allowed_factors) is not tuple or not self.allowed_factors:
            raise ValueError("allowed_factors must be a non-empty tuple")
        if any(type(factor) is not ControlledFactor for factor in self.allowed_factors):
            raise ValueError("allowed_factors must contain ControlledFactor values")
        allowed_factors = tuple(self.allowed_factors)
        if len(set(allowed_factors)) != len(allowed_factors):
            raise ValueError("allowed_factors must not contain duplicate values")

        max_experiments = _int_value(
            self.max_experiments,
            field="max_experiments",
            positive=True,
        )
        # StudyPlan caps the budget at 9,999; reject earlier than any source I/O.
        if max_experiments > 9_999:
            raise ValueError("max_experiments must not exceed 9999")
        n_bootstrap = _int_value(
            self.n_bootstrap,
            field="n_bootstrap",
            positive=True,
        )
        bootstrap_seed = _int_value(self.bootstrap_seed, field="bootstrap_seed")

        if self.study_protocol in {
            StudyProtocol.PPO_HOLDING_DURATION,
            StudyProtocol.PPO_SHARED_CASH_HOLDING_DURATION,
        }:
            risk = self.baseline.pretrade_risk_config
            if base_timeframe != "1h":
                raise ValueError(
                    "PPO holding-duration protocol requires base_timeframe '1h'"
                )
            if (
                allowed_factors != (ControlledFactor.PPO_MINIMUM_HOLD,)
                or max_experiments != len(PPO_HOLDING_DURATION_HORIZONS)
                or len(ppo_seeds) != PPO_HOLDING_DURATION_SEED_COUNT
                or self.baseline.ppo_minimum_hold_bars != 0
                or self.baseline.ppo_observation_schema != PPO_OBSERVATION_SCHEMA_V3
                or not self.baseline.ppo_settle_terminal_position
                or risk != PPO_HOLDING_DURATION_RISK_CONFIG
            ):
                raise ValueError(
                    "bootstrap config violates the PPO holding-duration protocol"
                )

        object.__setattr__(self, "research_question", research_question)
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "base_timeframe", base_timeframe)
        object.__setattr__(self, "feature_timeframes", feature_timeframes)
        object.__setattr__(self, "data_start", data_start)
        object.__setattr__(self, "data_stop_exclusive", data_stop)
        object.__setattr__(self, "ppo_seeds", ppo_seeds)
        object.__setattr__(self, "allowed_factors", allowed_factors)
        object.__setattr__(self, "max_experiments", max_experiments)
        object.__setattr__(self, "n_bootstrap", n_bootstrap)
        object.__setattr__(self, "bootstrap_seed", bootstrap_seed)
        object.__setattr__(self, "final_evaluation_start", final_start)
        object.__setattr__(self, "final_evaluation_stop_exclusive", final_stop)
        object.__setattr__(self, "research_context", research_context)
        object.__setattr__(self, "study_protocol", self.study_protocol)

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema_version": self.schema_version,
            "research_question": self.research_question,
            "market": self.market.value,
            "symbols": list(self.symbols),
            "base_timeframe": self.base_timeframe,
            "feature_timeframes": list(self.feature_timeframes),
            "data_start": self.data_start.astimezone(UTC).isoformat(),
            "data_stop_exclusive": self.data_stop_exclusive.astimezone(UTC).isoformat(),
            "baseline": (
                {
                    name: self.baseline.to_json_payload()[name]
                    for name in _BASELINE_FIELDS_V5
                }
                if self.schema_version in {_SCHEMA_VERSION_V5, _SCHEMA_VERSION_V6}
                else _baseline_payload(self.baseline)
            ),
            "ppo_seeds": list(self.ppo_seeds),
            "allowed_factors": [factor.value for factor in self.allowed_factors],
            "max_experiments": self.max_experiments,
            "n_bootstrap": self.n_bootstrap,
            "bootstrap_seed": self.bootstrap_seed,
        }
        if self.execution_economics is not None:
            payload["execution_economics"] = self.execution_economics.to_payload()
        if self.schema_version in {
            _SCHEMA_VERSION_V3,
            _SCHEMA_VERSION_V4,
            _SCHEMA_VERSION_V5,
            _SCHEMA_VERSION_V6,
        }:
            assert self.final_evaluation_start is not None
            assert self.final_evaluation_stop_exclusive is not None
            payload["final_evaluation_start"] = self.final_evaluation_start.astimezone(
                UTC
            ).isoformat()
            payload["final_evaluation_stop_exclusive"] = (
                self.final_evaluation_stop_exclusive.astimezone(UTC).isoformat()
            )
        if self.schema_version in {
            _SCHEMA_VERSION_V4,
            _SCHEMA_VERSION_V5,
            _SCHEMA_VERSION_V6,
        }:
            assert self.research_context is not None
            payload["research_context"] = self.research_context.to_payload()
        if self.schema_version in {_SCHEMA_VERSION_V5, _SCHEMA_VERSION_V6}:
            assert self.study_protocol is not None
            payload["study_protocol"] = self.study_protocol.value
        return payload

    @property
    def digest(self) -> str:
        return content_digest(self.to_payload())


def _parse_config(raw: Mapping[str, object]) -> CanonicalM2BootstrapConfig:
    raw = _require_mapping(raw, field="bootstrap config")
    raw_schema = raw.get("schema_version")
    if type(raw_schema) is not str:
        raise ValueError("schema_version must be a native string")
    schema_version = _require_text(raw_schema, field="schema_version")
    study_protocol: StudyProtocol | None = None
    if schema_version == _SCHEMA_VERSION_V1:
        _expect_exact_keys(raw, _TOP_LEVEL_KEYS_V1, field="bootstrap config")
        execution_economics = None
        final_evaluation_start = None
        final_evaluation_stop_exclusive = None
        research_context = None
    elif schema_version == _SCHEMA_VERSION_V2:
        _expect_exact_keys(raw, _TOP_LEVEL_KEYS_V2, field="bootstrap config")
        execution_economics = ExecutionEconomicsProfile.from_payload(
            raw.get("execution_economics"),
            field="execution_economics",
        )
        final_evaluation_start = None
        final_evaluation_stop_exclusive = None
        research_context = None
    elif schema_version == _SCHEMA_VERSION_V3:
        _expect_exact_keys(raw, _TOP_LEVEL_KEYS_V3, field="bootstrap config")
        execution_economics = ExecutionEconomicsProfile.from_payload(
            raw.get("execution_economics"),
            field="execution_economics",
        )
        final_evaluation_start = _parse_source_datetime(
            raw.get("final_evaluation_start"),
            field="final_evaluation_start",
        )
        final_evaluation_stop_exclusive = _parse_source_datetime(
            raw.get("final_evaluation_stop_exclusive"),
            field="final_evaluation_stop_exclusive",
        )
        research_context = None
    elif schema_version == _SCHEMA_VERSION_V4:
        _expect_exact_keys(raw, _TOP_LEVEL_KEYS_V4, field="bootstrap config")
        execution_economics = ExecutionEconomicsProfile.from_payload(
            raw.get("execution_economics"),
            field="execution_economics",
        )
        final_evaluation_start = _parse_source_datetime(
            raw.get("final_evaluation_start"),
            field="final_evaluation_start",
        )
        final_evaluation_stop_exclusive = _parse_source_datetime(
            raw.get("final_evaluation_stop_exclusive"),
            field="final_evaluation_stop_exclusive",
        )
        research_context = StudyResearchContext.from_payload(
            raw.get("research_context")
        )
    elif schema_version in {_SCHEMA_VERSION_V5, _SCHEMA_VERSION_V6}:
        expected_keys = (
            _TOP_LEVEL_KEYS_V6
            if schema_version == _SCHEMA_VERSION_V6
            else _TOP_LEVEL_KEYS_V5
        )
        _expect_exact_keys(raw, expected_keys, field="bootstrap config")
        execution_economics = ExecutionEconomicsProfile.from_payload(
            raw.get("execution_economics"),
            field="execution_economics",
        )
        final_evaluation_start = _parse_source_datetime(
            raw.get("final_evaluation_start"),
            field="final_evaluation_start",
        )
        final_evaluation_stop_exclusive = _parse_source_datetime(
            raw.get("final_evaluation_stop_exclusive"),
            field="final_evaluation_stop_exclusive",
        )
        research_context = StudyResearchContext.from_payload(
            raw.get("research_context")
        )
        try:
            study_protocol = StudyProtocol(
                _require_text(raw.get("study_protocol"), field="study_protocol")
            )
        except ValueError as error:
            raise ValueError("study_protocol is not supported") from error
    else:
        raise ValueError("schema_version does not match canonical M2 contract")

    market_text = _require_text(raw.get("market"), field="market")
    if market_text != BinanceMarket.USDS_M.value:
        raise ValueError("canonical M2 bootstrap supports only usds-m")
    market = BinanceMarket.USDS_M

    symbols = _string_sequence(raw.get("symbols"), field="symbols")
    base_timeframe = _require_text(raw.get("base_timeframe"), field="base_timeframe")
    binance_interval_milliseconds(base_timeframe)
    feature_timeframes = _string_sequence(
        raw.get("feature_timeframes"),
        field="feature_timeframes",
        allow_empty=True,
    )
    if base_timeframe in feature_timeframes:
        raise ValueError("feature_timeframes must not repeat the base timeframe")
    for timeframe in feature_timeframes:
        binance_interval_milliseconds(timeframe)

    data_start = _parse_source_datetime(raw.get("data_start"), field="data_start")
    data_stop = _parse_source_datetime(
        raw.get("data_stop_exclusive"), field="data_stop_exclusive"
    )
    timeframes = (base_timeframe, *feature_timeframes)
    _require_native_alignment(data_start, field="data_start", timeframes=timeframes)
    _require_native_alignment(
        data_stop,
        field="data_stop_exclusive",
        timeframes=timeframes,
    )

    ppo_seeds = _seed_policy(raw.get("ppo_seeds"), schema_version=schema_version)
    baseline_raw = _require_mapping(raw.get("baseline"), field="baseline")
    baseline_fields = (
        _BASELINE_FIELDS_V5
        if schema_version in {_SCHEMA_VERSION_V5, _SCHEMA_VERSION_V6}
        else frozenset(_BASELINE_FIELDS)
    )
    _expect_exact_keys(baseline_raw, baseline_fields, field="baseline")
    candidate_payload = dict(baseline_raw)
    candidate_payload["ppo_seed"] = ppo_seeds[0]
    baseline = parse_candidate_run_config(candidate_payload)
    if not set(baseline.fit_symbol_names).issubset(symbols):
        raise ValueError("fit_symbol_names must be a subset of symbols")

    factor_names = _string_sequence(raw.get("allowed_factors"), field="allowed_factors")
    try:
        allowed_factors = tuple(ControlledFactor(item) for item in factor_names)
    except ValueError as error:
        raise ValueError("controlled factor is not a valid ControlledFactor") from error

    return CanonicalM2BootstrapConfig(
        research_question=_require_text(
            raw.get("research_question"), field="research_question"
        ),
        market=market,
        symbols=symbols,
        base_timeframe=base_timeframe,
        feature_timeframes=feature_timeframes,
        data_start=data_start,
        data_stop_exclusive=data_stop,
        baseline=baseline,
        ppo_seeds=ppo_seeds,
        allowed_factors=allowed_factors,
        max_experiments=_int_value(
            raw.get("max_experiments"), field="max_experiments", positive=True
        ),
        n_bootstrap=_int_value(
            raw.get("n_bootstrap"), field="n_bootstrap", positive=True
        ),
        bootstrap_seed=_int_value(raw.get("bootstrap_seed"), field="bootstrap_seed"),
        execution_economics=execution_economics,
        final_evaluation_start=final_evaluation_start,
        final_evaluation_stop_exclusive=final_evaluation_stop_exclusive,
        research_context=research_context,
        schema_version=schema_version,
        study_protocol=study_protocol,
    )


def load_canonical_m2_bootstrap_config(
    path: str | Path,
) -> CanonicalM2BootstrapConfig:
    """Load one strict, regular-file bootstrap JSON contract."""

    raw = _read_json_object(
        Path(path),
        label="bootstrap config",
        invalid_json_message="bootstrap config is not valid JSON",
    )
    return _parse_config(raw)


__all__ = ["CanonicalM2BootstrapConfig", "load_canonical_m2_bootstrap_config"]
