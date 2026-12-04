"""Persisted Study payload codecs and stable semantic identity helpers."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import cast

import numpy as np

from trade_rl.artifacts.hashing import content_digest
from trade_rl.evaluation.experiments.contracts import (
    CANDIDATE_STRATEGY_NAMES,
    CONTROL_STRATEGY_NAMES,
    ControlledFactor,
    ExperimentComparison,
    ExperimentDecision,
    ExperimentDecisionKind,
    ExperimentDefinition,
    ExperimentFailure,
    ResolvedRunConfig,
    StudyFreeze,
    StudyOutcome,
    StudyPlan,
    StudyProtocol,
    StudyResearchContext,
)
from trade_rl.evaluation.experiments.delta import (
    ControlledVerification,
    ControlledVerificationStatus,
)
from trade_rl.evaluation.experiments.errors import (
    ArtifactIntegrityError,
    ContractViolationError,
)
from trade_rl.evaluation.runs import CandidateRunConfig
from trade_rl.risk import PreTradeRiskConfig

_ANALYSIS_BINDING_SCHEMA = "controlled_evidence_analysis_binding_v1"
_WITHIN_ANALYSIS_SCHEMA = "controlled_evidence_analysis_v1"


@dataclass(frozen=True, slots=True)
class _AnalysisBinding:
    evidence_fingerprint: str
    analysis: dict[str, object]
    analysis_digest: str


def _expect_keys(
    payload: dict[str, object],
    expected: set[str],
    *,
    label: str,
) -> None:
    _as_dict(payload, field=label)
    if set(payload) != expected:
        missing = sorted(expected - set(payload))
        extra = sorted(set(payload) - expected)
        raise ArtifactIntegrityError(
            f"{label} keys differ from contract: missing={missing}, extra={extra}"
        )


def _as_dict(value: object, *, field: str) -> dict[str, object]:
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ArtifactIntegrityError(f"{field} must be a JSON object")
    return cast(dict[str, object], value)


def _require_native_json_tree(value: object, *, field: str) -> None:
    """Admit decoded JSON values before invoking canonical conversion."""
    pending: list[tuple[int | None, Iterator[object]]] = [(None, iter((value,)))]
    active: set[int] = set()
    while pending:
        owner, children = pending[-1]
        try:
            child = next(children)
        except StopIteration:
            pending.pop()
            if owner is not None:
                active.remove(owner)
            continue
        if (
            child is None
            or type(child) is bool
            or type(child) is int
            or type(child) is float
            or type(child) is str
        ):
            continue
        if type(child) is dict:
            if any(type(key) is not str for key in child):
                raise ContractViolationError(
                    f"{field} must contain native JSON strings"
                )
            descendants = iter(child.values())
        elif type(child) is list:
            descendants = iter(child)
        else:
            # Inspect actual types, not caller-controlled instance hooks.
            if issubclass(type(child), str):
                raise ContractViolationError(
                    f"{field} must contain native JSON strings"
                )
            if issubclass(type(child), (int, float)):
                raise ContractViolationError(
                    f"{field} must contain native JSON numbers"
                )
            raise ContractViolationError(f"{field} must contain native JSON values")
        identity = id(child)
        if identity in active:
            raise ContractViolationError(f"{field} contains a JSON cycle")
        active.add(identity)
        pending.append((identity, descendants))


def _comparison_factor_effect_from_payload(value: object) -> dict[str, object]:
    effect = _as_dict(value, field="factor_effect")
    # Retain the existing owner-specific embedded reference diagnostic.
    if type(effect.get("analysis_digest")) is not str:
        raise ContractViolationError("factor_effect digest reference mismatch")
    _require_native_json_tree(effect, field="factor_effect")
    return effect


def _as_list(value: object, *, field: str) -> list[object]:
    if type(value) is not list:
        raise ArtifactIntegrityError(f"{field} must be a JSON array")
    return cast(list[object], value)


def _as_string(value: object, *, field: str) -> str:
    if type(value) is not str or not value:
        raise ArtifactIntegrityError(f"{field} must be a non-empty string")
    return value


def _as_optional_string(value: object, *, field: str) -> str | None:
    if value is None:
        return None
    return _as_string(value, field=field)


def _as_int(value: object, *, field: str) -> int:
    if type(value) is not int:
        raise ArtifactIntegrityError(f"{field} must be an integer")
    return value


def _as_number(value: object, *, field: str) -> int | float:
    if type(value) is not int and type(value) is not float:
        raise ArtifactIntegrityError(f"{field} must be numeric")
    return value


def _as_float(value: object, *, field: str) -> float:
    number = _as_number(value, field=field)
    try:
        resolved = float(number)
    except OverflowError as error:
        raise ArtifactIntegrityError(f"{field} must be finite") from error
    if not np.isfinite(resolved):
        raise ArtifactIntegrityError(f"{field} must be finite")
    return resolved


def _pretrade_risk_from_payload(
    value: object,
    *,
    field: str,
) -> PreTradeRiskConfig | None:
    if value is None:
        return None
    raw = _as_dict(value, field=field)
    _expect_keys(
        raw,
        {
            "max_gross",
            "max_abs_weight",
            "max_turnover",
            "drawdown_start",
            "drawdown_stop",
            "emergency_turnover_override",
            "fail_closed_tolerance",
        },
        label=field,
    )
    override = raw["emergency_turnover_override"]
    if type(override) is not bool:
        raise ArtifactIntegrityError(
            f"{field}.emergency_turnover_override must be boolean"
        )
    # Preserve native JSON number kinds: this nested config is hashed as written.
    # PreTradeRiskConfig owns finite/overflow validation, translating an
    # unrepresentable integer to ValueError; the reader maps that to integrity.
    try:
        return PreTradeRiskConfig(
            max_gross=_as_number(raw["max_gross"], field=f"{field}.max_gross"),
            max_abs_weight=_as_number(
                raw["max_abs_weight"], field=f"{field}.max_abs_weight"
            ),
            max_turnover=(
                None
                if raw["max_turnover"] is None
                else _as_number(raw["max_turnover"], field=f"{field}.max_turnover")
            ),
            drawdown_start=_as_number(
                raw["drawdown_start"], field=f"{field}.drawdown_start"
            ),
            drawdown_stop=_as_number(
                raw["drawdown_stop"], field=f"{field}.drawdown_stop"
            ),
            emergency_turnover_override=override,
            fail_closed_tolerance=_as_number(
                raw["fail_closed_tolerance"],
                field=f"{field}.fail_closed_tolerance",
            ),
        )
    except ValueError as error:
        raise ArtifactIntegrityError(f"{field} is invalid") from error


def _as_string_tuple(value: object, *, field: str) -> tuple[str, ...]:
    values = _as_list(value, field=field)
    return tuple(_as_string(item, field=field) for item in values)


def _as_int_tuple(value: object, *, field: str) -> tuple[int, ...]:
    values = _as_list(value, field=field)
    return tuple(_as_int(item, field=field) for item in values)


def _as_datetime(value: object, *, field: str) -> datetime:
    raw = _as_string(value, field=field)
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as error:
        raise ArtifactIntegrityError(f"{field} must be an ISO datetime") from error
    offset = parsed.utcoffset()
    if parsed.tzinfo is None or offset is None:
        raise ArtifactIntegrityError(f"{field} must be timezone-aware")
    # Python's ISO parser silently truncates fractional seconds beyond
    # microseconds and can discard fractions on a zero-whole-second offset.
    # Reject loss, not alternative spellings of the same exact instant.
    precision_error = f"{field} must be losslessly representable as a datetime"
    if any(
        any(digit != "0" for digit in fraction[6:])
        for fraction in re.findall(r"[.,]([0-9]+)", raw)
    ):
        raise ArtifactIntegrityError(precision_error)
    offset_fraction = re.search(
        r"[+-][0-9]{2}(?::?[0-9]{2})?(?::?[0-9]{2})?[.,]([0-9]+)\Z",
        raw,
    )
    if offset_fraction is not None:
        expected = int(offset_fraction.group(1)[:6].ljust(6, "0"))
        if abs(offset).microseconds != expected:
            raise ArtifactIntegrityError(precision_error)
    return parsed


def _resolved_from_payload(payload: object, *, field: str) -> ResolvedRunConfig:
    raw = _as_dict(payload, field=field)
    schema_version = raw.get("schema_version")
    if type(schema_version) is not str or not schema_version:
        raise ArtifactIntegrityError(
            f"{field}.schema_version must be a non-empty string"
        )
    expected = {
        "schema_version",
        "signal_name",
        "signal_index",
        "feature_names",
        "feature_indices",
        "fit_symbol_names",
        "fit_symbol_indices",
        "fit_cutoff",
        "rule_entry_threshold",
        "rule_exit_threshold",
        "forecast_entry_threshold",
        "forecast_exit_threshold",
        "ppo_total_timesteps",
        "ppo_seed",
        "evaluation_start",
        "evaluation_stop_exclusive",
        "gross_budget",
        "initial_capital",
        "execution_overlay",
    }
    if schema_version in {
        "resolved_run_config_v2",
        "resolved_run_config_v3",
        "resolved_run_config_v4",
        "resolved_run_config_v5",
        "resolved_run_config_v6",
        "resolved_run_config_v7",
    }:
        expected.update({"ppo_observation_schema", "ppo_global_feature_names"})
    if schema_version in {
        "resolved_run_config_v3",
        "resolved_run_config_v4",
        "resolved_run_config_v5",
        "resolved_run_config_v6",
        "resolved_run_config_v7",
    }:
        expected.update({"ppo_training_layout", "ppo_rollout_steps_per_env"})
    if schema_version in {
        "resolved_run_config_v4",
        "resolved_run_config_v5",
        "resolved_run_config_v6",
        "resolved_run_config_v7",
    }:
        expected.update({"ppo_minimum_hold_bars", "ppo_settle_terminal_position"})
    if schema_version == "resolved_run_config_v5":
        expected.add("pretrade_risk_config")
    elif schema_version == "resolved_run_config_v6":
        expected.update({"pretrade_risk_config", "supervised_forecast_horizon_hours"})
    elif schema_version == "resolved_run_config_v7":
        expected.update(
            {
                "pretrade_risk_config",
                "supervised_forecast_horizon_hours",
                "forecast_switch_cost",
            }
        )
    elif schema_version != "resolved_run_config_v1":
        if schema_version not in {
            "resolved_run_config_v2",
            "resolved_run_config_v3",
            "resolved_run_config_v4",
            "resolved_run_config_v5",
            "resolved_run_config_v6",
            "resolved_run_config_v7",
        }:
            raise ArtifactIntegrityError("unsupported resolved-run config schema")
    _expect_keys(raw, expected, label=field)
    terminal_settlement: object = raw.get("ppo_settle_terminal_position", False)
    if type(terminal_settlement) is not bool:
        raise ArtifactIntegrityError(
            f"{field}.ppo_settle_terminal_position must be boolean"
        )
    try:
        return ResolvedRunConfig(
            signal_name=_as_string(raw["signal_name"], field=f"{field}.signal_name"),
            signal_index=_as_int(raw["signal_index"], field=f"{field}.signal_index"),
            feature_names=_as_string_tuple(
                raw["feature_names"], field=f"{field}.feature_names"
            ),
            feature_indices=_as_int_tuple(
                raw["feature_indices"], field=f"{field}.feature_indices"
            ),
            fit_symbol_names=_as_string_tuple(
                raw["fit_symbol_names"], field=f"{field}.fit_symbol_names"
            ),
            fit_symbol_indices=_as_int_tuple(
                raw["fit_symbol_indices"], field=f"{field}.fit_symbol_indices"
            ),
            fit_cutoff=_as_string(raw["fit_cutoff"], field=f"{field}.fit_cutoff"),
            rule_entry_threshold=_as_float(
                raw["rule_entry_threshold"], field=f"{field}.rule_entry_threshold"
            ),
            rule_exit_threshold=_as_float(
                raw["rule_exit_threshold"], field=f"{field}.rule_exit_threshold"
            ),
            forecast_entry_threshold=_as_float(
                raw["forecast_entry_threshold"],
                field=f"{field}.forecast_entry_threshold",
            ),
            forecast_exit_threshold=_as_float(
                raw["forecast_exit_threshold"],
                field=f"{field}.forecast_exit_threshold",
            ),
            ppo_total_timesteps=_as_int(
                raw["ppo_total_timesteps"], field=f"{field}.ppo_total_timesteps"
            ),
            ppo_seed=_as_int(raw["ppo_seed"], field=f"{field}.ppo_seed"),
            evaluation_start=_as_string(
                raw["evaluation_start"], field=f"{field}.evaluation_start"
            ),
            evaluation_stop_exclusive=_as_string(
                raw["evaluation_stop_exclusive"],
                field=f"{field}.evaluation_stop_exclusive",
            ),
            gross_budget=_as_float(raw["gross_budget"], field=f"{field}.gross_budget"),
            initial_capital=_as_float(
                raw["initial_capital"], field=f"{field}.initial_capital"
            ),
            execution_overlay=_as_string(
                raw["execution_overlay"], field=f"{field}.execution_overlay"
            ),
            ppo_observation_schema=(
                None
                if schema_version == "resolved_run_config_v1"
                else _as_string(
                    raw["ppo_observation_schema"],
                    field=f"{field}.ppo_observation_schema",
                )
            ),
            ppo_global_feature_names=(
                ()
                if schema_version == "resolved_run_config_v1"
                else _as_string_tuple(
                    raw["ppo_global_feature_names"],
                    field=f"{field}.ppo_global_feature_names",
                )
            ),
            schema_version=schema_version,
            ppo_training_layout=(
                _as_string(
                    raw["ppo_training_layout"],
                    field=f"{field}.ppo_training_layout",
                )
                if schema_version
                in {
                    "resolved_run_config_v3",
                    "resolved_run_config_v4",
                    "resolved_run_config_v5",
                    "resolved_run_config_v6",
                    "resolved_run_config_v7",
                }
                else "sequential"
            ),
            ppo_rollout_steps_per_env=(
                None
                if schema_version
                not in {
                    "resolved_run_config_v3",
                    "resolved_run_config_v4",
                    "resolved_run_config_v5",
                    "resolved_run_config_v6",
                    "resolved_run_config_v7",
                }
                or raw["ppo_rollout_steps_per_env"] is None
                else _as_int(
                    raw["ppo_rollout_steps_per_env"],
                    field=f"{field}.ppo_rollout_steps_per_env",
                )
            ),
            ppo_minimum_hold_bars=(
                0
                if schema_version
                not in {
                    "resolved_run_config_v4",
                    "resolved_run_config_v5",
                    "resolved_run_config_v6",
                    "resolved_run_config_v7",
                }
                else _as_int(
                    raw["ppo_minimum_hold_bars"],
                    field=f"{field}.ppo_minimum_hold_bars",
                )
            ),
            ppo_settle_terminal_position=terminal_settlement,
            pretrade_risk_config=(
                _pretrade_risk_from_payload(
                    raw["pretrade_risk_config"],
                    field=f"{field}.pretrade_risk_config",
                )
                if schema_version
                in {
                    "resolved_run_config_v5",
                    "resolved_run_config_v6",
                    "resolved_run_config_v7",
                }
                else None
            ),
            supervised_forecast_horizon_hours=(
                _as_int(
                    raw["supervised_forecast_horizon_hours"],
                    field=f"{field}.supervised_forecast_horizon_hours",
                )
                if schema_version
                in {"resolved_run_config_v6", "resolved_run_config_v7"}
                else 24
            ),
            forecast_switch_cost=(
                None
                if schema_version != "resolved_run_config_v7"
                or raw["forecast_switch_cost"] is None
                else _as_float(
                    raw["forecast_switch_cost"],
                    field=f"{field}.forecast_switch_cost",
                )
            ),
        )
    except ContractViolationError as error:
        raise ArtifactIntegrityError(
            f"{field} violates resolved-run contract"
        ) from error


def _study_plan_from_payload(payload: dict[str, object]) -> StudyPlan:
    _as_dict(payload, field="plan.json")
    schema_version = payload.get("schema_version")
    if type(schema_version) is not str or not schema_version:
        raise ArtifactIntegrityError("schema_version must be a non-empty string")
    expected = {
        "schema_version",
        "research_question",
        "dataset_id",
        "dataset_artifact_schema",
        "dataset_artifact_digest",
        "symbols",
        "baseline_config",
        "ppo_seeds",
        "allowed_factors",
        "max_experiments",
        "n_bootstrap",
        "bootstrap_seed",
        "implementation_digest",
        "runtime_environment_digest",
        "candidate_strategy_names",
        "control_strategy_names",
    }
    if schema_version == "controlled_study_plan_v2":
        expected.update(
            {
                "final_evaluation_start",
                "final_evaluation_stop_exclusive",
            }
        )
    elif schema_version == "controlled_study_plan_v3":
        expected.add("research_context")
        if (
            "final_evaluation_start" in payload
            or "final_evaluation_stop_exclusive" in payload
        ):
            expected.update(
                {
                    "final_evaluation_start",
                    "final_evaluation_stop_exclusive",
                }
            )
    elif schema_version == "controlled_study_plan_v4":
        expected.add("protocol")
    elif schema_version == "controlled_study_plan_v5":
        expected.update(
            {
                "protocol",
                "research_context",
                "final_evaluation_start",
                "final_evaluation_stop_exclusive",
            }
        )
    elif schema_version == "controlled_study_plan_v6":
        expected.update(
            {
                "protocol",
                "research_context",
                "final_evaluation_start",
                "final_evaluation_stop_exclusive",
            }
        )
    elif schema_version != "controlled_study_plan_v1":
        raise ArtifactIntegrityError("unsupported StudyPlan schema_version")
    _expect_keys(payload, expected, label="plan.json")

    candidates = _as_string_tuple(
        payload["candidate_strategy_names"], field="candidate_strategy_names"
    )
    controls = _as_string_tuple(
        payload["control_strategy_names"], field="control_strategy_names"
    )
    if candidates != CANDIDATE_STRATEGY_NAMES or controls != CONTROL_STRATEGY_NAMES:
        raise ArtifactIntegrityError("Study strategy roster differs from contract")
    factors: list[ControlledFactor] = []
    for value in _as_list(payload["allowed_factors"], field="allowed_factors"):
        try:
            factors.append(ControlledFactor(_as_string(value, field="allowed_factors")))
        except ValueError as error:
            raise ArtifactIntegrityError(
                "Study contains unsupported controlled factor"
            ) from error

    research_context: StudyResearchContext | None = None
    if schema_version in {
        "controlled_study_plan_v3",
        "controlled_study_plan_v5",
        "controlled_study_plan_v6",
    }:
        try:
            research_context = StudyResearchContext.from_payload(
                _as_dict(payload["research_context"], field="research_context")
            )
        except ContractViolationError as error:
            raise ArtifactIntegrityError(
                "plan.json research_context violates contract"
            ) from error

    protocol: StudyProtocol | None = None
    if schema_version in {
        "controlled_study_plan_v4",
        "controlled_study_plan_v5",
        "controlled_study_plan_v6",
    }:
        try:
            protocol = StudyProtocol(_as_string(payload["protocol"], field="protocol"))
        except ValueError as error:
            raise ArtifactIntegrityError(
                "Study contains unsupported protocol"
            ) from error

    try:
        return StudyPlan(
            research_question=_as_string(
                payload["research_question"], field="research_question"
            ),
            dataset_id=_as_string(payload["dataset_id"], field="dataset_id"),
            dataset_artifact_schema=_as_string(
                payload["dataset_artifact_schema"], field="dataset_artifact_schema"
            ),
            dataset_artifact_digest=_as_string(
                payload["dataset_artifact_digest"], field="dataset_artifact_digest"
            ),
            symbols=_as_string_tuple(payload["symbols"], field="symbols"),
            baseline_config=_resolved_from_payload(
                payload["baseline_config"], field="baseline_config"
            ),
            ppo_seeds=_as_int_tuple(payload["ppo_seeds"], field="ppo_seeds"),
            allowed_factors=tuple(factors),
            max_experiments=_as_int(
                payload["max_experiments"], field="max_experiments"
            ),
            n_bootstrap=_as_int(payload["n_bootstrap"], field="n_bootstrap"),
            bootstrap_seed=_as_int(payload["bootstrap_seed"], field="bootstrap_seed"),
            implementation_digest=_as_string(
                payload["implementation_digest"], field="implementation_digest"
            ),
            runtime_environment_digest=_as_string(
                payload["runtime_environment_digest"],
                field="runtime_environment_digest",
            ),
            final_evaluation_start=(
                _as_string(
                    payload["final_evaluation_start"],
                    field="final_evaluation_start",
                )
                if "final_evaluation_start" in payload
                else None
            ),
            final_evaluation_stop_exclusive=(
                _as_string(
                    payload["final_evaluation_stop_exclusive"],
                    field="final_evaluation_stop_exclusive",
                )
                if "final_evaluation_stop_exclusive" in payload
                else None
            ),
            research_context=research_context,
            protocol=protocol,
            schema_version=schema_version,
        )
    except ContractViolationError as error:
        raise ArtifactIntegrityError("plan.json violates StudyPlan contract") from error


def _candidate_config_payload(
    config: CandidateRunConfig | ResolvedRunConfig,
    *,
    resolved_schema_version: str,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "signal_name": config.signal_name,
        "feature_names": list(config.feature_names),
        "fit_symbol_names": list(config.fit_symbol_names),
        "fit_cutoff": str(np.datetime64(config.fit_cutoff, "ns")),
        "evaluation_start": str(np.datetime64(config.evaluation_start, "ns")),
        "evaluation_stop_exclusive": str(
            np.datetime64(config.evaluation_stop_exclusive, "ns")
        ),
        "rule_entry_threshold": config.rule_entry_threshold,
        "rule_exit_threshold": config.rule_exit_threshold,
        "forecast_entry_threshold": config.forecast_entry_threshold,
        "forecast_exit_threshold": config.forecast_exit_threshold,
        "ppo_total_timesteps": config.ppo_total_timesteps,
        "ppo_seed": config.ppo_seed,
        "gross_budget": config.gross_budget,
        "initial_capital": config.initial_capital,
    }
    if resolved_schema_version in {
        "resolved_run_config_v4",
        "resolved_run_config_v5",
        "resolved_run_config_v6",
        "resolved_run_config_v7",
    }:
        payload["ppo_minimum_hold_bars"] = config.ppo_minimum_hold_bars
        payload["ppo_observation_schema"] = config.ppo_observation_schema
        payload["ppo_settle_terminal_position"] = config.ppo_settle_terminal_position
    if resolved_schema_version in {
        "resolved_run_config_v5",
        "resolved_run_config_v6",
        "resolved_run_config_v7",
    }:
        payload["pretrade_risk_config"] = (
            None
            if config.pretrade_risk_config is None
            else {
                "max_gross": config.pretrade_risk_config.max_gross,
                "max_abs_weight": config.pretrade_risk_config.max_abs_weight,
                "max_turnover": config.pretrade_risk_config.max_turnover,
                "drawdown_start": config.pretrade_risk_config.drawdown_start,
                "drawdown_stop": config.pretrade_risk_config.drawdown_stop,
                "emergency_turnover_override": (
                    config.pretrade_risk_config.emergency_turnover_override
                ),
                "fail_closed_tolerance": (
                    config.pretrade_risk_config.fail_closed_tolerance
                ),
            }
        )
    if resolved_schema_version in {"resolved_run_config_v6", "resolved_run_config_v7"}:
        payload["supervised_forecast_horizon_hours"] = (
            config.supervised_forecast_horizon_hours
        )
    if resolved_schema_version == "resolved_run_config_v7":
        payload["forecast_switch_cost"] = config.forecast_switch_cost
    if (
        config.ppo_training_layout != "sequential"
        or config.ppo_rollout_steps_per_env is not None
    ):
        payload["ppo_training_layout"] = config.ppo_training_layout
        payload["ppo_rollout_steps_per_env"] = config.ppo_rollout_steps_per_env
    return payload


def _candidate_config_from_resolved(config: ResolvedRunConfig) -> CandidateRunConfig:
    try:
        return CandidateRunConfig(
            signal_name=config.signal_name,
            feature_names=config.feature_names,
            fit_symbol_names=config.fit_symbol_names,
            fit_cutoff=np.datetime64(config.fit_cutoff, "ns"),
            evaluation_start=np.datetime64(config.evaluation_start, "ns"),
            evaluation_stop_exclusive=np.datetime64(
                config.evaluation_stop_exclusive, "ns"
            ),
            rule_entry_threshold=config.rule_entry_threshold,
            rule_exit_threshold=config.rule_exit_threshold,
            forecast_entry_threshold=config.forecast_entry_threshold,
            forecast_exit_threshold=config.forecast_exit_threshold,
            ppo_total_timesteps=config.ppo_total_timesteps,
            ppo_seed=config.ppo_seed,
            gross_budget=config.gross_budget,
            initial_capital=config.initial_capital,
            ppo_training_layout=config.ppo_training_layout,
            ppo_rollout_steps_per_env=config.ppo_rollout_steps_per_env,
            ppo_minimum_hold_bars=config.ppo_minimum_hold_bars,
            ppo_observation_schema=(
                config.ppo_observation_schema or "ppo_observation_v2"
            ),
            ppo_settle_terminal_position=config.ppo_settle_terminal_position,
            pretrade_risk_config=config.pretrade_risk_config,
            supervised_forecast_horizon_hours=(
                config.supervised_forecast_horizon_hours
            ),
            forecast_switch_cost=config.forecast_switch_cost,
        )
    except ValueError as error:
        raise ArtifactIntegrityError(
            "resolved configuration cannot reconstruct CandidateRunConfig"
        ) from error


def _definition_from_payload(payload: dict[str, object]) -> ExperimentDefinition:
    _expect_keys(
        payload,
        {
            "schema_version",
            "study_digest",
            "sequence",
            "hypothesis",
            "baseline_evidence_digest",
            "factor",
            "candidate_requested_config_digest",
            "candidate_config",
        },
        label="ExperimentDefinition",
    )
    try:
        definition = ExperimentDefinition(
            study_digest=_as_string(payload["study_digest"], field="study_digest"),
            sequence=_as_int(payload["sequence"], field="sequence"),
            hypothesis=_as_string(payload["hypothesis"], field="hypothesis"),
            baseline_evidence_digest=_as_string(
                payload["baseline_evidence_digest"], field="baseline_evidence_digest"
            ),
            factor=ControlledFactor(_as_string(payload["factor"], field="factor")),
            candidate_requested_config_digest=_as_string(
                payload["candidate_requested_config_digest"],
                field="candidate_requested_config_digest",
            ),
            candidate_config=_resolved_from_payload(
                payload["candidate_config"], field="candidate_config"
            ),
            schema_version=_as_string(
                payload["schema_version"], field="schema_version"
            ),
        )
    except (ContractViolationError, ValueError) as error:
        raise ArtifactIntegrityError(
            "definition.json violates ExperimentDefinition contract"
        ) from error
    if content_digest(
        _candidate_config_payload(
            definition.candidate_config,
            resolved_schema_version=definition.candidate_config.schema_version,
        )
    ) != (definition.candidate_requested_config_digest):
        raise ArtifactIntegrityError(
            "definition requested-config digest does not match resolved configuration"
        )
    return definition


def _verification_from_payload(payload: dict[str, object]) -> ControlledVerification:
    _expect_keys(
        payload,
        {
            "schema_version",
            "study_digest",
            "experiment_digest",
            "baseline_evidence_digest",
            "candidate_evidence_digest",
            "factor",
            "status",
            "changed_paths",
            "violations",
        },
        label="ControlledVerification",
    )
    changed_paths: list[tuple[str, ...]] = []
    for path in _as_list(payload["changed_paths"], field="changed_paths"):
        changed_paths.append(_as_string_tuple(path, field="changed_paths"))
    try:
        return ControlledVerification(
            study_digest=_as_string(payload["study_digest"], field="study_digest"),
            experiment_digest=_as_string(
                payload["experiment_digest"], field="experiment_digest"
            ),
            baseline_evidence_digest=_as_string(
                payload["baseline_evidence_digest"], field="baseline_evidence_digest"
            ),
            candidate_evidence_digest=_as_string(
                payload["candidate_evidence_digest"], field="candidate_evidence_digest"
            ),
            factor=ControlledFactor(_as_string(payload["factor"], field="factor")),
            status=ControlledVerificationStatus(
                _as_string(payload["status"], field="status")
            ),
            changed_paths=tuple(changed_paths),
            violations=_as_string_tuple(payload["violations"], field="violations"),
            schema_version=_as_string(
                payload["schema_version"], field="schema_version"
            ),
        )
    except (ArtifactIntegrityError, ValueError) as error:
        raise ArtifactIntegrityError(
            "verification.json violates ControlledVerification contract"
        ) from error


def _comparison_from_payload(payload: dict[str, object]) -> ExperimentComparison:
    _expect_keys(
        payload,
        {
            "schema_version",
            "study_digest",
            "experiment_digest",
            "baseline_evidence_digest",
            "candidate_evidence_digest",
            "verification_digest",
            "baseline_analysis_digest",
            "candidate_analysis_digest",
            "factor_effect_digest",
            "factor_effect",
        },
        label="ExperimentComparison",
    )
    # The comparison owner already admits exact native digest/schema strings
    # before any caller hooks. Pass them through without text coercion so its
    # existing field-specific ContractViolationError cause is preserved.
    try:
        return ExperimentComparison(
            study_digest=cast(str, payload["study_digest"]),
            experiment_digest=cast(str, payload["experiment_digest"]),
            baseline_evidence_digest=cast(str, payload["baseline_evidence_digest"]),
            candidate_evidence_digest=cast(str, payload["candidate_evidence_digest"]),
            verification_digest=cast(str, payload["verification_digest"]),
            baseline_analysis_digest=cast(str, payload["baseline_analysis_digest"]),
            candidate_analysis_digest=cast(str, payload["candidate_analysis_digest"]),
            factor_effect_digest=cast(str, payload["factor_effect_digest"]),
            factor_effect=_comparison_factor_effect_from_payload(
                payload["factor_effect"]
            ),
            schema_version=cast(str, payload["schema_version"]),
        )
    except (ContractViolationError, RecursionError) as error:
        raise ArtifactIntegrityError(
            "comparison.json violates ExperimentComparison contract"
        ) from error


def _decision_from_payload(payload: dict[str, object]) -> ExperimentDecision:
    _expect_keys(
        payload,
        {
            "schema_version",
            "study_digest",
            "experiment_digest",
            "verification_digest",
            "comparison_digest",
            "decision",
            "rationale",
            "decided_by",
            "decided_at",
        },
        label="ExperimentDecision",
    )
    try:
        return ExperimentDecision(
            study_digest=_as_string(payload["study_digest"], field="study_digest"),
            experiment_digest=_as_string(
                payload["experiment_digest"], field="experiment_digest"
            ),
            verification_digest=_as_string(
                payload["verification_digest"], field="verification_digest"
            ),
            comparison_digest=_as_string(
                payload["comparison_digest"], field="comparison_digest"
            ),
            decision=ExperimentDecisionKind(
                _as_string(payload["decision"], field="decision")
            ),
            rationale=_as_string(payload["rationale"], field="rationale"),
            decided_by=_as_string(payload["decided_by"], field="decided_by"),
            decided_at=_as_datetime(payload["decided_at"], field="decided_at"),
            schema_version=_as_string(
                payload["schema_version"], field="schema_version"
            ),
        )
    except (ContractViolationError, ValueError) as error:
        raise ArtifactIntegrityError(
            "decision.json violates ExperimentDecision contract"
        ) from error


def _failure_from_payload(payload: dict[str, object]) -> ExperimentFailure:
    _expect_keys(
        payload,
        {
            "schema_version",
            "study_digest",
            "experiment_digest",
            "reason",
            "recorded_by",
            "recorded_at",
        },
        label="ExperimentFailure",
    )
    try:
        return ExperimentFailure(
            study_digest=_as_string(payload["study_digest"], field="study_digest"),
            experiment_digest=_as_string(
                payload["experiment_digest"], field="experiment_digest"
            ),
            reason=_as_string(payload["reason"], field="reason"),
            recorded_by=_as_string(payload["recorded_by"], field="recorded_by"),
            recorded_at=_as_datetime(payload["recorded_at"], field="recorded_at"),
            schema_version=_as_string(
                payload["schema_version"], field="schema_version"
            ),
        )
    except ContractViolationError as error:
        raise ArtifactIntegrityError(
            "failure.json violates ExperimentFailure contract"
        ) from error


def _freeze_from_payload(payload: dict[str, object]) -> StudyFreeze:
    _expect_keys(
        payload,
        {
            "schema_version",
            "study_digest",
            "experiment_decision_digests",
            "outcome",
            "selected_evidence_digest",
            "selected_strategy",
            "rationale",
            "frozen_by",
            "frozen_at",
        },
        label="StudyFreeze",
    )
    try:
        return StudyFreeze(
            study_digest=_as_string(payload["study_digest"], field="study_digest"),
            experiment_decision_digests=_as_string_tuple(
                payload["experiment_decision_digests"],
                field="experiment_decision_digests",
            ),
            outcome=StudyOutcome(_as_string(payload["outcome"], field="outcome")),
            selected_evidence_digest=_as_optional_string(
                payload["selected_evidence_digest"], field="selected_evidence_digest"
            ),
            selected_strategy=_as_optional_string(
                payload["selected_strategy"], field="selected_strategy"
            ),
            rationale=_as_string(payload["rationale"], field="rationale"),
            frozen_by=_as_string(payload["frozen_by"], field="frozen_by"),
            frozen_at=_as_datetime(payload["frozen_at"], field="frozen_at"),
            schema_version=_as_string(
                payload["schema_version"], field="schema_version"
            ),
        )
    except (ContractViolationError, ValueError) as error:
        raise ArtifactIntegrityError(
            "freeze.json violates StudyFreeze contract"
        ) from error


def _semantic_without_seed(config: ResolvedRunConfig) -> dict[str, object]:
    payload = config.to_payload()
    payload.pop("ppo_seed")
    return payload


def _semantic_payload_without_seed(
    payload: Mapping[str, object],
) -> dict[str, object]:
    normalized = dict(payload)
    normalized.pop("ppo_seed", None)
    return normalized


def _baseline_context_digest(plan: StudyPlan) -> str:
    return content_digest({"kind": "baseline", "study_digest": plan.digest})


def _analysis_binding(
    *,
    evidence_fingerprint: str,
    analysis: dict[str, object],
) -> dict[str, object]:
    inner_digest = analysis.get("analysis_digest")
    if not isinstance(inner_digest, str):
        raise ArtifactIntegrityError("analysis payload is missing analysis_digest")
    body = dict(analysis)
    body.pop("analysis_digest", None)
    if content_digest(body) != inner_digest:
        raise ArtifactIntegrityError("analysis payload digest mismatch")
    if analysis.get("schema_version") != _WITHIN_ANALYSIS_SCHEMA:
        raise ArtifactIntegrityError("unsupported within-EvidenceSet analysis schema")
    payload: dict[str, object] = {
        "schema_version": _ANALYSIS_BINDING_SCHEMA,
        "evidence_fingerprint": evidence_fingerprint,
        "analysis": analysis,
    }
    return {**payload, "analysis_digest": content_digest(payload)}


def _persisted_analysis_digest(payload: dict[str, object]) -> str:
    """Classify canonical encoding failures while hashing an analysis tree."""
    try:
        return content_digest(payload)
    except RecursionError as error:
        raise ArtifactIntegrityError(
            "analysis binding exceeds canonical JSON recursion limit"
        ) from error
    except ValueError as error:
        raise ArtifactIntegrityError(
            "analysis binding contains invalid canonical JSON"
        ) from error


def _analysis_binding_from_payload(
    payload: dict[str, object],
    *,
    expected_evidence_fingerprint: str,
) -> _AnalysisBinding:
    _expect_keys(
        payload,
        {"schema_version", "evidence_fingerprint", "analysis", "analysis_digest"},
        label="analysis binding",
    )
    schema_version = payload["schema_version"]
    if type(schema_version) is not str or schema_version != _ANALYSIS_BINDING_SCHEMA:
        raise ArtifactIntegrityError("unsupported analysis binding schema")
    fingerprint = _as_string(
        payload["evidence_fingerprint"], field="evidence_fingerprint"
    )
    if fingerprint != expected_evidence_fingerprint:
        raise ArtifactIntegrityError("analysis binding references another EvidenceSet")
    analysis = _as_dict(payload["analysis"], field="analysis")
    analysis_schema = analysis.get("schema_version")
    if type(analysis_schema) is not str or analysis_schema != _WITHIN_ANALYSIS_SCHEMA:
        raise ArtifactIntegrityError("unsupported within-EvidenceSet analysis schema")
    inner_digest = _as_string(analysis.get("analysis_digest"), field="analysis_digest")
    try:
        _require_native_json_tree(analysis, field="analysis")
    except ContractViolationError as error:
        raise ArtifactIntegrityError(str(error)) from error
    inner_body = dict(analysis)
    inner_body.pop("analysis_digest", None)
    if _persisted_analysis_digest(inner_body) != inner_digest:
        raise ArtifactIntegrityError("within-EvidenceSet analysis digest mismatch")
    binding_digest = _as_string(
        payload["analysis_digest"], field="analysis binding digest"
    )
    binding_body = dict(payload)
    binding_body.pop("analysis_digest", None)
    if _persisted_analysis_digest(binding_body) != binding_digest:
        raise ArtifactIntegrityError("analysis binding digest mismatch")
    return _AnalysisBinding(
        evidence_fingerprint=fingerprint,
        analysis=analysis,
        analysis_digest=binding_digest,
    )
