"""Study-owned multi-seed candidate evidence sets."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import numpy as np

from trade_rl._validation import require_sha256
from trade_rl.artifacts.atomic_write import atomic_write_bytes
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.data import (
    MarketDataset,
    PublishedDatasetArtifact,
    load_published_market_dataset_artifact,
)
from trade_rl.evaluation.experiments._json_io import (
    bounded_m2_json_bytes,
    read_m2_json_snapshot,
)
from trade_rl.evaluation.experiments.contracts import ResolvedRunConfig, StudyPlan
from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError
from trade_rl.evaluation.experiments.store import StudyStore
from trade_rl.evaluation.runs import (
    CandidateRunConfig,
    LoadedCandidateRun,
    build_candidate_run_provenance,
    execute_candidate_run,
    load_candidate_run_artifact,
    publish_candidate_run,
    resolve_candidate_run_spec,
    supports_shared_cash_result_schema,
)

_EVIDENCE_SCHEMA = "controlled_evidence_set_v1"
_RUN_CONFIG_SCHEMA_BY_RESULT_SCHEMA = {
    "lean_candidate_result_v1": "resolved_run_config_v1",
    "lean_candidate_result_v2": "resolved_run_config_v2",
    "lean_candidate_result_v3": "resolved_run_config_v3",
    "lean_candidate_result_v4": "resolved_run_config_v4",
    "lean_candidate_result_v5": "resolved_run_config_v5",
    "lean_candidate_result_v6": "resolved_run_config_v5",
    "lean_candidate_result_v7": "resolved_run_config_v5",
    "lean_candidate_result_v8": "resolved_run_config_v6",
    "lean_candidate_result_v9": "resolved_run_config_v6",
    "lean_candidate_result_v10": "resolved_run_config_v7",
}
_RUN_RESULT_SCHEMA_VERSION = {
    "lean_candidate_result_v1": 1,
    "lean_candidate_result_v2": 2,
    "lean_candidate_result_v3": 3,
    "lean_candidate_result_v4": 4,
    "lean_candidate_result_v5": 5,
    "lean_candidate_result_v6": 6,
    "lean_candidate_result_v7": 7,
    "lean_candidate_result_v8": 8,
    "lean_candidate_result_v9": 9,
    "lean_candidate_result_v10": 10,
}
_VERSIONED_RUN_CONFIG_FIELDS = {
    2: {"summary": frozenset({"ppo_observation"})},
    3: {
        "candidate_config": frozenset(
            {
                "ppo_training_layout",
                "ppo_rollout_steps_per_env",
                "ppo_training_timesteps",
            }
        )
    },
    4: {
        "candidate_config": frozenset(
            {
                "ppo_minimum_hold_bars",
                "ppo_observation_schema",
                "ppo_settle_terminal_position",
                "ppo_training_minimum_hold_suppressed_count",
            }
        ),
        "evaluation": frozenset({"ppo_settle_terminal_position"}),
        "strategy_diagnostics": frozenset(
            {"minimum_hold_suppressed_count", "minimum_hold_unlocked_count"}
        ),
    },
    5: {
        "candidate_config": frozenset({"pretrade_risk_config"}),
        "evaluation": frozenset({"pretrade_risk_config"}),
        "strategy": frozenset(
            {
                "final_quantities",
                "active_order_remainders",
                "terminal_order_reasons",
                "terminal_settlement_complete",
                "minimum_hold_audit",
            }
        ),
    },
    6: {"evaluation": frozenset({"expected_periods"})},
    8: {"candidate_config": frozenset({"supervised_forecast_horizon_hours"})},
    10: {"candidate_config": frozenset({"forecast_switch_cost"})},
}


@dataclass(frozen=True, slots=True)
class EvidenceSet:
    """Raw Study-owned multi-seed evidence identity."""

    fingerprint: str
    semantic_config_digest: str
    ppo_seeds: tuple[int, ...]
    run_digests: tuple[tuple[int, str], ...]
    research_context_digest: str
    schema_version: str = _EVIDENCE_SCHEMA

    def __post_init__(self) -> None:
        for field, value in (
            ("fingerprint", self.fingerprint),
            ("semantic_config_digest", self.semantic_config_digest),
            ("research_context_digest", self.research_context_digest),
            ("schema_version", self.schema_version),
        ):
            if type(value) is not str:
                raise ArtifactIntegrityError(f"{field} must be a native string")
        try:
            require_sha256(self.fingerprint, field="fingerprint")
            require_sha256(
                self.semantic_config_digest,
                field="semantic_config_digest",
            )
            require_sha256(
                self.research_context_digest,
                field="research_context_digest",
            )
        except ValueError as error:
            raise ArtifactIntegrityError(str(error)) from error
        if self.schema_version != _EVIDENCE_SCHEMA:
            raise ArtifactIntegrityError("unsupported EvidenceSet schema")
        # Validate before hashing, unpacking or comparing: equality alone
        # conflates booleans/floats with integers and mutable rows can drift.
        if type(self.ppo_seeds) is not tuple or any(
            type(seed) is not int or seed < 0 for seed in self.ppo_seeds
        ):
            raise ArtifactIntegrityError(
                "EvidenceSet seeds must be a native integer tuple"
            )
        if len(self.ppo_seeds) < 2 or len(set(self.ppo_seeds)) != len(self.ppo_seeds):
            raise ArtifactIntegrityError("EvidenceSet seed roster must be unique")
        if type(self.run_digests) is not tuple or any(
            type(row) is not tuple
            or len(row) != 2
            or type(row[0]) is not int
            or row[0] < 0
            or type(row[1]) is not str
            for row in self.run_digests
        ):
            raise ArtifactIntegrityError(
                "EvidenceSet run digest roster must contain immutable integer/string pairs"
            )
        if tuple(seed for seed, _ in self.run_digests) != self.ppo_seeds:
            raise ArtifactIntegrityError(
                "EvidenceSet run digests must follow the seed roster"
            )
        for _, digest in self.run_digests:
            try:
                require_sha256(digest, field="run artifact digest")
            except ValueError as error:
                raise ArtifactIntegrityError(str(error)) from error
        expected = _evidence_fingerprint(
            semantic_config_digest=self.semantic_config_digest,
            ppo_seeds=self.ppo_seeds,
            run_digests=self.run_digests,
            research_context_digest=self.research_context_digest,
        )
        if self.fingerprint != expected:
            raise ArtifactIntegrityError("EvidenceSet fingerprint mismatch")

    def to_payload(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "fingerprint": self.fingerprint,
            "semantic_config_digest": self.semantic_config_digest,
            "ppo_seeds": list(self.ppo_seeds),
            "run_digests": [
                {"ppo_seed": seed, "artifact_digest": digest}
                for seed, digest in self.run_digests
            ],
            "research_context_digest": self.research_context_digest,
        }


@dataclass(frozen=True, slots=True)
class LoadedEvidenceSet:
    """Verified EvidenceSet plus its Study-owned Candidate Runs."""

    evidence: EvidenceSet
    semantic_config: dict[str, object]
    runs: Mapping[int, LoadedCandidateRun]


def _evidence_fingerprint(
    *,
    semantic_config_digest: str,
    ppo_seeds: tuple[int, ...],
    run_digests: tuple[tuple[int, str], ...],
    research_context_digest: str,
) -> str:
    return content_digest(
        {
            "schema_version": _EVIDENCE_SCHEMA,
            "semantic_config_digest": semantic_config_digest,
            "ppo_seeds": list(ppo_seeds),
            "run_digests": [
                {"ppo_seed": seed, "artifact_digest": digest}
                for seed, digest in run_digests
            ],
            "research_context_digest": research_context_digest,
        }
    )


def _without_seed(config: ResolvedRunConfig) -> dict[str, object]:
    payload = config.to_payload()
    payload.pop("ppo_seed")
    return payload


def _check_study_fixed_config(plan: StudyPlan, resolved: ResolvedRunConfig) -> None:
    baseline = plan.baseline_config
    for field in plan.FIXED_RESOLVED_FIELDS:
        actual = getattr(resolved, field)
        expected = getattr(baseline, field)
        if actual != expected:
            raise ArtifactIntegrityError(f"Study-fixed {field} drifted")


def _verify_plan_inputs(
    *,
    dataset_root: str | Path,
    plan: StudyPlan,
    research_context_digest: str,
) -> tuple[PublishedDatasetArtifact, MarketDataset]:
    try:
        require_sha256(
            research_context_digest,
            field="research_context_digest",
        )
    except ValueError as error:
        raise ArtifactIntegrityError(str(error)) from error

    artifact, dataset = load_published_market_dataset_artifact(dataset_root)
    if dataset.dataset_id != plan.dataset_id:
        raise ArtifactIntegrityError("Study dataset identity mismatch")
    if artifact.schema_version != plan.dataset_artifact_schema:
        raise ArtifactIntegrityError("Study dataset artifact schema mismatch")
    if artifact.artifact_digest != plan.dataset_artifact_digest:
        raise ArtifactIntegrityError("Study dataset artifact digest mismatch")
    if tuple(dataset.symbols) != plan.symbols:
        raise ArtifactIntegrityError("Study dataset symbol roster mismatch")

    provenance = build_candidate_run_provenance(
        research_context_digest=research_context_digest,
    )
    if provenance.get("implementation_digest") != plan.implementation_digest:
        raise ArtifactIntegrityError("Study implementation provenance mismatch")
    if provenance.get("runtime_environment_digest") != plan.runtime_environment_digest:
        raise ArtifactIntegrityError("Study runtime provenance mismatch")
    return artifact, dataset


def _run_return_map(
    run: LoadedCandidateRun,
    *,
    expected_symbols: tuple[str, ...],
) -> dict[tuple[str, str], np.ndarray]:
    symbols = run.summary.get("symbols")
    if (
        not isinstance(symbols, Sequence)
        or isinstance(symbols, (str, bytes, bytearray))
        or tuple(symbols) != expected_symbols
    ):
        raise ArtifactIntegrityError("EvidenceSet symbol roster mismatch")
    by_symbol = run.summary.get("by_symbol")
    if (
        not isinstance(by_symbol, Sequence)
        or isinstance(by_symbol, (str, bytes, bytearray))
        or len(by_symbol) != len(expected_symbols)
    ):
        raise ArtifactIntegrityError("EvidenceSet symbol results are incomplete")

    result: dict[tuple[str, str], np.ndarray] = {}
    for expected_symbol, entry in zip(expected_symbols, by_symbol, strict=True):
        if not isinstance(entry, Mapping) or entry.get("symbol") != expected_symbol:
            raise ArtifactIntegrityError("EvidenceSet symbol result ordering mismatch")
        strategies = entry.get("strategies")
        if not isinstance(strategies, Sequence) or isinstance(
            strategies, (str, bytes, bytearray)
        ):
            raise ArtifactIntegrityError("EvidenceSet strategy results are malformed")
        names: set[str] = set()
        for strategy in strategies:
            if not isinstance(strategy, Mapping):
                raise ArtifactIntegrityError("EvidenceSet strategy entry is malformed")
            name = strategy.get("name")
            return_key = strategy.get("return_key")
            if not isinstance(name, str) or not isinstance(return_key, str):
                raise ArtifactIntegrityError(
                    "EvidenceSet strategy evidence is malformed"
                )
            if name in names:
                raise ArtifactIntegrityError(
                    "EvidenceSet strategy roster has duplicates"
                )
            names.add(name)
            values = run.returns.get(return_key)
            if values is None:
                raise ArtifactIntegrityError("EvidenceSet return key is missing")
            result[(expected_symbol, name)] = values
        if names != frozenset(StudyPlan.STRATEGY_NAMES):
            raise ArtifactIntegrityError("EvidenceSet strategy roster mismatch")
    return result


def _run_summary_seed(run: LoadedCandidateRun) -> int:
    candidate_config = run.summary.get("candidate_config")
    if not isinstance(candidate_config, Mapping):
        raise ArtifactIntegrityError("EvidenceSet candidate_config is malformed")
    seed = candidate_config.get("ppo_seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ArtifactIntegrityError("EvidenceSet PPO seed evidence is malformed")
    return seed


def _reject_fields_newer_than_result_schema(
    summary: Mapping[str, object],
    *,
    result_schema: str,
) -> None:
    if "shared_cash_ppo" in summary and not supports_shared_cash_result_schema(
        result_schema
    ):
        raise ArtifactIntegrityError(
            "EvidenceSet shared-cash fields exceed the declared result schema"
        )
    version = _RUN_RESULT_SCHEMA_VERSION[result_schema]
    mappings: dict[str, list[Mapping[str, object]]] = {"summary": [summary]}
    for location in ("candidate_config", "evaluation"):
        value = summary.get(location)
        if isinstance(value, Mapping):
            mappings[location] = [value]
    by_symbol = summary.get("by_symbol")
    if isinstance(by_symbol, Sequence) and not isinstance(
        by_symbol, (str, bytes, bytearray)
    ):
        for symbol in by_symbol:
            if not isinstance(symbol, Mapping):
                continue
            strategies = symbol.get("strategies")
            if not isinstance(strategies, Sequence) or isinstance(
                strategies, (str, bytes, bytearray)
            ):
                continue
            for strategy in strategies:
                if not isinstance(strategy, Mapping):
                    continue
                mappings.setdefault("strategy", []).append(strategy)
                diagnostics = strategy.get("diagnostics")
                if isinstance(diagnostics, Mapping):
                    mappings.setdefault("strategy_diagnostics", []).append(diagnostics)

    for introduced_version, groups in _VERSIONED_RUN_CONFIG_FIELDS.items():
        if version >= introduced_version:
            continue
        for location, fields in groups.items():
            if any(
                fields.intersection(container)
                for container in mappings.get(location, ())
            ):
                raise ArtifactIntegrityError(
                    "EvidenceSet Run fields exceed the declared result schema"
                )


def _config_identity_matches(
    actual: Mapping[str, object],
    expected: Mapping[str, object],
) -> bool:
    try:
        return canonical_json_bytes(actual) == canonical_json_bytes(expected)
    except (TypeError, ValueError) as error:
        raise ArtifactIntegrityError(
            "EvidenceSet config identity is not canonical JSON"
        ) from error


def _run_semantic_config(
    run: LoadedCandidateRun,
    *,
    schema_version: str | None = None,
) -> dict[str, object]:
    """Project the persisted Run configuration into the Study config schema."""

    summary = run.summary
    candidate_config = summary.get("candidate_config")
    evaluation = summary.get("evaluation")
    if not isinstance(candidate_config, Mapping) or not isinstance(evaluation, Mapping):
        raise ArtifactIntegrityError("EvidenceSet Run config is malformed")
    result_schema = summary.get("schema_version")
    config_schema = _RUN_CONFIG_SCHEMA_BY_RESULT_SCHEMA.get(cast(str, result_schema))
    if config_schema is None:
        raise ArtifactIntegrityError("EvidenceSet Run config schema is unsupported")
    if schema_version is not None and schema_version != config_schema:
        compatible = False
        horizon = candidate_config.get("supervised_forecast_horizon_hours")
        switch_cost = candidate_config.get("forecast_switch_cost")
        if (
            result_schema in {"lean_candidate_result_v8", "lean_candidate_result_v9"}
            and schema_version == "resolved_run_config_v5"
            and config_schema == "resolved_run_config_v6"
            and isinstance(horizon, int)
            and not isinstance(horizon, bool)
            and horizon == 24
        ):
            compatible = True
        if (
            result_schema == "lean_candidate_result_v10"
            and config_schema == "resolved_run_config_v7"
            and switch_cost is None
            and schema_version in {"resolved_run_config_v5", "resolved_run_config_v6"}
        ):
            compatible = schema_version == "resolved_run_config_v6" or (
                isinstance(horizon, int)
                and not isinstance(horizon, bool)
                and horizon == 24
            )
        if not compatible:
            raise ArtifactIntegrityError(
                "EvidenceSet Run config schema differs from the frozen Study"
            )
        config_schema = schema_version
    _reject_fields_newer_than_result_schema(
        summary,
        result_schema=cast(str, result_schema),
    )

    resolved: dict[str, object] = {"schema_version": config_schema}
    candidate_fields = (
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
    )
    for name in candidate_fields:
        if name not in candidate_config:
            raise ArtifactIntegrityError(f"EvidenceSet Run config is missing {name}")
        value = candidate_config[name]
        resolved[name] = list(value) if isinstance(value, (list, tuple)) else value

    evaluation_fields = {
        "evaluation_start": "start",
        "evaluation_stop_exclusive": "stop_exclusive",
        "gross_budget": "gross_budget",
        "initial_capital": "initial_capital",
        "execution_overlay": "execution_overlay",
    }
    for name, source_name in evaluation_fields.items():
        if source_name not in evaluation:
            raise ArtifactIntegrityError(
                f"EvidenceSet Run evaluation config is missing {source_name}"
            )
        resolved[name] = evaluation[source_name]

    if config_schema != "resolved_run_config_v1":
        observation = summary.get("ppo_observation")
        if not isinstance(observation, Mapping):
            raise ArtifactIntegrityError(
                "EvidenceSet Run observation config is malformed"
            )
        for name, source_name in (
            ("ppo_observation_schema", "schema_version"),
            ("ppo_global_feature_names", "global_feature_names"),
        ):
            if source_name not in observation:
                raise ArtifactIntegrityError(
                    f"EvidenceSet Run observation config is missing {source_name}"
                )
            value = observation[source_name]
            resolved[name] = list(value) if isinstance(value, (list, tuple)) else value

    if config_schema in {
        "resolved_run_config_v3",
        "resolved_run_config_v4",
        "resolved_run_config_v5",
        "resolved_run_config_v6",
        "resolved_run_config_v7",
    }:
        for name in ("ppo_training_layout", "ppo_rollout_steps_per_env"):
            if name not in candidate_config:
                raise ArtifactIntegrityError(
                    f"EvidenceSet Run config is missing {name}"
                )
            resolved[name] = candidate_config[name]

    if config_schema in {
        "resolved_run_config_v4",
        "resolved_run_config_v5",
        "resolved_run_config_v6",
        "resolved_run_config_v7",
    }:
        for name in ("ppo_minimum_hold_bars", "ppo_settle_terminal_position"):
            if name not in candidate_config:
                raise ArtifactIntegrityError(
                    f"EvidenceSet Run config is missing {name}"
                )
            resolved[name] = candidate_config[name]

    if config_schema in {
        "resolved_run_config_v5",
        "resolved_run_config_v6",
        "resolved_run_config_v7",
    }:
        if "pretrade_risk_config" not in candidate_config:
            raise ArtifactIntegrityError(
                "EvidenceSet Run config is missing pretrade_risk_config"
            )
        resolved["pretrade_risk_config"] = candidate_config["pretrade_risk_config"]
    if config_schema in {"resolved_run_config_v6", "resolved_run_config_v7"}:
        horizon = candidate_config.get("supervised_forecast_horizon_hours")
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
            raise ArtifactIntegrityError(
                "EvidenceSet Run supervised forecast horizon is malformed"
            )
        resolved["supervised_forecast_horizon_hours"] = horizon
    if config_schema == "resolved_run_config_v7":
        if "forecast_switch_cost" not in candidate_config:
            raise ArtifactIntegrityError(
                "EvidenceSet Run config is missing forecast_switch_cost"
            )
        switch_cost = candidate_config["forecast_switch_cost"]
        if switch_cost is not None and (
            isinstance(switch_cost, bool)
            or not isinstance(switch_cost, (int, float))
            or not np.isfinite(float(switch_cost))
            or float(switch_cost) < 0.0
        ):
            raise ArtifactIntegrityError(
                "EvidenceSet Run forecast switch cost is malformed"
            )
        resolved["forecast_switch_cost"] = switch_cost
    return resolved


def _run_dataset_identity(run: LoadedCandidateRun) -> tuple[str, str, str]:
    dataset_id = run.summary.get("dataset_id")
    dataset_artifact = run.summary.get("dataset_artifact")
    if not isinstance(dataset_id, str) or not isinstance(dataset_artifact, Mapping):
        raise ArtifactIntegrityError("EvidenceSet Run dataset identity is malformed")
    schema = dataset_artifact.get("schema_version")
    digest = dataset_artifact.get("artifact_digest")
    if not isinstance(schema, str) or not isinstance(digest, str):
        raise ArtifactIntegrityError("EvidenceSet Run dataset identity is malformed")
    return dataset_id, schema, digest


def _verify_run_binding(
    run: LoadedCandidateRun,
    *,
    semantic_config: Mapping[str, object],
    expected_plan: StudyPlan | None = None,
) -> tuple[str, str, str]:
    if not _config_identity_matches(
        _run_semantic_config(
            run,
            schema_version=(
                None
                if expected_plan is None
                else expected_plan.baseline_config.schema_version
            ),
        ),
        semantic_config,
    ):
        raise ArtifactIntegrityError("EvidenceSet Run resolved config mismatch")
    dataset_identity = _run_dataset_identity(run)
    if expected_plan is not None and dataset_identity != (
        expected_plan.dataset_id,
        expected_plan.dataset_artifact_schema,
        expected_plan.dataset_artifact_digest,
    ):
        raise ArtifactIntegrityError("EvidenceSet Run dataset identity mismatch")
    if expected_plan is not None:
        if (
            run.provenance.get("implementation_digest")
            != expected_plan.implementation_digest
        ):
            raise ArtifactIntegrityError(
                "EvidenceSet Run implementation provenance mismatch"
            )
        if (
            run.provenance.get("runtime_environment_digest")
            != expected_plan.runtime_environment_digest
        ):
            raise ArtifactIntegrityError("EvidenceSet Run runtime provenance mismatch")
    return dataset_identity


def _verify_seed_invariance(
    runs: Mapping[int, LoadedCandidateRun],
    *,
    seeds: tuple[int, ...],
    symbols: tuple[str, ...],
    research_context_digest: str,
) -> None:
    first_seed = seeds[0]
    first_run = runs[first_seed]
    first_map = _run_return_map(first_run, expected_symbols=symbols)
    for seed in seeds:
        run = runs[seed]
        if run.provenance.get("implementation_digest") != first_run.provenance.get(
            "implementation_digest"
        ):
            raise ArtifactIntegrityError(
                "EvidenceSet implementation provenance drifted across seeds"
            )
        if run.provenance.get("runtime_environment_digest") != first_run.provenance.get(
            "runtime_environment_digest"
        ):
            raise ArtifactIntegrityError(
                "EvidenceSet runtime provenance drifted across seeds"
            )
        if run.provenance.get("research_context_digest") != research_context_digest:
            raise ArtifactIntegrityError("EvidenceSet research context mismatch")
        if _run_summary_seed(run) != seed:
            raise ArtifactIntegrityError("EvidenceSet PPO seed evidence mismatch")
        current_map = _run_return_map(run, expected_symbols=symbols)
        if seed == first_seed:
            continue
        for symbol in symbols:
            for strategy in StudyPlan.PPO_SEED_INVARIANT_STRATEGY_NAMES:
                if not np.array_equal(
                    first_map[(symbol, strategy)],
                    current_map[(symbol, strategy)],
                ):
                    raise ArtifactIntegrityError(
                        f"deterministic strategy {strategy} drifted across PPO seeds"
                    )


def execute_evidence_set(
    *,
    store: StudyStore,
    target: str | Path,
    dataset_root: str | Path,
    plan: StudyPlan,
    config: CandidateRunConfig,
    research_context_digest: str,
) -> EvidenceSet:
    """Generate, verify, and atomically publish one Study-owned EvidenceSet."""

    artifact, dataset = _verify_plan_inputs(
        dataset_root=dataset_root,
        plan=plan,
        research_context_digest=research_context_digest,
    )
    completed: EvidenceSet | None = None

    def builder(staging: Path) -> None:
        nonlocal completed
        loaded_runs: dict[int, LoadedCandidateRun] = {}
        run_digests: list[tuple[int, str]] = []
        normalized_contract: ResolvedRunConfig | None = None
        seedless_contract: dict[str, object] | None = None

        for seed in plan.ppo_seeds:
            seed_config = replace(config, ppo_seed=seed)
            spec = resolve_candidate_run_spec(
                dataset,
                dataset_artifact_schema=artifact.schema_version,
                dataset_artifact_digest=artifact.artifact_digest,
                config=seed_config,
                execution_overlay=plan.baseline_config.execution_overlay,
            )
            resolved = ResolvedRunConfig.from_candidate_spec(
                spec,
                schema_version=plan.baseline_config.schema_version,
            )
            _check_study_fixed_config(plan, resolved)
            if normalized_contract is None:
                normalized_contract = resolved
                seedless_contract = _without_seed(resolved)
            elif seedless_contract is None or not _config_identity_matches(
                _without_seed(resolved), seedless_contract
            ):
                raise ArtifactIntegrityError(
                    "EvidenceSet resolved config changed beyond ppo_seed"
                )

            before = build_candidate_run_provenance(
                research_context_digest=research_context_digest,
            )
            if before.get("implementation_digest") != plan.implementation_digest:
                raise ArtifactIntegrityError(
                    "Study implementation provenance changed during EvidenceSet"
                )
            if (
                before.get("runtime_environment_digest")
                != plan.runtime_environment_digest
            ):
                raise ArtifactIntegrityError(
                    "Study runtime provenance changed during EvidenceSet"
                )
            result = execute_candidate_run(dataset, spec)
            after = build_candidate_run_provenance(
                research_context_digest=research_context_digest,
            )
            if (
                before.get("implementation_digest"),
                before.get("runtime_environment_digest"),
            ) != (
                after.get("implementation_digest"),
                after.get("runtime_environment_digest"),
            ):
                raise ArtifactIntegrityError("Run provenance changed during execution")

            run_root = staging / "runs" / f"seed-{seed}"
            publish_candidate_run(run_root, result, after)
            loaded = load_candidate_run_artifact(run_root)
            _verify_run_binding(
                loaded,
                semantic_config=_without_seed(resolved),
                expected_plan=plan,
            )
            loaded_runs[seed] = loaded
            run_digests.append((seed, loaded.artifact_digest))

        if normalized_contract is None or seedless_contract is None:
            raise ArtifactIntegrityError("EvidenceSet contains no seed Runs")
        _verify_seed_invariance(
            loaded_runs,
            seeds=plan.ppo_seeds,
            symbols=plan.symbols,
            research_context_digest=research_context_digest,
        )
        run_digest_tuple = tuple(run_digests)
        semantic_config_digest = content_digest(seedless_contract)
        fingerprint = _evidence_fingerprint(
            semantic_config_digest=semantic_config_digest,
            ppo_seeds=plan.ppo_seeds,
            run_digests=run_digest_tuple,
            research_context_digest=research_context_digest,
        )
        evidence = EvidenceSet(
            fingerprint=fingerprint,
            semantic_config_digest=semantic_config_digest,
            ppo_seeds=plan.ppo_seeds,
            run_digests=run_digest_tuple,
            research_context_digest=research_context_digest,
        )
        manifest = evidence.to_payload()
        manifest["semantic_config"] = seedless_contract
        atomic_write_bytes(
            staging / "manifest.json",
            bounded_m2_json_bytes(
                canonical_json_bytes(manifest), field="EvidenceSet manifest"
            ),
        )
        completed = evidence

    with store.mutation_lock():
        store.publish_directory_once(target, builder)
    if completed is None:
        raise ArtifactIntegrityError("EvidenceSet publication did not complete")
    return completed


def _read_manifest(root: Path) -> dict[str, object]:
    manifest_path = root / "manifest.json"
    try:
        is_symlink = manifest_path.is_symlink()
    except OSError as error:
        raise ArtifactIntegrityError(
            "EvidenceSet manifest could not be inspected"
        ) from error
    if is_symlink:
        raise ArtifactIntegrityError("EvidenceSet manifest must not be a symlink")
    try:
        payload = read_m2_json_snapshot(manifest_path, field="EvidenceSet manifest")
    except ValueError as error:
        raise ArtifactIntegrityError(str(error)) from error
    try:
        raw = strict_json_loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise ArtifactIntegrityError("EvidenceSet manifest is malformed") from error
    except ValueError as error:
        raise ArtifactIntegrityError(f"EvidenceSet manifest JSON: {error}") from error
    if not isinstance(raw, dict) or any(not isinstance(key, str) for key in raw):
        raise ArtifactIntegrityError("EvidenceSet manifest must be a JSON object")
    return cast(dict[str, object], raw)


def _parse_evidence(
    manifest: dict[str, object],
) -> tuple[EvidenceSet, dict[str, object]]:
    # All supported writers emit this exact v1 field roster. Unknown members
    # would otherwise be dropped before the semantic fingerprint is checked.
    if set(manifest) != {
        "schema_version",
        "fingerprint",
        "semantic_config_digest",
        "ppo_seeds",
        "run_digests",
        "research_context_digest",
        "semantic_config",
    }:
        raise ArtifactIntegrityError("EvidenceSet manifest has missing or extra fields")
    semantic_config = manifest.get("semantic_config")
    seeds_raw = manifest.get("ppo_seeds")
    run_digests_raw = manifest.get("run_digests")
    if not isinstance(semantic_config, dict) or any(
        not isinstance(key, str) for key in semantic_config
    ):
        raise ArtifactIntegrityError("EvidenceSet semantic_config is malformed")
    if "ppo_seed" in semantic_config:
        raise ArtifactIntegrityError(
            "EvidenceSet semantic config must not contain ppo_seed"
        )
    if not isinstance(seeds_raw, list) or any(
        isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds_raw
    ):
        raise ArtifactIntegrityError("EvidenceSet seed roster is malformed")
    if not isinstance(run_digests_raw, list):
        raise ArtifactIntegrityError("EvidenceSet run digests are malformed")

    run_digests: list[tuple[int, str]] = []
    for entry in run_digests_raw:
        if not isinstance(entry, dict) or set(entry) != {
            "ppo_seed",
            "artifact_digest",
        }:
            raise ArtifactIntegrityError(
                "EvidenceSet run digest entry has missing or extra fields"
            )
        seed = entry.get("ppo_seed")
        digest = entry.get("artifact_digest")
        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or not isinstance(digest, str)
        ):
            raise ArtifactIntegrityError("EvidenceSet run digest entry is malformed")
        run_digests.append((seed, digest))

    fingerprint = manifest.get("fingerprint")
    semantic_digest = manifest.get("semantic_config_digest")
    context = manifest.get("research_context_digest")
    schema = manifest.get("schema_version")
    if not all(
        isinstance(value, str)
        for value in (fingerprint, semantic_digest, context, schema)
    ):
        raise ArtifactIntegrityError("EvidenceSet identity fields are malformed")
    try:
        observed_digest = content_digest(semantic_config)
    except RecursionError as error:
        raise ArtifactIntegrityError(
            "EvidenceSet semantic config exceeds canonical JSON recursion limit"
        ) from error
    if observed_digest != semantic_digest:
        raise ArtifactIntegrityError("EvidenceSet semantic config digest mismatch")

    evidence = EvidenceSet(
        fingerprint=cast(str, fingerprint),
        semantic_config_digest=cast(str, semantic_digest),
        ppo_seeds=tuple(cast(list[int], seeds_raw)),
        run_digests=tuple(run_digests),
        research_context_digest=cast(str, context),
        schema_version=cast(str, schema),
    )
    return evidence, cast(dict[str, object], semantic_config)


def _evidence_directory_names(path: Path, *, label: str) -> set[str]:
    """Preserve the integrity error boundary around filesystem inspection."""
    try:
        if path.is_symlink() or not path.is_dir():
            raise ArtifactIntegrityError(f"{label} must be a regular directory")
        return {entry.name for entry in path.iterdir()}
    except OSError as error:
        raise ArtifactIntegrityError(f"{label} could not be inspected") from error


def load_evidence_set(
    root: str | Path,
    *,
    expected_plan: StudyPlan | None = None,
) -> LoadedEvidenceSet:
    """Load and re-verify one complete Study-owned EvidenceSet."""

    evidence_root = Path(root)
    names = _evidence_directory_names(evidence_root, label="EvidenceSet root")
    if names != {"manifest.json", "runs"}:
        raise ArtifactIntegrityError(
            "EvidenceSet root must contain exactly manifest.json and runs"
        )

    manifest = _read_manifest(evidence_root)
    evidence, semantic_config = _parse_evidence(manifest)
    if expected_plan is not None and evidence.ppo_seeds != expected_plan.ppo_seeds:
        raise ArtifactIntegrityError(
            "EvidenceSet seed roster differs from frozen Study plan"
        )
    runs_root = evidence_root / "runs"
    expected_dirs = {f"seed-{seed}" for seed in evidence.ppo_seeds}
    actual_dirs = _evidence_directory_names(runs_root, label="EvidenceSet runs")
    if actual_dirs != expected_dirs:
        raise ArtifactIntegrityError("EvidenceSet seed Run roster mismatch")

    expected_digests = dict(evidence.run_digests)
    runs: dict[int, LoadedCandidateRun] = {}
    dataset_identity: tuple[str, str, str] | None = None
    for seed in evidence.ppo_seeds:
        run_root = runs_root / f"seed-{seed}"
        try:
            loaded = load_candidate_run_artifact(run_root)
        except OSError as error:
            raise ArtifactIntegrityError(
                f"EvidenceSet seed-{seed} Run could not be read"
            ) from error
        except ValueError as error:
            raise ArtifactIntegrityError(str(error)) from error
        if loaded.artifact_digest != expected_digests[seed]:
            raise ArtifactIntegrityError("EvidenceSet Run artifact digest mismatch")
        if (
            loaded.provenance.get("research_context_digest")
            != evidence.research_context_digest
        ):
            raise ArtifactIntegrityError("EvidenceSet Run research context mismatch")
        if _run_summary_seed(loaded) != seed:
            raise ArtifactIntegrityError("EvidenceSet Run seed mismatch")
        current_dataset_identity = _verify_run_binding(
            loaded,
            semantic_config=semantic_config,
            expected_plan=expected_plan,
        )
        if dataset_identity is None:
            dataset_identity = current_dataset_identity
        elif current_dataset_identity != dataset_identity:
            raise ArtifactIntegrityError("EvidenceSet Run dataset identity mismatch")
        runs[seed] = loaded

    _verify_seed_invariance(
        runs,
        seeds=evidence.ppo_seeds,
        symbols=(
            expected_plan.symbols
            if expected_plan is not None
            else tuple(
                cast(
                    Sequence[str],
                    runs[evidence.ppo_seeds[0]].summary.get("symbols"),
                )
            )
        ),
        research_context_digest=evidence.research_context_digest,
    )
    return LoadedEvidenceSet(
        evidence=evidence,
        semantic_config=semantic_config,
        runs=runs,
    )


__all__ = [
    "EvidenceSet",
    "LoadedEvidenceSet",
    "execute_evidence_set",
    "load_evidence_set",
]
