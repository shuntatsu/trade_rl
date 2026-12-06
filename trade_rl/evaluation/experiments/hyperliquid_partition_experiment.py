"""Append-only adaptive hyperliquid_partition Experiment and development-only freeze.

The existing seed Study owns all economic simulation and evidence replay.
This parent registry owns controlled-factor admission, the bounded sequential
incumbent chain, and its terminal decision. External pins are required for
each mutation; it does not run training or authorize final/economic work.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.artifacts.verified_file import read_regular_file_snapshot
from trade_rl.evaluation.experiments._json_io import read_m2_json_snapshot
from trade_rl.evaluation.experiments.contracts.decision import ExperimentDecisionKind
from trade_rl.evaluation.experiments.contracts.experiment import ControlledFactor
from trade_rl.evaluation.experiments.errors import (
    ExperimentBudgetExceededError,
    StudyFrozenError,
)
from trade_rl.evaluation.experiments.hyperliquid_partition_experiment_contract import (
    MAX_EXPERIMENTS,
    HyperliquidPartitionCohortInputs,
    HyperliquidPartitionResearchPlan,
    RegisteredHyperliquidPartitionExperiment,
    _pin,
    _text,
    compare_hyperliquid_partition_cohorts,
    controlled_configuration_digest,
    validate_hyperliquid_partition_factor,
)
from trade_rl.evaluation.experiments.hyperliquid_partition_study import (
    HyperliquidPartitionStudyPlan,
    _locked,
    _overlap,
    _paths,
    _plan_record,
    _preflight,
    _started_record,
    verify_hyperliquid_partition_study,
)
from trade_rl.evaluation.experiments.hyperliquid_partition_study import (
    _absolute as _absolute_path,
)
from trade_rl.evaluation.experiments.store import StudyStore, _pinned_publication_parent

_LOCK = ".mutation.lock"
_MAX_METADATA = 4 * 1024 * 1024
_DECISION_SCHEMA = "hyperliquid_local_partition_controlled_experiment_decision_v1"
_FAILURE_SCHEMA = "hyperliquid_local_partition_controlled_experiment_failure_v1"

__all__ = [
    "HyperliquidPartitionCohortInputs",
    "HyperliquidPartitionResearchPlan",
    "RegisteredHyperliquidPartitionExperiment",
    "compare_hyperliquid_partition_cohorts",
    "validate_hyperliquid_partition_factor",
    "create_hyperliquid_partition_research",
    "register_hyperliquid_partition_experiment",
    "decide_hyperliquid_partition_experiment",
    "record_hyperliquid_partition_experiment_failure",
    "freeze_hyperliquid_partition_research",
    "verify_hyperliquid_partition_research_freeze",
]


def _require_plan(plan: HyperliquidPartitionResearchPlan, expected_digest: str) -> None:
    if type(plan) is not HyperliquidPartitionResearchPlan or plan.digest != _pin(
        expected_digest, "research plan"
    ):
        raise ValueError("hyperliquid_partition research plan digest mismatch")


def _require_separate_roots(
    root: Path,
    cohorts: tuple[
        tuple[HyperliquidPartitionStudyPlan, HyperliquidPartitionCohortInputs], ...
    ],
) -> None:
    """Prevent the registry lock from aliasing child Study roots or inputs."""
    root = _absolute_path(root)
    studies = [root]
    assets: list[Path] = []
    for plan, inputs in cohorts:
        if type(inputs) is not HyperliquidPartitionCohortInputs or len(
            inputs.bundle_roots
        ) != len(plan.seed_bundles):
            raise ValueError("hyperliquid_partition cohort bundle path roster differs")
        child, _ = _paths(inputs.study_root, plan, inputs.bundle_roots)
        if any(_overlap(child, prior) for prior in studies):
            raise ValueError("hyperliquid_partition Study roots must be disjoint")
        studies.append(child)
        assets.extend(
            _absolute_path(p)
            for p in (
                *inputs.bundle_roots,
                plan.comparison.training.dataset_artifact_root,
                plan.comparison.evaluation.dataset_artifact_root,
            )
        )
    if any(_overlap(study, asset) for study in studies for asset in assets):
        raise ValueError(
            "hyperliquid_partition Study roots must not contain or alias source inputs"
        )
    locks = [p / _LOCK for p in studies if (p / _LOCK).exists()]
    identities = [(p.stat().st_dev, p.stat().st_ino) for p in locks]
    if len(set(identities)) != len(identities):
        raise ValueError("hyperliquid_partition Study lock identities must be disjoint")


def _read(path: Path) -> bytes:
    return read_regular_file_snapshot(
        path, field="hyperliquid_partition research metadata", max_bytes=_MAX_METADATA
    )


def _exact(path: Path, expected: object, *, field: str) -> str:
    raw = _read(path)
    if raw != canonical_json_bytes(expected):
        raise ValueError(
            f"hyperliquid_partition research {field} differs from pinned or replayed content"
        )
    return sha256(raw).hexdigest()


def _member_names(root: Path, *, limit: int) -> set[str]:
    # Bound the inventory before allocating an arbitrary directory roster.
    names: set[str] = set()
    with os.scandir(root) as entries:
        for entry in entries:
            names.add(entry.name)
            if len(names) > limit:
                raise ValueError(
                    "hyperliquid_partition research member roster exceeds bound"
                )
    return names


def _lock_identity(root: Path) -> tuple[int, int]:
    stat = (root / _LOCK).stat(follow_symlinks=False)
    return stat.st_dev, stat.st_ino


def _assert_snapshot(store: StudyStore, state: _State) -> None:
    if (
        _member_names(store.root, limit=2 * MAX_EXPERIMENTS + 3)
        != {*state.snapshot, _LOCK}
        or _lock_identity(store.root) != state.lock_identity
        or any(
            sha256(_read(store.root / name)).hexdigest() != digest
            for name, digest in state.snapshot.items()
        )
    ):
        raise ValueError(
            "hyperliquid_partition research metadata drift during evidence verification"
        )


def _decode(raw: bytes) -> dict[str, Any]:
    try:
        value = strict_json_loads(raw.decode("utf-8"))
        if type(value) is not dict or canonical_json_bytes(value) != raw:
            raise ValueError("noncanonical metadata")
    except (ValueError, TypeError, UnicodeError, RecursionError) as error:
        raise ValueError("invalid hyperliquid_partition research metadata") from error
    return value


def _publish(store: StudyStore, name: str, payload: object) -> None:
    if len(canonical_json_bytes(payload)) > _MAX_METADATA:
        raise ValueError("hyperliquid_partition research metadata exceeds byte bound")
    store.publish_json_once(name, payload)


def _definition_name(sequence: int) -> str:
    return f"definition-{sequence:04d}.json"


def _outcome_name(sequence: int) -> str:
    return f"outcome-{sequence:04d}.json"


def _history(
    plan: HyperliquidPartitionResearchPlan, entries: list[tuple[str, str | None]]
) -> str:
    return content_digest(
        {
            "schema": "hyperliquid_local_partition_controlled_research_history_v1",
            "study_digest": plan.digest,
            "entries": [
                {"definition_digest": d, "outcome_digest": o} for d, o in entries
            ],
        }
    )


def _verify_cohort(
    plan: HyperliquidPartitionStudyPlan,
    inputs: HyperliquidPartitionCohortInputs,
    expected_summary_digest: str,
) -> dict[str, Any]:
    return verify_hyperliquid_partition_study(
        inputs.study_root,
        plan,
        bundle_roots=inputs.bundle_roots,
        expected_plan_digest=plan.digest,
        expected_summary_digest=expected_summary_digest,
    ).summary


@contextmanager
def _prepared_candidate(
    candidate: HyperliquidPartitionStudyPlan,
    inputs: HyperliquidPartitionCohortInputs,
) -> Iterator[None]:
    """Keep the child prepared-only while publishing the parent's definition."""
    with _locked(inputs.study_root, write=False) as child:
        if _member_names(child.root, limit=5) != {"plan.json", _LOCK}:
            raise ValueError(
                "candidate must be prepared and not started before registration"
            )
        _exact(
            child.root / "plan.json", _plan_record(candidate), field="candidate plan"
        )
        lock = _lock_identity(child.root)
        _preflight(candidate, inputs.bundle_roots)
        if (
            _member_names(child.root, limit=5) != {"plan.json", _LOCK}
            or _lock_identity(child.root) != lock
        ):
            raise ValueError("candidate prepared metadata changed during admission")
        _exact(
            child.root / "plan.json", _plan_record(candidate), field="candidate plan"
        )
        yield


def _failure_snapshot(
    trial: RegisteredHyperliquidPartitionExperiment,
) -> dict[str, object]:
    """Bind a stopped child and the exact committed prefix without scoring it."""
    with _locked(trial.inputs.study_root, write=False) as child:
        names = _member_names(child.root, limit=5)
        required = {"plan.json", _LOCK, "started.json"}
        if not required <= names or not names <= required | {"failed.json", "seeds"}:
            raise ValueError(
                "candidate failure requires a started, incomplete child without summary"
            )
        _exact(
            child.root / "plan.json",
            _plan_record(trial.candidate),
            field="failed candidate plan",
        )
        _exact(
            child.root / "started.json",
            _started_record(trial.candidate),
            field="failed candidate start",
        )
        failure_digest = None
        if "failed.json" in names:
            raw = _read(child.root / "failed.json")
            payload = _decode(raw)
            if (
                set(payload) != {"schema", "plan_digest", "error_type"}
                or payload["schema"] != "hyperliquid_local_partition_study_failure_v1"
                or payload["plan_digest"] != trial.candidate.digest
                or type(payload["error_type"]) is not str
                or not payload["error_type"]
            ):
                raise ValueError("candidate failure record differs")
            failure_digest = sha256(raw).hexdigest()
        prefix: list[dict[str, object]] = []
        if "seeds" in names:
            seeds = child.root / "seeds"
            if seeds.is_symlink() or seeds.is_junction() or not seeds.is_dir():
                raise ValueError("failed candidate seed directory differs")
            members = _member_names(seeds, limit=len(trial.candidate.seed_bundles))
            roster = [
                (b.seed, f"{b.seed:010d}.json") for b in trial.candidate.seed_bundles
            ]
            if members != {name for _, name in roster[: len(members)]}:
                raise ValueError("failed candidate seed prefix differs")
            for seed, name in roster[: len(members)]:
                # Partial results are not verified successful outcomes.
                raw = read_m2_json_snapshot(seeds / name, field="failed seed prefix")
                prefix.append({"seed": seed, "sha256": sha256(raw).hexdigest()})
        return {
            "started_digest": content_digest(_started_record(trial.candidate)),
            "failure_digest": failure_digest,
            "committed_seed_prefix": prefix,
        }


@dataclass(slots=True)
class _State:
    entries: list[tuple[str, str | None]]
    incumbent: HyperliquidPartitionStudyPlan
    incumbent_summary: dict[str, Any]
    incumbent_summary_digest: str
    selected_sequence: int | None
    pending: RegisteredHyperliquidPartitionExperiment | None
    incomplete: bool
    controls: set[str]
    bundles: set[str]
    snapshot: dict[str, str]
    lock_identity: tuple[int, int]


def _check_trial(
    plan: HyperliquidPartitionResearchPlan,
    state: _State,
    trial: RegisteredHyperliquidPartitionExperiment,
) -> None:
    if (
        trial.study_digest != plan.digest
        or trial.sequence != len(state.entries) + 1
        or trial.parent_history_digest != _history(plan, state.entries)
        or trial.incumbent_plan_digest != state.incumbent.digest
        or trial.incumbent_summary_digest != state.incumbent_summary_digest
        or trial.factor not in plan.allowed_factors
    ):
        raise ValueError(
            "hyperliquid_partition experiment definition differs from incumbent/history or allowed factor"
        )
    validate_hyperliquid_partition_factor(
        state.incumbent, trial.candidate, trial.factor
    )
    controls = controlled_configuration_digest(trial.candidate)
    bundles = {b.bundle_digest for b in trial.candidate.seed_bundles}
    if controls in state.controls or state.bundles.intersection(bundles):
        raise ValueError(
            "hyperliquid_partition experiment repeats a configuration or registered bundle"
        )
    state.controls.add(controls)
    state.bundles.update(bundles)


def _decision(
    plan: HyperliquidPartitionResearchPlan,
    state: _State,
    trial: RegisteredHyperliquidPartitionExperiment,
    summary: dict[str, Any],
    summary_digest: str,
) -> dict[str, object]:
    effect = compare_hyperliquid_partition_cohorts(
        state.incumbent_summary,
        summary,
        minimum_paired_gain=plan.minimum_paired_gain,
    )
    return {
        "schema": _DECISION_SCHEMA,
        "study_digest": plan.digest,
        "definition_digest": trial.digest,
        "baseline_summary_digest": state.incumbent_summary_digest,
        "candidate_summary_digest": summary_digest,
        "effect": effect,
    }


def _failure(
    plan: HyperliquidPartitionResearchPlan,
    trial: RegisteredHyperliquidPartitionExperiment,
    reason: str,
) -> dict[str, object]:
    return {
        "schema": _FAILURE_SCHEMA,
        "study_digest": plan.digest,
        "definition_digest": trial.digest,
        "reason": _text(reason, "failure reason"),
        "snapshot": _failure_snapshot(trial),
    }


def _cohorts(
    plan: HyperliquidPartitionResearchPlan,
    baseline_inputs: HyperliquidPartitionCohortInputs,
    trials: tuple[RegisteredHyperliquidPartitionExperiment, ...],
) -> tuple[tuple[HyperliquidPartitionStudyPlan, HyperliquidPartitionCohortInputs], ...]:
    if (
        type(trials) is not tuple
        or len(trials) > plan.max_experiments
        or any(
            type(trial) is not RegisteredHyperliquidPartitionExperiment
            for trial in trials
        )
    ):
        raise ValueError("hyperliquid_partition research trial roster differs")
    return (
        (plan.baseline, baseline_inputs),
        *((t.candidate, t.inputs) for t in trials),
    )


def _inspect(
    store: StudyStore,
    plan: HyperliquidPartitionResearchPlan,
    baseline_inputs: HyperliquidPartitionCohortInputs,
    trials: tuple[RegisteredHyperliquidPartitionExperiment, ...],
    expected_history_digest: str,
    *,
    frozen: bool = False,
) -> _State:
    """Check the complete external history pin before any evidence replay."""
    pin = _pin(expected_history_digest, "research history")
    names = _member_names(store.root, limit=2 * MAX_EXPERIMENTS + 3)
    if "freeze.json" in names and not frozen:
        raise StudyFrozenError("hyperliquid_partition research is frozen")
    expected_names = {"plan.json", _LOCK}
    if frozen:
        expected_names.add("freeze.json")
    snapshot = {
        "plan.json": _exact(store.root / "plan.json", plan.payload(), field="plan")
    }
    lock_identity = _lock_identity(store.root)
    if frozen:
        snapshot["freeze.json"] = sha256(_read(store.root / "freeze.json")).hexdigest()
    records: list[dict[str, Any] | None] = []
    entries: list[tuple[str, str | None]] = []
    for sequence, trial in enumerate(trials, start=1):
        if trial.sequence != sequence:
            raise ValueError("hyperliquid_partition research sequence roster differs")
        definition = _definition_name(sequence)
        outcome = _outcome_name(sequence)
        expected_names.add(definition)
        snapshot[definition] = _exact(
            store.root / definition, trial.payload(), field="experiment definition"
        )
        if outcome in names:
            expected_names.add(outcome)
            raw = _read(store.root / outcome)
            snapshot[outcome] = sha256(raw).hexdigest()
            entries.append((trial.digest, snapshot[outcome]))
            records.append(_decode(raw))
        else:
            if sequence != len(trials) or frozen:
                raise ValueError(
                    "hyperliquid_partition research has a nonterminal earlier experiment"
                )
            entries.append((trial.digest, None))
            records.append(None)
    if names != expected_names:
        raise ValueError("hyperliquid_partition research member roster differs")
    if _history(plan, entries) != pin:
        raise ValueError("hyperliquid_partition research history digest mismatch")

    baseline = _verify_cohort(
        plan.baseline, baseline_inputs, plan.baseline_summary_digest
    )
    state = _State(
        entries=[],
        incumbent=plan.baseline,
        incumbent_summary=baseline,
        incumbent_summary_digest=plan.baseline_summary_digest,
        selected_sequence=None,
        pending=None,
        incomplete=baseline.get("status") != "complete",
        controls={controlled_configuration_digest(plan.baseline)},
        bundles={b.bundle_digest for b in plan.baseline.seed_bundles},
        snapshot=snapshot,
        lock_identity=lock_identity,
    )
    for trial, entry, record in zip(trials, entries, records, strict=True):
        _check_trial(plan, state, trial)
        if record is None:
            state.pending = trial
        elif record.get("schema") == _DECISION_SCHEMA:
            summary_digest = _pin(
                record.get("candidate_summary_digest"), "candidate summary"
            )
            summary = _verify_cohort(trial.candidate, trial.inputs, summary_digest)
            expected = _decision(plan, state, trial, summary, summary_digest)
            if canonical_json_bytes(record) != canonical_json_bytes(expected):
                raise ValueError(
                    "hyperliquid_partition experiment decision differs from replayed evidence"
                )
            effect = expected["effect"]
            assert isinstance(effect, dict)
            if effect["decision"] == ExperimentDecisionKind.ACCEPT_CANDIDATE.value:
                state.incumbent = trial.candidate
                state.incumbent_summary = summary
                state.incumbent_summary_digest = summary_digest
                state.selected_sequence = trial.sequence
            elif effect["decision"] == ExperimentDecisionKind.INCONCLUSIVE.value:
                state.incomplete = True
        elif record.get("schema") == _FAILURE_SCHEMA:
            reason = _text(record.get("reason"), "failure reason")
            expected = _failure(plan, trial, reason)
            if canonical_json_bytes(record) != canonical_json_bytes(expected):
                raise ValueError(
                    "hyperliquid_partition experiment failure differs from committed prefix"
                )
            state.incomplete = True
        else:
            raise ValueError(
                "unsupported hyperliquid_partition experiment outcome schema"
            )
        state.entries.append(entry)
    _assert_snapshot(store, state)
    return state


def create_hyperliquid_partition_research(
    root: Path,
    plan: HyperliquidPartitionResearchPlan,
    *,
    baseline_inputs: HyperliquidPartitionCohortInputs,
    expected_plan_digest: str,
) -> str:
    """Register an already completed, independently replay-verified baseline."""
    _require_plan(plan, expected_plan_digest)
    root = _absolute_path(root)
    _require_separate_roots(root, _cohorts(plan, baseline_inputs, ()))
    if root.exists():
        raise FileExistsError(f"hyperliquid_partition research already exists: {root}")
    if not root.parent.is_dir():
        raise ValueError("hyperliquid_partition research parent must already exist")
    payload = plan.payload()
    if len(canonical_json_bytes(payload)) > _MAX_METADATA:
        raise ValueError("hyperliquid_partition research metadata exceeds byte bound")
    _verify_cohort(plan.baseline, baseline_inputs, plan.baseline_summary_digest)
    _require_plan(plan, expected_plan_digest)
    head = _history(plan, [])
    with _pinned_publication_parent(root.parent) as (parent, check):
        target = parent / root.name
        check()
        target.mkdir(parents=False, exist_ok=False)
        with _pinned_publication_parent(target) as (pinned, check_target):
            store = StudyStore(pinned)
            with store.mutation_lock():
                if _member_names(pinned, limit=1) != {_LOCK}:
                    raise ValueError(
                        "hyperliquid_partition research preparation member roster differs"
                    )
                check()
                _publish(store, "plan.json", payload)
                check_target()
                check()
    return head


def register_hyperliquid_partition_experiment(
    root: Path,
    plan: HyperliquidPartitionResearchPlan,
    *,
    baseline_inputs: HyperliquidPartitionCohortInputs,
    trials: tuple[RegisteredHyperliquidPartitionExperiment, ...],
    expected_plan_digest: str,
    expected_history_digest: str,
    candidate: HyperliquidPartitionStudyPlan,
    candidate_inputs: HyperliquidPartitionCohortInputs,
    factor: ControlledFactor,
    hypothesis: str,
) -> tuple[RegisteredHyperliquidPartitionExperiment, str]:
    """Register only one prepared candidate, before its child Study starts."""
    _require_plan(plan, expected_plan_digest)
    if type(candidate) is not HyperliquidPartitionStudyPlan:
        raise ValueError(
            "hyperliquid_partition experiment candidate must be a native plan"
        )
    _require_separate_roots(
        root, (*_cohorts(plan, baseline_inputs, trials), (candidate, candidate_inputs))
    )
    with _locked(root, write=True) as store:
        state = _inspect(store, plan, baseline_inputs, trials, expected_history_digest)
        if state.pending is not None:
            raise ValueError(
                "hyperliquid_partition research already has a pending experiment"
            )
        if len(trials) >= plan.max_experiments:
            raise ExperimentBudgetExceededError(
                "hyperliquid_partition research experiment budget exhausted"
            )
        trial = RegisteredHyperliquidPartitionExperiment(
            plan.digest,
            len(trials) + 1,
            expected_history_digest,
            state.incumbent.digest,
            state.incumbent_summary_digest,
            factor,
            hypothesis,
            candidate,
            candidate_inputs,
        )
        _check_trial(plan, state, trial)
        with _prepared_candidate(candidate, candidate_inputs):
            _require_plan(plan, expected_plan_digest)
            _assert_snapshot(store, state)
            _publish(store, _definition_name(trial.sequence), trial.payload())
        state.entries.append((trial.digest, None))
        return trial, _history(plan, state.entries)


def _pending(state: _State) -> RegisteredHyperliquidPartitionExperiment:
    if state.pending is None:
        raise ValueError("hyperliquid_partition research has no pending experiment")
    return state.pending


def _commit_outcome(
    store: StudyStore,
    plan: HyperliquidPartitionResearchPlan,
    state: _State,
    trial: RegisteredHyperliquidPartitionExperiment,
    result: dict[str, object],
) -> str:
    if state.entries[-1] != (trial.digest, None):
        raise ValueError(
            "hyperliquid_partition research pending experiment identity differs"
        )
    _assert_snapshot(store, state)
    digest = content_digest(result)
    state.entries[-1] = (trial.digest, digest)
    head = _history(plan, state.entries)
    _publish(store, _outcome_name(trial.sequence), result)
    return head


def decide_hyperliquid_partition_experiment(
    root: Path,
    plan: HyperliquidPartitionResearchPlan,
    *,
    baseline_inputs: HyperliquidPartitionCohortInputs,
    trials: tuple[RegisteredHyperliquidPartitionExperiment, ...],
    expected_plan_digest: str,
    expected_history_digest: str,
    expected_candidate_summary_digest: str,
) -> tuple[dict[str, object], str]:
    """Consume the externally pinned complete child result; no training or retry."""
    _require_plan(plan, expected_plan_digest)
    summary_digest = _pin(expected_candidate_summary_digest, "candidate summary")
    _require_separate_roots(root, _cohorts(plan, baseline_inputs, trials))
    with _locked(root, write=True) as store:
        state = _inspect(store, plan, baseline_inputs, trials, expected_history_digest)
        trial = _pending(state)
        summary = _verify_cohort(trial.candidate, trial.inputs, summary_digest)
        result = _decision(plan, state, trial, summary, summary_digest)
        _require_plan(plan, expected_plan_digest)
        return result, _commit_outcome(store, plan, state, trial, result)


def record_hyperliquid_partition_experiment_failure(
    root: Path,
    plan: HyperliquidPartitionResearchPlan,
    *,
    baseline_inputs: HyperliquidPartitionCohortInputs,
    trials: tuple[RegisteredHyperliquidPartitionExperiment, ...],
    expected_plan_digest: str,
    expected_history_digest: str,
    reason: str,
) -> tuple[dict[str, object], str]:
    """Terminally retain an interrupted child and its committed prefix, without scoring."""
    _require_plan(plan, expected_plan_digest)
    _text(reason, "failure reason")
    _require_separate_roots(root, _cohorts(plan, baseline_inputs, trials))
    with _locked(root, write=True) as store:
        state = _inspect(store, plan, baseline_inputs, trials, expected_history_digest)
        trial = _pending(state)
        result = _failure(plan, trial, reason)
        _require_plan(plan, expected_plan_digest)
        return result, _commit_outcome(store, plan, state, trial, result)


def _freeze(plan: HyperliquidPartitionResearchPlan, state: _State) -> dict[str, object]:
    if not state.entries or state.pending is not None:
        raise ValueError(
            "hyperliquid_partition research needs at least one terminal experiment and no pending trial"
        )
    selected = state.selected_sequence is not None and not state.incomplete
    return {
        "schema": "hyperliquid_local_partition_development_research_freeze_v1",
        "study_digest": plan.digest,
        "history_digest": _history(plan, state.entries),
        "outcome": "development_selected" if selected else "no_candidate",
        "reason": "strict_controlled_improvement"
        if selected
        else "incomplete_or_failed_experiment"
        if state.incomplete
        else "no_strict_improvement",
        "registered_experiments": len(state.entries),
        "max_experiments": plan.max_experiments,
        "outcome_digests": [o for _, o in state.entries],
        "selected_sequence": state.selected_sequence if selected else None,
        "selected_plan_digest": state.incumbent.digest if selected else None,
        "selected_summary_digest": state.incumbent_summary_digest if selected else None,
        "final_evaluation_authorized": False,
    }


def freeze_hyperliquid_partition_research(
    root: Path,
    plan: HyperliquidPartitionResearchPlan,
    *,
    baseline_inputs: HyperliquidPartitionCohortInputs,
    trials: tuple[RegisteredHyperliquidPartitionExperiment, ...],
    expected_plan_digest: str,
    expected_history_digest: str,
) -> dict[str, object]:
    """Freeze the full terminal development history, not a final-test credential."""
    _require_plan(plan, expected_plan_digest)
    _require_separate_roots(root, _cohorts(plan, baseline_inputs, trials))
    with _locked(root, write=True) as store:
        state = _inspect(store, plan, baseline_inputs, trials, expected_history_digest)
        payload = _freeze(plan, state)
        _require_plan(plan, expected_plan_digest)
        _assert_snapshot(store, state)
        _publish(store, "freeze.json", payload)
        return payload


def verify_hyperliquid_partition_research_freeze(
    root: Path,
    plan: HyperliquidPartitionResearchPlan,
    *,
    baseline_inputs: HyperliquidPartitionCohortInputs,
    trials: tuple[RegisteredHyperliquidPartitionExperiment, ...],
    expected_plan_digest: str,
    expected_history_digest: str,
    expected_freeze_digest: str,
) -> dict[str, object]:
    """Read-only verification of the exact frozen graph from original child inputs."""
    _require_plan(plan, expected_plan_digest)
    pin = _pin(expected_freeze_digest, "research freeze")
    _require_separate_roots(root, _cohorts(plan, baseline_inputs, trials))
    with _locked(root, write=False) as store:
        raw = _read(store.root / "freeze.json")
        if sha256(raw).hexdigest() != pin:
            raise ValueError("hyperliquid_partition research freeze digest mismatch")
        state = _inspect(
            store, plan, baseline_inputs, trials, expected_history_digest, frozen=True
        )
        result = _freeze(plan, state)
        _require_plan(plan, expected_plan_digest)
        if state.snapshot["freeze.json"] != pin or canonical_json_bytes(result) != raw:
            raise ValueError(
                "hyperliquid_partition research freeze differs from replayed history"
            )
        return result
