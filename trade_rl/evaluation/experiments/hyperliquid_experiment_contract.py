"""Pure product-controlled experiment contracts and exact paired seed selection.

These are development-only contracts. They do not create a final-eligible
StudyFreeze or reinterpret the existing four-family factor rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from statistics import median
from typing import Any

from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.artifacts.hashing import content_digest
from trade_rl.evaluation.experiments.contracts._common import (
    contract_non_negative_int_tuple,
    contract_positive_int,
    contract_sha256,
    contract_text,
)
from trade_rl.evaluation.experiments.contracts.decision import ExperimentDecisionKind
from trade_rl.evaluation.experiments.contracts.experiment import ControlledFactor
from trade_rl.evaluation.experiments.hyperliquid_study import HyperliquidStudyPlan
from trade_rl.simulation.product_accounts._values import amount, fraction

MAX_EXPERIMENTS = 16
_FACTOR_FIELDS = {
    ControlledFactor.FEATURE_SET: frozenset({"use_fitted_features"}),
    ControlledFactor.PPO_TRAINING_BUDGET: frozenset({"total_timesteps"}),
    ControlledFactor.PPO_TRAINING_LAYOUT: frozenset({"n_steps", "batch_size"}),
}


def _pin(value: object, field: str) -> str:
    digest = contract_sha256(value, field=field)
    if digest == "0" * 64:
        raise ValueError(f"{field} must not be a null digest")
    return digest


def _text(value: object, field: str) -> str:
    result = contract_text(value, field=field)
    if not result.strip() or len(result) > 2048:
        raise ValueError(f"{field} must be nonempty and bounded")
    return result


@dataclass(frozen=True, slots=True)
class HyperliquidCohortInputs:
    """Relocatable paths; the native plan and external digests are authority."""

    study_root: Path
    bundle_roots: tuple[Path, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.study_root, Path)
            or type(self.bundle_roots) is not tuple
            or not 2 <= len(self.bundle_roots) <= 32
            or any(not isinstance(path, Path) for path in self.bundle_roots)
        ):
            raise ValueError("invalid product cohort path roster")


@dataclass(frozen=True, slots=True)
class HyperliquidResearchPlan:
    research_question: str
    baseline: HyperliquidStudyPlan
    baseline_summary_digest: str
    allowed_factors: tuple[ControlledFactor, ...]
    max_experiments: int
    minimum_paired_gain: Fraction

    def __post_init__(self) -> None:
        _text(self.research_question, "research question")
        if type(self.baseline) is not HyperliquidStudyPlan:
            raise ValueError("product research requires a native baseline cohort")
        _pin(self.baseline_summary_digest, "baseline summary")
        if (
            type(self.allowed_factors) is not tuple
            or not self.allowed_factors
            or any(
                type(f) is not ControlledFactor or f not in _FACTOR_FIELDS
                for f in self.allowed_factors
            )
            or len(set(self.allowed_factors)) != len(self.allowed_factors)
            or tuple(sorted(self.allowed_factors, key=lambda f: f.value))
            != self.allowed_factors
        ):
            raise ValueError("product research controlled factor roster differs")
        contract_positive_int(
            self.max_experiments, field="max_experiments", maximum=MAX_EXPERIMENTS
        )
        amount(self.minimum_paired_gain, "minimum paired gain", nonnegative=True)

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_controlled_research_plan_v1",
            "scope": "development_software_only",
            "research_question": self.research_question,
            "baseline": self.baseline.payload(),
            "baseline_plan_digest": self.baseline.digest,
            "baseline_summary_digest": self.baseline_summary_digest,
            "allowed_factors": [f.value for f in self.allowed_factors],
            "max_experiments": self.max_experiments,
            "minimum_paired_gain": str(self.minimum_paired_gain),
            "selection_rule": "settled_positive_equity_strict_paired_and_cohort_median_improvement_v1",
            "final_evaluation_authorized": False,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


@dataclass(frozen=True, slots=True)
class RegisteredHyperliquidExperiment:
    study_digest: str
    sequence: int
    parent_history_digest: str
    incumbent_plan_digest: str
    incumbent_summary_digest: str
    factor: ControlledFactor
    hypothesis: str
    candidate: HyperliquidStudyPlan
    inputs: HyperliquidCohortInputs

    def __post_init__(self) -> None:
        contract_positive_int(
            self.sequence, field="experiment sequence", maximum=MAX_EXPERIMENTS
        )
        for field in (
            "study_digest",
            "parent_history_digest",
            "incumbent_plan_digest",
            "incumbent_summary_digest",
        ):
            _pin(getattr(self, field), field)
        if (
            type(self.factor) is not ControlledFactor
            or self.factor not in _FACTOR_FIELDS
            or type(self.candidate) is not HyperliquidStudyPlan
            or type(self.inputs) is not HyperliquidCohortInputs
        ):
            raise ValueError("invalid product experiment definition")
        _text(self.hypothesis, "hypothesis")

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_controlled_experiment_definition_v1",
            "study_digest": self.study_digest,
            "sequence": self.sequence,
            "parent_history_digest": self.parent_history_digest,
            "incumbent_plan_digest": self.incumbent_plan_digest,
            "incumbent_summary_digest": self.incumbent_summary_digest,
            "factor": self.factor.value,
            "hypothesis": self.hypothesis,
            "candidate_plan_digest": self.candidate.digest,
            "candidate": self.candidate.payload(),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def _controls(plan: HyperliquidStudyPlan) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate the only mutable controls from the fixed economic/data context."""
    if type(plan) is not HyperliquidStudyPlan:
        raise ValueError("controlled comparison requires native product cohort plans")
    payload = plan.payload()
    comparison = plan.comparison.payload()
    # These declaration differences are derived from the optional feature mode.
    comparison.pop("schema")
    comparison.pop("bundle_digest")
    comparison.pop("use_fitted_features", None)
    payload["comparison_template"] = comparison
    payload["seed_bundles"] = [item.seed for item in plan.seed_bundles]
    training = payload.pop("training_config")
    if type(training) is not dict:
        raise ValueError("invalid product training controls")
    controls = {**training, "use_fitted_features": plan.comparison.use_fitted_features}
    return payload, controls


def controlled_configuration_digest(plan: HyperliquidStudyPlan) -> str:
    fixed, controls = _controls(plan)
    return content_digest({"fixed": fixed, "controls": controls})


def validate_hyperliquid_factor(
    baseline: HyperliquidStudyPlan,
    candidate: HyperliquidStudyPlan,
    factor: ControlledFactor,
) -> None:
    if type(factor) is not ControlledFactor or factor not in _FACTOR_FIELDS:
        raise ValueError("unsupported product controlled factor")
    fixed, before = _controls(baseline)
    other, after = _controls(candidate)
    if canonical_json_bytes(fixed) != canonical_json_bytes(other) or set(before) != set(
        after
    ):
        raise ValueError("controlled factor changed fixed economic/data/seed context")
    changed = {
        k
        for k in before
        if canonical_json_bytes(before[k]) != canonical_json_bytes(after[k])
    }
    if not changed or not changed <= _FACTOR_FIELDS[factor]:
        raise ValueError("controlled factor must change only its declared fields")
    if {b.bundle_digest for b in baseline.seed_bundles} & {
        b.bundle_digest for b in candidate.seed_bundles
    }:
        raise ValueError(
            "controlled factor requires distinct candidate training bundles"
        )


def _seed_rows(
    summary: dict[str, Any],
) -> tuple[tuple[int, Fraction, Fraction, bool], ...]:
    """Extract the exact numeric facts from an already replay-verified summary."""
    if (
        type(summary) is not dict
        or type(summary.get("seed_roster")) is not list
        or type(summary.get("seeds")) is not list
    ):
        raise ValueError("invalid seed summary")
    seeds = contract_non_negative_int_tuple(
        tuple(summary["seed_roster"]), field="PPO seeds", minimum_items=2
    )
    if not 2 <= len(seeds) <= 32 or len(summary["seeds"]) != len(seeds):
        raise ValueError("seed summary roster differs")
    rows = []
    for seed, row in zip(seeds, summary["seeds"], strict=True):
        if (
            type(row) is not dict
            or type(row.get("seed")) is not int
            or row["seed"] != seed
            or type(row.get("full_window")) is not bool
            or type(row.get("settlement_complete")) is not bool
        ):
            raise ValueError("seed outcome identity differs")
        rows.append(
            (
                seed,
                fraction(row.get("total_reward"), "seed total reward"),
                fraction(row.get("final_equity_quote"), "seed final equity"),
                row["full_window"] and row["settlement_complete"],
            )
        )
    complete = all(row[3] for row in rows)
    if type(summary.get("status")) is not str or summary["status"] != (
        "complete" if complete else "incomplete"
    ):
        raise ValueError("seed outcome completeness differs from status")
    return tuple(rows)


def compare_hyperliquid_cohorts(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    minimum_paired_gain: Fraction,
) -> dict[str, object]:
    """Pure exact comparison of verified cohort facts, not an evidence loader."""
    amount(minimum_paired_gain, "minimum paired gain", nonnegative=True)
    before, after = _seed_rows(baseline), _seed_rows(candidate)
    if tuple(row[0] for row in before) != tuple(row[0] for row in after):
        raise ValueError("paired seed roster differs")
    complete = all(a[3] and b[3] for a, b in zip(before, after, strict=True))
    result: dict[str, object] = {
        "schema": "hyperliquid_controlled_seed_effect_v1",
        "minimum_paired_gain": str(minimum_paired_gain),
        "decision": ExperimentDecisionKind.INCONCLUSIVE.value,
        "reason": "incomplete_endpoint",
        "seed_roster": [row[0] for row in before],
        "paired_gains": None,
        "median_paired_gain": None,
        "baseline_median_reward": None,
        "candidate_median_reward": None,
        "candidate_positive_terminal_equity": all(row[2] > 0 for row in after),
    }
    if not complete:
        return result
    gains = tuple(
        amount(b[1] - a[1], "paired gain") for a, b in zip(before, after, strict=True)
    )
    paired = amount(median(gains), "median paired gain")
    old = amount(median(row[1] for row in before), "baseline median reward")
    new = amount(median(row[1] for row in after), "candidate median reward")
    eligible = (
        all(row[2] > 0 for row in after) and paired > minimum_paired_gain and new > old
    )
    result.update(
        {
            "decision": ExperimentDecisionKind.ACCEPT_CANDIDATE.value
            if eligible
            else ExperimentDecisionKind.KEEP_BASELINE.value,
            "reason": "strict_improvement"
            if eligible
            else "nonpositive_terminal_equity"
            if not all(row[2] > 0 for row in after)
            else "insufficient_improvement",
            "paired_gains": [str(v) for v in gains],
            "median_paired_gain": str(paired),
            "baseline_median_reward": str(old),
            "candidate_median_reward": str(new),
        }
    )
    return result
