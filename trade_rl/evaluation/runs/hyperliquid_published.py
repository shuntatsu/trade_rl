"""Pinned published-input product PPO and durable two-arm software comparison.

This explicit path does not reinterpret existing four-family Study artifacts.
All fills, risk and accounting remain in the product Gym/native session. A
strictly later tape is necessary, but not sufficient, for economic OOS claims.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

from trade_rl._validation import require_sha256
from trade_rl.artifacts.atomic_write import atomic_rename_directory
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.artifacts.verified_file import read_regular_file_snapshot
from trade_rl.evaluation.hyperliquid_dataset import load_published_hyperliquid_inputs
from trade_rl.evaluation.runs.provenance import build_candidate_run_provenance
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.simulation.product_accounts.hyperliquid import HyperliquidRules
from trade_rl.simulation.stateful.hyperliquid_session import HyperliquidSessionConfig
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid
from trade_rl.strategies.rl.hyperliquid_bundle import (
    HyperliquidPPOBundleReceipt,
    fit_hyperliquid_ppo_bundle,
    load_hyperliquid_ppo_bundle,
)
from trade_rl.strategies.rl.hyperliquid_env import HyperliquidPortfolioGymEnv
from trade_rl.strategies.rl.hyperliquid_features import (
    HyperliquidFeatureTransform,
    HyperliquidFeatureView,
    fit_hyperliquid_feature_transform,
)
from trade_rl.strategies.rl.hyperliquid_replay import (
    HyperliquidPolicyReplay,
    replay_hyperliquid_actor,
)
from trade_rl.strategies.rl.portfolio_training import SharedPortfolioPPOConfig

_MAX_RESULT_BYTES = 64 * 1024 * 1024


def _pin(value: str, field: str) -> None:
    if type(value) is not str or value == "0" * 64:
        raise ValueError(f"{field} requires a native non-null digest")
    require_sha256(value, field=f"{field} digest")


@dataclass(frozen=True, slots=True)
class PublishedHyperliquidInputs:
    """External pins for one published Dataset and its independent exact tape."""

    dataset_artifact_root: Path
    expected_dataset_artifact_digest: str
    tape: HyperliquidEventTape
    expected_tape_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_artifact_root, Path):
            raise TypeError("published Dataset root must be a Path")
        _pin(self.expected_dataset_artifact_digest, "Dataset artifact")
        _pin(self.expected_tape_digest, "event tape")
        if (
            type(self.tape) is not HyperliquidEventTape
            or self.tape.digest != self.expected_tape_digest
        ):
            raise ValueError("published input tape differs from expected digest")

    def payload(self) -> dict[str, object]:
        first, last = self.tape.events[0], self.tape.events[-1]
        return {
            "dataset_artifact_digest": self.expected_dataset_artifact_digest,
            "dataset_id": first.dataset_id,
            "tape_digest": self.expected_tape_digest,
            "start_index": first.index,
            "end_index": last.index,
            "start_time_ns": first.timestamp_ns,
            "end_time_ns": last.timestamp_ns,
        }


def build_published_hyperliquid_env(
    inputs: PublishedHyperliquidInputs,
    *,
    rules: HyperliquidRules,
    config: HyperliquidSessionConfig,
    exposure_grid: ExposureActionGrid,
    fit_features: bool = False,
    feature_transform: HyperliquidFeatureTransform | None = None,
) -> HyperliquidPortfolioGymEnv:
    """Only construct the published-mode Gym after byte/semantic admission."""
    if type(inputs) is not PublishedHyperliquidInputs:
        raise ValueError("expected native published product inputs")
    if type(fit_features) is not bool or (
        fit_features and feature_transform is not None
    ):
        raise ValueError(
            "feature fit and frozen transform modes are mutually exclusive"
        )
    artifact, dataset, tape = load_published_hyperliquid_inputs(
        dataset_artifact_root=inputs.dataset_artifact_root,
        expected_dataset_artifact_digest=inputs.expected_dataset_artifact_digest,
        tape_payload=inputs.tape.payload(),
        expected_tape_digest=inputs.expected_tape_digest,
        rules=rules,
    )
    if fit_features:
        feature_transform = fit_hyperliquid_feature_transform(
            dataset,
            tape,
            dataset_artifact_digest=artifact.artifact_digest,
            config=config,
        )
    view = (
        None
        if feature_transform is None
        else HyperliquidFeatureView(
            dataset, tape, artifact.artifact_digest, feature_transform, config
        )
    )
    return HyperliquidPortfolioGymEnv(
        tape,
        rules,
        expected_tape_digest=inputs.expected_tape_digest,
        config=config,
        exposure_grid=exposure_grid,
        published_dataset_artifact_digest=artifact.artifact_digest,
        feature_view=view,
    )


def fit_published_hyperliquid_ppo(
    root: Path,
    inputs: PublishedHyperliquidInputs,
    *,
    rules: HyperliquidRules,
    config: HyperliquidSessionConfig,
    exposure_grid: ExposureActionGrid,
    training_config: SharedPortfolioPPOConfig,
    use_fitted_features: bool = False,
) -> HyperliquidPPOBundleReceipt:
    """Fit a bundle whose original training context includes the Dataset pin."""
    env = build_published_hyperliquid_env(
        inputs,
        rules=rules,
        config=config,
        exposure_grid=exposure_grid,
        fit_features=use_fitted_features,
    )
    return fit_hyperliquid_ppo_bundle(
        root,
        env,
        expected_environment_digest=env.environment_digest,
        config=training_config,
    )


@dataclass(frozen=True, slots=True)
class HyperliquidComparisonPlan:
    """Predeclared cash vs frozen PPO scope, excluding relocatable file paths."""

    training: PublishedHyperliquidInputs
    evaluation: PublishedHyperliquidInputs
    rules: HyperliquidRules
    config: HyperliquidSessionConfig
    exposure_grid: ExposureActionGrid
    bundle_digest: str
    research_context_digest: str
    expected_implementation_digest: str
    expected_runtime_environment_digest: str
    use_fitted_features: bool = False
    expected_training_config: SharedPortfolioPPOConfig | None = None

    def __post_init__(self) -> None:
        if (
            type(self.training) is not PublishedHyperliquidInputs
            or type(self.evaluation) is not PublishedHyperliquidInputs
            or type(self.rules) is not HyperliquidRules
            or type(self.config) is not HyperliquidSessionConfig
            or type(self.exposure_grid) is not ExposureActionGrid
            or type(self.use_fitted_features) is not bool
            or (
                self.expected_training_config is not None
                and type(self.expected_training_config) is not SharedPortfolioPPOConfig
            )
        ):
            raise ValueError(
                "comparison plan requires native input and policy contracts"
            )
        if (
            self.training.tape.events[-1].timestamp_ns
            >= self.evaluation.tape.events[0].timestamp_ns
            or self.training.tape.events[0].dataset_id
            == self.evaluation.tape.events[0].dataset_id
            or self.training.expected_dataset_artifact_digest
            == self.evaluation.expected_dataset_artifact_digest
        ):
            raise ValueError(
                "comparison evaluation requires a strictly later, nonoverlapping Dataset tape"
            )
        for name in (
            "bundle_digest",
            "research_context_digest",
            "expected_implementation_digest",
            "expected_runtime_environment_digest",
        ):
            _pin(getattr(self, name), name)

    def payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "published_hyperliquid_comparison_plan_v1",
            "training": self.training.payload(),
            "evaluation": self.evaluation.payload(),
            "rules_digest": self.rules.digest,
            "config": self.config.payload(),
            "exposure_grid": self.exposure_grid.payload(),
            "bundle_digest": self.bundle_digest,
            "research_context_digest": self.research_context_digest,
            "expected_implementation_digest": self.expected_implementation_digest,
            "expected_runtime_environment_digest": self.expected_runtime_environment_digest,
            "arms": ["cash", "product_ppo"],
            "objective": "settled_full_window_exact_equity_increment_v1",
        }
        if self.use_fitted_features:
            payload["schema"] = "published_hyperliquid_feature_comparison_plan_v1"
            payload["use_fitted_features"] = True
        if self.expected_training_config is not None:
            payload["schema"] = "published_hyperliquid_config_bound_comparison_plan_v1"
            payload["expected_training_config"] = asdict(self.expected_training_config)
            payload["use_fitted_features"] = self.use_fitted_features
        return payload

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


@dataclass(frozen=True, slots=True)
class HyperliquidComparisonResult:
    plan_digest: str
    plan_bytes: bytes
    implementation_digest: str
    runtime_environment_digest: str
    baseline: HyperliquidPolicyReplay
    candidate: HyperliquidPolicyReplay

    @property
    def comparison_delta(self) -> Fraction | None:
        if not (self.baseline.comparable and self.candidate.comparable):
            return None
        return self.candidate.total_reward - self.baseline.total_reward

    def payload(self) -> dict[str, object]:
        return {
            "schema": "published_hyperliquid_comparison_result_v1",
            "plan_digest": self.plan_digest,
            "plan": strict_json_loads(self.plan_bytes.decode("utf-8")),
            "implementation_digest": self.implementation_digest,
            "runtime_environment_digest": self.runtime_environment_digest,
            "baseline": self.baseline.payload(),
            "candidate": self.candidate.payload(),
            "comparison_delta": None
            if self.comparison_delta is None
            else str(self.comparison_delta),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def _require_plan(plan: HyperliquidComparisonPlan, expected_plan_digest: str) -> None:
    _pin(expected_plan_digest, "comparison plan")
    if (
        type(plan) is not HyperliquidComparisonPlan
        or plan.digest != expected_plan_digest
    ):
        raise ValueError("comparison plan digest mismatch")


def _require_provenance(plan: HyperliquidComparisonPlan) -> None:
    provenance = build_candidate_run_provenance(
        research_context_digest=plan.research_context_digest
    )
    if (
        provenance["implementation_digest"] != plan.expected_implementation_digest
        or provenance["runtime_environment_digest"]
        != plan.expected_runtime_environment_digest
    ):
        raise ValueError(
            "comparison implementation/runtime provenance differs from plan"
        )


def run_published_hyperliquid_comparison(
    plan: HyperliquidComparisonPlan,
    *,
    bundle_root: Path,
    expected_plan_digest: str,
) -> HyperliquidComparisonResult:
    """Replay cash and frozen PPO over exactly one admitted evaluation window."""
    _require_plan(plan, expected_plan_digest)
    _require_provenance(plan)
    training = build_published_hyperliquid_env(
        plan.training,
        rules=plan.rules,
        config=plan.config,
        exposure_grid=plan.exposure_grid,
        fit_features=plan.use_fitted_features,
    )
    evaluation = build_published_hyperliquid_env(
        plan.evaluation,
        rules=plan.rules,
        config=plan.config,
        exposure_grid=plan.exposure_grid,
        feature_transform=training.fitted_feature_transform,
    )
    policy = load_hyperliquid_ppo_bundle(
        bundle_root,
        expected_digest=plan.bundle_digest,
        training_env=training,
        evaluation_env=evaluation,
        expected_evaluation_digest=evaluation.environment_digest,
        expected_training_config=plan.expected_training_config,
    )
    flat = evaluation.flat_action
    baseline = replay_hyperliquid_actor(
        evaluation, lambda _: flat, manifest_digest=None
    )
    candidate = policy.replay_outcome()
    if (
        not baseline.comparable
        or baseline.final_equity_quote != plan.config.initial_wallet
        or baseline.total_reward != 0
        or baseline.environment_digest != evaluation.environment_digest
        or candidate.environment_digest != evaluation.environment_digest
        or candidate.manifest_digest != plan.bundle_digest
        or (baseline.start_index, baseline.expected_end_index)
        != (candidate.start_index, candidate.expected_end_index)
    ):
        raise ValueError(
            "comparison arms do not share the pinned product wallet/window"
        )
    _require_plan(plan, expected_plan_digest)
    _require_provenance(plan)
    return HyperliquidComparisonResult(
        expected_plan_digest,
        canonical_json_bytes(plan.payload()),
        plan.expected_implementation_digest,
        plan.expected_runtime_environment_digest,
        baseline,
        candidate,
    )


@dataclass(frozen=True, slots=True)
class PublishedHyperliquidComparison:
    root: Path
    result_digest: str
    result: HyperliquidComparisonResult


def publish_hyperliquid_comparison(
    root: Path,
    plan: HyperliquidComparisonPlan,
    *,
    bundle_root: Path,
    expected_plan_digest: str,
) -> PublishedHyperliquidComparison:
    """Write-once result, retaining invalid endpoints rather than a false delta."""
    _require_plan(plan, expected_plan_digest)
    root = Path(root).absolute()
    if ".." in root.parts or any(
        p.is_symlink() or p.is_junction() for p in root.parents
    ):
        raise ValueError("comparison result path must not traverse symlinks or parents")
    if root.exists() or root.is_symlink() or root.is_junction():
        raise FileExistsError(f"comparison result already exists: {root}")
    if not root.parent.is_dir():
        raise ValueError("comparison result parent must exist")
    result = run_published_hyperliquid_comparison(
        plan,
        bundle_root=bundle_root,
        expected_plan_digest=expected_plan_digest,
    )
    raw = canonical_json_bytes(result.payload())
    if len(raw) > _MAX_RESULT_BYTES:
        raise ValueError("comparison result exceeds byte bound")
    digest = hashlib.sha256(raw).hexdigest()
    staging = Path(tempfile.mkdtemp(prefix=f".{root.name}.staging-", dir=root.parent))
    try:
        with (staging / "result.json").open("xb") as stream:
            stream.write(raw)
        atomic_rename_directory(staging, root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return PublishedHyperliquidComparison(root, digest, result)


def verify_hyperliquid_comparison(
    root: Path,
    plan: HyperliquidComparisonPlan,
    *,
    bundle_root: Path,
    expected_plan_digest: str,
    expected_result_digest: str,
) -> HyperliquidComparisonResult:
    """Recompute both arms from pinned source inputs, not artifact-supplied actions."""
    _require_plan(plan, expected_plan_digest)
    _pin(expected_result_digest, "comparison result")
    root = Path(root)
    if (
        root.is_symlink()
        or root.is_junction()
        or not root.is_dir()
        or {p.name for p in root.iterdir()} != {"result.json"}
    ):
        raise ValueError("comparison result member roster differs")
    raw = read_regular_file_snapshot(
        root / "result.json", field="comparison result", max_bytes=_MAX_RESULT_BYTES
    )
    if hashlib.sha256(raw).hexdigest() != expected_result_digest:
        raise ValueError("comparison result digest mismatch")
    # No untrusted JSON needs to be decoded: exact canonical byte equality
    # with the regenerated result simultaneously checks every field.
    result = run_published_hyperliquid_comparison(
        plan,
        bundle_root=bundle_root,
        expected_plan_digest=expected_plan_digest,
    )
    if canonical_json_bytes(result.payload()) != raw:
        raise ValueError("comparison result differs from deterministic replay")
    return result
