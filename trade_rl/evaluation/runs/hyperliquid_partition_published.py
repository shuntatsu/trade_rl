"""Published-only partition PPO fit and bounded, exact two-arm software evidence.

Time separation and content verification do not establish unused-data or
economic research authority. No market access, model refit, evaluation-feature
fit or second ledger is part of the comparison. The flat baseline retains
the same pre-funded isolated/cross USDC allocation and terminal policy.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

from trade_rl.artifacts.atomic_write import atomic_rename_directory
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.artifacts.verified_file import read_regular_file_snapshot
from trade_rl.evaluation.hyperliquid_dataset import (
    load_published_hyperliquid_inputs,
)
from trade_rl.evaluation.runs.provenance import build_candidate_run_provenance
from trade_rl.simulation.product_accounts.event import _digest as _pin
from trade_rl.simulation.product_accounts.event_tape import (
    HyperliquidEventTape,
)
from trade_rl.simulation.product_accounts.isolated import (
    HyperliquidCollateralPolicy,
    require_partition_event,
)
from trade_rl.simulation.stateful.hyperliquid_collateral_session import (
    HyperliquidCollateralSession,
)
from trade_rl.simulation.stateful.hyperliquid_partition_episode import (
    HyperliquidPartitionEpisodeConfig,
)
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid
from trade_rl.strategies.rl.hyperliquid_partition_bundle import (
    HyperliquidPartitionPPOBundleReceipt,
    fit_hyperliquid_partition_ppo_bundle,
    load_hyperliquid_partition_ppo_bundle,
)
from trade_rl.strategies.rl.hyperliquid_partition_env import HyperliquidPartitionGymEnv
from trade_rl.strategies.rl.hyperliquid_partition_features import (
    HyperliquidPartitionFeatureTransform,
)
from trade_rl.strategies.rl.hyperliquid_partition_replay import (
    HyperliquidPartitionPolicyReplay,
    replay_hyperliquid_partition_actor,
)
from trade_rl.strategies.rl.portfolio_training import SharedPortfolioPPOConfig

_MAX_RESULT_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class PublishedHyperliquidPartitionInputs:
    dataset_artifact_root: Path
    expected_dataset_artifact_digest: str
    tape: HyperliquidEventTape
    expected_tape_digest: str
    policy: HyperliquidCollateralPolicy
    expected_policy_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_artifact_root, Path):
            raise ValueError("hyperliquid_partition Dataset root must be a Path")
        _pin(self.expected_dataset_artifact_digest, "Dataset artifact")
        _pin(self.expected_tape_digest, "hyperliquid_partition tape")
        _pin(self.expected_policy_digest, "hyperliquid_partition policy")
        if (
            type(self.tape) is not HyperliquidEventTape
            or self.tape.digest != self.expected_tape_digest
        ):
            raise ValueError("published hyperliquid_partition tape digest differs")
        if (
            type(self.policy) is not HyperliquidCollateralPolicy
            or self.policy.digest != self.expected_policy_digest
        ):
            raise ValueError("published partition policy digest differs")
        for event in (self.tape.events[0], self.tape.events[-1]):
            require_partition_event(self.policy, event, event.digest)

    def payload(self) -> dict[str, object]:
        first, last = self.tape.events[0], self.tape.events[-1]
        return {
            "dataset_artifact_digest": self.expected_dataset_artifact_digest,
            "dataset_id": first.dataset_id,
            "tape_digest": self.expected_tape_digest,
            "policy_digest": self.expected_policy_digest,
            "start_index": first.index,
            "end_index": last.index,
            "start_time_ns": first.timestamp_ns,
            "end_time_ns": last.timestamp_ns,
        }


def build_published_hyperliquid_partition_gym(
    *,
    dataset_artifact_root: str | Path,
    expected_dataset_artifact_digest: str,
    tape_payload: object,
    expected_tape_digest: str,
    policy: HyperliquidCollateralPolicy,
    expected_policy_digest: str,
    config: HyperliquidPartitionEpisodeConfig,
    exposure_grid: ExposureActionGrid,
    fit_features: bool = False,
    feature_transform: HyperliquidPartitionFeatureTransform | None = None,
) -> HyperliquidPartitionGymEnv:
    """Admit independently pinned published inputs before fitting or projecting."""
    if type(fit_features) is not bool or (
        fit_features and feature_transform is not None
    ):
        raise ValueError("partition feature fit and frozen transform are exclusive")
    _pin(expected_policy_digest, "partition policy")
    if (
        type(policy) is not HyperliquidCollateralPolicy
        or policy.digest != expected_policy_digest
    ):
        raise ValueError("published partition policy digest differs")
    artifact, dataset, tape = load_published_hyperliquid_inputs(
        dataset_artifact_root=dataset_artifact_root,
        expected_dataset_artifact_digest=expected_dataset_artifact_digest,
        tape_payload=tape_payload,
        expected_tape_digest=expected_tape_digest,
        rules=policy.rules,
    )
    from trade_rl.strategies.rl.hyperliquid_partition_env import (
        HyperliquidPartitionGymEnv,
    )
    from trade_rl.strategies.rl.hyperliquid_partition_features import (
        HyperliquidPartitionFeatureView,
        fit_hyperliquid_partition_feature_transform,
    )

    opening = HyperliquidCollateralSession.open(
        tape,
        policy,
        expected_tape_digest=expected_tape_digest,
        expected_policy_digest=expected_policy_digest,
        published_dataset_artifact_digest=artifact.artifact_digest,
    )
    if fit_features:
        feature_transform = fit_hyperliquid_partition_feature_transform(
            dataset,
            tape,
            dataset_artifact_digest=artifact.artifact_digest,
            config=config,
        )
    view = (
        None
        if feature_transform is None
        else HyperliquidPartitionFeatureView(
            dataset, tape, artifact.artifact_digest, feature_transform, config
        )
    )
    return HyperliquidPartitionGymEnv(
        opening, config=config, exposure_grid=exposure_grid, feature_view=view
    )


def build_published_hyperliquid_partition_env(
    inputs: PublishedHyperliquidPartitionInputs,
    *,
    config: HyperliquidPartitionEpisodeConfig,
    exposure_grid: ExposureActionGrid,
    fit_features: bool = False,
    feature_transform: HyperliquidPartitionFeatureTransform | None = None,
) -> HyperliquidPartitionGymEnv:
    if type(inputs) is not PublishedHyperliquidPartitionInputs:
        raise ValueError(
            "hyperliquid_partition environment requires native published inputs"
        )
    return build_published_hyperliquid_partition_gym(
        dataset_artifact_root=inputs.dataset_artifact_root,
        expected_dataset_artifact_digest=inputs.expected_dataset_artifact_digest,
        tape_payload=inputs.tape.payload(),
        expected_tape_digest=inputs.expected_tape_digest,
        policy=inputs.policy,
        expected_policy_digest=inputs.expected_policy_digest,
        config=config,
        exposure_grid=exposure_grid,
        fit_features=fit_features,
        feature_transform=feature_transform,
    )


def _disjoint_destination(root: Path, *sources: Path) -> Path:
    root = Path(root).absolute()
    if ".." in root.parts or any(
        p.is_symlink() or p.is_junction() for p in root.parents
    ):
        raise ValueError(
            "hyperliquid_partition publication parent must be a regular path"
        )
    if root.exists() or root.is_symlink() or root.is_junction():
        raise FileExistsError(
            f"hyperliquid_partition destination already exists: {root}"
        )
    if not root.parent.is_dir():
        raise ValueError("hyperliquid_partition publication parent must exist")
    target = root.resolve()
    for source in sources:
        path = Path(source).resolve()
        if target.is_relative_to(path) or path.is_relative_to(target):
            raise ValueError(
                "hyperliquid_partition destination must not overlap pinned sources"
            )
    return root


def fit_published_hyperliquid_partition_ppo(
    root: Path,
    inputs: PublishedHyperliquidPartitionInputs,
    *,
    config: HyperliquidPartitionEpisodeConfig,
    exposure_grid: ExposureActionGrid,
    training_config: SharedPortfolioPPOConfig,
    use_fitted_features: bool = False,
) -> HyperliquidPartitionPPOBundleReceipt:
    if type(inputs) is not PublishedHyperliquidPartitionInputs:
        raise ValueError("hyperliquid_partition fit requires native published inputs")
    root = _disjoint_destination(root, inputs.dataset_artifact_root)
    env = build_published_hyperliquid_partition_env(
        inputs,
        config=config,
        exposure_grid=exposure_grid,
        fit_features=use_fitted_features,
    )
    return fit_hyperliquid_partition_ppo_bundle(
        root,
        env,
        expected_environment_digest=env.environment_digest,
        config=training_config,
    )


@dataclass(frozen=True, slots=True)
class HyperliquidPartitionComparisonPlan:
    training: PublishedHyperliquidPartitionInputs
    evaluation: PublishedHyperliquidPartitionInputs
    config: HyperliquidPartitionEpisodeConfig
    exposure_grid: ExposureActionGrid
    bundle_digest: str
    research_context_digest: str
    expected_implementation_digest: str
    expected_runtime_environment_digest: str
    training_config: SharedPortfolioPPOConfig
    use_fitted_features: bool = False

    def __post_init__(self) -> None:
        if (
            type(self.training) is not PublishedHyperliquidPartitionInputs
            or type(self.evaluation) is not PublishedHyperliquidPartitionInputs
            or type(self.config) is not HyperliquidPartitionEpisodeConfig
            or type(self.exposure_grid) is not ExposureActionGrid
            or type(self.training_config) is not SharedPortfolioPPOConfig
            or type(self.use_fitted_features) is not bool
        ):
            raise ValueError(
                "hyperliquid_partition comparison requires native declared contracts"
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
                "hyperliquid_partition comparison requires a strictly later separate Dataset"
            )
        for name in (
            "bundle_digest",
            "research_context_digest",
            "expected_implementation_digest",
            "expected_runtime_environment_digest",
        ):
            _pin(getattr(self, name), name)

    def payload(self) -> dict[str, object]:
        return {
            "schema": "published_hyperliquid_partition_comparison_plan_v1",
            "training": self.training.payload(),
            "evaluation": self.evaluation.payload(),
            "config": self.config.payload(),
            "exposure_grid": self.exposure_grid.payload(),
            "bundle_digest": self.bundle_digest,
            "research_context_digest": self.research_context_digest,
            "expected_implementation_digest": self.expected_implementation_digest,
            "expected_runtime_environment_digest": self.expected_runtime_environment_digest,
            "training_config": asdict(self.training_config),
            "use_fitted_features": self.use_fitted_features,
            "arms": ["flat_partition_cash", "hyperliquid_partition_ppo"],
            "objective": "settled_full_window_exact_equity_increment_v1",
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


@dataclass(frozen=True, slots=True)
class HyperliquidPartitionComparisonResult:
    plan_digest: str
    plan_bytes: bytes
    baseline: HyperliquidPartitionPolicyReplay
    candidate: HyperliquidPartitionPolicyReplay

    @property
    def comparison_delta(self) -> Fraction | None:
        if not (self.baseline.comparable and self.candidate.comparable):
            return None
        return self.candidate.total_reward - self.baseline.total_reward

    def payload(self) -> dict[str, object]:
        return {
            "schema": "published_hyperliquid_partition_comparison_result_v1",
            "plan_digest": self.plan_digest,
            "plan": strict_json_loads(self.plan_bytes.decode("utf-8")),
            "baseline": self.baseline.payload(),
            "candidate": self.candidate.payload(),
            "comparison_delta": None
            if self.comparison_delta is None
            else str(self.comparison_delta),
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def _require_plan(plan: HyperliquidPartitionComparisonPlan, digest: str) -> None:
    _pin(digest, "hyperliquid_partition comparison plan")
    if type(plan) is not HyperliquidPartitionComparisonPlan or plan.digest != digest:
        raise ValueError("hyperliquid_partition comparison plan digest mismatch")


def _require_provenance(plan: HyperliquidPartitionComparisonPlan) -> None:
    actual = build_candidate_run_provenance(
        research_context_digest=plan.research_context_digest
    )
    if (
        actual["implementation_digest"] != plan.expected_implementation_digest
        or actual["runtime_environment_digest"]
        != plan.expected_runtime_environment_digest
    ):
        raise ValueError(
            "hyperliquid_partition comparison implementation/runtime differs from plan"
        )


def run_published_hyperliquid_partition_comparison(
    plan: HyperliquidPartitionComparisonPlan,
    *,
    bundle_root: Path,
    expected_plan_digest: str,
) -> HyperliquidPartitionComparisonResult:
    _require_plan(plan, expected_plan_digest)
    _require_provenance(plan)
    training = build_published_hyperliquid_partition_env(
        plan.training,
        config=plan.config,
        exposure_grid=plan.exposure_grid,
        fit_features=plan.use_fitted_features,
    )
    evaluation = build_published_hyperliquid_partition_env(
        plan.evaluation,
        config=plan.config,
        exposure_grid=plan.exposure_grid,
        feature_transform=training.fitted_feature_transform,
    )
    policy = load_hyperliquid_partition_ppo_bundle(
        bundle_root,
        expected_digest=plan.bundle_digest,
        training_env=training,
        evaluation_env=evaluation,
        expected_evaluation_digest=evaluation.environment_digest,
        expected_training_config=plan.training_config,
    )
    flat = evaluation.flat_action
    baseline = replay_hyperliquid_partition_actor(evaluation, lambda _: flat)
    candidate = policy.replay_outcome()
    for raw in baseline.step_receipts:
        step = strict_json_loads(raw.decode("utf-8"))
        if type(step) is not dict or type(step.get("actor")) is not dict:
            raise ValueError("flat derivative baseline receipt differs")
        if step["actor"].get("submitted_order_ids") != []:
            raise ValueError("flat derivative baseline submitted an order")
    if (
        not baseline.comparable
        or baseline.final_equity_quote != evaluation.initial_quote
        or baseline.total_reward != 0
        or not baseline.full_window
        or not candidate.full_window
        or baseline.environment_digest != evaluation.environment_digest
        or candidate.environment_digest != evaluation.environment_digest
        or baseline.manifest_digest is not None
        or candidate.manifest_digest != plan.bundle_digest
        or (baseline.start_index, baseline.expected_end_index)
        != (candidate.start_index, candidate.expected_end_index)
    ):
        raise ValueError(
            "hyperliquid_partition comparison arms differ from pinned evaluation window"
        )
    _require_plan(plan, expected_plan_digest)
    _require_provenance(plan)
    return HyperliquidPartitionComparisonResult(
        expected_plan_digest, canonical_json_bytes(plan.payload()), baseline, candidate
    )


@dataclass(frozen=True, slots=True)
class PublishedHyperliquidPartitionComparison:
    root: Path
    result_digest: str
    result: HyperliquidPartitionComparisonResult


def publish_hyperliquid_partition_comparison(
    root: Path,
    plan: HyperliquidPartitionComparisonPlan,
    *,
    bundle_root: Path,
    expected_plan_digest: str,
) -> PublishedHyperliquidPartitionComparison:
    _require_plan(plan, expected_plan_digest)
    root = _disjoint_destination(
        root,
        plan.training.dataset_artifact_root,
        plan.evaluation.dataset_artifact_root,
        bundle_root,
    )
    result = run_published_hyperliquid_partition_comparison(
        plan, bundle_root=bundle_root, expected_plan_digest=expected_plan_digest
    )
    raw = canonical_json_bytes(result.payload())
    if len(raw) > _MAX_RESULT_BYTES:
        raise ValueError("hyperliquid_partition comparison result exceeds byte bound")
    digest = hashlib.sha256(raw).hexdigest()
    staging = Path(tempfile.mkdtemp(prefix=f".{root.name}.staging-", dir=root.parent))
    try:
        with (staging / "result.json").open("xb") as stream:
            if stream.write(raw) != len(raw):
                raise OSError("hyperliquid_partition result short write")
        atomic_rename_directory(staging, root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return PublishedHyperliquidPartitionComparison(root, digest, result)


def verify_hyperliquid_partition_comparison(
    root: Path,
    plan: HyperliquidPartitionComparisonPlan,
    *,
    bundle_root: Path,
    expected_plan_digest: str,
    expected_result_digest: str,
) -> HyperliquidPartitionComparisonResult:
    _require_plan(plan, expected_plan_digest)
    _pin(expected_result_digest, "hyperliquid_partition comparison result")
    root = Path(root)
    if (
        ".." in root.parts
        or any(p.is_symlink() or p.is_junction() for p in root.parents)
        or root.is_symlink()
        or root.is_junction()
        or not root.is_dir()
    ):
        raise ValueError("hyperliquid_partition result requires a regular directory")
    seen = False
    for path in root.iterdir():
        if path.name != "result.json" or seen:
            raise ValueError(
                "hyperliquid_partition comparison result member roster differs"
            )
        seen = True
    if not seen:
        raise ValueError(
            "hyperliquid_partition comparison result member roster differs"
        )
    raw = read_regular_file_snapshot(
        root / "result.json",
        field="hyperliquid_partition comparison result",
        max_bytes=_MAX_RESULT_BYTES,
    )
    if hashlib.sha256(raw).hexdigest() != expected_result_digest:
        raise ValueError("hyperliquid_partition comparison result digest mismatch")
    result = run_published_hyperliquid_partition_comparison(
        plan, bundle_root=bundle_root, expected_plan_digest=expected_plan_digest
    )
    if canonical_json_bytes(result.payload()) != raw:
        raise ValueError(
            "hyperliquid_partition comparison result differs from deterministic replay"
        )
    return result
