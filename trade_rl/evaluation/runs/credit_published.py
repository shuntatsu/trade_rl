"""Published-only credit PPO fit and bounded, exact two-arm software evidence.

Time separation and content verification do not establish unused-data or
economic research authority. No market access, model refit, evaluation-feature
fit or second ledger is part of the comparison.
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
from trade_rl.evaluation.credit_dataset import build_published_credit_gym
from trade_rl.evaluation.runs.provenance import build_candidate_run_provenance
from trade_rl.simulation.product_accounts.credit_event import CreditEventPolicy, _pin
from trade_rl.simulation.product_accounts.credit_margin import CreditLimitPolicy
from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape
from trade_rl.simulation.stateful.credit_session import CreditTargetSessionConfig
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid
from trade_rl.strategies.rl.credit_bundle import (
    CreditPPOBundleReceipt,
    fit_credit_ppo_bundle,
    load_credit_ppo_bundle,
)
from trade_rl.strategies.rl.credit_env import CreditPortfolioGymEnv
from trade_rl.strategies.rl.credit_features import CreditFeatureTransform
from trade_rl.strategies.rl.credit_replay import CreditPolicyReplay, replay_credit_actor
from trade_rl.strategies.rl.portfolio_training import SharedPortfolioPPOConfig

_MAX_RESULT_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class PublishedCreditInputs:
    dataset_artifact_root: Path
    expected_dataset_artifact_digest: str
    tape: CreditEventTape
    expected_tape_digest: str
    policy: CreditEventPolicy

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_artifact_root, Path):
            raise ValueError("credit Dataset root must be a Path")
        _pin(self.expected_dataset_artifact_digest, "Dataset artifact")
        _pin(self.expected_tape_digest, "credit tape")
        if (
            type(self.tape) is not CreditEventTape
            or self.tape.digest != self.expected_tape_digest
        ):
            raise ValueError("published credit tape digest differs")
        self.tape.require_policy(self.policy)

    def payload(self) -> dict[str, object]:
        first, last = self.tape.events[0], self.tape.events[-1]
        return {
            "dataset_artifact_digest": self.expected_dataset_artifact_digest,
            "dataset_id": first.dataset_id,
            "tape_digest": self.expected_tape_digest,
            "policy_digest": self.policy.digest,
            "start_index": first.index,
            "end_index": last.index,
            "start_time_ns": first.timestamp_ns,
            "end_time_ns": last.timestamp_ns,
        }


def build_published_credit_env(
    inputs: PublishedCreditInputs,
    *,
    limits: CreditLimitPolicy,
    config: CreditTargetSessionConfig,
    exposure_grid: ExposureActionGrid,
    fit_features: bool = False,
    feature_transform: CreditFeatureTransform | None = None,
) -> CreditPortfolioGymEnv:
    if type(inputs) is not PublishedCreditInputs:
        raise ValueError("credit environment requires native published inputs")
    return build_published_credit_gym(
        dataset_artifact_root=inputs.dataset_artifact_root,
        expected_dataset_artifact_digest=inputs.expected_dataset_artifact_digest,
        tape_payload=inputs.tape.payload(),
        expected_tape_digest=inputs.expected_tape_digest,
        policy=inputs.policy,
        limits=limits,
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
        raise ValueError("credit publication parent must be a regular path")
    if root.exists() or root.is_symlink() or root.is_junction():
        raise FileExistsError(f"credit destination already exists: {root}")
    if not root.parent.is_dir():
        raise ValueError("credit publication parent must exist")
    target = root.resolve()
    for source in sources:
        path = Path(source).resolve()
        if target.is_relative_to(path) or path.is_relative_to(target):
            raise ValueError("credit destination must not overlap pinned sources")
    return root


def fit_published_credit_ppo(
    root: Path,
    inputs: PublishedCreditInputs,
    *,
    limits: CreditLimitPolicy,
    config: CreditTargetSessionConfig,
    exposure_grid: ExposureActionGrid,
    training_config: SharedPortfolioPPOConfig,
    use_fitted_features: bool = False,
) -> CreditPPOBundleReceipt:
    if type(inputs) is not PublishedCreditInputs:
        raise ValueError("credit fit requires native published inputs")
    root = _disjoint_destination(root, inputs.dataset_artifact_root)
    env = build_published_credit_env(
        inputs,
        limits=limits,
        config=config,
        exposure_grid=exposure_grid,
        fit_features=use_fitted_features,
    )
    return fit_credit_ppo_bundle(
        root,
        env,
        expected_environment_digest=env.environment_digest,
        config=training_config,
    )


@dataclass(frozen=True, slots=True)
class CreditComparisonPlan:
    training: PublishedCreditInputs
    evaluation: PublishedCreditInputs
    limits: CreditLimitPolicy
    config: CreditTargetSessionConfig
    exposure_grid: ExposureActionGrid
    bundle_digest: str
    research_context_digest: str
    expected_implementation_digest: str
    expected_runtime_environment_digest: str
    training_config: SharedPortfolioPPOConfig
    use_fitted_features: bool = False

    def __post_init__(self) -> None:
        if (
            type(self.training) is not PublishedCreditInputs
            or type(self.evaluation) is not PublishedCreditInputs
            or type(self.limits) is not CreditLimitPolicy
            or type(self.config) is not CreditTargetSessionConfig
            or self.config.risk_config is None
            or type(self.exposure_grid) is not ExposureActionGrid
            or type(self.training_config) is not SharedPortfolioPPOConfig
            or type(self.use_fitted_features) is not bool
        ):
            raise ValueError("credit comparison requires native declared contracts")
        if (
            self.training.tape.events[-1].timestamp_ns
            >= self.evaluation.tape.events[0].timestamp_ns
            or self.training.tape.events[0].dataset_id
            == self.evaluation.tape.events[0].dataset_id
            or self.training.expected_dataset_artifact_digest
            == self.evaluation.expected_dataset_artifact_digest
        ):
            raise ValueError(
                "credit comparison requires a strictly later separate Dataset"
            )
        if (
            self.training.policy.binance_hourly_interest
            != self.evaluation.policy.binance_hourly_interest
            or self.training.policy.binance_order_execution
            != self.evaluation.policy.binance_order_execution
        ):
            raise ValueError("credit comparison interest mode differs")
        for name in (
            "bundle_digest",
            "research_context_digest",
            "expected_implementation_digest",
            "expected_runtime_environment_digest",
        ):
            _pin(getattr(self, name), name)

    def payload(self) -> dict[str, object]:
        return {
            "schema": "published_credit_comparison_plan_v1",
            "training": self.training.payload(),
            "evaluation": self.evaluation.payload(),
            "limits_digest": self.limits.digest,
            "config": self.config.payload(),
            "exposure_grid": self.exposure_grid.payload(),
            "bundle_digest": self.bundle_digest,
            "research_context_digest": self.research_context_digest,
            "expected_implementation_digest": self.expected_implementation_digest,
            "expected_runtime_environment_digest": self.expected_runtime_environment_digest,
            "training_config": asdict(self.training_config),
            "use_fitted_features": self.use_fitted_features,
            "arms": ["cash", "credit_ppo"],
            "objective": "settled_full_window_exact_equity_increment_v1",
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


@dataclass(frozen=True, slots=True)
class CreditComparisonResult:
    """Native result projection, not admission of arbitrary receipt bytes.

    payload() decodes the recorded objects; digest additionally canonicalizes
    that projection and classifies serialization recursion as ValueError.
    Callers serializing arbitrary projections directly own their error boundary.
    Published evidence is verified against deterministic replay, not this type
    or a digest of an independently constructed result alone.
    """

    plan_digest: str
    plan_bytes: bytes
    baseline: CreditPolicyReplay
    candidate: CreditPolicyReplay

    @property
    def comparison_delta(self) -> Fraction | None:
        if not (self.baseline.comparable and self.candidate.comparable):
            return None
        return self.candidate.total_reward - self.baseline.total_reward

    def payload(self) -> dict[str, object]:
        try:
            plan = strict_json_loads(self.plan_bytes.decode("utf-8"))
        except RecursionError as error:
            raise ValueError(
                "credit comparison plan exceeds JSON recursion limit"
            ) from error
        if type(plan) is not dict:
            raise ValueError("credit comparison plan must be a JSON object")
        return {
            "schema": "published_credit_comparison_result_v1",
            "plan_digest": self.plan_digest,
            "plan": plan,
            "baseline": self.baseline.payload(),
            "candidate": self.candidate.payload(),
            "comparison_delta": None
            if self.comparison_delta is None
            else str(self.comparison_delta),
        }

    @property
    def digest(self) -> str:
        payload = self.payload()
        try:
            return content_digest(payload)
        except RecursionError as error:
            raise ValueError(
                "credit comparison result exceeds canonical JSON recursion limit"
            ) from error


def _require_plan(plan: CreditComparisonPlan, digest: str) -> None:
    _pin(digest, "credit comparison plan")
    if type(plan) is not CreditComparisonPlan or plan.digest != digest:
        raise ValueError("credit comparison plan digest mismatch")


def _require_provenance(plan: CreditComparisonPlan) -> None:
    actual = build_candidate_run_provenance(
        research_context_digest=plan.research_context_digest
    )
    if (
        actual["implementation_digest"] != plan.expected_implementation_digest
        or actual["runtime_environment_digest"]
        != plan.expected_runtime_environment_digest
    ):
        raise ValueError("credit comparison implementation/runtime differs from plan")


def run_published_credit_comparison(
    plan: CreditComparisonPlan,
    *,
    bundle_root: Path,
    expected_plan_digest: str,
) -> CreditComparisonResult:
    _require_plan(plan, expected_plan_digest)
    _require_provenance(plan)
    training = build_published_credit_env(
        plan.training,
        limits=plan.limits,
        config=plan.config,
        exposure_grid=plan.exposure_grid,
        fit_features=plan.use_fitted_features,
    )
    evaluation = build_published_credit_env(
        plan.evaluation,
        limits=plan.limits,
        config=plan.config,
        exposure_grid=plan.exposure_grid,
        feature_transform=training.fitted_feature_transform,
    )
    policy = load_credit_ppo_bundle(
        bundle_root,
        expected_digest=plan.bundle_digest,
        training_env=training,
        evaluation_env=evaluation,
        expected_evaluation_digest=evaluation.environment_digest,
        expected_training_config=plan.training_config,
    )
    flat = evaluation.flat_action
    baseline = replay_credit_actor(evaluation, lambda _: flat, require_settled=True)
    candidate = policy.replay_outcome()
    if (
        not baseline.comparable
        or baseline.total_reward != 0
        or baseline.final_equity_quote != plan.config.initial_quote
        or baseline.environment_digest != evaluation.environment_digest
        or candidate.environment_digest != evaluation.environment_digest
        or baseline.manifest_digest is not None
        or candidate.manifest_digest != plan.bundle_digest
        or (baseline.start_index, baseline.expected_end_index)
        != (candidate.start_index, candidate.expected_end_index)
    ):
        raise ValueError("credit comparison arms differ from pinned evaluation window")
    _require_plan(plan, expected_plan_digest)
    _require_provenance(plan)
    return CreditComparisonResult(
        expected_plan_digest, canonical_json_bytes(plan.payload()), baseline, candidate
    )


@dataclass(frozen=True, slots=True)
class PublishedCreditComparison:
    root: Path
    result_digest: str
    result: CreditComparisonResult


def publish_credit_comparison(
    root: Path,
    plan: CreditComparisonPlan,
    *,
    bundle_root: Path,
    expected_plan_digest: str,
) -> PublishedCreditComparison:
    _require_plan(plan, expected_plan_digest)
    root = _disjoint_destination(
        root,
        plan.training.dataset_artifact_root,
        plan.evaluation.dataset_artifact_root,
        bundle_root,
    )
    result = run_published_credit_comparison(
        plan, bundle_root=bundle_root, expected_plan_digest=expected_plan_digest
    )
    raw = canonical_json_bytes(result.payload())
    if len(raw) > _MAX_RESULT_BYTES:
        raise ValueError("credit comparison result exceeds byte bound")
    digest = hashlib.sha256(raw).hexdigest()
    staging = Path(tempfile.mkdtemp(prefix=f".{root.name}.staging-", dir=root.parent))
    try:
        with (staging / "result.json").open("xb") as stream:
            if stream.write(raw) != len(raw):
                raise OSError("credit result short write")
        atomic_rename_directory(staging, root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return PublishedCreditComparison(root, digest, result)


def verify_credit_comparison(
    root: Path,
    plan: CreditComparisonPlan,
    *,
    bundle_root: Path,
    expected_plan_digest: str,
    expected_result_digest: str,
) -> CreditComparisonResult:
    _require_plan(plan, expected_plan_digest)
    _pin(expected_result_digest, "credit comparison result")
    root = Path(root)
    if root.is_symlink() or root.is_junction() or not root.is_dir():
        raise ValueError("credit result requires a regular directory")
    seen = False
    for path in root.iterdir():
        if path.name != "result.json" or seen:
            raise ValueError("credit comparison result member roster differs")
        seen = True
    if not seen:
        raise ValueError("credit comparison result member roster differs")
    raw = read_regular_file_snapshot(
        root / "result.json",
        field="credit comparison result",
        max_bytes=_MAX_RESULT_BYTES,
    )
    if hashlib.sha256(raw).hexdigest() != expected_result_digest:
        raise ValueError("credit comparison result digest mismatch")
    result = run_published_credit_comparison(
        plan, bundle_root=bundle_root, expected_plan_digest=expected_plan_digest
    )
    if canonical_json_bytes(result.payload()) != raw:
        raise ValueError("credit comparison result differs from deterministic replay")
    return result
