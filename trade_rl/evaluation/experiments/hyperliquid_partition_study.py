"""Registered partition seed cohorts over the existing M2 publication store.

Preparation checks artifacts without loading models. One execution attempt
retains each actual comparison and a complete or invalid-endpoint summary.
No economic, unused-data or final-evaluation authorization is granted.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.evaluation.experiments._json_io import (
    bounded_m2_json_bytes,
    read_m2_json_snapshot,
)
from trade_rl.evaluation.experiments.contracts._common import (
    contract_non_negative_int,
    contract_non_negative_int_tuple,
)
from trade_rl.evaluation.experiments.contracts.research import StudyResearchContext
from trade_rl.evaluation.experiments.hyperliquid_partition_study_samples import (
    MAX_SEEDS,
    HyperliquidPartitionSeedSample,
    hyperliquid_partition_seed_sample,
    require_seed_budget,
    summarize_hyperliquid_partition_samples,
)
from trade_rl.evaluation.experiments.store import StudyStore, _pinned_publication_parent
from trade_rl.evaluation.runs import build_candidate_run_provenance
from trade_rl.evaluation.runs.hyperliquid_partition_published import (
    HyperliquidPartitionComparisonPlan,
    build_published_hyperliquid_partition_env,
    run_published_hyperliquid_partition_comparison,
)
from trade_rl.simulation.product_accounts.event import _digest as _pin
from trade_rl.strategies.rl.hyperliquid_partition_bundle import (
    verify_hyperliquid_partition_ppo_bundle_inputs,
)

_LOCK = ".mutation.lock"


@dataclass(frozen=True, slots=True)
class HyperliquidPartitionSeedBundle:
    seed: int
    bundle_digest: str

    def __post_init__(self) -> None:
        contract_non_negative_int(self.seed, field="PPO seed")
        if self.seed > 2**32 - 1:
            raise ValueError(
                "hyperliquid_partition PPO seed exceeds runtime seed range"
            )
        _pin(self.bundle_digest, "hyperliquid_partition seed bundle")


@dataclass(frozen=True, slots=True)
class HyperliquidPartitionStudyPlan:
    comparison: HyperliquidPartitionComparisonPlan
    research_context: StudyResearchContext
    seed_bundles: tuple[HyperliquidPartitionSeedBundle, ...]
    n_bootstrap: int
    bootstrap_seed: int
    block_size_events: int

    def __post_init__(self) -> None:
        if (
            type(self.comparison) is not HyperliquidPartitionComparisonPlan
            or type(self.research_context) is not StudyResearchContext
            or type(self.seed_bundles) is not tuple
            or not 2 <= len(self.seed_bundles) <= MAX_SEEDS
            or any(
                type(b) is not HyperliquidPartitionSeedBundle for b in self.seed_bundles
            )
        ):
            raise ValueError("invalid hyperliquid_partition Study seed plan")
        seeds = contract_non_negative_int_tuple(
            tuple(b.seed for b in self.seed_bundles), field="PPO seeds", minimum_items=2
        )
        if (
            len({b.bundle_digest for b in self.seed_bundles}) != len(seeds)
            or self.comparison.training_config.ppo_seed != seeds[0]
            or self.comparison.training_config.reset_seed in seeds
            or self.comparison.bundle_digest != self.seed_bundles[0].bundle_digest
            or self.comparison.research_context_digest != self.research_context.digest
        ):
            raise ValueError(
                "hyperliquid_partition Study seed, bundle or research context differs"
            )
        require_seed_budget(
            seeds=len(seeds),
            intervals=len(self.comparison.evaluation.tape.events) - 1,
            n_bootstrap=self.n_bootstrap,
            bootstrap_seed=self.bootstrap_seed,
            block_size_events=self.block_size_events,
        )

    def comparison_for_seed(self, seed: int) -> HyperliquidPartitionComparisonPlan:
        contract_non_negative_int(seed, field="PPO seed")
        for item in self.seed_bundles:
            if item.seed == seed:
                return replace(
                    self.comparison,
                    bundle_digest=item.bundle_digest,
                    training_config=replace(
                        self.comparison.training_config, ppo_seed=seed
                    ),
                )
        raise ValueError("seed is not in registered hyperliquid_partition Study roster")

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_local_partition_seed_study_plan_v1",
            "scope": "development_software_only",
            "comparison_template": self.comparison.payload(),
            "research_context": self.research_context.to_payload(),
            "seed_bundles": [asdict(b) for b in self.seed_bundles],
            "n_bootstrap": self.n_bootstrap,
            "bootstrap_seed": self.bootstrap_seed,
            "block_size_events": self.block_size_events,
            "analysis": "median_seed_paired_fixed_capital_event_increment_bootstrap_v1",
            "final_evaluation_authorized": False,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def _require_plan(plan: HyperliquidPartitionStudyPlan, expected: str) -> None:
    _pin(expected, "hyperliquid_partition Study plan")
    if type(plan) is not HyperliquidPartitionStudyPlan or plan.digest != expected:
        raise ValueError("hyperliquid_partition Study plan digest mismatch")


def _require_provenance(plan: HyperliquidPartitionStudyPlan) -> None:
    p = build_candidate_run_provenance(
        research_context_digest=plan.research_context.digest
    )
    if (
        p["implementation_digest"] != plan.comparison.expected_implementation_digest
        or p["runtime_environment_digest"]
        != plan.comparison.expected_runtime_environment_digest
    ):
        raise ValueError("hyperliquid_partition Study implementation/runtime differs")


def _absolute(path: Path) -> Path:
    if not isinstance(path, Path):
        raise ValueError("hyperliquid_partition Study requires native paths")
    path = path.absolute()
    if ".." in path.parts or any(
        p.is_symlink() or p.is_junction() for p in (path, *path.parents)
    ):
        raise ValueError(
            "hyperliquid_partition Study path has linked ancestor or parent traversal"
        )
    return path


def _overlap(a: Path, b: Path) -> bool:
    return a.is_relative_to(b) or b.is_relative_to(a)


def _paths(
    root: Path, plan: HyperliquidPartitionStudyPlan, roots: tuple[Path, ...]
) -> tuple[Path, tuple[Path, ...]]:
    root = _absolute(root)
    if type(roots) is not tuple or len(roots) != len(plan.seed_bundles):
        raise ValueError("hyperliquid_partition Study bundle root roster differs")
    bundles = tuple(_absolute(p) for p in roots)
    datasets = tuple(
        _absolute(p)
        for p in (
            plan.comparison.training.dataset_artifact_root,
            plan.comparison.evaluation.dataset_artifact_root,
        )
    )
    sources = (*bundles, *datasets)
    if any(
        _overlap(a, b) for i, a in enumerate(sources) for b in sources[i + 1 :]
    ) or any(_overlap(root, p) for p in sources):
        raise ValueError(
            "hyperliquid_partition Study source and output roots must be disjoint"
        )
    return root, bundles


def _preflight(plan: HyperliquidPartitionStudyPlan, roots: tuple[Path, ...]) -> str:
    """Admit every registered bundle without model load or evaluation."""
    _require_provenance(plan)
    c = plan.comparison
    training = build_published_hyperliquid_partition_env(
        c.training,
        config=c.config,
        exposure_grid=c.exposure_grid,
        fit_features=c.use_fitted_features,
    )
    evaluation = build_published_hyperliquid_partition_env(
        c.evaluation,
        config=c.config,
        exposure_grid=c.exposure_grid,
        feature_transform=training.fitted_feature_transform,
    )
    for item, root in zip(plan.seed_bundles, roots, strict=True):
        verify_hyperliquid_partition_ppo_bundle_inputs(
            root,
            expected_digest=item.bundle_digest,
            training_env=training,
            evaluation_env=evaluation,
            expected_evaluation_digest=evaluation.environment_digest,
            expected_training_config=plan.comparison_for_seed(
                item.seed
            ).training_config,
        )
    _require_provenance(plan)
    return evaluation.environment_digest


def _plan_record(plan: HyperliquidPartitionStudyPlan) -> dict[str, object]:
    return {
        "schema": "hyperliquid_local_partition_prepared_study_v1",
        "plan_digest": plan.digest,
        "plan": plan.payload(),
    }


def _started_record(plan: HyperliquidPartitionStudyPlan) -> dict[str, object]:
    return {
        "schema": "hyperliquid_local_partition_study_started_v1",
        "plan_digest": plan.digest,
    }


def _members(root: Path, expected: set[str]) -> None:
    seen = set()
    for item in root.iterdir():
        if item.name not in expected:
            raise ValueError(
                "hyperliquid_partition Study has unexpected members or already started"
            )
        seen.add(item.name)
    if seen != expected:
        raise ValueError("hyperliquid_partition Study member roster differs")


def _read_exact(path: Path, payload: object, *, field: str) -> None:
    if read_m2_json_snapshot(path, field=field) != canonical_json_bytes(payload):
        raise ValueError(f"{field} differs from replayed or pinned evidence")


@contextmanager
def _locked(root: Path, *, write: bool) -> Iterator[StudyStore]:
    if not root.is_dir() or not (root / _LOCK).is_file() or (root / _LOCK).is_symlink():
        raise ValueError(
            "hyperliquid_partition Study requires existing committed root and lock"
        )
    with _pinned_publication_parent(root) as (parent, check):
        store = StudyStore(parent)
        gate = (
            store.mutation_lock()
            if write
            else store._publication_read_lock(blocking=True)
        )
        with gate:
            check()
            yield store
            check()


def prepare_hyperliquid_partition_study(
    root: Path,
    plan: HyperliquidPartitionStudyPlan,
    *,
    bundle_roots: tuple[Path, ...],
    expected_plan_digest: str,
) -> str:
    _require_plan(plan, expected_plan_digest)
    root, roots = _paths(root, plan, bundle_roots)
    if root.exists():
        raise FileExistsError(f"hyperliquid_partition Study already exists: {root}")
    if not root.parent.is_dir():
        raise ValueError("hyperliquid_partition Study parent must exist")
    _preflight(plan, roots)
    _require_plan(plan, expected_plan_digest)
    with _pinned_publication_parent(root.parent) as (parent, check):
        check()
        target = parent / root.name
        target.mkdir(exist_ok=False)
        with _pinned_publication_parent(target) as (pinned, check_target):
            store = StudyStore(pinned)
            with store.mutation_lock():
                _members(store.root, {_LOCK})
                store.publish_json_once("plan.json", _plan_record(plan))
                check_target()
                check()
    return plan.digest


@dataclass(frozen=True, slots=True)
class HyperliquidPartitionStudyOutcome:
    summary_bytes: bytes

    @property
    def summary(self) -> dict[str, Any]:
        try:
            value = strict_json_loads(self.summary_bytes.decode("utf-8"))
            if (
                type(value) is not dict
                or canonical_json_bytes(value) != self.summary_bytes
            ):
                raise ValueError("noncanonical partition Study summary")
        except (ValueError, TypeError, UnicodeError, RecursionError) as error:
            raise ValueError("invalid partition Study summary") from error
        return value

    @property
    def summary_digest(self) -> str:
        return sha256(self.summary_bytes).hexdigest()


def _seed_path(seed: int) -> str:
    return f"seeds/{seed:010d}.json"


def _collect(
    plan: HyperliquidPartitionStudyPlan,
    roots: tuple[Path, ...],
    store: StudyStore,
    *,
    verify: bool,
    expected_environment_digest: str,
) -> HyperliquidPartitionStudyOutcome:
    samples: list[HyperliquidPartitionSeedSample] = []
    references = []
    baseline_digest: str | None = None
    financial_digest: str | None = None
    c = plan.comparison
    tape = c.evaluation.tape
    for item, root in zip(plan.seed_bundles, roots, strict=True):
        per_seed = plan.comparison_for_seed(item.seed)
        result = run_published_hyperliquid_partition_comparison(
            per_seed, bundle_root=root, expected_plan_digest=per_seed.digest
        )
        if (
            result.plan_digest != per_seed.digest
            or result.plan_bytes != canonical_json_bytes(per_seed.payload())
            or result.candidate.manifest_digest != item.bundle_digest
            or result.baseline.environment_digest != expected_environment_digest
            or result.candidate.environment_digest != expected_environment_digest
        ):
            raise ValueError("partition seed result differs from registered plan")
        sample = hyperliquid_partition_seed_sample(
            item.seed,
            result.candidate,
            result.baseline,
            tape=tape,
            policy=c.evaluation.policy,
            config=c.config,
            exposure_grid=c.exposure_grid,
            expected_environment_digest=expected_environment_digest,
            published_dataset_artifact_digest=c.evaluation.expected_dataset_artifact_digest,
        )
        if result.comparison_delta != sample.comparison_delta:
            raise ValueError("partition seed paired result differs")
        # Both step digests and the terminal digest were regenerated by the
        # native sample verifier. No feature-dependent environment digest
        # belongs in this otherwise complete financial identity.
        flat = result.baseline
        financial = content_digest(
            {
                "schema": "hyperliquid_local_partition_flat_financial_path_v1",
                "actions": [list(a) for a in flat.actions],
                "step_digests": list(flat.step_digests),
                "terminal_state_digest": flat.terminal_state_digest,
                "start_index": flat.start_index,
                "end_index": flat.end_index,
                "expected_end_index": flat.expected_end_index,
                "total_reward": str(flat.total_reward),
                "final_equity_quote": str(flat.final_equity_quote),
                "settlement_complete": flat.settlement_complete,
            }
        )
        if baseline_digest is None:
            baseline_digest = sample.baseline_digest
            financial_digest = financial
        elif baseline_digest != sample.baseline_digest or financial_digest != financial:
            raise ValueError("partition seed baselines differ")
        path = _seed_path(item.seed)
        if verify:
            _read_exact(
                store.root / path,
                result.payload(),
                field="hyperliquid_partition seed result",
            )
        else:
            payload = result.payload()
            bounded_m2_json_bytes(
                canonical_json_bytes(payload), field="partition seed result"
            )
            store.publish_json_once(path, payload)
        samples.append(sample)
        references.append(
            {"seed": item.seed, "path": path, "result_digest": result.digest}
        )
    summary = summarize_hyperliquid_partition_samples(
        tape,
        tuple(samples),
        n_bootstrap=plan.n_bootstrap,
        bootstrap_seed=plan.bootstrap_seed,
        block_size_events=plan.block_size_events,
    )
    _require_provenance(plan)
    return HyperliquidPartitionStudyOutcome(
        canonical_json_bytes(
            {
                "schema": "hyperliquid_local_partition_seed_study_summary_v2",
                "scope": "development_software_only",
                "plan_digest": plan.digest,
                "flat_partition_baseline_digest": baseline_digest,
                "flat_partition_financial_digest": financial_digest,
                "results": references,
                "final_evaluation_authorized": False,
                **summary,
            }
        )
    )


def run_hyperliquid_partition_study(
    root: Path,
    plan: HyperliquidPartitionStudyPlan,
    *,
    bundle_roots: tuple[Path, ...],
    expected_plan_digest: str,
) -> HyperliquidPartitionStudyOutcome:
    _require_plan(plan, expected_plan_digest)
    root, roots = _paths(root, plan, bundle_roots)
    with _locked(root, write=True) as store:
        _members(store.root, {"plan.json", _LOCK})
        _read_exact(
            store.root / "plan.json",
            _plan_record(plan),
            field="hyperliquid_partition Study plan",
        )
        environment_digest = _preflight(plan, roots)
        _require_plan(plan, expected_plan_digest)
        store.publish_json_once("started.json", _started_record(plan))
        try:
            result = _collect(
                plan,
                roots,
                store,
                verify=False,
                expected_environment_digest=environment_digest,
            )
            _require_plan(plan, expected_plan_digest)
            bounded_m2_json_bytes(result.summary_bytes, field="partition Study summary")
            store.publish_json_once("summary.json", result.summary)
        except BaseException as error:
            try:
                store.publish_json_once(
                    "failed.json",
                    {
                        "schema": "hyperliquid_local_partition_study_failure_v1",
                        "plan_digest": plan.digest,
                        "error_type": type(error).__name__,
                    },
                )
            except BaseException as secondary:
                error.add_note(
                    f"hyperliquid_partition failure journal publication failed: {type(secondary).__name__}"
                )
            raise
        return result


def verify_hyperliquid_partition_study(
    root: Path,
    plan: HyperliquidPartitionStudyPlan,
    *,
    bundle_roots: tuple[Path, ...],
    expected_plan_digest: str,
    expected_summary_digest: str,
) -> HyperliquidPartitionStudyOutcome:
    _require_plan(plan, expected_plan_digest)
    _pin(expected_summary_digest, "hyperliquid_partition Study summary")
    root, roots = _paths(root, plan, bundle_roots)
    with _locked(root, write=False) as store:
        _members(
            store.root, {"plan.json", _LOCK, "started.json", "seeds", "summary.json"}
        )
        seed_root = store.root / "seeds"
        if seed_root.is_symlink() or seed_root.is_junction() or not seed_root.is_dir():
            raise ValueError(
                "hyperliquid_partition Study seeds require a regular directory"
            )
        _members(seed_root, {Path(_seed_path(b.seed)).name for b in plan.seed_bundles})
        _read_exact(
            store.root / "plan.json",
            _plan_record(plan),
            field="hyperliquid_partition Study plan",
        )
        _read_exact(
            store.root / "started.json",
            _started_record(plan),
            field="hyperliquid_partition Study start",
        )
        raw = read_m2_json_snapshot(
            store.root / "summary.json", field="hyperliquid_partition Study summary"
        )
        if sha256(raw).hexdigest() != expected_summary_digest:
            raise ValueError("hyperliquid_partition Study summary digest differs")
        environment_digest = _preflight(plan, roots)
        result = _collect(
            plan,
            roots,
            store,
            verify=True,
            expected_environment_digest=environment_digest,
        )
        _require_plan(plan, expected_plan_digest)
        if result.summary_bytes != raw:
            raise ValueError(
                "hyperliquid_partition Study summary differs from replayed evidence"
            )
        return result
