"""Registered credit seed cohorts over the existing M2 publication store.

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
from trade_rl.evaluation.experiments._json_io import read_m2_json_snapshot
from trade_rl.evaluation.experiments.contracts._common import (
    contract_non_negative_int,
    contract_non_negative_int_tuple,
)
from trade_rl.evaluation.experiments.contracts.research import StudyResearchContext
from trade_rl.evaluation.experiments.credit_study_samples import (
    MAX_SEEDS,
    CreditSeedSample,
    credit_event_rewards,
    credit_seed_sample,
    require_seed_budget,
    summarize_credit_samples,
)
from trade_rl.evaluation.experiments.store import StudyStore, _pinned_publication_parent
from trade_rl.evaluation.runs import build_candidate_run_provenance
from trade_rl.evaluation.runs.credit_published import (
    CreditComparisonPlan,
    build_published_credit_env,
    run_published_credit_comparison,
)
from trade_rl.simulation.product_accounts.credit_event import _pin
from trade_rl.strategies.rl.credit_bundle import verify_credit_ppo_bundle_inputs

_LOCK = ".mutation.lock"


@dataclass(frozen=True, slots=True)
class CreditSeedBundle:
    seed: int
    bundle_digest: str

    def __post_init__(self) -> None:
        contract_non_negative_int(self.seed, field="PPO seed")
        if self.seed > 2**32 - 1:
            raise ValueError("credit PPO seed exceeds runtime seed range")
        _pin(self.bundle_digest, "credit seed bundle")


@dataclass(frozen=True, slots=True)
class CreditStudyPlan:
    comparison: CreditComparisonPlan
    research_context: StudyResearchContext
    seed_bundles: tuple[CreditSeedBundle, ...]
    n_bootstrap: int
    bootstrap_seed: int
    block_size_events: int

    def __post_init__(self) -> None:
        if (
            type(self.comparison) is not CreditComparisonPlan
            or type(self.research_context) is not StudyResearchContext
            or type(self.seed_bundles) is not tuple
            or not 2 <= len(self.seed_bundles) <= MAX_SEEDS
            or any(type(b) is not CreditSeedBundle for b in self.seed_bundles)
        ):
            raise ValueError("invalid credit Study seed plan")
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
            raise ValueError("credit Study seed, bundle or research context differs")
        require_seed_budget(
            seeds=len(seeds),
            intervals=len(self.comparison.evaluation.tape.events) - 1,
            n_bootstrap=self.n_bootstrap,
            bootstrap_seed=self.bootstrap_seed,
            block_size_events=self.block_size_events,
        )

    def comparison_for_seed(self, seed: int) -> CreditComparisonPlan:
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
        raise ValueError("seed is not in registered credit Study roster")

    def payload(self) -> dict[str, object]:
        return {
            "schema": "local_credit_seed_study_plan_v1",
            "scope": "development_software_only",
            "comparison_template": self.comparison.payload(),
            "research_context": self.research_context.to_payload(),
            "seed_bundles": [asdict(b) for b in self.seed_bundles],
            "n_bootstrap": self.n_bootstrap,
            "bootstrap_seed": self.bootstrap_seed,
            "block_size_events": self.block_size_events,
            "analysis": "median_seed_fixed_capital_event_increment_bootstrap_v1",
            "final_evaluation_authorized": False,
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def _require_plan(plan: CreditStudyPlan, expected: str) -> None:
    _pin(expected, "credit Study plan")
    if type(plan) is not CreditStudyPlan or plan.digest != expected:
        raise ValueError("credit Study plan digest mismatch")


def _require_provenance(plan: CreditStudyPlan) -> None:
    p = build_candidate_run_provenance(
        research_context_digest=plan.research_context.digest
    )
    if (
        p["implementation_digest"] != plan.comparison.expected_implementation_digest
        or p["runtime_environment_digest"]
        != plan.comparison.expected_runtime_environment_digest
    ):
        raise ValueError("credit Study implementation/runtime differs")


def _absolute(path: Path) -> Path:
    if not isinstance(path, Path):
        raise ValueError("credit Study requires native paths")
    path = path.absolute()
    if ".." in path.parts or any(
        p.is_symlink() or p.is_junction() for p in (path, *path.parents)
    ):
        raise ValueError("credit Study path has linked ancestor or parent traversal")
    return path


def _overlap(a: Path, b: Path) -> bool:
    return a.is_relative_to(b) or b.is_relative_to(a)


def _paths(
    root: Path, plan: CreditStudyPlan, roots: tuple[Path, ...]
) -> tuple[Path, tuple[Path, ...]]:
    root = _absolute(root)
    if type(roots) is not tuple or len(roots) != len(plan.seed_bundles):
        raise ValueError("credit Study bundle root roster differs")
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
        raise ValueError("credit Study source and output roots must be disjoint")
    return root, bundles


def _preflight(plan: CreditStudyPlan, roots: tuple[Path, ...]) -> None:
    """Admit every registered bundle without model load or evaluation."""
    _require_provenance(plan)
    c = plan.comparison
    training = build_published_credit_env(
        c.training,
        limits=c.limits,
        config=c.config,
        exposure_grid=c.exposure_grid,
        fit_features=c.use_fitted_features,
    )
    evaluation = build_published_credit_env(
        c.evaluation,
        limits=c.limits,
        config=c.config,
        exposure_grid=c.exposure_grid,
        feature_transform=training.fitted_feature_transform,
    )
    for item, root in zip(plan.seed_bundles, roots, strict=True):
        verify_credit_ppo_bundle_inputs(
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


def _plan_record(plan: CreditStudyPlan) -> dict[str, object]:
    return {
        "schema": "local_credit_prepared_study_v1",
        "plan_digest": plan.digest,
        "plan": plan.payload(),
    }


def _started_record(plan: CreditStudyPlan) -> dict[str, object]:
    return {"schema": "local_credit_study_started_v1", "plan_digest": plan.digest}


def _members(root: Path, expected: set[str]) -> None:
    seen = set()
    for item in root.iterdir():
        if item.name not in expected:
            raise ValueError("credit Study has unexpected members or already started")
        seen.add(item.name)
    if seen != expected:
        raise ValueError("credit Study member roster differs")


def _read_exact(path: Path, payload: object, *, field: str) -> None:
    if read_m2_json_snapshot(path, field=field) != canonical_json_bytes(payload):
        raise ValueError(f"{field} differs from replayed or pinned evidence")


@contextmanager
def _locked(root: Path, *, write: bool) -> Iterator[StudyStore]:
    if not root.is_dir() or not (root / _LOCK).is_file() or (root / _LOCK).is_symlink():
        raise ValueError("credit Study requires existing committed root and lock")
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


def prepare_credit_study(
    root: Path,
    plan: CreditStudyPlan,
    *,
    bundle_roots: tuple[Path, ...],
    expected_plan_digest: str,
) -> str:
    _require_plan(plan, expected_plan_digest)
    root, roots = _paths(root, plan, bundle_roots)
    if root.exists():
        raise FileExistsError(f"credit Study already exists: {root}")
    if not root.parent.is_dir():
        raise ValueError("credit Study parent must exist")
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
class CreditStudyOutcome:
    """Summary bytes and their raw identity, not evidence admission.

    The summary accessor decodes an object; summary_digest hashes exactly the
    stored bytes. verify_credit_study independently requires the replayed
    canonical bytes to match the persisted snapshot, even with a valid raw pin.
    """

    summary_bytes: bytes

    @property
    def summary(self) -> dict[str, Any]:
        try:
            value = strict_json_loads(self.summary_bytes.decode("utf-8"))
        except RecursionError as error:
            raise ValueError(
                "credit Study summary exceeds JSON recursion limit"
            ) from error
        if type(value) is not dict:
            raise ValueError("credit Study summary must be a JSON object")
        return value

    @property
    def summary_digest(self) -> str:
        return sha256(self.summary_bytes).hexdigest()


def _seed_path(seed: int) -> str:
    return f"seeds/{seed:010d}.json"


def _collect(
    plan: CreditStudyPlan, roots: tuple[Path, ...], store: StudyStore, *, verify: bool
) -> CreditStudyOutcome:
    samples: list[CreditSeedSample] = []
    references = []
    baseline_digest: str | None = None
    c = plan.comparison
    tape = c.evaluation.tape
    for item, root in zip(plan.seed_bundles, roots, strict=True):
        per_seed = plan.comparison_for_seed(item.seed)
        result = run_published_credit_comparison(
            per_seed, bundle_root=root, expected_plan_digest=per_seed.digest
        )
        if (
            result.plan_digest != per_seed.digest
            or result.candidate.manifest_digest != item.bundle_digest
            or result.baseline.environment_digest != result.candidate.environment_digest
            or not result.baseline.comparable
            or any(
                credit_event_rewards(
                    result.baseline,
                    tape=tape,
                    policy=c.evaluation.policy,
                    limits=c.limits,
                    config=c.config,
                    published_dataset_artifact_digest=c.evaluation.expected_dataset_artifact_digest,
                )
            )
        ):
            raise ValueError(
                "credit seed result differs from registered plan or cash baseline"
            )
        digest = result.baseline.digest
        if baseline_digest is None:
            baseline_digest = digest
        elif baseline_digest != digest:
            raise ValueError("credit seed cash baselines differ")
        sample = credit_seed_sample(
            item.seed,
            result.candidate,
            tape=tape,
            policy=c.evaluation.policy,
            limits=c.limits,
            config=c.config,
            published_dataset_artifact_digest=c.evaluation.expected_dataset_artifact_digest,
        )
        path = _seed_path(item.seed)
        if verify:
            _read_exact(store.root / path, result.payload(), field="credit seed result")
        else:
            store.publish_json_once(path, result.payload())
        samples.append(sample)
        references.append(
            {"seed": item.seed, "path": path, "result_digest": result.digest}
        )
    summary = summarize_credit_samples(
        tape,
        tuple(samples),
        n_bootstrap=plan.n_bootstrap,
        bootstrap_seed=plan.bootstrap_seed,
        block_size_events=plan.block_size_events,
    )
    _require_provenance(plan)
    return CreditStudyOutcome(
        canonical_json_bytes(
            {
                "schema": "local_credit_seed_study_summary_v1",
                "scope": "development_software_only",
                "plan_digest": plan.digest,
                "cash_baseline_digest": baseline_digest,
                "results": references,
                "final_evaluation_authorized": False,
                **summary,
            }
        )
    )


def run_credit_study(
    root: Path,
    plan: CreditStudyPlan,
    *,
    bundle_roots: tuple[Path, ...],
    expected_plan_digest: str,
) -> CreditStudyOutcome:
    _require_plan(plan, expected_plan_digest)
    root, roots = _paths(root, plan, bundle_roots)
    with _locked(root, write=True) as store:
        _members(store.root, {"plan.json", _LOCK})
        _read_exact(
            store.root / "plan.json", _plan_record(plan), field="credit Study plan"
        )
        _preflight(plan, roots)
        _require_plan(plan, expected_plan_digest)
        store.publish_json_once("started.json", _started_record(plan))
        try:
            result = _collect(plan, roots, store, verify=False)
            _require_plan(plan, expected_plan_digest)
            store.publish_json_once("summary.json", result.summary)
        except BaseException as error:
            try:
                store.publish_json_once(
                    "failed.json",
                    {
                        "schema": "local_credit_study_failure_v1",
                        "plan_digest": plan.digest,
                        "error_type": type(error).__name__,
                    },
                )
            except BaseException as secondary:
                error.add_note(
                    f"credit failure journal publication failed: {type(secondary).__name__}"
                )
            raise
        return result


def verify_credit_study(
    root: Path,
    plan: CreditStudyPlan,
    *,
    bundle_roots: tuple[Path, ...],
    expected_plan_digest: str,
    expected_summary_digest: str,
) -> CreditStudyOutcome:
    _require_plan(plan, expected_plan_digest)
    _pin(expected_summary_digest, "credit Study summary")
    root, roots = _paths(root, plan, bundle_roots)
    with _locked(root, write=False) as store:
        _members(
            store.root, {"plan.json", _LOCK, "started.json", "seeds", "summary.json"}
        )
        seed_root = store.root / "seeds"
        if seed_root.is_symlink() or seed_root.is_junction() or not seed_root.is_dir():
            raise ValueError("credit Study seeds require a regular directory")
        _members(seed_root, {Path(_seed_path(b.seed)).name for b in plan.seed_bundles})
        _read_exact(
            store.root / "plan.json", _plan_record(plan), field="credit Study plan"
        )
        _read_exact(
            store.root / "started.json",
            _started_record(plan),
            field="credit Study start",
        )
        raw = read_m2_json_snapshot(
            store.root / "summary.json", field="credit Study summary"
        )
        if sha256(raw).hexdigest() != expected_summary_digest:
            raise ValueError("credit Study summary digest differs")
        _preflight(plan, roots)
        result = _collect(plan, roots, store, verify=True)
        _require_plan(plan, expected_plan_digest)
        if result.summary_bytes != raw:
            raise ValueError("credit Study summary differs from replayed evidence")
        return result
