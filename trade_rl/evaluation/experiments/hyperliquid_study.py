"""Product-specific development Study over an externally registered seed cohort.

Preparation verifies existing training bundles without deserialization or
evaluation. Reuse M2 immutable storage, research context and block bootstrap;
do not reinterpret the Binance acquisition Study or grant economic authority.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Any, cast

from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.evaluation.comparison.bootstrap import moving_block_mean_test
from trade_rl.evaluation.experiments._json_io import read_m2_json_snapshot
from trade_rl.evaluation.experiments.contracts._common import (
    contract_non_negative_int,
    contract_non_negative_int_tuple,
    contract_positive_int,
    contract_sha256,
)
from trade_rl.evaluation.experiments.contracts.research import StudyResearchContext
from trade_rl.evaluation.experiments.store import StudyStore, _pinned_publication_parent
from trade_rl.evaluation.runs.hyperliquid_published import (
    HyperliquidComparisonPlan,
    build_published_hyperliquid_env,
    run_published_hyperliquid_comparison,
)
from trade_rl.evaluation.runs.provenance import build_candidate_run_provenance
from trade_rl.simulation.product_accounts._values import amount, fraction
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.strategies.rl.hyperliquid_bundle import (
    verify_hyperliquid_ppo_bundle_inputs,
)
from trade_rl.strategies.rl.hyperliquid_replay import HyperliquidPolicyReplay
from trade_rl.strategies.rl.portfolio_training import SharedPortfolioPPOConfig

_MAX_SEEDS = 32
_MAX_BOOTSTRAP = 10_000
_MAX_BOOTSTRAP_WORK = 10_000_000
_MAX_SEED_EVENT_ROWS = 1_000_000
_LOCK = ".mutation.lock"


def _pin(value: object, field: str) -> str:
    digest = contract_sha256(value, field=field)
    if digest == "0" * 64:
        raise ValueError(f"{field} must not be a null digest")
    return digest


@dataclass(frozen=True, slots=True)
class HyperliquidSeedBundle:
    seed: int
    bundle_digest: str

    def __post_init__(self) -> None:
        contract_non_negative_int(self.seed, field="PPO seed")
        if self.seed > 2**32 - 1:
            raise ValueError("PPO seed exceeds runtime seed range")
        _pin(self.bundle_digest, "seed bundle digest")


def _bootstrap_limits(
    *, intervals: int, n_bootstrap: int, bootstrap_seed: int, block_size_events: int
) -> None:
    contract_positive_int(n_bootstrap, field="n_bootstrap", maximum=_MAX_BOOTSTRAP)
    contract_non_negative_int(bootstrap_seed, field="bootstrap_seed")
    contract_positive_int(block_size_events, field="block_size_events")
    if (
        bootstrap_seed > 2**32 - 1
        or block_size_events > intervals
        or intervals * n_bootstrap > _MAX_BOOTSTRAP_WORK
    ):
        raise ValueError("product Study bootstrap work or seed exceeds bound")


@dataclass(frozen=True, slots=True)
class HyperliquidStudyPlan:
    comparison: HyperliquidComparisonPlan
    research_context: StudyResearchContext
    training_config: SharedPortfolioPPOConfig
    seed_bundles: tuple[HyperliquidSeedBundle, ...]
    n_bootstrap: int
    bootstrap_seed: int
    block_size_events: int

    def __post_init__(self) -> None:
        if (
            type(self.comparison) is not HyperliquidComparisonPlan
            or type(self.research_context) is not StudyResearchContext
            or type(self.training_config) is not SharedPortfolioPPOConfig
            or type(self.seed_bundles) is not tuple
            or not 2 <= len(self.seed_bundles) <= _MAX_SEEDS
            or any(type(b) is not HyperliquidSeedBundle for b in self.seed_bundles)
        ):
            raise ValueError("invalid product Study seed plan")
        seeds = contract_non_negative_int_tuple(
            tuple(b.seed for b in self.seed_bundles),
            field="PPO seeds",
            minimum_items=2,
        )
        if (
            len({b.bundle_digest for b in self.seed_bundles}) != len(seeds)
            or self.training_config.ppo_seed != seeds[0]
            or self.training_config.reset_seed in seeds
            or self.comparison.bundle_digest != self.seed_bundles[0].bundle_digest
            or self.comparison.expected_training_config is not None
            or self.comparison.research_context_digest != self.research_context.digest
        ):
            raise ValueError(
                "product Study seed, bundle or research-context binding differs"
            )
        intervals = len(self.comparison.evaluation.tape.events) - 1
        _bootstrap_limits(
            intervals=intervals,
            n_bootstrap=self.n_bootstrap,
            bootstrap_seed=self.bootstrap_seed,
            block_size_events=self.block_size_events,
        )
        if len(seeds) * intervals > _MAX_SEED_EVENT_ROWS:
            raise ValueError("product Study seed/event roster exceeds bound")

    def comparison_for_seed(self, seed: int) -> HyperliquidComparisonPlan:
        contract_non_negative_int(seed, field="PPO seed")
        for item in self.seed_bundles:
            if item.seed == seed:
                return replace(
                    self.comparison,
                    bundle_digest=item.bundle_digest,
                    expected_training_config=replace(
                        self.training_config, ppo_seed=seed
                    ),
                )
        raise ValueError("seed is not in the registered Study roster")

    def payload(self) -> dict[str, object]:
        return {
            "schema": "hyperliquid_product_seed_study_plan_v1",
            "scope": "development_software_only",
            "comparison_template": self.comparison.payload(),
            "research_context": self.research_context.to_payload(),
            "training_config": asdict(self.training_config),
            "seed_bundles": [asdict(b) for b in self.seed_bundles],
            "n_bootstrap": self.n_bootstrap,
            "bootstrap_seed": self.bootstrap_seed,
            "block_size_events": self.block_size_events,
            "analysis": "median_seed_fixed_capital_event_increment_bootstrap_v1",
        }

    @property
    def digest(self) -> str:
        return content_digest(self.payload())


def product_event_rewards(
    replay: HyperliquidPolicyReplay, tape: HyperliquidEventTape
) -> tuple[Fraction, ...]:
    """Flatten native event receipts, not variable-length actor-step rewards."""
    if (
        type(replay) is not HyperliquidPolicyReplay
        or type(tape) is not HyperliquidEventTape
    ):
        raise ValueError("expected native product replay and tape")
    if (
        replay.start_index != tape.events[0].index
        or replay.expected_end_index != tape.events[-1].index
        or not replay.start_index < replay.end_index <= replay.expected_end_index
        or len(replay.step_receipts) != len(replay.step_digests)
        or len(replay.step_receipts) != len(replay.actions)
    ):
        raise ValueError("product event sample endpoint or actor roster differs")
    terminal = replay.terminal_account_payload
    if (
        canonical_json_bytes(terminal) != replay.terminal_account_bytes
        or content_digest(terminal) != replay.terminal_account_digest
    ):
        raise ValueError("product terminal account digest differs")
    capital = fraction(terminal["account"]["initial_wallet_quote"], "initial capital")
    if capital <= 0:
        raise ValueError("invalid product replay capital")
    values: list[Fraction] = []
    events = tape.event_digests[1 : replay.end_index - replay.start_index + 1]
    for index, (raw, digest) in enumerate(
        zip(replay.step_receipts, replay.step_digests, strict=True)
    ):
        receipt = strict_json_loads(raw.decode("utf-8"))
        last = index + 1 == len(replay.step_receipts)
        if (
            type(receipt) is not dict
            or canonical_json_bytes(receipt) != raw
            or content_digest(receipt) != digest
            or receipt.get("tape_digest") != tape.digest
            or receipt.get("terminated") is not last
            or receipt.get("settlement_complete")
            is not (last and replay.settlement_complete)
            or receipt.get("objective_endpoint_valid")
            is not (last and replay.settlement_complete)
            or (last and receipt.get("after_digest") != replay.terminal_account_digest)
        ):
            raise ValueError("product event sample receipt differs")
        transitions = receipt.get("transitions")
        if type(transitions) is not list or not transitions:
            raise ValueError("product event sample has no transitions")
        subtotal = Fraction(0)
        for transition in transitions:
            if (
                type(transition) is not dict
                or type(transition.get("event_receipt")) is not dict
            ):
                raise ValueError("invalid native event receipt")
            event = transition["event_receipt"]
            if (
                len(values) >= len(events)
                or event.get("event_digest") != events[len(values)]
            ):
                raise ValueError("product event sample digest/order differs")
            reward = fraction(event["reward"], "event reward")
            if reward * capital != fraction(
                event["net_equity_delta_quote"], "event equity delta"
            ):
                raise ValueError("event reward differs from fixed-capital equity delta")
            subtotal += reward
            values.append(reward)
        if subtotal != fraction(receipt["reward"], "actor reward"):
            raise ValueError("actor and event rewards differ")
    if (
        len(values) != len(events)
        or sum(values, Fraction(0)) != replay.total_reward
        or replay.total_reward != (replay.final_equity_quote - capital) / capital
    ):
        raise ValueError("product event samples do not reconcile")
    return tuple(values)


@dataclass(frozen=True, slots=True)
class _SeedSample:
    """Keep only bounded numeric samples after each full receipt is persisted."""

    seed: int
    environment_digest: str
    total_reward: Fraction
    final_equity_quote: Fraction
    full_window: bool
    settlement_complete: bool
    terminal_account_digest: str
    event_rewards: tuple[Fraction, ...]

    def payload(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "total_reward": str(self.total_reward),
            "final_equity_quote": str(self.final_equity_quote),
            "full_window": self.full_window,
            "settlement_complete": self.settlement_complete,
            "terminal_account_digest": self.terminal_account_digest,
        }


def _sample(
    seed: int, replay: HyperliquidPolicyReplay, tape: HyperliquidEventTape
) -> _SeedSample:
    contract_non_negative_int(seed, field="PPO seed")
    return _SeedSample(
        seed,
        replay.environment_digest,
        replay.total_reward,
        replay.final_equity_quote,
        replay.full_window,
        replay.settlement_complete,
        replay.terminal_account_digest,
        product_event_rewards(replay, tape),
    )


def summarize_product_seed_outcomes(
    tape: HyperliquidEventTape,
    outcomes: tuple[tuple[int, HyperliquidPolicyReplay], ...],
    *,
    n_bootstrap: int,
    bootstrap_seed: int,
    block_size_events: int,
) -> dict[str, Any]:
    """Numerical summary of already replay-verified outcomes against zero-return cash."""
    if (
        type(tape) is not HyperliquidEventTape
        or type(outcomes) is not tuple
        or not 2 <= len(outcomes) <= _MAX_SEEDS
    ):
        raise ValueError("invalid seed outcome roster")
    if any(
        type(row) is not tuple
        or len(row) != 2
        or type(row[1]) is not HyperliquidPolicyReplay
        for row in outcomes
    ):
        raise ValueError("invalid seed outcome type")
    if len(outcomes) * (len(tape.events) - 1) > _MAX_SEED_EVENT_ROWS:
        raise ValueError("product Study seed/event roster exceeds bound")
    return _summarize_samples(
        tape,
        tuple(_sample(seed, replay, tape) for seed, replay in outcomes),
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
        block_size_events=block_size_events,
    )


def _summarize_samples(
    tape: HyperliquidEventTape,
    samples: tuple[_SeedSample, ...],
    *,
    n_bootstrap: int,
    bootstrap_seed: int,
    block_size_events: int,
) -> dict[str, Any]:
    seeds = contract_non_negative_int_tuple(
        tuple(sample.seed for sample in samples), field="PPO seeds", minimum_items=2
    )
    intervals = len(tape.events) - 1
    _bootstrap_limits(
        intervals=intervals,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
        block_size_events=block_size_events,
    )
    if intervals * len(seeds) > _MAX_SEED_EVENT_ROWS:
        raise ValueError("product Study seed/event roster exceeds bound")
    if len({sample.environment_digest for sample in samples}) != 1:
        raise ValueError("seed outcomes use different evaluation contexts")
    series = [sample.event_rewards for sample in samples]
    seed_rows = [sample.payload() for sample in samples]
    summary: dict[str, Any] = {
        "status": "incomplete",
        "seed_roster": list(seeds),
        "seeds": seed_rows,
        "median_total_reward": None,
        "worst_seed": None,
        "worst_total_reward": None,
        "mean_median_event_increment": None,
        "bootstrap": None,
        "bootstrap_status": "invalid_endpoint",
    }
    if not all(sample.full_window and sample.settlement_complete for sample in samples):
        return summary
    worst = min(samples, key=lambda sample: (sample.total_reward, sample.seed))
    med = amount(
        median(sample.total_reward for sample in samples), "median total reward"
    )
    median_events = tuple(
        amount(median(column), "median event reward")
        for column in zip(*series, strict=True)
    )
    mean = amount(
        sum(median_events, Fraction(0)) / intervals, "mean median event increment"
    )
    summary.update(
        {
            "status": "complete",
            "median_total_reward": str(med),
            "worst_seed": worst.seed,
            "worst_total_reward": str(worst.total_reward),
            "mean_median_event_increment": str(mean),
        }
    )
    durations = {
        b.timestamp_ns - a.timestamp_ns for a, b in zip(tape.events, tape.events[1:])
    }
    if len(durations) != 1:
        summary["bootstrap_status"] = "irregular_event_clock"
    elif intervals < 2 * block_size_events:
        summary["bootstrap_status"] = "fewer_than_two_blocks"
    else:
        result = moving_block_mean_test(
            tuple(float(x) for x in median_events),
            n_bootstrap=n_bootstrap,
            seed=bootstrap_seed,
            block_size=block_size_events,
        )
        summary["bootstrap"] = asdict(result)
        summary["bootstrap_status"] = "descriptive_fixed_capital_event_mean"
    return summary


def _require_plan(plan: HyperliquidStudyPlan, expected_plan_digest: str) -> None:
    if type(plan) is not HyperliquidStudyPlan or plan.digest != _pin(
        expected_plan_digest, "Study plan"
    ):
        raise ValueError("product Study plan digest mismatch")


def _require_provenance(plan: HyperliquidStudyPlan) -> None:
    p = build_candidate_run_provenance(
        research_context_digest=plan.research_context.digest
    )
    if (
        p["implementation_digest"] != plan.comparison.expected_implementation_digest
        or p["runtime_environment_digest"]
        != plan.comparison.expected_runtime_environment_digest
    ):
        raise ValueError("product Study implementation/runtime differs from plan")


def _roots(plan: HyperliquidStudyPlan, roots: tuple[Path, ...]) -> tuple[Path, ...]:
    if (
        type(roots) is not tuple
        or len(roots) != len(plan.seed_bundles)
        or any(not isinstance(p, Path) for p in roots)
    ):
        raise ValueError("product Study bundle root roster differs")
    if len({p.absolute() for p in roots}) != len(roots):
        raise ValueError("product Study bundle roots must be distinct")
    return roots


def _preflight(plan: HyperliquidStudyPlan, roots: tuple[Path, ...]) -> None:
    """Verify all registered artifacts and journals, without evaluation or pickle load."""
    _require_provenance(plan)
    c = plan.comparison
    training = build_published_hyperliquid_env(
        c.training,
        rules=c.rules,
        config=c.config,
        exposure_grid=c.exposure_grid,
        fit_features=c.use_fitted_features,
    )
    evaluation = build_published_hyperliquid_env(
        c.evaluation,
        rules=c.rules,
        config=c.config,
        exposure_grid=c.exposure_grid,
        feature_transform=training.fitted_feature_transform,
    )
    for item, root in zip(plan.seed_bundles, _roots(plan, roots), strict=True):
        verify_hyperliquid_ppo_bundle_inputs(
            root,
            expected_digest=item.bundle_digest,
            training_env=training,
            evaluation_env=evaluation,
            expected_evaluation_digest=evaluation.environment_digest,
            expected_training_config=plan.comparison_for_seed(
                item.seed
            ).expected_training_config,
        )
    _require_provenance(plan)


def _plan_record(plan: HyperliquidStudyPlan) -> dict[str, object]:
    return {
        "schema": "hyperliquid_prepared_study_v1",
        "plan_digest": plan.digest,
        "plan": plan.payload(),
    }


def _started_record(plan: HyperliquidStudyPlan) -> dict[str, object]:
    return {"schema": "hyperliquid_study_started_v1", "plan_digest": plan.digest}


def _read_exact(path: Path, payload: object, *, field: str) -> None:
    if read_m2_json_snapshot(path, field=field) != canonical_json_bytes(payload):
        raise ValueError(f"{field} differs from pinned or replayed content")


def _existing_store(root: Path) -> StudyStore:
    if root.is_symlink() or root.is_junction() or not root.is_dir():
        raise ValueError("product Study root must exist as a regular directory")
    return StudyStore(root)


def prepare_hyperliquid_study(
    root: Path,
    plan: HyperliquidStudyPlan,
    *,
    bundle_roots: tuple[Path, ...],
    expected_plan_digest: str,
) -> str:
    """Preparation only; no model deserialization, candidate replay or selection."""
    _require_plan(plan, expected_plan_digest)
    root = Path(root).absolute()
    if ".." in root.parts or any(
        p.is_symlink() or p.is_junction() for p in root.parents
    ):
        raise ValueError("product Study preparation path traverses parent or symlink")
    if root.exists() or root.is_symlink() or root.is_junction():
        raise FileExistsError(f"product Study already exists: {root}")
    _preflight(plan, bundle_roots)
    _require_plan(plan, expected_plan_digest)
    # The descriptor-bound parent prevents a post-preflight symlink swap
    # from redirecting creation. A competing creator never owns this root.
    with _pinned_publication_parent(root.parent) as (parent, check_parent):
        target = parent / root.name
        check_parent()
        target.mkdir(parents=False, exist_ok=False)
        store = StudyStore(target)
        with store.mutation_lock():
            check_parent()
            if {p.name for p in target.iterdir()} != {_LOCK}:
                raise ValueError(
                    "product Study preparation root contains unexpected members"
                )
            store.publish_json_once("plan.json", _plan_record(plan))
            check_parent()
    return plan.digest


@dataclass(frozen=True, slots=True)
class HyperliquidStudyOutcome:
    summary_bytes: bytes

    @property
    def summary(self) -> dict[str, Any]:
        return cast(
            dict[str, Any], strict_json_loads(self.summary_bytes.decode("utf-8"))
        )

    @property
    def summary_digest(self) -> str:
        return sha256(self.summary_bytes).hexdigest()


def _seed_path(seed: int) -> str:
    return f"seeds/{seed:010d}.json"


def _collect(
    plan: HyperliquidStudyPlan,
    roots: tuple[Path, ...],
    store: StudyStore,
    *,
    verify: bool,
) -> HyperliquidStudyOutcome:
    samples: list[_SeedSample] = []
    references: list[dict[str, object]] = []
    baseline_digest: str | None = None
    tape = plan.comparison.evaluation.tape
    for item, root in zip(plan.seed_bundles, _roots(plan, roots), strict=True):
        c = plan.comparison_for_seed(item.seed)
        result = run_published_hyperliquid_comparison(
            c, bundle_root=root, expected_plan_digest=c.digest
        )
        if (
            result.plan_digest != c.digest
            or result.candidate.manifest_digest != item.bundle_digest
        ):
            raise ValueError("seed result does not bind registered plan and bundle")
        if not result.baseline.comparable or any(
            product_event_rewards(result.baseline, tape)
        ):
            raise ValueError(
                "registered cash baseline must have zero reward at every event"
            )
        current_baseline_digest = content_digest(result.baseline.payload())
        if baseline_digest is None:
            baseline_digest = current_baseline_digest
        elif current_baseline_digest != baseline_digest:
            raise ValueError("registered seed cash baselines differ")
        sample = _sample(item.seed, result.candidate, tape)
        payload = result.payload()
        path = _seed_path(item.seed)
        if verify:
            _read_exact(store.root / path, payload, field="seed result")
        else:
            store.publish_json_once(path, payload)
        samples.append(sample)
        references.append(
            {"seed": item.seed, "path": path, "result_digest": result.digest}
        )
    summary = _summarize_samples(
        tape,
        tuple(samples),
        n_bootstrap=plan.n_bootstrap,
        bootstrap_seed=plan.bootstrap_seed,
        block_size_events=plan.block_size_events,
    )
    _require_provenance(plan)
    return HyperliquidStudyOutcome(
        canonical_json_bytes(
            {
                "schema": "hyperliquid_product_seed_study_summary_v1",
                "plan_digest": plan.digest,
                "results": references,
                **summary,
            }
        )
    )


def run_hyperliquid_study(
    root: Path,
    plan: HyperliquidStudyPlan,
    *,
    bundle_roots: tuple[Path, ...],
    expected_plan_digest: str,
) -> HyperliquidStudyOutcome:
    """One explicit development attempt; a started attempt is never retried."""
    _require_plan(plan, expected_plan_digest)
    store = _existing_store(root)
    with store.mutation_lock():
        if {p.name for p in store.root.iterdir()} != {"plan.json", _LOCK}:
            raise ValueError("product Study already started or has unexpected members")
        _read_exact(store.root / "plan.json", _plan_record(plan), field="Study plan")
        _preflight(plan, bundle_roots)
        store.publish_json_once("started.json", _started_record(plan))
        try:
            result = _collect(plan, bundle_roots, store, verify=False)
            _require_plan(plan, expected_plan_digest)
            store.publish_json_once("summary.json", result.summary)
        except BaseException as error:
            try:
                store.publish_json_once(
                    "failed.json",
                    {
                        "schema": "hyperliquid_product_study_failure_v1",
                        "plan_digest": plan.digest,
                        "error_type": type(error).__name__,
                    },
                )
            except BaseException as secondary:
                error.add_note(
                    f"failure journal publication also failed: {type(secondary).__name__}"
                )
            raise
        return result


def verify_hyperliquid_study(
    root: Path,
    plan: HyperliquidStudyPlan,
    *,
    bundle_roots: tuple[Path, ...],
    expected_plan_digest: str,
    expected_summary_digest: str,
) -> HyperliquidStudyOutcome:
    """Read-only, regenerate every registered seed and the derived summary."""
    _require_plan(plan, expected_plan_digest)
    _pin(expected_summary_digest, "Study summary")
    store = _existing_store(root)
    with store._publication_read_lock(blocking=True):
        if {p.name for p in store.root.iterdir()} != {
            "plan.json",
            _LOCK,
            "started.json",
            "seeds",
            "summary.json",
        }:
            raise ValueError("product Study completion roster differs")
        seed_root = store.root / "seeds"
        if (
            seed_root.is_symlink()
            or seed_root.is_junction()
            or not seed_root.is_dir()
            or {p.name for p in seed_root.iterdir()}
            != {Path(_seed_path(item.seed)).name for item in plan.seed_bundles}
        ):
            raise ValueError("product Study seed result roster differs")
        _read_exact(store.root / "plan.json", _plan_record(plan), field="Study plan")
        _read_exact(
            store.root / "started.json", _started_record(plan), field="Study start"
        )
        raw = read_m2_json_snapshot(store.root / "summary.json", field="Study summary")
        if sha256(raw).hexdigest() != expected_summary_digest:
            raise ValueError("Study summary digest differs")
        _preflight(plan, bundle_roots)
        result = _collect(plan, bundle_roots, store, verify=True)
        _require_plan(plan, expected_plan_digest)
        if result.summary_bytes != raw:
            raise ValueError("Study summary differs from replayed evidence")
        return result
