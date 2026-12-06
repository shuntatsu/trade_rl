"""Scoped Study: independent exact event increments and persisted paired seeds."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.evaluation.test_hyperliquid_partition_published_comparison import (
    _plan,
    _publish,
)
from tests.simulation.test_hyperliquid_local_account import HOUR
from tests.simulation.test_hyperliquid_partition_episode import _opening
from tests.simulation.test_hyperliquid_partition_risk import _config as weights
from tests.strategies.rl.test_hyperliquid_partition_gym import _env
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.evaluation.experiments.contracts.research import StudyResearchContext


def _study(train, evaluation, digests=("a" * 64, "b" * 64), *, features=True):
    from trade_rl.evaluation.experiments.hyperliquid_partition_study import (
        HyperliquidPartitionSeedBundle,
        HyperliquidPartitionStudyPlan,
    )

    context = StudyResearchContext((), ())
    return HyperliquidPartitionStudyPlan(
        replace(
            _plan(train, evaluation, digests[0], features=features),
            research_context_digest=context.digest,
        ),
        context,
        tuple(
            HyperliquidPartitionSeedBundle(seed, digest)
            for seed, digest in zip((2, 3), digests, strict=True)
        ),
        16,
        7,
        1,
    )


def _replays(*, failure=False, irregular=False):
    from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
    from trade_rl.simulation.stateful.hyperliquid_collateral_session import (
        HyperliquidCollateralSession,
    )
    from trade_rl.strategies.rl.hyperliquid_partition_replay import (
        replay_hyperliquid_partition_actor,
    )

    # Long 0.5 BTC @1000, opening fee .5; then mark 1100, terminal close
    # at 1200 with fee .6. No ETH orders or funding after close.
    changes = {
        1: {"fee": F(1, 1000)},
        2: {"btc": F(1100), "btc_capacity": F(0) if failure else F(10)},
        3: {
            "btc": F(1200),
            "fee": F(1, 1000),
            "btc_capacity": F(0) if failure else F(10),
        },
    }
    opening, tape, p = _opening(count=4, changes=changes)
    if irregular:
        es = list(tape.events)
        es[0] = replace(
            es[0],
            timestamp_ns=es[0].timestamp_ns - 1000000,
            available_at_ns=es[0].available_at_ns - 1000000,
        )
        tape = HyperliquidEventTape(tuple(es))
        opening = HyperliquidCollateralSession.open(
            tape, p, expected_tape_digest=tape.digest, expected_policy_digest=p.digest
        )
    env = _env(opening, weights=weights(fee=F(1, 1000)))
    actor = iter(([3, 2], [0, 0]))
    candidate = replay_hyperliquid_partition_actor(env, lambda _: next(actor))
    baseline = replay_hyperliquid_partition_actor(env, lambda _: env.flat_action)
    return (
        candidate,
        baseline,
        dict(
            tape=tape,
            policy=p,
            config=env._config,
            exposure_grid=env._grid,
            expected_environment_digest=env.environment_digest,
        ),
    )


def test_exact_interval_rewards_and_resealed_receipt_rejection(monkeypatch):
    from trade_rl.evaluation.experiments import (
        hyperliquid_partition_study_samples as api,
    )

    c, b, ctx = _replays()
    assert api.hyperliquid_partition_event_rewards(c, **ctx) == (
        F(-1, 2000),
        F(1, 20),
        F(247, 5000),
    )
    assert api.hyperliquid_partition_event_rewards(b, **ctx) == (0, 0, 0)
    sample = api.hyperliquid_partition_seed_sample(2, c, b, **ctx)
    assert sample.comparison_delta == F(989, 10000)
    assert sum(sample.paired_event_rewards, F(0)) == sample.comparison_delta
    rows = [strict_json_loads(raw.decode()) for raw in c.step_receipts]
    rows[-1]["reward"] = "0"
    forged = replace(
        c,
        step_receipts=tuple(canonical_json_bytes(x) for x in rows),
        step_digests=tuple(content_digest(x) for x in rows),
    )
    for bad in (
        forged,
        replace(c, final_equity_quote=F(123)),
        replace(c, environment_digest="f" * 64),
        replace(c, actions=((2, 2), *c.actions[1:])),
    ):
        with pytest.raises(ValueError):
            api.hyperliquid_partition_event_rewards(bad, **ctx)
    with pytest.raises(ValueError, match="flat"):
        api.hyperliquid_partition_seed_sample(2, b, c, **ctx)
    monkeypatch.setattr(api, "_MAX_RECEIPT_BYTES", 1)
    with pytest.raises(ValueError, match="byte bound"):
        api.hyperliquid_partition_event_rewards(c, **ctx)


@pytest.mark.parametrize(
    "failure,irregular", [(False, False), (True, False), (False, True)]
)
def test_paired_summary_requires_complete_scope_endpoint_and_regular_clock(
    failure, irregular
):
    from trade_rl.evaluation.experiments import (
        hyperliquid_partition_study_samples as api,
    )

    c, b, ctx = _replays(failure=failure, irregular=irregular)
    samples = (
        api.hyperliquid_partition_seed_sample(2, c, b, **ctx),
        api.hyperliquid_partition_seed_sample(3, b, b, **ctx),
    )
    s = api.summarize_hyperliquid_partition_samples(
        ctx["tape"], samples, n_bootstrap=16, bootstrap_seed=7, block_size_events=1
    )
    if failure:
        assert (
            s["status"] == "incomplete"
            and s["median_comparison_delta"] is None
            and s["bootstrap"] is None
        )
    else:
        assert (
            s["status"] == "complete"
            and s["median_comparison_delta"] == "989/20000"
            and s["worst_seed"] == 3
        )
        assert s["bootstrap_status"] == (
            "irregular_event_clock"
            if irregular
            else "descriptive_paired_fixed_capital_event_mean"
        )
        assert (s["bootstrap"] is None) is irregular
    with pytest.raises(ValueError, match="baseline"):
        api.summarize_hyperliquid_partition_samples(
            ctx["tape"],
            (samples[0], replace(samples[1], baseline_digest="f" * 64)),
            n_bootstrap=16,
            bootstrap_seed=7,
            block_size_events=1,
        )


def test_plan_requires_registered_seed_context(tmp_path):
    p = _study(
        _publish(tmp_path / "train"), _publish(tmp_path / "eval", shift=2 * HOUR)
    )
    assert p.comparison_for_seed(3).training_config.ppo_seed == 3
    for changes in (
        {"seed_bundles": p.seed_bundles[::-1]},
        {"seed_bundles": p.seed_bundles[:1]},
        {"n_bootstrap": 10001},
        {"comparison": replace(p.comparison, research_context_digest="f" * 64)},
    ):
        with pytest.raises(ValueError):
            replace(p, **changes)


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.evaluation.runs.hyperliquid_partition_published import (
        fit_published_hyperliquid_partition_ppo,
    )

    work = tmp_path_factory.mktemp("partition-study")
    train = _publish(work / "train")
    later = _publish(work / "later", shift=2 * HOUR)
    template = _study(train, later)
    roots = []
    digests = []
    for seed in (2, 3):
        path = work / f"bundle-{seed}"
        r = fit_published_hyperliquid_partition_ppo(
            path,
            train,
            config=template.comparison.config,
            exposure_grid=template.comparison.exposure_grid,
            training_config=template.comparison_for_seed(seed).training_config,
            use_fitted_features=True,
        )
        roots.append(path)
        digests.append(r.manifest_digest)
    return _study(train, later, tuple(digests)), tuple(roots)


def test_real_partition_seed_study_preparation_run_and_reverification(
    cohort, tmp_path, monkeypatch
):
    from trade_rl.evaluation.experiments import hyperliquid_partition_study as api
    from trade_rl.strategies.rl import hyperliquid_partition_bundle as bundle

    p, roots = cohort
    root = tmp_path / "study"
    with monkeypatch.context() as patch:
        patch.setattr(
            bundle, "_load_policy", lambda *a: pytest.fail("preflight deserialized")
        )
        patch.setattr(
            api,
            "run_published_hyperliquid_partition_comparison",
            lambda *a, **kw: pytest.fail("preflight evaluated"),
        )
        assert (
            api.prepare_hyperliquid_partition_study(
                root, p, bundle_roots=roots, expected_plan_digest=p.digest
            )
            == p.digest
        )
    assert {f.name for f in root.iterdir()} == {"plan.json", ".mutation.lock"}
    result = api.run_hyperliquid_partition_study(
        root, p, bundle_roots=roots, expected_plan_digest=p.digest
    )
    assert (
        result.summary["status"] == "complete"
        and result.summary["seed_roster"] == [2, 3]
        and result.summary["baseline_reward"] == "0"
    )
    before = {f.relative_to(root): f.read_bytes() for f in root.rglob("*.json")}
    assert (
        api.verify_hyperliquid_partition_study(
            root,
            p,
            bundle_roots=roots,
            expected_plan_digest=p.digest,
            expected_summary_digest=result.summary_digest,
        )
        == result
    )
    assert before == {f.relative_to(root): f.read_bytes() for f in root.rglob("*.json")}
    with pytest.raises(ValueError, match="started"):
        api.run_hyperliquid_partition_study(
            root, p, bundle_roots=roots, expected_plan_digest=p.digest
        )
    bad = result.summary
    bad["median_comparison_delta"] = "123"
    (root / "summary.json").write_bytes(canonical_json_bytes(bad))
    with pytest.raises(ValueError, match="replayed"):
        api.verify_hyperliquid_partition_study(
            root,
            p,
            bundle_roots=roots,
            expected_plan_digest=p.digest,
            expected_summary_digest=content_digest(bad),
        )


def test_failure_preserves_prefix_and_forbids_retry(cohort, tmp_path, monkeypatch):
    from trade_rl.evaluation.experiments import hyperliquid_partition_study as api

    p, roots = cohort
    root = tmp_path / "study"
    with pytest.raises(ValueError, match="disjoint"):
        api.prepare_hyperliquid_partition_study(
            root, p, bundle_roots=(roots[0], roots[0]), expected_plan_digest=p.digest
        )
    assert not root.exists()
    api.prepare_hyperliquid_partition_study(
        root, p, bundle_roots=roots, expected_plan_digest=p.digest
    )
    original = api.run_published_hyperliquid_partition_comparison

    def fail_second(c, **kw):
        if c.training_config.ppo_seed == 3:
            raise RuntimeError("injected second seed failure")
        return original(c, **kw)

    monkeypatch.setattr(
        api, "run_published_hyperliquid_partition_comparison", fail_second
    )
    with pytest.raises(RuntimeError, match="injected"):
        api.run_hyperliquid_partition_study(
            root, p, bundle_roots=roots, expected_plan_digest=p.digest
        )
    assert {f.name for f in (root / "seeds").iterdir()} == {"0000000002.json"}
    assert (
        not (root / "summary.json").exists()
        and strict_json_loads((root / "failed.json").read_text())["error_type"]
        == "RuntimeError"
    )
    with pytest.raises(ValueError, match="started"):
        api.run_hyperliquid_partition_study(
            root, p, bundle_roots=roots, expected_plan_digest=p.digest
        )


def test_early_local_debt_keeps_all_terminal_intervals():
    from trade_rl.evaluation.experiments import (
        hyperliquid_partition_study_samples as api,
    )
    from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid
    from trade_rl.strategies.rl.hyperliquid_partition_replay import (
        replay_hyperliquid_partition_actor,
    )

    opening, tape, policy = _opening(count=6, changes={2: {"btc": F(500)}})
    env = _env(
        opening,
        grid=ExposureActionGrid(("BTC", "ETH"), ((-1.0, 0.0, 1.0), (-0.5, 0.0, 0.5))),
    )
    actions = iter(([3, 2], [0, 0]))
    candidate = replay_hyperliquid_partition_actor(env, lambda _: next(actions))
    baseline = replay_hyperliquid_partition_actor(env, lambda _: env.flat_action)
    ctx = dict(
        tape=tape,
        policy=policy,
        config=env._config,
        exposure_grid=env._grid,
        expected_environment_digest=env.environment_digest,
    )
    assert candidate.final_equity_quote == 500 and not candidate.settlement_complete
    increments = api.hyperliquid_partition_event_rewards(candidate, **ctx)
    assert increments == (F(0), -F(1, 2), F(0), F(0), F(0))
    sample = api.hyperliquid_partition_seed_sample(2, candidate, baseline, **ctx)
    assert sample.comparison_delta is None and sample.final_equity_quote == 500
    assert sample.event_rewards == increments


def test_concurrent_starts_preserve_single_attempt(cohort, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from trade_rl.evaluation.experiments import hyperliquid_partition_study as api

    p, roots = cohort
    root = tmp_path / "study"
    with pytest.raises(ValueError, match="digest"):
        api.prepare_hyperliquid_partition_study(
            root, p, bundle_roots=roots[::-1], expected_plan_digest=p.digest
        )
    assert not root.exists()
    api.prepare_hyperliquid_partition_study(
        root, p, bundle_roots=roots, expected_plan_digest=p.digest
    )

    def attempt():
        try:
            return api.run_hyperliquid_partition_study(
                root, p, bundle_roots=roots, expected_plan_digest=p.digest
            )
        except ValueError as error:
            assert "started" in str(error)
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: attempt(), range(2)))
    assert sum(r is not None for r in results) == 1
    r = next(r for r in results if r is not None)
    assert (
        api.verify_hyperliquid_partition_study(
            root,
            p,
            bundle_roots=roots,
            expected_plan_digest=p.digest,
            expected_summary_digest=r.summary_digest,
        )
        == r
    )


@pytest.mark.parametrize(
    "raw", [b"[]", b'{"a":1,"a":2}', b'{"x":' + b"[" * 2000 + b"0" + b"]" * 2000 + b"}"]
)
def test_summary_projection_refuses_noncanonical_or_recursive_bytes(raw):
    from trade_rl.evaluation.experiments.hyperliquid_partition_study import (
        HyperliquidPartitionStudyOutcome,
    )

    with pytest.raises(ValueError, match="summary"):
        _ = HyperliquidPartitionStudyOutcome(raw).summary
