"""Native paired event evidence and registered multi-collateral seed cohorts."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.evaluation.test_multi_collateral_published_comparison import (
    _grid,
    _plan,
    _publish,
)
from tests.simulation.test_multi_collateral_tape import DAY, _affordable_case
from tests.strategies.rl.test_multi_collateral_features import _episode_config
from tests.strategies.rl.test_multi_collateral_gym import _env
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.evaluation.experiments.contracts.research import StudyResearchContext
from trade_rl.simulation.product_accounts.collateral_tape import (
    MultiCollateralEventTape,
)


def _study(train, evaluation, digests=("a" * 64, "b" * 64)):
    from trade_rl.evaluation.experiments.multi_collateral_study import (
        MultiCollateralSeedBundle,
        MultiCollateralStudyPlan,
    )

    context = StudyResearchContext((), ())
    return MultiCollateralStudyPlan(
        replace(
            _plan(train, evaluation, digests[0]), research_context_digest=context.digest
        ),
        context,
        tuple(
            MultiCollateralSeedBundle(seed, digest)
            for seed, digest in zip((2, 3), digests, strict=True)
        ),
        n_bootstrap=16,
        bootstrap_seed=7,
        block_size_events=1,
    )


def _replays(*, failure=False, irregular=False):
    from trade_rl.strategies.rl.multi_collateral_replay import (
        replay_multi_collateral_actor,
    )

    p, t = _affordable_case(limit=16)
    es = list(t.events)
    if failure:
        for i in (2, 3):
            es[i] = replace(
                es[i], rows=(replace(es[i].rows[0], executable_contracts=F(0)),)
            )
    if irregular:
        es[-1] = replace(
            es[-1],
            timestamp_ns=es[-1].timestamp_ns + DAY,
            available_at_ns=es[-1].available_at_ns + DAY,
        )
    t = MultiCollateralEventTape(tuple(es))
    env = _env(p, t)
    actions = iter(([3], [0]))
    first = replay_multi_collateral_actor(env, lambda _: next(actions))
    baseline = replay_multi_collateral_actor(env, lambda _: env.flat_action)
    context = dict(
        tape=t,
        policy=p,
        config=_episode_config(),
        exposure_grid=_grid(),
        expected_environment_digest=env.environment_digest,
    )
    return first, baseline, context


def test_exact_event_rewards_include_terminal_conversion_and_paired_delta():
    from trade_rl.evaluation.experiments.multi_collateral_study_samples import (
        multi_collateral_event_rewards,
        multi_collateral_seed_sample,
    )

    first, baseline, context = _replays()
    assert multi_collateral_event_rewards(first, **context) == (
        -F(1, 5),
        F(6, 500),
        F(0),
    )
    assert multi_collateral_event_rewards(baseline, **context) == (
        -F(1, 5),
        F(96, 500),
        F(0),
    )
    sample = multi_collateral_seed_sample(2, first, baseline, **context)
    assert sample.paired_event_rewards == (F(0), -F(90, 500), F(0))
    assert sample.comparison_delta == -F(90, 500)
    assert sample.baseline_reward == -F(4, 500)
    assert sum(sample.paired_event_rewards, F(0)) == sample.comparison_delta


def test_resealed_event_action_endpoint_and_budget_refusal(monkeypatch):
    from trade_rl.evaluation.experiments import multi_collateral_study_samples as api

    first, baseline, context = _replays()
    rows = [strict_json_loads(raw.decode()) for raw in first.step_receipts]
    rows[-1]["terminal"]["steps"][0]["conversions"][0]["fee_quote"] = "0"
    forged = replace(
        first,
        step_receipts=tuple(canonical_json_bytes(x) for x in rows),
        step_digests=tuple(content_digest(x) for x in rows),
    )
    with pytest.raises(ValueError, match="receipt"):
        api.multi_collateral_event_rewards(forged, **context)
    for bad in (
        replace(first, actions=((2,), *first.actions[1:])),
        replace(first, final_equity_quote=F(123)),
        replace(first, total_reward=F(0)),
        replace(first, environment_digest="f" * 64),
    ):
        with pytest.raises(ValueError):
            api.multi_collateral_event_rewards(bad, **context)
    with pytest.raises(ValueError, match="flat"):
        api.multi_collateral_seed_sample(2, baseline, first, **context)
    monkeypatch.setattr(api, "_MAX_RECEIPT_BYTES", 1)
    with pytest.raises(ValueError, match="byte bound"):
        api.multi_collateral_event_rewards(first, **context)


def test_seed_summary_uses_paired_not_absolute_returns():
    from trade_rl.evaluation.comparison.bootstrap import moving_block_mean_test
    from trade_rl.evaluation.experiments.multi_collateral_study_samples import (
        multi_collateral_seed_sample,
        summarize_multi_collateral_samples,
    )

    first, baseline, context = _replays()
    samples = (
        multi_collateral_seed_sample(2, first, baseline, **context),
        multi_collateral_seed_sample(3, baseline, baseline, **context),
    )
    kw = dict(n_bootstrap=16, bootstrap_seed=7, block_size_events=1)
    summary = summarize_multi_collateral_samples(context["tape"], samples, **kw)
    assert summary["status"] == "complete"
    assert summary["median_comparison_delta"] == "-9/100"
    assert summary["median_total_reward"] == "-49/500"
    assert summary["baseline_reward"] == "-1/125"
    assert summary["worst_seed"] == 2
    assert summary["mean_median_paired_event_increment"] == "-3/100"
    expected = moving_block_mean_test(
        (0.0, -0.09, 0.0), n_bootstrap=16, seed=7, block_size=1
    )
    assert summary["bootstrap"]["p_value"] == expected.p_value
    assert summary["bootstrap_status"] == "descriptive_paired_fixed_capital_event_mean"
    assert (
        summarize_multi_collateral_samples(
            context["tape"], samples, **(kw | {"block_size_events": 2})
        )["bootstrap_status"]
        == "fewer_than_two_blocks"
    )
    bad = replace(samples[1], baseline_digest="f" * 64)
    with pytest.raises(ValueError, match="baseline"):
        summarize_multi_collateral_samples(context["tape"], (samples[0], bad), **kw)


@pytest.mark.parametrize("failure,irregular", [(True, False), (False, True)])
def test_invalid_endpoint_and_irregular_clock_are_not_bootstrapped(failure, irregular):
    from trade_rl.evaluation.experiments.multi_collateral_study_samples import (
        multi_collateral_seed_sample,
        summarize_multi_collateral_samples,
    )

    first, baseline, context = _replays(failure=failure, irregular=irregular)
    samples = (
        multi_collateral_seed_sample(2, first, baseline, **context),
        multi_collateral_seed_sample(3, baseline, baseline, **context),
    )
    result = summarize_multi_collateral_samples(
        context["tape"], samples, n_bootstrap=16, bootstrap_seed=7, block_size_events=1
    )
    assert result["bootstrap"] is None
    if failure:
        assert result["status"] == "incomplete"
        assert result["median_comparison_delta"] is None
        assert result["seeds"][0]["settlement_complete"] is False
    else:
        assert result["status"] == "complete"
        assert result["bootstrap_status"] == "irregular_event_clock"


def test_plan_rejects_seed_budget_and_context_drift(tmp_path):
    train = _publish(tmp_path / "train")
    later = _publish(tmp_path / "eval", shift=10 * DAY)
    plan = _study(train, later)
    assert plan.comparison_for_seed(3).training_config == replace(
        plan.comparison.training_config, ppo_seed=3
    )
    for changes in (
        {"seed_bundles": plan.seed_bundles[::-1]},
        {"seed_bundles": plan.seed_bundles[:1]},
        {
            "seed_bundles": (
                plan.seed_bundles[0],
                replace(
                    plan.seed_bundles[1],
                    bundle_digest=plan.seed_bundles[0].bundle_digest,
                ),
            )
        },
        {"n_bootstrap": True},
        {"block_size_events": 4},
        {"research_context": StudyResearchContext(("e" * 64,), ())},
    ):
        with pytest.raises(ValueError):
            replace(plan, **changes)
    with pytest.raises(ValueError):
        plan.comparison_for_seed(9)


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.evaluation.runs.multi_collateral_published import (
        fit_published_multi_collateral_ppo,
    )

    root = tmp_path_factory.mktemp("multi-collateral-study")
    train = _publish(root / "train")
    later = _publish(root / "eval", shift=10 * DAY)
    base = _plan(train, later, "a" * 64)
    roots, digests = [], []
    for seed in (2, 3):
        target = root / f"bundle-{seed}"
        receipt = fit_published_multi_collateral_ppo(
            target,
            train,
            config=base.config,
            exposure_grid=base.exposure_grid,
            training_config=replace(base.training_config, ppo_seed=seed),
            use_fitted_features=True,
        )
        roots.append(target)
        digests.append(receipt.manifest_digest)
    return _study(train, later, tuple(digests)), tuple(roots)


def test_real_multi_collateral_seed_study_preparation_run_and_reverification(
    cohort, tmp_path, monkeypatch
):
    from trade_rl.evaluation.experiments import multi_collateral_study as api
    from trade_rl.strategies.rl import multi_collateral_bundle

    plan, roots = cohort
    root = tmp_path / "study"
    with monkeypatch.context() as patch:
        patch.setattr(
            multi_collateral_bundle,
            "_load_policy",
            lambda *a: pytest.fail("preparation deserialized model"),
        )
        patch.setattr(
            api,
            "run_published_multi_collateral_comparison",
            lambda *a, **kw: pytest.fail("preparation ran evaluation"),
        )
        assert (
            api.prepare_multi_collateral_study(
                root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
            )
            == plan.digest
        )
    assert {p.name for p in root.iterdir()} == {"plan.json", ".mutation.lock"}
    result = api.run_multi_collateral_study(
        root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
    )
    assert result.summary["status"] == "complete"
    assert result.summary["seed_roster"] == [2, 3]
    assert result.summary["baseline_reward"] == "-1/125"
    assert (
        result.summary["bootstrap_status"]
        == "descriptive_paired_fixed_capital_event_mean"
    )
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*.json")}
    assert (
        api.verify_multi_collateral_study(
            root,
            plan,
            bundle_roots=roots,
            expected_plan_digest=plan.digest,
            expected_summary_digest=result.summary_digest,
        )
        == result
    )
    assert before == {p.relative_to(root): p.read_bytes() for p in root.rglob("*.json")}
    with pytest.raises(ValueError, match="started"):
        api.run_multi_collateral_study(
            root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
        )
    forged = result.summary
    forged["median_comparison_delta"] = "999"
    (root / "summary.json").write_bytes(canonical_json_bytes(forged))
    with pytest.raises(ValueError, match="replayed"):
        api.verify_multi_collateral_study(
            root,
            plan,
            bundle_roots=roots,
            expected_plan_digest=plan.digest,
            expected_summary_digest=content_digest(forged),
        )


def test_started_failure_retains_prefix_and_refuses_retry(
    cohort, tmp_path, monkeypatch
):
    from trade_rl.evaluation.experiments import multi_collateral_study as api

    plan, roots = cohort
    root = tmp_path / "study"
    with pytest.raises(ValueError, match="disjoint"):
        api.prepare_multi_collateral_study(
            root,
            plan,
            bundle_roots=(roots[0], roots[0]),
            expected_plan_digest=plan.digest,
        )
    assert not root.exists()
    api.prepare_multi_collateral_study(
        root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
    )
    original = api.run_published_multi_collateral_comparison

    def fail_second(c, **kwargs):
        if c.training_config.ppo_seed == 3:
            raise RuntimeError("injected second seed failure")
        return original(c, **kwargs)

    monkeypatch.setattr(api, "run_published_multi_collateral_comparison", fail_second)
    with pytest.raises(RuntimeError, match="injected"):
        api.run_multi_collateral_study(
            root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
        )
    assert {p.name for p in (root / "seeds").iterdir()} == {"0000000002.json"}
    assert not (root / "summary.json").exists()
    assert (
        strict_json_loads((root / "failed.json").read_text())["error_type"]
        == "RuntimeError"
    )
    with pytest.raises(ValueError, match="started"):
        api.run_multi_collateral_study(
            root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
        )


def test_conversion_spread_partial_capacity_and_final_row_are_not_lost():
    from tests.simulation.test_futures_multi_collateral import _observation
    from trade_rl.evaluation.experiments.multi_collateral_study_samples import (
        multi_collateral_event_rewards,
    )
    from trade_rl.strategies.rl.multi_collateral_replay import (
        replay_multi_collateral_actor,
    )

    p, t = _affordable_case(limit=16, collateral_btc=F(100), collateral_eur=F(1))
    es = list(t.events)
    first = _observation(p.collateral, 1, cap=F(1))
    first = replace(
        first,
        prices=(
            replace(first.prices[0], sell_quote=F(90)),
            replace(first.prices[1], executable_units=F(0)),
        ),
    )
    second = _observation(p.collateral, 2, btc=F(120), cap=F(0))
    second = replace(
        second,
        prices=(second.prices[0], replace(second.prices[1], executable_units=F(0))),
    )
    final = _observation(p.collateral, 3, cap=F(1))
    final = replace(
        final, prices=(replace(final.prices[0], sell_quote=F(90)), final.prices[1])
    )
    for i, o in enumerate((first, second, final), start=1):
        es[i] = replace(es[i], collateral=o)
    t = MultiCollateralEventTape(tuple(es))
    env = _env(p, t, reserve=2)
    replay = replay_multi_collateral_actor(env, lambda _: env.flat_action)
    assert replay.comparable and replay.final_equity_quote == F(2381, 5)
    assert multi_collateral_event_rewards(
        replay,
        tape=t,
        policy=p,
        config=replace(_episode_config(), terminal_reserve_events=2),
        exposure_grid=_grid(),
        expected_environment_digest=env.environment_digest,
    ) == (-F(109, 5000), F(1, 25), -F(329, 5000))


def test_baseline_incomplete_suppresses_even_all_flat_candidate_summary():
    from trade_rl.evaluation.experiments.multi_collateral_study_samples import (
        multi_collateral_seed_sample,
        summarize_multi_collateral_samples,
    )
    from trade_rl.strategies.rl.multi_collateral_replay import (
        replay_multi_collateral_actor,
    )

    p, t = _affordable_case(limit=16)
    es = list(t.events)
    for i in (2, 3):
        es[i] = replace(
            es[i],
            collateral=replace(
                es[i].collateral,
                prices=tuple(
                    replace(x, executable_units=F(0)) for x in es[i].collateral.prices
                ),
            ),
        )
    t = MultiCollateralEventTape(tuple(es))
    env = _env(p, t)
    flat = replay_multi_collateral_actor(env, lambda _: env.flat_action)
    assert flat.full_window and not flat.comparable
    context = dict(
        tape=t,
        policy=p,
        config=_episode_config(),
        exposure_grid=_grid(),
        expected_environment_digest=env.environment_digest,
    )
    samples = tuple(
        multi_collateral_seed_sample(seed, flat, flat, **context) for seed in (2, 3)
    )
    assert all(x.comparison_delta is None for x in samples)
    result = summarize_multi_collateral_samples(
        t, samples, n_bootstrap=16, bootstrap_seed=7, block_size_events=1
    )
    assert (
        result["status"] == "incomplete"
        and result["baseline_settlement_complete"] is False
    )
    assert (
        result["median_total_reward"] is None
        and result["median_comparison_delta"] is None
    )
    assert result["bootstrap"] is None


def test_replay_context_requires_native_environment_pin_and_bounded_baseline():
    from trade_rl.evaluation.experiments.multi_collateral_study_samples import (
        multi_collateral_event_rewards,
        multi_collateral_seed_sample,
    )

    class Proxy:
        def __eq__(self, other):
            return True

    first, baseline, context = _replays()
    with pytest.raises(ValueError, match="environment"):
        multi_collateral_event_rewards(
            replace(first, environment_digest=Proxy()), **context
        )
    with pytest.raises(ValueError, match="roster"):
        multi_collateral_seed_sample(
            2, first, replace(baseline, actions=None), **context
        )


def test_concurrent_starts_preserve_single_attempt(cohort, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from trade_rl.evaluation.experiments import multi_collateral_study as api

    plan, roots = cohort
    root = tmp_path / "study"
    with pytest.raises(ValueError, match="digest"):
        api.prepare_multi_collateral_study(
            root, plan, bundle_roots=roots[::-1], expected_plan_digest=plan.digest
        )
    assert not root.exists()
    api.prepare_multi_collateral_study(
        root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
    )

    def attempt():
        try:
            return api.run_multi_collateral_study(
                root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
            )
        except ValueError as error:
            assert "started" in str(error)
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: attempt(), range(2)))
    assert sum(r is not None for r in results) == 1
    result = next(r for r in results if r is not None)
    assert (
        api.verify_multi_collateral_study(
            root,
            plan,
            bundle_roots=roots,
            expected_plan_digest=plan.digest,
            expected_summary_digest=result.summary_digest,
        )
        == result
    )
