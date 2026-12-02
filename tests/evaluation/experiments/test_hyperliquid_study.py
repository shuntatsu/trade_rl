"""Synthetic preregistered product-seed Study; no market/economic authorization."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.evaluation.test_hyperliquid_published_comparison import _plan, _publish
from tests.simulation.test_hyperliquid_local_account import HOUR
from tests.strategies.rl.test_hyperliquid_bundle import _train_config
from tests.strategies.rl.test_hyperliquid_gym import _env, _tape
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.evaluation.experiments.contracts.research import StudyResearchContext


def _study(train, evaluation, rules, digests=("a" * 64, "b" * 64)):
    from trade_rl.evaluation.experiments.hyperliquid_study import (
        HyperliquidSeedBundle,
        HyperliquidStudyPlan,
    )

    context = StudyResearchContext((), ())
    comparison = replace(
        _plan(train, evaluation, rules, digests[0]),
        research_context_digest=context.digest,
        use_fitted_features=True,
    )
    return HyperliquidStudyPlan(
        comparison=comparison,
        research_context=context,
        training_config=_train_config(),
        seed_bundles=tuple(
            HyperliquidSeedBundle(i, d) for i, d in zip((2, 3), digests, strict=True)
        ),
        n_bootstrap=16,
        bootstrap_seed=7,
        block_size_events=1,
    )


def test_plan_rejects_seed_roster_drift_and_duplicate_bundle(tmp_path):
    train, rules = _publish(tmp_path / "train")
    evaluation, _ = _publish(tmp_path / "eval", shift=2 * HOUR)
    plan = _study(train, evaluation, rules)
    assert plan.comparison_for_seed(3).expected_training_config.ppo_seed == 3
    for changes in (
        {"seed_bundles": plan.seed_bundles[::-1]},
        {"seed_bundles": (plan.seed_bundles[0],)},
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
        {"block_size_events": 0},
        {"training_config": replace(plan.training_config, reset_seed=3)},
        {"research_context": StudyResearchContext(("e" * 64,), ())},
    ):
        with pytest.raises(ValueError):
            replace(plan, **changes)


def _replay(prices, actions, *, capacities=None):
    from trade_rl.strategies.rl.hyperliquid_replay import replay_hyperliquid_actor

    tape, rules = _tape(prices=prices, fee=F(0), capacities=capacities)
    env = _env(tape, rules)
    iterator = iter(actions)
    return tape, replay_hyperliquid_actor(
        env, lambda _: (next(iterator),), manifest_digest="a" * 64
    )


def test_event_samples_include_terminal_events_and_not_actor_aggregates():
    from trade_rl.evaluation.experiments.hyperliquid_study import product_event_rewards

    tape, result = _replay((1000, 1000, 1100, 1200, 1200), (3, 0, 0))
    values = product_event_rewards(result, tape)
    assert values == (-F(9, 10000), F(1, 10), F(1, 10), F(0))
    assert sum(values, F(0)) == result.total_reward
    assert len(values) == len(tape.events) - 1 > result.actor_steps
    with pytest.raises(ValueError):
        product_event_rewards(replace(result, total_reward=F(0)), tape)
    wrong, _ = _tape(prices=(1000, 1000, 1110, 1200, 1200), fee=F(0))
    with pytest.raises(ValueError):
        product_event_rewards(result, wrong)


def test_bootstrap_uses_event_medians_and_retains_invalid_seed():
    from trade_rl.evaluation.comparison.bootstrap import moving_block_mean_test
    from trade_rl.evaluation.experiments.hyperliquid_study import (
        summarize_product_seed_outcomes,
    )

    tape, first = _replay((1000, 1000, 1100, 1200, 1200), (3, 0, 0))
    _, second = _replay((1000, 1000, 1100, 1200, 1200), (2, 2, 2))
    summary = summarize_product_seed_outcomes(
        tape,
        ((2, first), (3, second)),
        n_bootstrap=16,
        bootstrap_seed=7,
        block_size_events=1,
    )
    assert summary["status"] == "complete"
    assert summary["median_total_reward"] == str(first.total_reward / 2)
    # The millisecond tape crosses the UTC hour with a fixed cadence.
    median_values = tuple(
        float(v / 2) for v in (-F(9, 10000), F(1, 10), F(1, 10), F(0))
    )
    expected = moving_block_mean_test(
        median_values, n_bootstrap=16, seed=7, block_size=1
    )
    assert summary["bootstrap"]["p_value"] == expected.p_value
    assert summary["bootstrap"]["block_size"] == 1

    capacities = (F(10), F(10), F(10), F(10), F(0))
    tape, invalid = _replay(
        (1000, 1000, 1100, 1200, 1200), (3, 0, 0), capacities=capacities
    )
    _, second = _replay(
        (1000, 1000, 1100, 1200, 1200), (2, 2, 2), capacities=capacities
    )
    assert not invalid.settlement_complete and second.settlement_complete
    summary = summarize_product_seed_outcomes(
        tape,
        ((2, invalid), (3, second)),
        n_bootstrap=16,
        bootstrap_seed=7,
        block_size_events=1,
    )
    assert summary["status"] == "incomplete"
    assert summary["bootstrap"] is None
    assert summary["median_total_reward"] is None
    assert summary["seeds"][0]["total_reward"] == str(invalid.total_reward)


@pytest.fixture
def prepared_inputs(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.evaluation.runs.hyperliquid_published import (
        fit_published_hyperliquid_ppo,
    )

    train, rules = _publish(tmp_path / "train")
    evaluation, _ = _publish(tmp_path / "eval", shift=2 * HOUR)
    base = _plan(train, evaluation, rules, "a" * 64)
    roots = []
    digests = []
    for seed in (2, 3):
        root = tmp_path / f"bundle-{seed}"
        receipt = fit_published_hyperliquid_ppo(
            root,
            train,
            rules=rules,
            config=base.config,
            exposure_grid=base.exposure_grid,
            training_config=replace(_train_config(), ppo_seed=seed),
            use_fitted_features=True,
        )
        roots.append(root)
        digests.append(receipt.manifest_digest)
    return _study(train, evaluation, rules, tuple(digests)), tuple(roots)


def test_real_seed_complete_preparation_execution_and_reverification(
    prepared_inputs, tmp_path, monkeypatch
):
    from trade_rl.evaluation.experiments import hyperliquid_study as study
    from trade_rl.strategies.rl import hyperliquid_bundle

    plan, roots = prepared_inputs
    root = tmp_path / "study"
    from trade_rl.evaluation.runs.hyperliquid_published import (
        build_published_hyperliquid_env,
    )
    from trade_rl.strategies.rl.hyperliquid_bundle import (
        verify_hyperliquid_ppo_bundle_inputs,
    )

    c = plan.comparison
    training = build_published_hyperliquid_env(
        c.training,
        rules=c.rules,
        config=c.config,
        exposure_grid=c.exposure_grid,
        fit_features=True,
    )
    evaluation = build_published_hyperliquid_env(
        c.evaluation,
        rules=c.rules,
        config=c.config,
        exposure_grid=c.exposure_grid,
        feature_transform=training.fitted_feature_transform,
    )
    verify_hyperliquid_ppo_bundle_inputs(
        str(roots[0]),
        expected_digest=plan.seed_bundles[0].bundle_digest,
        training_env=training,
        evaluation_env=evaluation,
        expected_evaluation_digest=evaluation.environment_digest,
        expected_training_config=plan.training_config,
    )
    with monkeypatch.context() as patch:

        def forbidden(*args, **kwargs):
            pytest.fail("preparation attempted model deserialization")

        patch.setattr(hyperliquid_bundle, "_load_policy", forbidden)
        study.prepare_hyperliquid_study(
            root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
        )
    assert {p.name for p in root.iterdir()} == {"plan.json", ".mutation.lock"}
    outcome = study.run_hyperliquid_study(
        root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
    )
    assert outcome.summary["seed_roster"] == [2, 3]
    assert outcome.summary["status"] == "complete"
    assert len(outcome.summary["results"]) == 2
    assert (
        study.verify_hyperliquid_study(
            root,
            plan,
            bundle_roots=roots,
            expected_plan_digest=plan.digest,
            expected_summary_digest=outcome.summary_digest,
        )
        == outcome
    )
    with pytest.raises((FileExistsError, ValueError, RuntimeError)):
        study.run_hyperliquid_study(
            root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
        )


def test_wrong_seed_manifest_rejected_before_preparation(
    prepared_inputs, tmp_path, monkeypatch
):
    from trade_rl.evaluation.experiments import hyperliquid_study as study
    from trade_rl.strategies.rl import hyperliquid_bundle

    plan, roots = prepared_inputs
    wrong = replace(plan, training_config=replace(plan.training_config, n_epochs=2))

    def forbidden(*args, **kwargs):
        pytest.fail("unsafe model load on wrong registered training config")

    monkeypatch.setattr(hyperliquid_bundle, "_load_policy", forbidden)
    with pytest.raises(ValueError, match="training config"):
        study.prepare_hyperliquid_study(
            tmp_path / "bad",
            wrong,
            bundle_roots=roots,
            expected_plan_digest=wrong.digest,
        )
    assert not (tmp_path / "bad").exists()


def test_resealed_summary_or_seed_result_refused(prepared_inputs, tmp_path):
    from trade_rl.evaluation.experiments import hyperliquid_study as study

    plan, roots = prepared_inputs
    root = tmp_path / "study"
    study.prepare_hyperliquid_study(
        root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
    )
    outcome = study.run_hyperliquid_study(
        root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
    )
    path = root / "summary.json"
    summary = strict_json_loads(path.read_text())
    summary["median_total_reward"] = "123"
    path.write_bytes(canonical_json_bytes(summary))
    with pytest.raises(ValueError, match="summary"):
        study.verify_hyperliquid_study(
            root,
            plan,
            bundle_roots=roots,
            expected_plan_digest=plan.digest,
            expected_summary_digest=content_digest(summary),
        )
    path.write_bytes(canonical_json_bytes(outcome.summary))
    arm = root / "seeds" / "0000000002.json"
    payload = strict_json_loads(arm.read_text())
    payload["candidate"]["final_equity_quote"] = "0"
    arm.write_bytes(canonical_json_bytes(payload))
    with pytest.raises(ValueError, match="seed result"):
        study.verify_hyperliquid_study(
            root,
            plan,
            bundle_roots=roots,
            expected_plan_digest=plan.digest,
            expected_summary_digest=outcome.summary_digest,
        )


def test_bootstrap_withholds_small_or_irregular_clock_sample():
    from trade_rl.evaluation.experiments.hyperliquid_study import (
        summarize_product_seed_outcomes,
    )
    from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
    from trade_rl.strategies.rl.hyperliquid_replay import replay_hyperliquid_actor

    tape, first = _replay((1000, 1000, 1100, 1200, 1200), (3, 0, 0))
    _, second = _replay((1000, 1000, 1100, 1200, 1200), (2, 2, 2))
    summary = summarize_product_seed_outcomes(
        tape,
        ((2, first), (3, second)),
        n_bootstrap=16,
        bootstrap_seed=7,
        block_size_events=3,
    )
    assert summary["status"] == "complete"
    assert summary["bootstrap"] is None
    assert summary["bootstrap_status"] == "fewer_than_two_blocks"

    original, rules = _tape(prices=(1000, 1000, 1100, 1200, 1200), fee=F(0))
    tape = HyperliquidEventTape(
        tuple(
            replace(
                e,
                timestamp_ns=e.timestamp_ns + (1_000_000 if i >= 3 else 0),
                available_at_ns=e.available_at_ns + (1_000_000 if i >= 3 else 0),
            )
            for i, e in enumerate(original.events)
        )
    )
    outcomes = []
    for seed, actions in ((2, (3, 0, 0)), (3, (2, 2, 2))):
        iterator = iter(actions)
        result = replay_hyperliquid_actor(
            _env(tape, rules), lambda _: (next(iterator),), manifest_digest="a" * 64
        )
        outcomes.append((seed, result))
    summary = summarize_product_seed_outcomes(
        tape,
        tuple(outcomes),
        n_bootstrap=16,
        bootstrap_seed=7,
        block_size_events=1,
    )
    assert summary["status"] == "complete" and summary["bootstrap"] is None
    assert summary["bootstrap_status"] == "irregular_event_clock"


def test_wrong_seed_identity_and_swapped_roots_fail_closed(prepared_inputs, tmp_path):
    from trade_rl.evaluation.experiments import hyperliquid_study as study

    plan, roots = prepared_inputs
    first, second = plan.seed_bundles
    swapped = replace(
        plan,
        seed_bundles=(
            replace(first, bundle_digest=second.bundle_digest),
            replace(second, bundle_digest=first.bundle_digest),
        ),
        comparison=replace(plan.comparison, bundle_digest=second.bundle_digest),
    )
    with pytest.raises(ValueError, match="training config"):
        study.prepare_hyperliquid_study(
            tmp_path / "bad",
            swapped,
            bundle_roots=roots[::-1],
            expected_plan_digest=swapped.digest,
        )
    assert not (tmp_path / "bad").exists()
    with pytest.raises(ValueError, match="roster|distinct"):
        study.prepare_hyperliquid_study(
            tmp_path / "bad",
            plan,
            bundle_roots=(roots[0], roots[0]),
            expected_plan_digest=plan.digest,
        )


def test_interrupted_seed_attempt_keeps_previous_result_and_cannot_retry(
    prepared_inputs, tmp_path, monkeypatch
):
    from trade_rl.evaluation.experiments import hyperliquid_study as study

    plan, roots = prepared_inputs
    root = tmp_path / "study"
    study.prepare_hyperliquid_study(
        root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
    )
    original = study.run_published_hyperliquid_comparison

    def fail_second(c, **kwargs):
        if c.expected_training_config.ppo_seed == 3:
            raise RuntimeError("synthetic failure")
        return original(c, **kwargs)

    monkeypatch.setattr(study, "run_published_hyperliquid_comparison", fail_second)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        study.run_hyperliquid_study(
            root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
        )
    assert (root / "started.json").is_file()
    assert (root / "seeds" / "0000000002.json").is_file()
    assert not (root / "seeds" / "0000000003.json").exists()
    assert (root / "failed.json").is_file()
    assert not (root / "summary.json").exists()
    with pytest.raises(ValueError, match="already started"):
        study.run_hyperliquid_study(
            root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
        )
    with pytest.raises(ValueError, match="roster"):
        study.verify_hyperliquid_study(
            root,
            plan,
            bundle_roots=roots,
            expected_plan_digest=plan.digest,
            expected_summary_digest="f" * 64,
        )
