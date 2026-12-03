"""Synthetic multi-seed credit Study and exact event sampling."""

from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256

import pytest

from tests.evaluation.test_credit_published_comparison import _plan, _publish
from tests.simulation.test_credit_event import DAY
from tests.simulation.test_credit_target_session import _tape
from tests.strategies.rl.test_credit_gym import _env, _risk_config
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.evaluation.experiments.contracts.research import StudyResearchContext


def _study(train, evaluation, limits, digests=("a" * 64, "b" * 64)):
    from trade_rl.evaluation.experiments.credit_study import (
        CreditSeedBundle,
        CreditStudyPlan,
    )

    context = StudyResearchContext((), ())
    return CreditStudyPlan(
        replace(
            _plan(train, evaluation, limits, digests[0]),
            research_context_digest=context.digest,
        ),
        context,
        tuple(
            CreditSeedBundle(seed, digest)
            for seed, digest in zip((2, 3), digests, strict=True)
        ),
        n_bootstrap=16,
        bootstrap_seed=7,
        block_size_events=1,
    )


def test_plan_fixes_seed_roster_and_training_controls(tmp_path):
    train, limits = _publish(tmp_path / "train")
    evaluation, _ = _publish(tmp_path / "eval", shift=10 * DAY)
    plan = _study(train, evaluation, limits)
    assert plan.comparison_for_seed(3).training_config.ppo_seed == 3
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
        {"block_size_events": 0},
        {
            "comparison": replace(
                plan.comparison,
                training_config=replace(plan.comparison.training_config, reset_seed=3),
            )
        },
        {"research_context": StudyResearchContext(("e" * 64,), ())},
    ):
        with pytest.raises(ValueError):
            replace(plan, **changes)
    with pytest.raises(ValueError):
        plan.comparison_for_seed(9)


def _replays(*, capacity=F(20), rates=(F(0), F(0), F(0))):
    from trade_rl.strategies.rl.credit_replay import replay_credit_actor

    tape, policy, limits = _tape(
        prices=(100, 100, 110, 110, 110), terminal_capacity=capacity, rates=rates
    )
    config = _risk_config()
    env = _env(tape, policy, limits, config)
    a = iter(([3, 0], [0, 0], [0, 0]))
    first = replay_credit_actor(env, lambda _: next(a))
    cash = replay_credit_actor(env, lambda _: env.flat_action)
    context = dict(tape=tape, policy=policy, limits=limits, config=config)
    return first, cash, context


def test_exact_event_rewards_include_terminal_and_reconcile():
    from trade_rl.evaluation.experiments.credit_study_samples import (
        credit_event_rewards,
    )

    first, cash, context = _replays()
    result = credit_event_rewards(first, **context)
    assert result == (F(0), F(1, 20), F(0), F(0))
    assert sum(result, F(0)) == first.total_reward
    assert len(result) == 4 > len(first.actions)
    assert credit_event_rewards(cash, **context) == (F(0),) * 4
    with pytest.raises(ValueError, match="reconcile"):
        credit_event_rewards(replace(first, total_reward=F(0)), **context)


def test_event_receipts_resealed_wrong_order_and_bad_terminal_refused():
    from trade_rl.evaluation.experiments.credit_study_samples import (
        credit_event_rewards,
    )

    first, _, context = _replays()
    rows = [strict_json_loads(raw.decode()) for raw in first.step_receipts]
    rows[0]["transitions"][0]["event"]["event_digest"] = "f" * 64
    forged = replace(
        first,
        step_receipts=tuple(canonical_json_bytes(row) for row in rows),
        step_digests=tuple(content_digest(row) for row in rows),
    )
    with pytest.raises(ValueError, match="event"):
        credit_event_rewards(forged, **context)
    with pytest.raises(ValueError, match="terminal"):
        credit_event_rewards(replace(first, final_equity_quote=F(123)), **context)


def test_seed_median_bootstrap_and_incomplete_are_distinct():
    from trade_rl.evaluation.comparison.bootstrap import moving_block_mean_test
    from trade_rl.evaluation.experiments.credit_study_samples import (
        summarize_credit_seed_outcomes,
    )

    first, cash, context = _replays()
    options = dict(n_bootstrap=16, bootstrap_seed=7, block_size_events=1)
    summary = summarize_credit_seed_outcomes(
        ((2, first), (3, cash)), **context, **options
    )
    assert summary["status"] == "complete"
    assert summary["median_total_reward"] == "1/40"
    assert summary["worst_seed"] == 3
    assert summary["mean_median_event_increment"] == "1/160"
    expected = moving_block_mean_test(
        (0.0, 0.025, 0.0, 0.0), n_bootstrap=16, seed=7, block_size=1
    )
    assert summary["bootstrap"]["p_value"] == expected.p_value
    first, cash, context = _replays(capacity=F(0))
    summary = summarize_credit_seed_outcomes(
        ((2, first), (3, cash)), **context, **options
    )
    assert summary["status"] == "incomplete"
    assert summary["median_total_reward"] is None and summary["bootstrap"] is None
    assert summary["seeds"][0]["settlement_complete"] is False
    assert summary["seeds"][0]["total_reward"] == str(first.total_reward)


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.evaluation.runs.credit_published import fit_published_credit_ppo

    root = tmp_path_factory.mktemp("credit-study")
    train, limits = _publish(root / "train")
    evaluation, _ = _publish(root / "eval", shift=10 * DAY)
    base = _plan(train, evaluation, limits, "a" * 64)
    roots = []
    digests = []
    for seed in (2, 3):
        bundle = root / f"bundle-{seed}"
        receipt = fit_published_credit_ppo(
            bundle,
            train,
            limits=limits,
            config=base.config,
            exposure_grid=base.exposure_grid,
            training_config=replace(base.training_config, ppo_seed=seed),
            use_fitted_features=True,
        )
        roots.append(bundle)
        digests.append(receipt.manifest_digest)
    return _study(train, evaluation, limits, tuple(digests)), tuple(roots)


def test_real_credit_seed_study_preparation_run_and_reverification(
    cohort, tmp_path, monkeypatch
):
    from trade_rl.evaluation.experiments import credit_study as api
    from trade_rl.strategies.rl import credit_bundle

    plan, roots = cohort
    root = tmp_path / "study"
    with monkeypatch.context() as patch:
        patch.setattr(
            credit_bundle,
            "_load_policy",
            lambda *a: pytest.fail("preparation deserialized model"),
        )
        patch.setattr(
            api,
            "run_published_credit_comparison",
            lambda *a, **k: pytest.fail("preparation ran evaluation"),
        )
        assert (
            api.prepare_credit_study(
                root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
            )
            == plan.digest
        )
    assert {p.name for p in root.iterdir()} == {"plan.json", ".mutation.lock"}
    outcome = api.run_credit_study(
        root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
    )
    assert outcome.summary["status"] == "complete"
    assert outcome.summary["seed_roster"] == [2, 3]
    assert outcome.summary["bootstrap_status"] == "descriptive_fixed_capital_event_mean"
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*.json")}
    assert (
        api.verify_credit_study(
            root,
            plan,
            bundle_roots=roots,
            expected_plan_digest=plan.digest,
            expected_summary_digest=outcome.summary_digest,
        )
        == outcome
    )
    assert before == {p.relative_to(root): p.read_bytes() for p in root.rglob("*.json")}
    with pytest.raises(ValueError, match="started"):
        api.run_credit_study(
            root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
        )
    with pytest.raises(ValueError, match="digest"):
        api.verify_credit_study(
            root,
            plan,
            bundle_roots=roots,
            expected_plan_digest=plan.digest,
            expected_summary_digest="f" * 64,
        )
    # Rehashed, semantically identical but noncanonical bytes must not pass
    # the actual persisted verification boundary.
    noncanonical = b" " + outcome.summary_bytes + b"\n"
    (root / "summary.json").write_bytes(noncanonical)
    with pytest.raises(ValueError, match="replayed"):
        api.verify_credit_study(
            root,
            plan,
            bundle_roots=roots,
            expected_plan_digest=plan.digest,
            expected_summary_digest=sha256(noncanonical).hexdigest(),
        )
    assert (root / "summary.json").read_bytes() == noncanonical
    raw = outcome.summary
    raw["median_total_reward"] = "999"
    (root / "summary.json").write_bytes(canonical_json_bytes(raw))
    with pytest.raises(ValueError, match="replayed"):
        api.verify_credit_study(
            root,
            plan,
            bundle_roots=roots,
            expected_plan_digest=plan.digest,
            expected_summary_digest=content_digest(raw),
        )


def test_short_interest_and_terminal_sublot_debt_are_included():
    from trade_rl.evaluation.experiments.credit_study_samples import (
        credit_event_rewards,
    )
    from trade_rl.strategies.rl.credit_replay import replay_credit_actor

    tape, policy, limits = _tape(rates=(F(0), F(365, 100), F(0)))
    config = _risk_config()
    env = _env(tape, policy, limits, config)
    actions = iter(([1, 0], [0, 0], [0, 0]))
    result = replay_credit_actor(env, lambda _: next(actions))
    # Five units borrowed at event 1. Daily rate .01: .05 at each
    # of events 2/3. At event 3 the hard risk reduction covers one
    # lot, interest first, leaving 4.1 principal; event 4 charges .041.
    assert credit_event_rewards(
        result, tape=tape, policy=policy, limits=limits, config=config
    ) == (F(0), -F(5, 1000), -F(5, 1000), -F(41, 10000))
    assert result.total_reward == -F(141, 10000)
    assert not result.settlement_complete
    assert (
        result.terminal_state_payload["account"]["credit"]["account"]["balances"][1][
            "principal"
        ]
        == "141/1000"
    )


def test_irregular_clock_and_insufficient_blocks_do_not_bootstrap():
    from trade_rl.evaluation.experiments.credit_study_samples import (
        summarize_credit_seed_outcomes,
    )
    from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape
    from trade_rl.strategies.rl.credit_replay import replay_credit_actor

    first, cash, context = _replays()
    result = summarize_credit_seed_outcomes(
        ((2, first), (3, cash)),
        **context,
        n_bootstrap=16,
        bootstrap_seed=7,
        block_size_events=3,
    )
    assert result["status"] == "complete" and result["bootstrap"] is None
    assert result["bootstrap_status"] == "fewer_than_two_blocks"
    tape, policy, limits = _tape()
    last = tape.events[-1]
    tape = CreditEventTape(
        (
            *tape.events[:-1],
            replace(
                last,
                timestamp_ns=last.timestamp_ns + DAY,
                available_at_ns=last.available_at_ns + DAY,
            ),
        )
    )
    config = _risk_config()
    env = _env(tape, policy, limits, config)
    a = replay_credit_actor(env, lambda _: env.flat_action)
    result = summarize_credit_seed_outcomes(
        ((2, a), (3, a)),
        tape=tape,
        policy=policy,
        limits=limits,
        config=config,
        n_bootstrap=16,
        bootstrap_seed=7,
        block_size_events=1,
    )
    assert (
        result["bootstrap_status"] == "irregular_event_clock"
        and result["bootstrap"] is None
    )


def test_prepare_wrong_bundle_seed_roster_and_path_alias_fail_closed(cohort, tmp_path):
    from trade_rl.evaluation.experiments import credit_study as api

    plan, roots = cohort
    root = tmp_path / "study"
    with pytest.raises(ValueError, match="digest"):
        api.prepare_credit_study(
            root, plan, bundle_roots=roots[::-1], expected_plan_digest=plan.digest
        )
    assert not root.exists()
    with pytest.raises(ValueError, match="disjoint"):
        api.prepare_credit_study(
            root,
            plan,
            bundle_roots=(roots[0], roots[0]),
            expected_plan_digest=plan.digest,
        )
    with pytest.raises(ValueError, match="disjoint"):
        api.prepare_credit_study(
            roots[0] / "study",
            plan,
            bundle_roots=roots,
            expected_plan_digest=plan.digest,
        )
    assert not root.exists() and not (roots[0] / "study").exists()
    root.mkdir()
    with pytest.raises(ValueError, match="existing committed"):
        api.verify_credit_study(
            root,
            plan,
            bundle_roots=roots,
            expected_plan_digest=plan.digest,
            expected_summary_digest="a" * 64,
        )
    assert not list(root.iterdir())


def test_started_failure_retains_prior_seed_and_cannot_retry(
    cohort, tmp_path, monkeypatch
):
    from trade_rl.evaluation.experiments import credit_study as api

    plan, roots = cohort
    root = tmp_path / "study"
    api.prepare_credit_study(
        root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
    )
    original = api.run_published_credit_comparison

    def fail_second(c, **kwargs):
        if c.training_config.ppo_seed == 3:
            raise RuntimeError("injected second seed failure")
        return original(c, **kwargs)

    monkeypatch.setattr(api, "run_published_credit_comparison", fail_second)
    with pytest.raises(RuntimeError, match="injected"):
        api.run_credit_study(
            root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
        )
    assert {p.name for p in root.iterdir()} == {
        "plan.json",
        ".mutation.lock",
        "started.json",
        "seeds",
        "failed.json",
    }
    assert {p.name for p in (root / "seeds").iterdir()} == {"0000000002.json"}
    raw = strict_json_loads((root / "failed.json").read_text())
    assert raw["plan_digest"] == plan.digest and raw["error_type"] == "RuntimeError"
    with pytest.raises(ValueError, match="started"):
        api.run_credit_study(
            root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
        )
    with pytest.raises(ValueError):
        api.verify_credit_study(
            root,
            plan,
            bundle_roots=roots,
            expected_plan_digest=plan.digest,
            expected_summary_digest="a" * 64,
        )


def test_concurrent_starts_are_single_attempt(cohort, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from trade_rl.evaluation.experiments import credit_study as api

    plan, roots = cohort
    root = tmp_path / "study"
    api.prepare_credit_study(
        root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
    )

    def attempt():
        try:
            return api.run_credit_study(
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
        api.verify_credit_study(
            root,
            plan,
            bundle_roots=roots,
            expected_plan_digest=plan.digest,
            expected_summary_digest=result.summary_digest,
        )
        == result
    )


def test_sample_receipt_budget_is_checked_before_decode(monkeypatch):
    from trade_rl.evaluation.experiments import credit_study_samples as samples

    first, _, context = _replays()
    monkeypatch.setattr(samples, "_MAX_RECEIPT_BYTES", 1)
    with pytest.raises(ValueError, match="byte bound"):
        samples.credit_event_rewards(first, **context)
