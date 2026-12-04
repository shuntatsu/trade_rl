"""Published hourly credit: exact rate binding, fitted PPO and seed Study."""

from dataclasses import replace
from fractions import Fraction as F

import numpy as np
import pytest

from tests.simulation.test_binance_credit_orders import hourly_order_tape
from tests.strategies.rl.test_binance_credit_runtime import hourly_env
from trade_rl.data import MarketDataset, publish_market_dataset_artifact
from trade_rl.evaluation.credit_dataset import credit_tape_provenance
from trade_rl.evaluation.runs.credit_published import PublishedCreditInputs
from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape


def rebind(tape, policy, dataset_id):
    p = replace(
        policy, rules=tuple(replace(r, dataset_id=dataset_id) for r in policy.rules)
    )
    return CreditEventTape(
        tuple(
            replace(e, dataset_id=dataset_id, policy_digest=p.digest)
            for e in tape.events
        )
    ), p


def hourly_data(
    *, shift=0, terminal_feature=100.0, native=None, rates=(F(1, 10000), F(0), F(0))
):
    tape, policy, limits = hourly_order_tape(shift=shift, limits=native, rates=rates)
    n = len(tape.events)
    mark = np.tile([100.0, 50.0], (n, 1))
    local = np.repeat(
        np.asarray(
            [1.0, 3.0, 5.0, 7.0, terminal_feature, terminal_feature], dtype=np.float32
        )[:, None, None],
        2,
        axis=1,
    )
    ds = MarketDataset(
        dataset_id=tape.events[0].dataset_id,
        symbols=("AAA", "BBB"),
        timestamps=np.asarray(
            [e.timestamp_ns for e in tape.events], dtype="datetime64[ns]"
        ),
        features=local,
        global_features=(local[:, 0, :] * 2 + 10),
        open=mark,
        high=mark,
        low=mark,
        close=mark,
        volume=np.full((n, 2), 1000.0),
        funding_rate=np.zeros((n, 2)),
        funding_due=np.zeros((n, 2), dtype=bool),
        funding_event_count=np.zeros((n, 2), dtype=np.int32),
        mark_price=mark,
        lot_size=np.ones((n, 2)),
        borrow_rate=np.zeros((n, 2)),
        borrow_available=np.ones((n, 2), dtype=bool)
        if tape.events[0].borrowing is None
        else np.asarray(
            [e.borrowing.sell_borrow_allowed for e in tape.events], dtype=bool
        ),
        tradable=np.ones((n, 2), dtype=bool),
        feature_available=np.ones((n, 2, 1), dtype=bool),
        feature_names=("signal",),
        global_feature_names=("global",),
        feature_config_digest="e" * 64,
        periods_per_year=8760,
    )
    ds = ds.with_content_identity(credit_tape_provenance(tape, policy))
    tape, policy = rebind(tape, policy, ds.dataset_id)
    return ds, tape, policy, limits


def published(root, **kwargs):
    d, t, p, limits = hourly_data(**kwargs)
    artifact = publish_market_dataset_artifact(root, d)
    return PublishedCreditInputs(root, artifact.artifact_digest, t, t.digest, p), limits


def test_hourly_publication_binds_rates_and_refuses_annual_rate_projection(tmp_path):
    from tests.evaluation.test_credit_dataset_binding import _load

    ds, t, p, limits = hourly_data()
    binding = credit_tape_provenance(t, p)["credit_event_binding"]
    assert binding["schema"] == "local_credit_binance_hourly_dataset_binding_v1"
    assert credit_tape_provenance(*rebind(t, p, "f" * 64)) == credit_tape_provenance(
        t, p
    )
    a = publish_market_dataset_artifact(tmp_path / "data", ds)
    assert _load(a.root, a, t, p, limits)[2] == t
    for index in (0, 1, 2):
        rates = list(t.events[1].hourly_interest_rates)
        rates[index] += F(1, 10000)
        changed = CreditEventTape(
            (
                t.events[0],
                replace(t.events[1], hourly_interest_rates=tuple(rates)),
                *t.events[2:],
            )
        )
        with pytest.raises(ValueError, match="provenance"):
            _load(a.root, a, changed, p, limits)
    annual = np.zeros((6, 2))
    annual[1, 0] = 0.01
    bad = replace(
        ds, identity_payload_json=None, borrow_rate=annual
    ).with_content_identity(credit_tape_provenance(t, p))
    t2, p2 = rebind(t, p, bad.dataset_id)
    b = publish_market_dataset_artifact(tmp_path / "bad", bad)
    with pytest.raises(ValueError, match="annual|borrowing-rate"):
        _load(b.root, b, t2, p2, limits)


def test_hourly_feature_fit_uses_actor_rows_and_mode_is_bound(tmp_path):
    from tests.strategies.rl.test_credit_features import _data
    from trade_rl.evaluation.runs.credit_published import build_published_credit_env
    from trade_rl.strategies.rl.credit_features import (
        CreditFeatureView,
        fit_credit_feature_transform,
    )

    train, limits = published(tmp_path / "train")
    template = hourly_env()
    kwargs = dict(limits=limits, config=template._config, exposure_grid=template._grid)
    env = build_published_credit_env(train, **kwargs, fit_features=True)
    fit = env.fitted_feature_transform
    assert fit.hourly_interest
    assert fit.local.mean == (4.0,)
    assert fit.global_mean == (18.0,)
    assert fit.local.stop_index == 4
    later, _ = published(tmp_path / "later", shift=20, terminal_feature=999.0)
    evaluation = build_published_credit_env(later, **kwargs, feature_transform=fit)
    assert (
        evaluation.observation_schema
        == "local_credit_binance_feature_gym_observation_v1"
    )
    assert env.semantic_payload() == evaluation.semantic_payload()
    obs, _ = evaluation.reset()
    assert obs.shape == (57,)
    assert obs[-11] == 3600 and obs[-10] == 1
    np.testing.assert_array_equal(
        obs[-9:], evaluation._feature_view.observe(0, terminated=False)
    )
    with pytest.raises(ValueError, match="own fitted"):
        evaluation.require_training_feature_scope()
    from tests.simulation.test_credit_event import DAY

    d, t, p, _ = _data(shift=30000 * DAY)
    assert t.events[0].timestamp_ns > fit.training_terminal_ns
    with pytest.raises(ValueError, match="interest mode"):
        CreditFeatureView(d, t, "a" * 64, fit, template._config)
    d, t, _, _ = hourly_data(terminal_feature=12345.0)
    another = fit_credit_feature_transform(
        d, t, dataset_artifact_digest="a" * 64, config=template._config
    )
    assert (
        another.local.mean == fit.local.mean and another.global_mean == fit.global_mean
    )


def test_hourly_sample_includes_on_borrow_and_periodic_and_terminal():
    from trade_rl.evaluation.experiments.credit_study_samples import (
        credit_event_rewards,
    )
    from trade_rl.strategies.rl.credit_replay import replay_credit_actor

    env = hourly_env()
    actions = iter(([3, 0], [0, 0], [0, 0], [0, 0]))
    result = replay_credit_actor(env, lambda _: next(actions))
    rewards = credit_event_rewards(
        result,
        tape=env._tape,
        policy=env._policy,
        limits=env._limits,
        config=env._config,
    )
    assert result.comparable
    assert len(rewards) == 5
    assert rewards[0] == -F(1, 20000)
    assert rewards[1] == -F(1, 20000)
    assert rewards[2] == -F(1, 20000)
    assert rewards[3] == -F(1, 20000)
    assert rewards[4] == -F(1, 20000)
    assert sum(rewards, F(0)) == result.total_reward == -F(1, 4000)


def test_hourly_publication_dynamic_limits_and_direction_mask(tmp_path):
    from tests.evaluation.test_credit_dataset_binding import _load
    from tests.simulation.test_credit_dynamic_borrowing import _dynamic, _terms
    from trade_rl.evaluation.runs.credit_published import build_published_credit_env

    native = _dynamic(_terms(caps=(1000, 10, 20), sell=(True, False)))
    d, t, p, limits = hourly_data(native=native)
    a = publish_market_dataset_artifact(tmp_path / "dynamic", d)
    assert _load(a.root, a, t, p, limits)[2] == t
    inputs = PublishedCreditInputs(a.root, a.artifact_digest, t, t.digest, p)
    template = hourly_env()
    env = build_published_credit_env(
        inputs,
        limits=limits,
        config=template._config,
        exposure_grid=template._grid,
        fit_features=True,
    )
    obs, _ = env.reset()
    assert (
        env.observation_schema
        == "local_credit_binance_dynamic_feature_gym_observation_v1"
    )
    assert obs.shape == (67,)
    changed = d.resolved_array("borrow_available").copy()
    changed[0, 1] = True
    bad = replace(
        d, identity_payload_json=None, borrow_available=changed
    ).with_content_identity(credit_tape_provenance(t, p))
    t2, p2 = rebind(t, p, bad.dataset_id)
    b = publish_market_dataset_artifact(tmp_path / "wrong_direction", bad)
    with pytest.raises(ValueError, match="direction mask"):
        _load(b.root, b, t2, p2, limits)


def test_hourly_event_samples_refuse_legacy_schema_and_resealed_terminal_rate():
    from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
    from trade_rl.artifacts.hashing import content_digest
    from trade_rl.evaluation.experiments.credit_study_samples import (
        credit_event_rewards,
    )
    from trade_rl.strategies.rl.credit_replay import replay_credit_actor

    env = hourly_env()
    replay = replay_credit_actor(env, lambda _: env.flat_action)
    kwargs = dict(
        tape=env._tape, policy=env._policy, limits=env._limits, config=env._config
    )
    rows = [strict_json_loads(raw.decode()) for raw in replay.step_receipts]
    rows[0]["transitions"][0]["event"]["schema"] = "local_credit_event_risk_receipt_v1"
    changed = replace(
        replay,
        step_receipts=tuple(canonical_json_bytes(row) for row in rows),
        step_digests=tuple(content_digest(row) for row in rows),
    )
    with pytest.raises(ValueError, match="event sample"):
        credit_event_rewards(changed, **kwargs)
    terminal = replay.terminal_state_payload
    terminal["hourly_interest_rates"][0] = "0"
    digest = content_digest(terminal)
    changed = replace(
        replay,
        terminal_state_bytes=canonical_json_bytes(terminal),
        terminal_state_digest=digest,
    )
    with pytest.raises(ValueError, match="terminal ledger"):
        credit_event_rewards(changed, **kwargs)


def comparison(train, later, limits, digest, *, features=True, seed=2):
    from trade_rl.evaluation.experiments.contracts.research import StudyResearchContext
    from trade_rl.evaluation.runs.credit_published import CreditComparisonPlan
    from trade_rl.evaluation.runs.provenance import build_candidate_run_provenance
    from trade_rl.strategies.rl.portfolio_training import SharedPortfolioPPOConfig

    template = hourly_env()
    context = StudyResearchContext((), ())
    prov = build_candidate_run_provenance(research_context_digest=context.digest)
    return CreditComparisonPlan(
        train,
        later,
        limits,
        replace(template._config, terminal_reserve_events=2),
        template._grid,
        digest,
        context.digest,
        prov["implementation_digest"],
        prov["runtime_environment_digest"],
        SharedPortfolioPPOConfig(
            total_timesteps=36,
            n_steps=4,
            batch_size=2,
            n_epochs=1,
            reset_seed=1,
            ppo_seed=seed,
        ),
        features,
    )


def test_hourly_comparison_rejects_mixed_interest_modes(tmp_path):
    from tests.evaluation.test_credit_published_comparison import _publish
    from tests.simulation.test_credit_event import DAY

    train, limits = published(tmp_path / "hourly")
    annual, _ = _publish(tmp_path / "annual", shift=30000 * DAY)
    assert annual.tape.events[0].timestamp_ns > train.tape.events[-1].timestamp_ns
    with pytest.raises(ValueError, match="interest mode"):
        comparison(train, annual, limits, "a" * 64)


def fit_bundle(root, plan):
    from trade_rl.evaluation.runs.credit_published import fit_published_credit_ppo

    return fit_published_credit_ppo(
        root,
        plan.training,
        limits=plan.limits,
        config=plan.config,
        exposure_grid=plan.exposure_grid,
        training_config=plan.training_config,
        use_fitted_features=plan.use_fitted_features,
    )


@pytest.mark.parametrize("features", [False, True])
def test_real_hourly_published_credit_comparison_and_reverification(
    tmp_path, monkeypatch, features
):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
    from trade_rl.artifacts.hashing import content_digest
    from trade_rl.evaluation.runs import credit_published as api
    from trade_rl.strategies.rl import credit_features

    train, limits = published(tmp_path / "train")
    later, _ = published(tmp_path / "later", shift=20, terminal_feature=9999.0)
    plan = comparison(train, later, limits, "a" * 64, features=features)
    fit = fit_bundle(tmp_path / "model", plan)
    assert (
        fit.actor_steps == 36
        and fit.completed_episodes == 12
        and fit.optimizer_steps == 18
    )
    rows = [
        strict_json_loads(line)
        for line in (fit.root / "journal.jsonl").read_text().splitlines()
    ]
    assert any(
        F(q) > 0
        for row in rows
        for tr in row["step_receipt"]["transitions"]
        for fill in tr["event"]["fills"]
        for q in fill["on_borrow_interest_units"]
    )
    plan = replace(plan, bundle_digest=fit.manifest_digest)
    original = credit_features.fit_credit_feature_transform
    fitted = []

    def guarded(dataset, tape, **kw):
        assert dataset.dataset_id == train.tape.events[0].dataset_id
        fitted.append(dataset.dataset_id)
        return original(dataset, tape, **kw)

    monkeypatch.setattr(credit_features, "fit_credit_feature_transform", guarded)
    result = api.publish_credit_comparison(
        tmp_path / "result",
        plan,
        bundle_root=fit.root,
        expected_plan_digest=plan.digest,
    )
    assert result.result.baseline.total_reward == 0
    assert result.result.baseline.final_equity_quote == 1000
    assert result.result.candidate.comparable
    assert result.result.comparison_delta == result.result.candidate.total_reward
    assert result.result.candidate.manifest_digest == fit.manifest_digest
    assert (
        api.verify_credit_comparison(
            result.root,
            plan,
            bundle_root=fit.root,
            expected_plan_digest=plan.digest,
            expected_result_digest=result.result_digest,
        )
        == result.result
    )
    assert bool(fitted) == features
    value = strict_json_loads((result.root / "result.json").read_text())
    value["comparison_delta"] = "1"
    (result.root / "result.json").write_bytes(canonical_json_bytes(value))
    with pytest.raises(ValueError, match="deterministic replay"):
        api.verify_credit_comparison(
            result.root,
            plan,
            bundle_root=fit.root,
            expected_plan_digest=plan.digest,
            expected_result_digest=content_digest(value),
        )


def test_real_hourly_published_credit_seed_study_and_reverification(
    tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.evaluation.experiments import credit_study as api
    from trade_rl.evaluation.experiments.contracts.research import StudyResearchContext
    from trade_rl.strategies.rl import credit_bundle

    train, limits = published(tmp_path / "train")
    later, _ = published(tmp_path / "later", shift=20)
    template = comparison(train, later, limits, "a" * 64)
    roots = tuple(tmp_path / f"seed-{seed}" for seed in (2, 3))
    receipts = tuple(
        fit_bundle(
            root,
            replace(
                template,
                training_config=replace(template.training_config, ppo_seed=seed),
            ),
        )
        for seed, root in zip((2, 3), roots, strict=True)
    )
    plan = api.CreditStudyPlan(
        replace(template, bundle_digest=receipts[0].manifest_digest),
        StudyResearchContext((), ()),
        tuple(
            api.CreditSeedBundle(seed, r.manifest_digest)
            for seed, r in zip((2, 3), receipts, strict=True)
        ),
        n_bootstrap=16,
        bootstrap_seed=7,
        block_size_events=1,
    )
    root = tmp_path / "study"
    with monkeypatch.context() as patch:
        patch.setattr(
            credit_bundle,
            "_load_policy",
            lambda *a: pytest.fail("preflight deserialized checkpoint"),
        )
        assert (
            api.prepare_credit_study(
                root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
            )
            == plan.digest
        )
    outcome = api.run_credit_study(
        root, plan, bundle_roots=roots, expected_plan_digest=plan.digest
    )
    assert outcome.summary["status"] == "complete"
    assert outcome.summary["seed_roster"] == [2, 3]
    assert outcome.summary["bootstrap_status"] == "descriptive_fixed_capital_event_mean"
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


def test_hourly_incomplete_seed_suppresses_selection_and_bootstrap():
    from trade_rl.evaluation.experiments.credit_study_samples import (
        summarize_credit_seed_outcomes,
    )
    from trade_rl.strategies.rl.credit_replay import replay_credit_actor

    env = hourly_env(base_rate=F(1, 10000))
    actions = iter(([1, 0], [0, 0], [0, 0], [0, 0]))
    failed = replay_credit_actor(env, lambda _: next(actions))
    cash = replay_credit_actor(env, lambda _: env.flat_action)
    assert failed.full_window and not failed.comparable
    summary = summarize_credit_seed_outcomes(
        ((2, failed), (3, cash)),
        tape=env._tape,
        policy=env._policy,
        limits=env._limits,
        config=env._config,
        n_bootstrap=16,
        bootstrap_seed=7,
        block_size_events=1,
    )
    assert summary["status"] == "incomplete"
    assert summary["median_total_reward"] is None and summary["bootstrap"] is None
    assert summary["seeds"][0]["total_reward"] == str(failed.total_reward)
    assert not summary["seeds"][0]["settlement_complete"]


def test_hourly_terminal_reserve_requires_causal_sale_then_cover():
    from tests.simulation.test_credit_target_session import _config, _session

    for reserve, count in ((1, 4), (2, 5)):
        tape, policy, limits = hourly_order_tape(count=count)
        session = _session(
            tape, policy, limits, _config(terminal_reserve_events=reserve)
        )
        first = session.step((None, F(-4)))
        assert first.after.account.credit.account.balance("BBB").principal == 4
        assert first.after.account.credit.account.balance("USDT").free == 1200
        final = session.step((F(15), None))
        sell = final.transitions[1]
        assert sell.kind == "terminal_settlement"
        assert sell.refused_orders and sell.refused_orders[0][0] == 1
        assert sell.event.after.account.credit.account.balance("AAA").free == 0
        assert sell.event.after.account.credit.account.balance("BBB").principal == 4
        assert final.settlement_complete == (reserve == 2)
        if reserve == 2:
            cover = final.transitions[2]
            assert cover.event.fills[0].filled_quantity == 4
            assert cover.event.fills[0].borrowed_units == (0, 0, 0)
            assert final.after.account.credit.account.balance("BBB").debt == 0
        else:
            assert final.after.account.credit.account.balance("BBB").debt == 4


def test_real_hourly_fractional_credit_controlled_experiment(tmp_path):
    """Actual software-only budget comparison, with positive short interest."""
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from tests.evaluation.experiments.test_credit_experiment import _research
    from trade_rl.artifacts.canonical import strict_json_loads
    from trade_rl.artifacts.hashing import content_digest
    from trade_rl.evaluation.experiments import ControlledFactor
    from trade_rl.evaluation.experiments import credit_experiment as api
    from trade_rl.evaluation.experiments import credit_study as study
    from trade_rl.evaluation.experiments.contracts.research import StudyResearchContext

    rates = (F(1, 10000), F(1, 10000), F(1, 10000))
    train, limits = published(tmp_path / "train", rates=rates)
    later, _ = published(tmp_path / "later", shift=20, rates=rates)
    template = comparison(train, later, limits, "a" * 64)
    template = replace(
        template, config=replace(template.config, terminal_fractional_settlement=True)
    )
    cohorts = []
    saw_fractional = False
    for label, budget in (("baseline", 12), ("candidate", 24)):
        c = replace(
            template,
            training_config=replace(template.training_config, total_timesteps=budget),
        )
        roots = tuple(tmp_path / f"{label}-{seed}" for seed in (2, 3))
        fits = tuple(
            fit_bundle(
                root,
                replace(c, training_config=replace(c.training_config, ppo_seed=seed)),
            )
            for seed, root in zip((2, 3), roots, strict=True)
        )
        assert all(
            f.actor_steps == budget and f.completed_episodes == budget // 3
            for f in fits
        )
        for f in fits:
            for line in (f.root / "journal.jsonl").read_text().splitlines():
                row = strict_json_loads(line)
                for tr in row["step_receipt"]["transitions"]:
                    event = tr["event"]
                    receipt = event.get("fractional_terminal_settlement")
                    if receipt is not None:
                        assert tr["kind"] == "terminal_settlement"
                        saw_fractional |= bool(receipt["fills"])
        plan = study.CreditStudyPlan(
            replace(c, bundle_digest=fits[0].manifest_digest),
            StudyResearchContext((), ()),
            tuple(
                study.CreditSeedBundle(seed, f.manifest_digest)
                for seed, f in zip((2, 3), fits, strict=True)
            ),
            n_bootstrap=16,
            bootstrap_seed=7,
            block_size_events=1,
        )
        inputs = api.CreditCohortInputs(tmp_path / label, roots)
        study.prepare_credit_study(
            inputs.study_root,
            plan,
            bundle_roots=roots,
            expected_plan_digest=plan.digest,
        )
        cohorts.append((plan, inputs))
    assert saw_fractional
    base, base_inputs = cohorts[0]
    candidate, inputs = cohorts[1]
    # The fractional settlement approximation is a fixed economic control.
    altered = replace(
        candidate,
        comparison=replace(
            candidate.comparison,
            config=replace(
                candidate.comparison.config, terminal_fractional_settlement=False
            ),
        ),
    )
    with pytest.raises(ValueError, match="fixed"):
        api.validate_credit_factor(base, altered, ControlledFactor.PPO_TRAINING_BUDGET)
    baseline = study.run_credit_study(
        base_inputs.study_root,
        base,
        bundle_roots=base_inputs.bundle_roots,
        expected_plan_digest=base.digest,
    )
    assert baseline.summary["status"] == "complete"
    research = _research(base, baseline.summary_digest, budget=1)
    root = tmp_path / "research"
    head = api.create_credit_research(
        root,
        research,
        baseline_inputs=base_inputs,
        expected_plan_digest=research.digest,
    )
    registered, head = api.register_credit_experiment(
        root,
        research,
        baseline_inputs=base_inputs,
        trials=(),
        expected_plan_digest=research.digest,
        expected_history_digest=head,
        candidate=candidate,
        candidate_inputs=inputs,
        factor=ControlledFactor.PPO_TRAINING_BUDGET,
        hypothesis="More optimizer updates",
    )
    outcome = study.run_credit_study(
        inputs.study_root,
        candidate,
        bundle_roots=inputs.bundle_roots,
        expected_plan_digest=candidate.digest,
    )
    assert outcome.summary["status"] == "complete"
    decision, head = api.decide_credit_experiment(
        root,
        research,
        baseline_inputs=base_inputs,
        trials=(registered,),
        expected_plan_digest=research.digest,
        expected_history_digest=head,
        expected_candidate_summary_digest=outcome.summary_digest,
    )
    assert decision["candidate_summary_digest"] == outcome.summary_digest
    freeze = api.freeze_credit_research(
        root,
        research,
        baseline_inputs=base_inputs,
        trials=(registered,),
        expected_plan_digest=research.digest,
        expected_history_digest=head,
    )
    assert freeze["final_evaluation_authorized"] is False
    assert (
        api.verify_credit_research_freeze(
            root,
            research,
            baseline_inputs=base_inputs,
            trials=(registered,),
            expected_plan_digest=research.digest,
            expected_history_digest=head,
            expected_freeze_digest=content_digest(freeze),
        )
        == freeze
    )
