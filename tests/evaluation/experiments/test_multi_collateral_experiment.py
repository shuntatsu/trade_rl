"""Controlled multi_collateral research, synthetic models only."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.evaluation.experiments.test_multi_collateral_study import _study
from tests.evaluation.test_multi_collateral_published_comparison import _publish
from tests.simulation.test_multi_collateral_tape import DAY
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.evaluation.experiments import ControlledFactor, ExperimentDecisionKind


def _variant(base, *, budget=12, digests=("c" * 64, "d" * 64)):
    bundles = tuple(
        replace(b, bundle_digest=d)
        for b, d in zip(base.seed_bundles, digests, strict=True)
    )
    return replace(
        base,
        comparison=replace(
            base.comparison,
            bundle_digest=digests[0],
            training_config=replace(
                base.comparison.training_config, total_timesteps=budget
            ),
        ),
        seed_bundles=bundles,
    )


def _research(base, summary_digest="e" * 64, *, budget=2):
    from trade_rl.evaluation.experiments.multi_collateral_experiment import (
        MultiCollateralResearchPlan,
    )

    return MultiCollateralResearchPlan(
        research_question="Controlled PPO budget screen",
        baseline=base,
        baseline_summary_digest=summary_digest,
        allowed_factors=(
            ControlledFactor.FEATURE_SET,
            ControlledFactor.PPO_TRAINING_BUDGET,
            ControlledFactor.PPO_TRAINING_LAYOUT,
        ),
        max_experiments=budget,
        minimum_paired_gain=F(0),
    )


def test_controlled_delta_excludes_bundle_identity_but_not_other_controls(tmp_path):
    from trade_rl.evaluation.experiments.multi_collateral_experiment import (
        validate_multi_collateral_factor,
    )

    train = _publish(tmp_path / "train")
    eval_ = _publish(tmp_path / "eval", shift=10 * DAY)
    base = _study(train, eval_)
    candidate = _variant(base)
    validate_multi_collateral_factor(
        base, candidate, ControlledFactor.PPO_TRAINING_BUDGET
    )
    for changed, factor in (
        (base, ControlledFactor.PPO_TRAINING_BUDGET),
        (candidate, ControlledFactor.FEATURE_SET),
        (
            replace(
                candidate,
                comparison=replace(
                    candidate.comparison,
                    training_config=replace(
                        candidate.comparison.training_config, learning_rate=0.01
                    ),
                ),
            ),
            ControlledFactor.PPO_TRAINING_BUDGET,
        ),
        (replace(candidate, bootstrap_seed=8), ControlledFactor.PPO_TRAINING_BUDGET),
        (
            replace(
                candidate,
                comparison=replace(
                    candidate.comparison,
                    config=replace(
                        candidate.comparison.config, terminal_reserve_events=2
                    ),
                ),
            ),
            ControlledFactor.PPO_TRAINING_BUDGET,
        ),
    ):
        with pytest.raises(ValueError, match="factor|controlled|change"):
            validate_multi_collateral_factor(base, changed, factor)
    _research(base)


def test_exact_seed_paired_decision_does_not_promote_incomplete_or_debt():
    from trade_rl.evaluation.experiments.multi_collateral_experiment import (
        compare_multi_collateral_cohorts,
    )

    def summary(values, *, complete=True):
        return {
            "flat_derivative_financial_digest": "d" * 64,
            "baseline_reward": "-1/125",
            "baseline_settlement_complete": True,
            "seed_roster": [2, 3, 4],
            "status": "complete" if complete else "incomplete",
            "seeds": [
                {
                    "seed": seed,
                    "total_reward": str(v),
                    "baseline_reward": "-1/125",
                    "baseline_settlement_complete": True,
                    "comparison_delta": str(v + F(1, 125)) if complete else None,
                    "final_equity_quote": str(500 * (1 + v)),
                    "full_window": True,
                    "settlement_complete": complete,
                }
                for seed, v in zip((2, 3, 4), values, strict=True)
            ],
        }

    a = summary((F(1, 10), F(2, 10), F(3, 10)))
    b = summary((F(2, 10), F(3, 10), F(4, 10)))
    result = compare_multi_collateral_cohorts(a, b, minimum_paired_gain=F(0))
    assert result["decision"] == ExperimentDecisionKind.ACCEPT_CANDIDATE.value
    assert result["median_paired_gain"] == "1/10"
    assert (
        compare_multi_collateral_cohorts(a, b, minimum_paired_gain=F(1, 10))["decision"]
        == "KEEP_BASELINE"
    )
    # Positive median cannot erase negative terminal equity.
    debt = summary((F(-1), F(1), F(1)))
    assert (
        compare_multi_collateral_cohorts(a, debt, minimum_paired_gain=F(0))["decision"]
        == "KEEP_BASELINE"
    )
    incomplete = summary((F(2, 10), F(3, 10), F(4, 10)), complete=False)
    result = compare_multi_collateral_cohorts(a, incomplete, minimum_paired_gain=F(0))
    assert result["decision"] == "INCONCLUSIVE" and result["median_paired_gain"] is None
    bad = dict(b, seed_roster=[2, 4, 3])
    with pytest.raises(ValueError, match="seed"):
        compare_multi_collateral_cohorts(a, bad, minimum_paired_gain=F(0))


@pytest.fixture
def cohorts(tmp_path, request):
    feature_switch = getattr(request, "param", False)
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.evaluation.experiments.multi_collateral_experiment import (
        MultiCollateralCohortInputs,
    )
    from trade_rl.evaluation.experiments.multi_collateral_study import (
        prepare_multi_collateral_study,
        run_multi_collateral_study,
    )
    from trade_rl.evaluation.runs.multi_collateral_published import (
        fit_published_multi_collateral_ppo,
    )

    train = _publish(tmp_path / "train")
    eval_ = _publish(tmp_path / "eval", shift=10 * DAY)
    template = _study(train, eval_)
    resolved = []
    for label, budget in (("baseline", 8), ("candidate", 8 if feature_switch else 12)):
        fitted = label == "baseline" or not feature_switch
        roots = []
        digests = []
        config = replace(template.comparison.training_config, total_timesteps=budget)
        for seed in (2, 3):
            root = tmp_path / f"{label}-bundle-{seed}"
            receipt = fit_published_multi_collateral_ppo(
                root,
                train,
                config=template.comparison.config,
                exposure_grid=template.comparison.exposure_grid,
                training_config=replace(config, ppo_seed=seed),
                use_fitted_features=fitted,
            )
            roots.append(root)
            digests.append(receipt.manifest_digest)
        plan = _variant(template, budget=budget, digests=tuple(digests))
        plan = replace(
            plan, comparison=replace(plan.comparison, use_fitted_features=fitted)
        )
        inputs = MultiCollateralCohortInputs(tmp_path / label, tuple(roots))
        prepare_multi_collateral_study(
            inputs.study_root,
            plan,
            bundle_roots=inputs.bundle_roots,
            expected_plan_digest=plan.digest,
        )
        resolved.append((plan, inputs))
    base, base_inputs = resolved[0]
    result = run_multi_collateral_study(
        base_inputs.study_root,
        base,
        bundle_roots=base_inputs.bundle_roots,
        expected_plan_digest=base.digest,
    )
    return _research(base, result.summary_digest, budget=1), base_inputs, *resolved[1]


@pytest.mark.parametrize(
    "cohorts", [False, True], indirect=True, ids=["budget", "features"]
)
def test_real_multi_collateral_registered_experiment_and_freeze_replayed(
    cohorts, tmp_path
):
    from trade_rl.evaluation.experiments import multi_collateral_experiment as m
    from trade_rl.evaluation.experiments.multi_collateral_study import (
        run_multi_collateral_study,
    )

    plan, base_inputs, candidate, inputs = cohorts
    root = tmp_path / "research"
    head = m.create_multi_collateral_research(
        root, plan, baseline_inputs=base_inputs, expected_plan_digest=plan.digest
    )
    registered, new_head = m.register_multi_collateral_experiment(
        root,
        plan,
        baseline_inputs=base_inputs,
        trials=(),
        expected_plan_digest=plan.digest,
        expected_history_digest=head,
        candidate=candidate,
        candidate_inputs=inputs,
        factor=(
            ControlledFactor.FEATURE_SET
            if not candidate.comparison.use_fitted_features
            else ControlledFactor.PPO_TRAINING_BUDGET
        ),
        hypothesis="One controlled synthetic change",
    )
    assert new_head != head
    with pytest.raises(ValueError, match="pending|terminal"):
        m.freeze_multi_collateral_research(
            root,
            plan,
            baseline_inputs=base_inputs,
            trials=(registered,),
            expected_plan_digest=plan.digest,
            expected_history_digest=new_head,
        )
    outcome = run_multi_collateral_study(
        inputs.study_root,
        candidate,
        bundle_roots=inputs.bundle_roots,
        expected_plan_digest=candidate.digest,
    )
    decision, head = m.decide_multi_collateral_experiment(
        root,
        plan,
        baseline_inputs=base_inputs,
        trials=(registered,),
        expected_plan_digest=plan.digest,
        expected_history_digest=new_head,
        expected_candidate_summary_digest=outcome.summary_digest,
    )
    assert decision["candidate_summary_digest"] == outcome.summary_digest
    baseline_summary = strict_json_loads(
        (base_inputs.study_root / "summary.json").read_text()
    )
    assert baseline_summary["schema"] == "local_multi_collateral_seed_study_summary_v2"
    assert (
        baseline_summary["flat_derivative_financial_digest"]
        == outcome.summary["flat_derivative_financial_digest"]
    )
    if not candidate.comparison.use_fitted_features:
        assert (
            baseline_summary["flat_derivative_baseline_digest"]
            != outcome.summary["flat_derivative_baseline_digest"]
        )
    assert (
        decision["effect"]["common_flat_derivative_financial_digest"]
        == outcome.summary["flat_derivative_financial_digest"]
    )
    freeze = m.freeze_multi_collateral_research(
        root,
        plan,
        baseline_inputs=base_inputs,
        trials=(registered,),
        expected_plan_digest=plan.digest,
        expected_history_digest=head,
    )
    assert freeze["final_evaluation_authorized"] is False
    from trade_rl.evaluation.experiments.codec import _freeze_from_payload
    from trade_rl.evaluation.experiments.errors import ArtifactIntegrityError

    with pytest.raises(ArtifactIntegrityError):
        _freeze_from_payload(freeze)
    assert (
        m.verify_multi_collateral_research_freeze(
            root,
            plan,
            baseline_inputs=base_inputs,
            trials=(registered,),
            expected_plan_digest=plan.digest,
            expected_history_digest=head,
            expected_freeze_digest=content_digest(freeze),
        )
        == freeze
    )
    with pytest.raises(RuntimeError, match="frozen"):
        m.freeze_multi_collateral_research(
            root,
            plan,
            baseline_inputs=base_inputs,
            trials=(registered,),
            expected_plan_digest=plan.digest,
            expected_history_digest=head,
        )
    # A resealed freeze with a different selection is not authoritative.
    path = root / "freeze.json"
    raw = strict_json_loads(path.read_text())
    raw["selected_summary_digest"] = "f" * 64
    path.write_bytes(canonical_json_bytes(raw))
    with pytest.raises(ValueError, match="freeze"):
        m.verify_multi_collateral_research_freeze(
            root,
            plan,
            baseline_inputs=base_inputs,
            trials=(registered,),
            expected_plan_digest=plan.digest,
            expected_history_digest=head,
            expected_freeze_digest=content_digest(raw),
        )


def _register(
    m,
    root,
    plan,
    base_inputs,
    candidate,
    inputs,
    head,
    *,
    trials=(),
    factor=ControlledFactor.PPO_TRAINING_BUDGET,
):
    return m.register_multi_collateral_experiment(
        root,
        plan,
        baseline_inputs=base_inputs,
        trials=trials,
        expected_plan_digest=plan.digest,
        expected_history_digest=head,
        candidate=candidate,
        candidate_inputs=inputs,
        factor=factor,
        hypothesis="Controlled synthetic variant",
    )


def test_real_multi_collateral_failed_child_prefix_is_retained_without_selection(
    cohorts, tmp_path, monkeypatch
):
    from trade_rl.evaluation.experiments import multi_collateral_experiment as m
    from trade_rl.evaluation.experiments import multi_collateral_study as child

    plan, base_inputs, candidate, inputs = cohorts
    root = tmp_path / "research"
    head = m.create_multi_collateral_research(
        root, plan, baseline_inputs=base_inputs, expected_plan_digest=plan.digest
    )
    trial, head = _register(m, root, plan, base_inputs, candidate, inputs, head)
    original = child.run_published_multi_collateral_comparison

    def fail_second(c, **kwargs):
        if c.training_config.ppo_seed == 3:
            raise RuntimeError("injected second seed failure")
        return original(c, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(child, "run_published_multi_collateral_comparison", fail_second)
        with pytest.raises(RuntimeError, match="injected second seed"):
            child.run_multi_collateral_study(
                inputs.study_root,
                candidate,
                bundle_roots=inputs.bundle_roots,
                expected_plan_digest=candidate.digest,
            )
    failure, head = m.record_multi_collateral_experiment_failure(
        root,
        plan,
        baseline_inputs=base_inputs,
        trials=(trial,),
        expected_plan_digest=plan.digest,
        expected_history_digest=head,
        reason="Stopped after second seed failure",
    )
    assert [row["seed"] for row in failure["snapshot"]["committed_seed_prefix"]] == [2]
    assert failure["snapshot"]["failure_digest"]
    freeze = m.freeze_multi_collateral_research(
        root,
        plan,
        baseline_inputs=base_inputs,
        trials=(trial,),
        expected_plan_digest=plan.digest,
        expected_history_digest=head,
    )
    assert freeze["outcome"] == "no_candidate"
    assert freeze["selected_summary_digest"] is None
    assert (
        m.verify_multi_collateral_research_freeze(
            root,
            plan,
            baseline_inputs=base_inputs,
            trials=(trial,),
            expected_plan_digest=plan.digest,
            expected_history_digest=head,
            expected_freeze_digest=content_digest(freeze),
        )
        == freeze
    )
    seed = inputs.study_root / "seeds" / "0000000002.json"
    seed.write_bytes(seed.read_bytes() + b" ")
    with pytest.raises(ValueError, match="committed prefix"):
        m.verify_multi_collateral_research_freeze(
            root,
            plan,
            baseline_inputs=base_inputs,
            trials=(trial,),
            expected_plan_digest=plan.digest,
            expected_history_digest=head,
            expected_freeze_digest=content_digest(freeze),
        )


@pytest.fixture
def controlled_registry(tmp_path, monkeypatch):
    """State-machine oracle: substitute only the already-verified child evidence boundary."""
    from trade_rl.evaluation.experiments import multi_collateral_experiment as m
    from trade_rl.evaluation.experiments import multi_collateral_study as child

    train = _publish(tmp_path / "train")
    eval_ = _publish(tmp_path / "eval", shift=10 * DAY)
    base = _study(train, eval_)
    first = _variant(base)
    second = _variant(first, budget=12, digests=("6" * 64, "7" * 64))
    second = replace(
        second, comparison=replace(second.comparison, use_fitted_features=False)
    )

    def summary(returns):
        return {
            "flat_derivative_financial_digest": "d" * 64,
            "baseline_reward": "-1/125",
            "baseline_settlement_complete": True,
            "seed_roster": [2, 3],
            "status": "complete",
            "seeds": [
                {
                    "seed": seed,
                    "total_reward": str(value),
                    "baseline_reward": "-1/125",
                    "baseline_settlement_complete": True,
                    "comparison_delta": str(value + F(1, 125)),
                    "final_equity_quote": str(500 * (1 + value)),
                    "full_window": True,
                    "settlement_complete": True,
                }
                for seed, value in zip((2, 3), returns, strict=True)
            ],
        }

    summaries = {
        base.digest: summary((F(0), F(0))),
        first.digest: summary((F(1, 10), F(1, 5))),
        second.digest: summary((F(3, 10), F(2, 5))),
    }
    calls = []

    def verify(plan, inputs, digest):
        calls.append(plan.digest)
        result = summaries[plan.digest]
        assert digest == content_digest(result)
        return result

    monkeypatch.setattr(m, "_verify_cohort", verify)
    # Prepared child metadata is real; only expensive model admission and
    # replay are replaced by the explicit deterministic state-machine oracle.
    monkeypatch.setattr(m, "_preflight", lambda *a, **kw: None)

    def inputs_for(label, plan):
        from trade_rl.evaluation.experiments.store import StudyStore

        inputs = m.MultiCollateralCohortInputs(
            tmp_path / label, (tmp_path / f"{label}-b2", tmp_path / f"{label}-b3")
        )
        store = StudyStore(inputs.study_root)
        with store.mutation_lock():
            store.publish_json_once("plan.json", child._plan_record(plan))
        return inputs

    base_inputs = inputs_for("baseline", base)
    first_inputs = inputs_for("first", first)
    second_inputs = inputs_for("second", second)
    plan = _research(base, content_digest(summaries[base.digest]), budget=2)
    return (
        m,
        plan,
        base_inputs,
        first,
        first_inputs,
        second,
        second_inputs,
        summaries,
        calls,
    )


def test_adaptive_incumbent_budget_and_exact_history_roster(
    controlled_registry, tmp_path
):
    (
        m,
        plan,
        base_inputs,
        first,
        first_inputs,
        second,
        second_inputs,
        summaries,
        calls,
    ) = controlled_registry
    root = tmp_path / "research"
    head = m.create_multi_collateral_research(
        root, plan, baseline_inputs=base_inputs, expected_plan_digest=plan.digest
    )
    trial, first_head = _register(m, root, plan, base_inputs, first, first_inputs, head)
    before = len(calls)
    with pytest.raises(ValueError, match="history digest"):
        m.decide_multi_collateral_experiment(
            root,
            plan,
            baseline_inputs=base_inputs,
            trials=(trial,),
            expected_plan_digest=plan.digest,
            expected_history_digest=head,
            expected_candidate_summary_digest=content_digest(summaries[first.digest]),
        )
    assert len(calls) == before
    with pytest.raises(ValueError, match="roster"):
        m.freeze_multi_collateral_research(
            root,
            plan,
            baseline_inputs=base_inputs,
            trials=(),
            expected_plan_digest=plan.digest,
            expected_history_digest=first_head,
        )
    first_decision, head = m.decide_multi_collateral_experiment(
        root,
        plan,
        baseline_inputs=base_inputs,
        trials=(trial,),
        expected_plan_digest=plan.digest,
        expected_history_digest=first_head,
        expected_candidate_summary_digest=content_digest(summaries[first.digest]),
    )
    assert first_decision["effect"]["decision"] == "ACCEPT_CANDIDATE"
    second_trial, head = _register(
        m,
        root,
        plan,
        base_inputs,
        second,
        second_inputs,
        head,
        trials=(trial,),
        factor=ControlledFactor.FEATURE_SET,
    )
    assert second_trial.incumbent_plan_digest == first.digest
    assert second_trial.incumbent_summary_digest == content_digest(
        summaries[first.digest]
    )
    decision, head = m.decide_multi_collateral_experiment(
        root,
        plan,
        baseline_inputs=base_inputs,
        trials=(trial, second_trial),
        expected_plan_digest=plan.digest,
        expected_history_digest=head,
        expected_candidate_summary_digest=content_digest(summaries[second.digest]),
    )
    assert decision["effect"]["median_paired_gain"] == "1/5"
    third = _variant(second, budget=16, digests=("8" * 64, "9" * 64))
    third_inputs = m.MultiCollateralCohortInputs(
        tmp_path / "third", (tmp_path / "third2", tmp_path / "third3")
    )
    with pytest.raises(RuntimeError, match="budget"):
        _register(
            m,
            root,
            plan,
            base_inputs,
            third,
            third_inputs,
            head,
            trials=(trial, second_trial),
        )
    freeze = m.freeze_multi_collateral_research(
        root,
        plan,
        baseline_inputs=base_inputs,
        trials=(trial, second_trial),
        expected_plan_digest=plan.digest,
        expected_history_digest=head,
    )
    assert freeze["selected_sequence"] == 2
    assert freeze["selected_plan_digest"] == second.digest
    assert freeze["final_evaluation_authorized"] is False


def test_registration_refuses_already_started_child(controlled_registry, tmp_path):
    m, plan, base_inputs, first, inputs, *_ = controlled_registry
    root = tmp_path / "research"
    head = m.create_multi_collateral_research(
        root, plan, baseline_inputs=base_inputs, expected_plan_digest=plan.digest
    )
    from trade_rl.evaluation.experiments import multi_collateral_study as child
    from trade_rl.evaluation.experiments.store import StudyStore

    store = StudyStore(inputs.study_root)
    with store.mutation_lock():
        store.publish_json_once("started.json", child._started_record(first))
    with pytest.raises(ValueError, match="not started"):
        _register(m, root, plan, base_inputs, first, inputs, head)
    assert not (root / "definition-0001.json").exists()


def test_registry_drift_during_child_verification_refused(
    controlled_registry, tmp_path, monkeypatch
):
    m, plan, base_inputs, first, inputs, _, _, summaries, _ = controlled_registry
    root = tmp_path / "research"
    head = m.create_multi_collateral_research(
        root, plan, baseline_inputs=base_inputs, expected_plan_digest=plan.digest
    )
    trial, head = _register(m, root, plan, base_inputs, first, inputs, head)
    original = m._verify_cohort

    def mutate(candidate_plan, inputs, digest):
        result = original(candidate_plan, inputs, digest)
        if candidate_plan.digest == first.digest:
            path = root / "definition-0001.json"
            path.write_bytes(path.read_bytes() + b" ")
        return result

    monkeypatch.setattr(m, "_verify_cohort", mutate)
    with pytest.raises(ValueError, match="drift|changed"):
        m.decide_multi_collateral_experiment(
            root,
            plan,
            baseline_inputs=base_inputs,
            trials=(trial,),
            expected_plan_digest=plan.digest,
            expected_history_digest=head,
            expected_candidate_summary_digest=content_digest(summaries[first.digest]),
        )
    assert not (root / "outcome-0001.json").exists()


def test_resealed_decision_requires_replayed_effect(controlled_registry, tmp_path):
    m, plan, base_inputs, first, inputs, _, _, summaries, _ = controlled_registry
    root = tmp_path / "research"
    head = m.create_multi_collateral_research(
        root, plan, baseline_inputs=base_inputs, expected_plan_digest=plan.digest
    )
    trial, head = _register(m, root, plan, base_inputs, first, inputs, head)
    result, head = m.decide_multi_collateral_experiment(
        root,
        plan,
        baseline_inputs=base_inputs,
        trials=(trial,),
        expected_plan_digest=plan.digest,
        expected_history_digest=head,
        expected_candidate_summary_digest=content_digest(summaries[first.digest]),
    )
    assert result["effect"]["decision"] == "ACCEPT_CANDIDATE"
    result["effect"]["decision"] = "KEEP_BASELINE"
    (root / "outcome-0001.json").write_bytes(canonical_json_bytes(result))
    forged = m._history(plan, [(trial.digest, content_digest(result))])
    with pytest.raises(ValueError, match="decision differs"):
        m.freeze_multi_collateral_research(
            root,
            plan,
            baseline_inputs=base_inputs,
            trials=(trial,),
            expected_plan_digest=plan.digest,
            expected_history_digest=forged,
        )
    assert not (root / "freeze.json").exists()


def test_disjoint_paths_rejected_before_any_replay(controlled_registry, tmp_path):
    m, plan, base_inputs, first, inputs, *_, calls = controlled_registry
    root = tmp_path / "research"
    head = m.create_multi_collateral_research(
        root, plan, baseline_inputs=base_inputs, expected_plan_digest=plan.digest
    )
    before = len(calls)
    with pytest.raises(ValueError, match="disjoint"):
        _register(
            m, root, plan, base_inputs, first, replace(inputs, study_root=root), head
        )
    assert len(calls) == before
    with pytest.raises(ValueError, match="source inputs"):
        _register(
            m,
            root,
            plan,
            base_inputs,
            first,
            replace(inputs, bundle_roots=(root, inputs.bundle_roots[1])),
            head,
        )
    assert len(calls) == before


def test_prepared_child_drift_during_admission_refuses_registration(
    controlled_registry, tmp_path, monkeypatch
):
    m, plan, base_inputs, first, inputs, *_ = controlled_registry
    root = tmp_path / "research"
    head = m.create_multi_collateral_research(
        root, plan, baseline_inputs=base_inputs, expected_plan_digest=plan.digest
    )

    def mutate(*args, **kwargs):
        path = inputs.study_root / "plan.json"
        path.write_bytes(path.read_bytes() + b" ")

    monkeypatch.setattr(m, "_preflight", mutate)
    with pytest.raises(ValueError, match="candidate plan"):
        _register(m, root, plan, base_inputs, first, inputs, head)
    assert not (root / "definition-0001.json").exists()


def test_incomplete_trial_cannot_be_hidden_by_later_improvement(
    controlled_registry, tmp_path
):
    m, plan, base_inputs, first, first_inputs, second, second_inputs, summaries, _ = (
        controlled_registry
    )
    root = tmp_path / "research"
    # First trial fails settlement; the later trial must not turn the
    # entire development history into a successful selection.
    summaries[first.digest]["status"] = "incomplete"
    summaries[first.digest]["seeds"][0]["settlement_complete"] = False
    summaries[first.digest]["seeds"][0]["comparison_delta"] = None
    head = m.create_multi_collateral_research(
        root, plan, baseline_inputs=base_inputs, expected_plan_digest=plan.digest
    )
    trial, head = _register(m, root, plan, base_inputs, first, first_inputs, head)
    result, head = m.decide_multi_collateral_experiment(
        root,
        plan,
        baseline_inputs=base_inputs,
        trials=(trial,),
        expected_plan_digest=plan.digest,
        expected_history_digest=head,
        expected_candidate_summary_digest=content_digest(summaries[first.digest]),
    )
    assert result["effect"]["decision"] == "INCONCLUSIVE"
    # Incumbent remains the original feature-enabled eight-step plan.
    old_second_digest = second.digest
    second = replace(
        second,
        comparison=replace(
            second.comparison,
            training_config=replace(
                second.comparison.training_config, total_timesteps=8
            ),
        ),
    )
    summaries[second.digest] = summaries.pop(old_second_digest)
    from trade_rl.evaluation.experiments.multi_collateral_study import _plan_record

    (second_inputs.study_root / "plan.json").write_bytes(
        canonical_json_bytes(_plan_record(second))
    )
    second_trial, head = _register(
        m,
        root,
        plan,
        base_inputs,
        second,
        second_inputs,
        head,
        trials=(trial,),
        factor=ControlledFactor.FEATURE_SET,
    )
    assert second_trial.incumbent_plan_digest == plan.baseline.digest
    result, head = m.decide_multi_collateral_experiment(
        root,
        plan,
        baseline_inputs=base_inputs,
        trials=(trial, second_trial),
        expected_plan_digest=plan.digest,
        expected_history_digest=head,
        expected_candidate_summary_digest=content_digest(summaries[second.digest]),
    )
    assert result["effect"]["decision"] == "ACCEPT_CANDIDATE"
    freeze = m.freeze_multi_collateral_research(
        root,
        plan,
        baseline_inputs=base_inputs,
        trials=(trial, second_trial),
        expected_plan_digest=plan.digest,
        expected_history_digest=head,
    )
    assert freeze["outcome"] == "no_candidate"
    assert freeze["reason"] == "incomplete_or_failed_experiment"
    assert freeze["selected_plan_digest"] is None


def test_layout_and_feature_changes_are_exclusive(tmp_path):
    from trade_rl.evaluation.experiments.multi_collateral_experiment_contract import (
        validate_multi_collateral_factor,
    )

    train = _publish(tmp_path / "train")
    later = _publish(tmp_path / "eval", shift=10 * DAY)
    base = _study(train, later)
    candidate = _variant(base, budget=8)
    layout = replace(
        candidate,
        comparison=replace(
            candidate.comparison,
            training_config=replace(
                candidate.comparison.training_config, n_steps=8, batch_size=4
            ),
        ),
    )
    validate_multi_collateral_factor(base, layout, ControlledFactor.PPO_TRAINING_LAYOUT)
    feature = replace(
        candidate, comparison=replace(candidate.comparison, use_fitted_features=False)
    )
    validate_multi_collateral_factor(base, feature, ControlledFactor.FEATURE_SET)
    for mixed in (
        replace(
            layout, comparison=replace(layout.comparison, use_fitted_features=False)
        ),
        replace(
            layout,
            comparison=replace(
                layout.comparison,
                training_config=replace(
                    layout.comparison.training_config, total_timesteps=16
                ),
            ),
        ),
        replace(
            layout,
            comparison=replace(
                layout.comparison,
                training_config=replace(layout.comparison.training_config, n_epochs=2),
            ),
        ),
    ):
        with pytest.raises(ValueError, match="factor"):
            validate_multi_collateral_factor(
                base, mixed, ControlledFactor.PPO_TRAINING_LAYOUT
            )


def test_repeat_configuration_cannot_consume_new_trial(controlled_registry, tmp_path):
    m, plan, base_inputs, first, first_inputs, second, second_inputs, summaries, _ = (
        controlled_registry
    )
    root = tmp_path / "research"
    head = m.create_multi_collateral_research(
        root, plan, baseline_inputs=base_inputs, expected_plan_digest=plan.digest
    )
    trial, head = _register(m, root, plan, base_inputs, first, first_inputs, head)
    _, head = m.decide_multi_collateral_experiment(
        root,
        plan,
        baseline_inputs=base_inputs,
        trials=(trial,),
        expected_plan_digest=plan.digest,
        expected_history_digest=head,
        expected_candidate_summary_digest=content_digest(summaries[first.digest]),
    )
    # New bundle identities cannot disguise a return to the original controls.
    repeat = _variant(
        plan.baseline,
        budget=8,
        digests=tuple(b.bundle_digest for b in second.seed_bundles),
    )
    with pytest.raises(ValueError, match="repeats a configuration"):
        _register(
            m, root, plan, base_inputs, repeat, second_inputs, head, trials=(trial,)
        )
    assert not (root / "definition-0002.json").exists()


def test_common_financial_baseline_and_incomplete_baseline_are_required():
    from trade_rl.evaluation.experiments.multi_collateral_experiment import (
        compare_multi_collateral_cohorts,
    )

    def summary(values, *, settled=True):
        return {
            "seed_roster": [2, 3],
            "status": "complete" if settled else "incomplete",
            "flat_derivative_financial_digest": "d" * 64,
            "baseline_reward": "-1/125",
            "baseline_settlement_complete": settled,
            "seeds": [
                {
                    "seed": seed,
                    "total_reward": str(v),
                    "final_equity_quote": str(500 * (1 + v)),
                    "full_window": True,
                    "settlement_complete": True,
                    "baseline_reward": "-1/125",
                    "baseline_settlement_complete": settled,
                    "comparison_delta": str(v + F(1, 125)) if settled else None,
                }
                for seed, v in zip((2, 3), values, strict=True)
            ],
        }

    a = summary((F(0), F(0)))
    b = summary((F(1, 10), F(1, 5)))
    result = compare_multi_collateral_cohorts(a, b, minimum_paired_gain=F(0))
    assert result["common_flat_derivative_reward"] == "-1/125"
    assert result["median_paired_gain"] == "3/20"
    assert result["incumbent_median_comparison_delta"] == "1/125"
    assert result["candidate_median_comparison_delta"] == "79/500"
    assert result["decision"] == "ACCEPT_CANDIDATE"
    with pytest.raises(ValueError, match="baseline"):
        compare_multi_collateral_cohorts(
            a,
            b | {"flat_derivative_financial_digest": "f" * 64},
            minimum_paired_gain=F(0),
        )
    bad = summary((F(1, 10), F(1, 5)))
    bad["seeds"][0]["comparison_delta"] = "999"
    with pytest.raises(ValueError, match="delta"):
        compare_multi_collateral_cohorts(a, bad, minimum_paired_gain=F(0))
    incomplete = summary((F(0), F(0)), settled=False)
    later = summary((F(1, 10), F(1, 5)), settled=False)
    r = compare_multi_collateral_cohorts(incomplete, later, minimum_paired_gain=F(0))
    assert r["decision"] == "INCONCLUSIVE" and r["median_paired_gain"] is None
