"""Synthetic published credit PPO with frozen feature and result evidence."""

import hashlib
from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_credit_event import DAY
from tests.strategies.rl.test_credit_bundle import _config as _training
from tests.strategies.rl.test_credit_features import _data
from tests.strategies.rl.test_credit_gym import _grid, _risk_config
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.data import publish_market_dataset_artifact


def _publish(root, **kw):
    from trade_rl.evaluation.runs.credit_published import PublishedCreditInputs

    # Zero borrowing rates in this end-to-end software smoke: fractional
    # short interest can correctly prevent a cash-only terminal.
    d, tape, policy, limits = _data(**kw)
    import numpy as np

    from tests.evaluation.test_credit_dataset_binding import _rebind
    from trade_rl.evaluation.credit_dataset import credit_tape_provenance
    from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape

    tape = CreditEventTape(
        tuple(replace(e, next_annual_rates=(F(0),) * 3) for e in tape.events)
    )
    d = replace(
        d, identity_payload_json=None, borrow_rate=np.zeros((4, 2))
    ).with_content_identity(credit_tape_provenance(tape, policy))
    tape, policy = _rebind(tape, policy, d.dataset_id)
    artifact = publish_market_dataset_artifact(root, d)
    return PublishedCreditInputs(
        root, artifact.artifact_digest, tape, tape.digest, policy
    ), limits


def _plan(train, later, limits, bundle_digest, *, features=True):
    from trade_rl.evaluation.runs.credit_published import CreditComparisonPlan
    from trade_rl.evaluation.runs.provenance import build_candidate_run_provenance

    prov = build_candidate_run_provenance(research_context_digest="9" * 64)
    return CreditComparisonPlan(
        train,
        later,
        limits,
        _risk_config(),
        _grid(),
        bundle_digest,
        "9" * 64,
        prov["implementation_digest"],
        prov["runtime_environment_digest"],
        _training(),
        features,
    )


def test_wrong_pin_overlap_and_destination_refused_before_fit(tmp_path, monkeypatch):
    from trade_rl.evaluation.runs import credit_published

    train, limits = _publish(tmp_path / "train")
    later, _ = _publish(tmp_path / "later", shift=10 * DAY)
    monkeypatch.setattr(
        credit_published,
        "fit_credit_ppo_bundle",
        lambda *a, **k: pytest.fail("fit before input verification"),
    )
    kwargs = dict(
        limits=limits,
        config=_risk_config(),
        exposure_grid=_grid(),
        training_config=_training(),
        use_fitted_features=True,
    )
    root = tmp_path / "model"
    with pytest.raises(ValueError, match="digest"):
        credit_published.fit_published_credit_ppo(
            root, replace(train, expected_dataset_artifact_digest="f" * 64), **kwargs
        )
    assert not root.exists()
    with pytest.raises(ValueError, match="overlap"):
        credit_published.fit_published_credit_ppo(
            train.dataset_artifact_root / "bad", train, **kwargs
        )
    with pytest.raises(ValueError, match="later"):
        _plan(train, train, limits, "a" * 64)
    plan = _plan(train, later, limits, "a" * 64)
    with pytest.raises(ValueError, match="plan digest"):
        credit_published.run_published_credit_comparison(
            plan, bundle_root=root, expected_plan_digest="f" * 64
        )


def test_real_published_credit_feature_fit_comparison_and_verify(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.evaluation.runs import credit_published as api

    train, limits = _publish(tmp_path / "train")
    later, _ = _publish(
        tmp_path / "later",
        shift=10 * DAY,
        local=(5.0, 7.0, 99.0, 100.0),
        global_=(18.0, 20.0, 99.0, 100.0),
    )
    bundle = tmp_path / "bundle"
    fit = api.fit_published_credit_ppo(
        bundle,
        train,
        limits=limits,
        config=_risk_config(),
        exposure_grid=_grid(),
        training_config=_training(),
        use_fitted_features=True,
    )
    plan = _plan(train, later, limits, fit.manifest_digest)
    # A real bundle must recompute only its original training fit, never
    # estimate preprocessing statistics from the later evaluation tape.
    from trade_rl.strategies.rl import credit_features

    original = credit_features.fit_credit_feature_transform
    fitted_ids = []

    def guarded(dataset, tape, **kwargs):
        assert dataset.dataset_id == train.tape.events[0].dataset_id
        fitted_ids.append(dataset.dataset_id)
        return original(dataset, tape, **kwargs)

    monkeypatch.setattr(credit_features, "fit_credit_feature_transform", guarded)
    assert fit.actor_steps == 8 and fit.completed_episodes == 4
    result = api.publish_credit_comparison(
        tmp_path / "result", plan, bundle_root=bundle, expected_plan_digest=plan.digest
    )
    assert result.result.baseline.total_reward == 0
    assert result.result.baseline.final_equity_quote == 1000
    assert result.result.candidate.comparable
    assert fitted_ids and set(fitted_ids) == {train.tape.events[0].dataset_id}
    assert result.result.comparison_delta == result.result.candidate.total_reward
    assert (
        result.result.baseline.environment_digest
        == result.result.candidate.environment_digest
    )
    assert result.result.candidate.manifest_digest == fit.manifest_digest
    assert (
        api.verify_credit_comparison(
            result.root,
            plan,
            bundle_root=bundle,
            expected_plan_digest=plan.digest,
            expected_result_digest=result.result_digest,
        )
        == result.result
    )
    with pytest.raises(FileExistsError):
        api.publish_credit_comparison(
            result.root, plan, bundle_root=bundle, expected_plan_digest=plan.digest
        )
    m = strict_json_loads((result.root / "result.json").read_text())
    m["comparison_delta"] = "123"
    raw = canonical_json_bytes(m)
    (result.root / "result.json").write_bytes(raw)
    with pytest.raises(ValueError, match="deterministic replay"):
        api.verify_credit_comparison(
            result.root,
            plan,
            bundle_root=bundle,
            expected_plan_digest=plan.digest,
            expected_result_digest=hashlib.sha256(raw).hexdigest(),
        )


def test_native_incomplete_candidate_retained_without_comparison_delta(
    tmp_path, monkeypatch
):
    from tests.evaluation.test_credit_dataset_binding import _rebind
    from trade_rl.data import publish_market_dataset_artifact
    from trade_rl.evaluation.credit_dataset import credit_tape_provenance
    from trade_rl.evaluation.runs import credit_published as api
    from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape
    from trade_rl.strategies.rl.credit_replay import replay_credit_actor

    train, limits = _publish(tmp_path / "train")
    d, tape, policy, _ = _data(shift=10 * DAY)
    last = tape.events[-1]
    tape = CreditEventTape(
        (
            *tape.events[:-1],
            replace(
                last,
                rows=tuple(replace(row, executable_quantity=F(0)) for row in last.rows),
            ),
        )
    )
    d = replace(d, identity_payload_json=None).with_content_identity(
        credit_tape_provenance(tape, policy)
    )
    tape, policy = _rebind(tape, policy, d.dataset_id)
    artifact = publish_market_dataset_artifact(tmp_path / "later", d)
    later = api.PublishedCreditInputs(
        artifact.root, artifact.artifact_digest, tape, tape.digest, policy
    )
    plan = _plan(train, later, limits, "a" * 64)

    # Isolate the model loader in this failure-path test only. Native Gym,
    # credit event, receipt, both replay arms and publication are real.
    class ForcedActor:
        def __init__(self, env):
            self.env = env

        def replay_outcome(self):
            actions = iter(([3, 0], [0, 0]))
            result = replay_credit_actor(self.env, lambda _: next(actions))
            return replace(result, manifest_digest=plan.bundle_digest)

    monkeypatch.setattr(
        api,
        "load_credit_ppo_bundle",
        lambda *a, **kw: ForcedActor(kw["evaluation_env"]),
    )
    result = api.publish_credit_comparison(
        tmp_path / "result",
        plan,
        bundle_root=tmp_path / "not-loaded",
        expected_plan_digest=plan.digest,
    )
    assert result.result.baseline.comparable
    assert (
        result.result.candidate.full_window
        and not result.result.candidate.settlement_complete
    )
    assert (
        result.result.candidate.terminal_state_payload["account"]["credit"]["account"][
            "balances"
        ][1]["free"]
        == "5"
    )
    assert result.result.comparison_delta is None
    assert result.result.payload()["comparison_delta"] is None
    assert (
        api.verify_credit_comparison(
            result.root,
            plan,
            bundle_root=tmp_path / "not-loaded",
            expected_plan_digest=plan.digest,
            expected_result_digest=result.result_digest,
        )
        == result.result
    )


def test_published_raw_mode_real_bundle_comparison(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.evaluation.runs import credit_published as api

    train, limits = _publish(tmp_path / "train")
    later, _ = _publish(tmp_path / "later", shift=10 * DAY)
    root = tmp_path / "bundle"
    fit = api.fit_published_credit_ppo(
        root,
        train,
        limits=limits,
        config=_risk_config(),
        exposure_grid=_grid(),
        training_config=_training(),
        use_fitted_features=False,
    )
    plan = _plan(train, later, limits, fit.manifest_digest, features=False)
    result = api.run_published_credit_comparison(
        plan, bundle_root=root, expected_plan_digest=plan.digest
    )
    assert result.baseline.total_reward == 0 and result.candidate.comparable
    with pytest.raises(ValueError, match="environment digest"):
        wrong = replace(plan, use_fitted_features=True)
        api.run_published_credit_comparison(
            wrong, bundle_root=root, expected_plan_digest=wrong.digest
        )
