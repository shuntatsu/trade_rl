"""Published-only comparison over the native multi-collateral ledger."""

import hashlib
from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.evaluation.test_multi_collateral_dataset import _inputs, _rebind
from tests.simulation.test_multi_collateral_tape import DAY
from tests.strategies.rl.test_multi_collateral_bundle import _config
from tests.strategies.rl.test_multi_collateral_features import _columns, _episode_config
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.data import publish_market_dataset_artifact
from trade_rl.simulation.product_accounts.collateral_tape import (
    MultiCollateralEventTape,
)
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid


def _publish(root, *, shift=0, failure=None):
    from trade_rl.evaluation.multi_collateral_dataset import (
        multi_collateral_tape_provenance,
    )
    from trade_rl.evaluation.runs.multi_collateral_published import (
        PublishedMultiCollateralInputs,
    )

    d, p, t = _inputs(affordable_ioc=True, time_shift_ns=shift, **_columns())
    if failure:
        es = list(t.events)
        if failure == "position":
            # Drawdown control already requests reduction at row 2.
            # Refuse capacity throughout both attempted close rows.
            for i in (2, 3):
                es[i] = replace(
                    es[i], rows=(replace(es[i].rows[0], executable_contracts=F(0)),)
                )
        else:
            for i in (2, 3):
                es[i] = replace(
                    es[i],
                    collateral=replace(
                        es[i].collateral,
                        prices=tuple(
                            replace(x, executable_units=F(0))
                            for x in es[i].collateral.prices
                        ),
                    ),
                )
        t = MultiCollateralEventTape(tuple(es))
        d = replace(d, identity_payload_json=None).with_content_identity(
            multi_collateral_tape_provenance(t, p)
        )
        p, t = _rebind(p, t, d.dataset_id)
    a = publish_market_dataset_artifact(root, d)
    return PublishedMultiCollateralInputs(
        a.root, a.artifact_digest, t, t.digest, p, p.digest
    )


def _grid():
    return ExposureActionGrid(("X",), ((-0.6, 0.0, 0.6),))


def _plan(train, later, bundle_digest, *, features=True):
    from trade_rl.evaluation.runs.multi_collateral_published import (
        MultiCollateralComparisonPlan,
    )
    from trade_rl.evaluation.runs.provenance import build_candidate_run_provenance

    prov = build_candidate_run_provenance(research_context_digest="9" * 64)
    return MultiCollateralComparisonPlan(
        train,
        later,
        _episode_config(),
        _grid(),
        bundle_digest,
        "9" * 64,
        prov["implementation_digest"],
        prov["runtime_environment_digest"],
        _config(),
        features,
    )


def test_bad_pins_overlap_and_destination_refused_before_fit(tmp_path, monkeypatch):
    from trade_rl.evaluation.runs import multi_collateral_published as api

    train = _publish(tmp_path / "train")
    later = _publish(tmp_path / "later", shift=10 * DAY)
    monkeypatch.setattr(
        api,
        "fit_multi_collateral_ppo_bundle",
        lambda *a, **k: pytest.fail("fit before verification"),
    )
    kwargs = dict(
        config=_episode_config(),
        exposure_grid=_grid(),
        training_config=_config(),
        use_fitted_features=True,
    )
    with pytest.raises(ValueError, match="digest"):
        api.fit_published_multi_collateral_ppo(
            tmp_path / "model",
            replace(train, expected_dataset_artifact_digest="f" * 64),
            **kwargs,
        )
    with pytest.raises(ValueError, match="overlap"):
        api.fit_published_multi_collateral_ppo(
            train.dataset_artifact_root / "bad", train, **kwargs
        )
    with pytest.raises(ValueError, match="later"):
        _plan(train, train, "a" * 64)
    plan = _plan(train, later, "a" * 64)
    with pytest.raises(ValueError, match="plan digest"):
        api.run_published_multi_collateral_comparison(
            plan, bundle_root=tmp_path / "model", expected_plan_digest="f" * 64
        )


@pytest.mark.parametrize("features", [False, True])
def test_real_published_multi_collateral_comparison(tmp_path, monkeypatch, features):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.evaluation.runs import multi_collateral_published as api
    from trade_rl.strategies.rl import multi_collateral_features

    train = _publish(tmp_path / "train")
    later = _publish(tmp_path / "later", shift=10 * DAY)
    bundle = tmp_path / "bundle"
    fit = api.fit_published_multi_collateral_ppo(
        bundle,
        train,
        config=_episode_config(),
        exposure_grid=_grid(),
        training_config=_config(),
        use_fitted_features=features,
    )
    plan = _plan(train, later, fit.manifest_digest, features=features)
    original = multi_collateral_features.fit_multi_collateral_feature_transform
    observed = []

    def guarded(dataset, tape, **kw):
        assert dataset.dataset_id == train.policy.dataset_id
        observed.append(dataset.dataset_id)
        return original(dataset, tape, **kw)

    monkeypatch.setattr(
        multi_collateral_features, "fit_multi_collateral_feature_transform", guarded
    )
    published = api.publish_multi_collateral_comparison(
        tmp_path / "result", plan, bundle_root=bundle, expected_plan_digest=plan.digest
    )
    result = published.result
    # No derivatives, but 400 collateral value is converted at 1% fee.
    assert result.baseline.final_equity_quote == 496
    assert result.baseline.total_reward == F(-4, 500)
    assert result.candidate.comparable
    assert result.comparison_delta == result.candidate.total_reward + F(4, 500)
    assert bool(observed) is features
    assert result.baseline.environment_digest == result.candidate.environment_digest
    assert result.candidate.manifest_digest == fit.manifest_digest
    assert (
        api.verify_multi_collateral_comparison(
            published.root,
            plan,
            bundle_root=bundle,
            expected_plan_digest=plan.digest,
            expected_result_digest=published.result_digest,
        )
        == result
    )
    with pytest.raises(FileExistsError):
        api.publish_multi_collateral_comparison(
            published.root, plan, bundle_root=bundle, expected_plan_digest=plan.digest
        )
    data = strict_json_loads((published.root / "result.json").read_text())
    data["comparison_delta"] = "123"
    raw = canonical_json_bytes(data)
    (published.root / "result.json").write_bytes(raw)
    with pytest.raises(ValueError, match="deterministic replay"):
        api.verify_multi_collateral_comparison(
            published.root,
            plan,
            bundle_root=bundle,
            expected_plan_digest=plan.digest,
            expected_result_digest=hashlib.sha256(raw).hexdigest(),
        )


@pytest.mark.parametrize("failure", ["position", "collateral"])
def test_incomplete_endpoint_preserves_receipts_without_delta(
    tmp_path, monkeypatch, failure
):
    from trade_rl.evaluation.runs import multi_collateral_published as api
    from trade_rl.strategies.rl.multi_collateral_replay import (
        replay_multi_collateral_actor,
    )

    train = _publish(tmp_path / "train")
    later = _publish(tmp_path / "later", shift=10 * DAY, failure=failure)
    plan = _plan(train, later, "a" * 64, features=False)

    class ForcedActor:
        def __init__(self, env):
            self.env = env

        def replay_outcome(self):
            # Open at the first decision, request 0.6 again at the second.
            # Use flat controls for the collateral-only endpoint failure.
            code = 3 if failure == "position" else 2
            result = replay_multi_collateral_actor(self.env, lambda _: [code])
            return replace(result, manifest_digest=plan.bundle_digest)

    monkeypatch.setattr(
        api,
        "load_multi_collateral_ppo_bundle",
        lambda *a, **kw: ForcedActor(kw["evaluation_env"]),
    )
    result = api.run_published_multi_collateral_comparison(
        plan, bundle_root=tmp_path / "not_loaded", expected_plan_digest=plan.digest
    )
    assert result.baseline.full_window and result.candidate.full_window
    assert not result.candidate.comparable
    assert result.baseline.comparable is (failure == "position")
    assert result.comparison_delta is None
    terminal = result.candidate.terminal_state_payload["session"]["state"]["account"]
    if failure == "position":
        assert terminal["positions"][0]["quantity"] == "3"
    else:
        assert result.candidate.final_equity_quote != 0
        assert not result.baseline.settlement_complete
