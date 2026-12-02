"""Actor-only feature fitting and frozen product observation contracts."""

from dataclasses import replace

import numpy as np
import pytest

from tests.evaluation.test_hyperliquid_dataset_binding import _inputs, _rebind
from tests.simulation.test_hyperliquid_local_account import HOUR
from tests.strategies.rl.test_hyperliquid_gym import _config
from trade_rl.evaluation.hyperliquid_dataset import hyperliquid_tape_provenance
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.strategies.rl.hyperliquid_features import (
    HyperliquidFeatureView,
    fit_hyperliquid_feature_transform,
)


def _data(
    *,
    local=(1.0, 3.0, 1000.0, 2000.0),
    global_=(10.0, 14.0, 3000.0, 4000.0),
    shift=0,
    feature_available=None,
    global_available=None,
    **changes,
):
    ds, tape, rules = _inputs()
    if shift:
        tape = HyperliquidEventTape(
            tuple(
                replace(
                    e,
                    timestamp_ns=e.timestamp_ns + shift,
                    available_at_ns=e.available_at_ns + shift,
                    funding=tuple(
                        replace(f, timestamp_ns=f.timestamp_ns + shift)
                        for f in e.funding
                    ),
                )
                for e in tape.events
            )
        )
    options = dict(
        features=np.asarray(local, dtype=np.float32)[:, None, None],
        global_features=np.asarray(global_, dtype=np.float32)[:, None],
        identity_payload_json=None,
        timestamps=ds.timestamps + np.timedelta64(shift, "ns"),
        available_at=ds.available_at + np.timedelta64(shift, "ns"),
        feature_available=np.ones((4, 1, 1), dtype=bool)
        if feature_available is None
        else np.asarray(feature_available, dtype=bool)[:, None, None],
        feature_staleness=None,
        global_feature_available=np.ones((4, 1), dtype=bool)
        if global_available is None
        else np.asarray(global_available, dtype=bool)[:, None],
        feature_config_digest="e" * 64,
    )
    ds = replace(ds, **(options | changes)).with_content_identity(
        hyperliquid_tape_provenance(tape)
    )
    return ds, _rebind(tape, ds.dataset_id), rules


def _fit(ds, tape, *, artifact="a" * 64, config=None):
    return fit_hyperliquid_feature_transform(
        ds, tape, dataset_artifact_digest=artifact, config=config or _config()
    )


def _view(ds, tape, transform, *, artifact="a" * 64, config=None):
    return HyperliquidFeatureView(ds, tape, artifact, transform, config or _config())


def test_fit_excludes_terminal_and_future_rows():
    ds, tape, _ = _data()
    transform = _fit(ds, tape)
    assert transform.local.start_index == 0
    assert transform.local.stop_index == 2
    assert transform.local.mean == (2.0,)
    assert transform.local.scale == (1.0,)
    assert transform.global_mean == (12.0,)
    assert transform.global_scale == (2.0,)
    assert transform.global_counts == (2,)
    changed, other, _ = _data(
        local=(1.0, 3.0, 99.0, 999.0), global_=(10.0, 14.0, -3.0, -4.0)
    )
    other_transform = _fit(changed, other)
    assert transform.local.mean == other_transform.local.mean
    assert transform.local.scale == other_transform.local.scale
    assert transform.global_mean == other_transform.global_mean
    assert transform.global_scale == other_transform.global_scale
    assert transform.digest != other_transform.digest


def test_frozen_eval_uses_training_statistics_and_current_row_only():
    ds, tape, _ = _data()
    transform = _fit(ds, tape)
    later, test, _ = _data(
        local=(5.0, 7.0, 100.0, 100.0), global_=(18.0, 20.0, 30.0, 40.0), shift=2 * HOUR
    )
    view = _view(later, test, transform, artifact="b" * 64)
    first = view.observe(0, terminated=False)
    np.testing.assert_allclose(first, [3.0, 1.0, 0.0, 3.0, 1.0, 0.0])
    changed, other, _ = _data(
        local=(5.0, 700.0, 999.0, -999.0),
        global_=(18.0, 200.0, 999.0, -999.0),
        shift=2 * HOUR,
    )
    other_view = _view(changed, other, transform, artifact="c" * 64)
    np.testing.assert_array_equal(first, other_view.observe(0, terminated=False))
    assert view.semantic_payload() == other_view.semantic_payload()
    assert view.context_payload() != other_view.context_payload()
    assert view.width == 6
    np.testing.assert_array_equal(view.observe(3, terminated=True), np.zeros(6))


def test_unavailable_values_are_masked_not_fit_or_exposed():
    ds, tape, _ = _data(
        local=(1.0, 9999.0, 50.0, 50.0),
        global_=(5.0, -9999.0, 10.0, 10.0),
        feature_available=(True, False, True, True),
        global_available=(True, False, True, True),
    )
    transform = _fit(ds, tape)
    assert transform.local.mean == (1.0,)
    assert transform.local.usable_counts == ((1,),)
    assert transform.global_mean == (5.0,)
    assert transform.global_counts == (1,)
    view = _view(ds, tape, transform)
    # Missing value zero with explicit mask and local normalized staleness=1.
    np.testing.assert_array_equal(
        view.observe(1, terminated=False), [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    )


@pytest.mark.parametrize(
    "change", ["schema", "clock_overlap", "artifact", "terminal_scope", "feature_order"]
)
def test_view_rejects_contract_or_scope_drift(change):
    ds, tape, _ = _data()
    transform = _fit(ds, tape)
    if change == "artifact":
        with pytest.raises(ValueError, match="training|artifact"):
            _view(ds, tape, transform, artifact="f" * 64)
        return
    if change == "terminal_scope":
        with pytest.raises(ValueError, match="scope|training"):
            _view(ds, tape, transform, config=_config(reserve=2))
        return
    kw = {"shift": 2 * HOUR}
    if change == "schema":
        kw["feature_config_digest"] = "f" * 64
    elif change == "clock_overlap":
        kw["shift"] = HOUR
    elif change == "feature_order":
        kw["feature_names"] = ("different",)
    other, later, _ = _data(**kw)
    with pytest.raises(ValueError, match="feature|later|overlap"):
        _view(other, later, transform, artifact="b" * 64)


def test_empty_actor_feature_refused():
    ds, tape, _ = _data(feature_available=(False, False, True, True))
    with pytest.raises(ValueError, match="usable"):
        _fit(ds, tape)
    ds, tape, _ = _data(global_available=(False, False, True, True))
    with pytest.raises(ValueError, match="usable"):
        _fit(ds, tape)


def test_dataset_and_tape_identity_mismatch_refused():
    ds, tape, _ = _data()
    other, _, _ = _data(local=(2.0, 4.0, 6.0, 8.0))
    with pytest.raises(ValueError, match="identity|dataset"):
        _fit(other, tape)


def _gym(ds, tape, rules, transform, *, artifact="a" * 64):
    from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid
    from trade_rl.strategies.rl.hyperliquid_env import HyperliquidPortfolioGymEnv

    config = _config()
    return HyperliquidPortfolioGymEnv(
        tape,
        rules,
        expected_tape_digest=tape.digest,
        config=config,
        exposure_grid=ExposureActionGrid(("BTC",), ((-1.0, 0.0, 1.0),)),
        published_dataset_artifact_digest=artifact,
        feature_view=_view(ds, tape, transform, artifact=artifact, config=config),
    )


def test_feature_gym_appends_current_rows_and_terminal_padding():
    from tests.strategies.rl.test_hyperliquid_gym import _env

    ds, tape, rules = _data()
    transform = _fit(ds, tape)
    env = _gym(ds, tape, rules, transform)
    raw = _env(tape, rules)
    assert env.observation_space.shape[0] == raw.observation_space.shape[0] + 6
    assert env.semantic_payload() != raw.semantic_payload()
    assert env.fresh().environment_digest == env.environment_digest
    observation, info = env.reset()
    assert info["observation_schema"] == env.observation_schema
    np.testing.assert_allclose(observation[-6:], [-1.0, 1.0, 0.0, -1.0, 1.0, 0.0])
    observation, _, done, _, _ = env.step([0])
    assert not done
    np.testing.assert_allclose(observation[-6:], [1.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    observation, _, done, _, _ = env.step([0])
    assert done
    np.testing.assert_array_equal(observation[-6:], np.zeros(6))


def test_feature_context_drift_is_refused():
    ds, tape, rules = _data()
    transform = _fit(ds, tape)
    env = _gym(ds, tape, rules, transform)
    env._feature_view = None
    with pytest.raises(ValueError, match="context"):
        env.reset()


def test_real_feature_bundle_replays_with_frozen_training_statistics(
    tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from tests.strategies.rl.test_hyperliquid_bundle import _train_config
    from trade_rl.strategies.rl import hyperliquid_bundle

    ds, tape, rules = _data()
    t = _fit(ds, tape)
    train = _gym(ds, tape, rules, t)
    eval_ds, eval_tape, _ = _data(
        local=(5.0, 7.0, 11.0, 13.0), global_=(18.0, 20.0, 24.0, 26.0), shift=2 * HOUR
    )
    evaluation = _gym(eval_ds, eval_tape, rules, t, artifact="b" * 64)
    assert train.semantic_payload() == evaluation.semantic_payload()
    assert train.environment_digest != evaluation.environment_digest
    root = tmp_path / "feature-model"
    receipt = hyperliquid_bundle.fit_hyperliquid_ppo_bundle(
        root,
        train,
        expected_environment_digest=train.environment_digest,
        config=_train_config(),
    )
    model = hyperliquid_bundle.load_hyperliquid_ppo_bundle(
        root,
        expected_digest=receipt.manifest_digest,
        training_env=train,
        evaluation_env=evaluation,
        expected_evaluation_digest=evaluation.environment_digest,
    )
    assert model.replay().actor_steps == 2
    assert model.replay() == model.replay()

    wrong = replace(t, global_mean=(13.0,))
    bad_env = _gym(eval_ds, eval_tape, rules, wrong, artifact="b" * 64)

    def forbidden(*args, **kwargs):
        pytest.fail("checkpoint loaded despite different fitted transform")

    monkeypatch.setattr(hyperliquid_bundle, "_load_policy", forbidden)
    with pytest.raises(ValueError, match="semantics"):
        hyperliquid_bundle.load_hyperliquid_ppo_bundle(
            root,
            expected_digest=receipt.manifest_digest,
            training_env=train,
            evaluation_env=bad_env,
            expected_evaluation_digest=bad_env.environment_digest,
        )


def test_training_refuses_forged_statistics_before_runtime(tmp_path, monkeypatch):
    from tests.strategies.rl.test_hyperliquid_bundle import _train_config
    from trade_rl.strategies.rl import hyperliquid_bundle

    ds, tape, rules = _data()
    good = _fit(ds, tape)
    forged = replace(good, global_mean=(99.0,))
    env = _gym(ds, tape, rules, forged)

    def forbidden(*args, **kwargs):
        pytest.fail("runtime entered before verifying actor-only statistics")

    monkeypatch.setattr(hyperliquid_bundle, "_runtime", forbidden)
    root = tmp_path / "invalid"
    with pytest.raises(ValueError, match="fitted|statistics"):
        hyperliquid_bundle.fit_hyperliquid_ppo_bundle(
            root,
            env,
            expected_environment_digest=env.environment_digest,
            config=_train_config(),
        )
    assert not root.exists()


def _publish_feature_input(root, **changes):
    from trade_rl.data import publish_market_dataset_artifact
    from trade_rl.evaluation.runs.hyperliquid_published import (
        PublishedHyperliquidInputs,
    )

    ds, tape, rules = _data(**changes)
    artifact = publish_market_dataset_artifact(root, ds)
    return PublishedHyperliquidInputs(
        root, artifact.artifact_digest, tape, tape.digest
    ), rules


def test_published_feature_route_pins_transform_and_uses_later_tape(
    tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from tests.evaluation.test_hyperliquid_published_comparison import _grid, _plan
    from tests.strategies.rl.test_hyperliquid_bundle import _train_config
    from trade_rl.artifacts.canonical import strict_json_loads
    from trade_rl.evaluation.runs import hyperliquid_published as runner

    train, rules = _publish_feature_input(tmp_path / "train")
    evaluation, _ = _publish_feature_input(
        tmp_path / "eval",
        shift=2 * HOUR,
        local=(5.0, 7.0, 11.0, 13.0),
        global_=(18.0, 20.0, 24.0, 26.0),
    )
    root = tmp_path / "bundle"
    receipt = runner.fit_published_hyperliquid_ppo(
        root,
        train,
        rules=rules,
        config=_config(),
        exposure_grid=_grid(),
        training_config=_train_config(),
        use_fitted_features=True,
    )
    manifest = strict_json_loads((root / "manifest.json").read_text())
    view = manifest["training_environment"]["feature_view"]
    assert view["dataset_artifact_digest"] == train.expected_dataset_artifact_digest
    assert view["semantics"]["transform"]["local"]["mean"] == [2.0]
    assert view["semantics"]["transform"]["global_mean"] == [12.0]
    assert view["semantics"]["transform"]["local"]["stop_index"] == 2
    plan = replace(
        _plan(train, evaluation, rules, receipt.manifest_digest),
        use_fitted_features=True,
    )
    assert plan.payload()["use_fitted_features"] is True
    assert plan.digest != replace(plan, use_fitted_features=False).digest
    real_fit = runner.fit_hyperliquid_feature_transform
    seen = []

    def guarded_fit(dataset, tape, **kwargs):
        seen.append(dataset.dataset_id)
        assert dataset.dataset_id == train.tape.events[0].dataset_id
        return real_fit(dataset, tape, **kwargs)

    monkeypatch.setattr(runner, "fit_hyperliquid_feature_transform", guarded_fit)
    result_root = tmp_path / "comparison"
    output = runner.publish_hyperliquid_comparison(
        result_root,
        plan,
        bundle_root=root,
        expected_plan_digest=plan.digest,
    )
    assert output.result.baseline.total_reward == 0
    assert output.result.candidate.full_window
    assert (
        runner.verify_hyperliquid_comparison(
            result_root,
            plan,
            bundle_root=root,
            expected_plan_digest=plan.digest,
            expected_result_digest=output.result_digest,
        )
        == output.result
    )
    assert seen and set(seen) == {train.tape.events[0].dataset_id}
