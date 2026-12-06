"""Synthetic actor-window normalization and frozen published feature contracts."""

from dataclasses import replace

import numpy as np
import pytest

from tests.evaluation.test_multi_collateral_dataset import _inputs, _publish
from tests.simulation.test_multi_collateral_tape import DAY, _weight_config
from tests.strategies.rl.test_multi_collateral_bundle import _config, _fit, _load
from trade_rl.simulation.product_accounts.collateral_tape import (
    MultiCollateralEventTape,
)
from trade_rl.simulation.stateful.multi_collateral_episode import (
    MultiCollateralEpisodeConfig,
)
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid


def _episode_config():
    return MultiCollateralEpisodeConfig(_weight_config(), 1)


def _columns(local=(1.0, 3.0, 100.0, 200.0), global_=(10.0, 14.0, 100.0, 200.0), **kw):
    return (
        dict(
            features=np.asarray(local, dtype=np.float32).reshape(4, 1, 1),
            global_features=np.asarray(global_, dtype=np.float32).reshape(4, 1),
            feature_config_digest="e" * 64,
            feature_staleness=None,
            feature_staleness_hours=None,
            global_feature_staleness_hours=None,
        )
        | kw
    )


def _data(**kw):
    return _inputs(affordable_ioc=True, **kw)


def _fit_transform(d, t, artifact="a" * 64):
    from trade_rl.strategies.rl.multi_collateral_features import (
        fit_multi_collateral_feature_transform,
    )

    return fit_multi_collateral_feature_transform(
        d, t, dataset_artifact_digest=artifact, config=_episode_config()
    )


def _view(d, t, f, artifact="a" * 64):
    from trade_rl.strategies.rl.multi_collateral_features import (
        MultiCollateralFeatureView,
    )

    return MultiCollateralFeatureView(d, t, artifact, f, _episode_config())


def test_fit_uses_only_actor_rows_and_not_terminal_values():
    d, p, t = _data(**_columns())
    f = _fit_transform(d, t)
    assert (f.local.start_index, f.local.stop_index) == (0, 2)
    assert f.local.mean == (2.0,) and f.local.scale == (1.0,)
    assert f.global_mean == (12.0,) and f.global_scale == (2.0,)
    changed, _, other = _data(
        **_columns(
            local=(1.0, 3.0, 900.0, 1000.0), global_=(10.0, 14.0, -900.0, -1000.0)
        )
    )
    f2 = _fit_transform(changed, other)
    assert f2.local.mean == f.local.mean and f2.local.scale == f.local.scale
    assert f2.global_mean == f.global_mean and f2.global_scale == f.global_scale
    assert f2.digest != f.digest


def test_frozen_later_view_current_observation_only():
    d, _, t = _data(**_columns())
    f = _fit_transform(d, t)
    d2, _, t2 = _data(
        time_shift_ns=10 * DAY,
        **_columns(local=(5.0, 7.0, 99.0, 100.0), global_=(18.0, 20.0, 99.0, 100.0)),
    )
    view = _view(d2, t2, f, "b" * 64)
    np.testing.assert_array_equal(view.observe(0, terminated=False), [3, 1, 0, 3, 1, 0])
    d3, _, t3 = _data(
        time_shift_ns=10 * DAY,
        **_columns(
            local=(5.0, 700.0, 900.0, 1000.0), global_=(18.0, 200.0, 900.0, 1000.0)
        ),
    )
    other = _view(d3, t3, f, "c" * 64)
    np.testing.assert_array_equal(
        view.observe(0, terminated=False), other.observe(0, terminated=False)
    )
    assert view.semantic_payload() == other.semantic_payload()
    assert view.context_payload() != other.context_payload()
    with pytest.raises(ValueError, match="own fitted"):
        view.require_training_fit()
    with pytest.raises(ValueError, match="actor window"):
        view.observe(2, terminated=False)
    np.testing.assert_array_equal(view.observe(3, terminated=True), np.zeros(6))


def test_missing_masks_and_forged_statistics():
    d, _, t = _data(
        **_columns(
            local=(1.0, 999.0, 100.0, 200.0),
            global_=(10.0, 999.0, 100.0, 200.0),
            feature_available=np.array([True, False, True, True])[:, None, None],
            global_feature_available=np.array([True, False, True, True])[:, None],
        )
    )
    f = _fit_transform(d, t)
    assert f.local.mean == (1.0,) and f.global_mean == (10.0,)
    assert f.local.usable_counts == ((1,),) and f.global_counts == (1,)
    v = _view(d, t, f)
    x = v.observe(1, terminated=False)
    assert x[0] == x[1] == x[3] == x[4] == 0
    with pytest.raises(ValueError, match="statistics"):
        _view(d, t, replace(f, global_mean=(999.0,))).require_training_fit()
    with pytest.raises(ValueError):
        _view(d, t, f, "b" * 64)
    later, _, t2 = _data(
        time_shift_ns=10 * DAY, **_columns(feature_config_digest="f" * 64)
    )
    with pytest.raises(ValueError, match="schema"):
        _view(later, t2, f, "b" * 64)


def test_transform_rejects_noncausal_availability_and_overlapping_tape():
    d, _, t = _data(**_columns())
    f = _fit_transform(d, t)
    altered = MultiCollateralEventTape(
        (
            replace(t.events[0], available_at_ns=t.events[0].timestamp_ns - 1),
            *t.events[1:],
        )
    )
    with pytest.raises(ValueError, match="availability"):
        _fit_transform(d, altered)
    d2, _, t2 = _data(time_shift_ns=DAY, **_columns())
    with pytest.raises(ValueError, match="strictly later"):
        _view(d2, t2, f, "b" * 64)


def _published_env(root, *, shift=0, fit=False, transform=None, **changes):
    from trade_rl.evaluation.runs.multi_collateral_published import (
        build_published_multi_collateral_gym,
    )

    a, p, t = _publish(root, affordable_ioc=True, time_shift_ns=shift, **changes)
    env = build_published_multi_collateral_gym(
        dataset_artifact_root=a.root,
        expected_dataset_artifact_digest=a.artifact_digest,
        tape_payload=t.payload(),
        expected_tape_digest=t.digest,
        policy=p,
        expected_policy_digest=p.digest,
        config=_episode_config(),
        exposure_grid=ExposureActionGrid(("X",), ((-0.6, 0.0, 0.6),)),
        fit_features=fit,
        feature_transform=transform,
    )
    return env, a, p, t


def test_published_feature_environment_and_eval_fit_refusal(tmp_path, monkeypatch):
    from trade_rl.strategies.rl import multi_collateral_bundle

    train, _, _, _ = _published_env(tmp_path / "train", fit=True, **_columns())
    f = train.fitted_feature_transform
    assert f is not None
    obs, _ = train.reset()
    np.testing.assert_array_equal(obs[-6:], [-1, 1, 0, -1, 1, 0])
    assert train.observation_space.contains(obs)
    train.require_training_feature_scope()
    later, _, _, _ = _published_env(
        tmp_path / "later",
        shift=10 * DAY,
        transform=f,
        **_columns(local=(5.0, 7.0, 99.0, 100.0), global_=(18.0, 20.0, 99.0, 100.0)),
    )
    obs, _ = later.reset()
    np.testing.assert_array_equal(obs[-6:], [3, 1, 0, 3, 1, 0])
    assert train.semantic_payload() == later.semantic_payload()
    assert train.environment_digest != later.environment_digest
    assert later.fresh().environment_digest == later.environment_digest
    monkeypatch.setattr(
        multi_collateral_bundle,
        "runtime",
        lambda: pytest.fail("evaluation view fit reached runtime"),
    )
    with pytest.raises(ValueError, match="own fitted"):
        _fit(tmp_path / "forbidden", later)
    assert not (tmp_path / "forbidden").exists()


def test_real_published_fitted_bundle_and_frozen_later_replay(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    train, a, _, _ = _published_env(tmp_path / "train", fit=True, **_columns())
    f = train.fitted_feature_transform
    assert f is not None
    later, b, _, _ = _published_env(
        tmp_path / "later",
        shift=10 * DAY,
        transform=f,
        **_columns(
            local=(5.0, 7.0, 900.0, 1000.0), global_=(18.0, 20.0, 900.0, 1000.0)
        ),
    )
    assert a.artifact_digest != b.artifact_digest
    root = tmp_path / "bundle"
    receipt = _fit(root, train)
    assert receipt.actor_steps == _config().total_timesteps
    result = _load(root, train, later, receipt.manifest_digest).replay()
    assert result.comparable
    assert (
        result.total_reward
        == (result.final_equity_quote - later.initial_quote) / later.initial_quote
    )
    assert (
        result.terminal_state_payload["session"]["published_dataset_artifact_digest"]
        == b.artifact_digest
    )
    assert (
        train.fitted_feature_transform.digest
        == later.fitted_feature_transform.digest
        == f.digest
    )


def test_transform_roundtrip_and_known_pre_normalization_refusal():
    from trade_rl.artifacts.hashing import content_digest
    from trade_rl.strategies.rl.multi_collateral_features import (
        MultiCollateralFeatureTransform,
    )

    d, _, t = _data(**_columns())
    f = _fit_transform(d, t)
    assert (
        MultiCollateralFeatureTransform.from_payload(
            f.payload(), expected_digest=f.digest
        )
        == f
    )
    with pytest.raises(ValueError):
        MultiCollateralFeatureTransform.from_payload(
            f.payload(), expected_digest="f" * 64
        )
    altered = f.payload() | {"global_scale": [0.0]}
    with pytest.raises(ValueError):
        MultiCollateralFeatureTransform.from_payload(
            altered, expected_digest=content_digest(altered)
        )
    changed, _, other = _data(**_columns(normalization_digest="1" * 64))
    with pytest.raises(ValueError, match="unnormalized"):
        _fit_transform(changed, other)


def test_feature_gym_rejects_wrong_artifact_and_fit_apply_collision(tmp_path):
    from trade_rl.evaluation.runs.multi_collateral_published import (
        build_published_multi_collateral_gym,
    )

    train, a, p, t = _published_env(tmp_path / "train", fit=True, **_columns())
    transform = train.fitted_feature_transform
    kwargs = dict(
        dataset_artifact_root=a.root,
        expected_dataset_artifact_digest=a.artifact_digest,
        tape_payload=t.payload(),
        expected_tape_digest=t.digest,
        policy=p,
        expected_policy_digest=p.digest,
        config=_episode_config(),
        exposure_grid=ExposureActionGrid(("X",), ((-0.6, 0.0, 0.6),)),
    )
    with pytest.raises(ValueError, match="exclusive"):
        build_published_multi_collateral_gym(
            **kwargs, fit_features=True, feature_transform=transform
        )
    with pytest.raises(ValueError, match="digest"):
        build_published_multi_collateral_gym(
            **(kwargs | {"expected_dataset_artifact_digest": "f" * 64}),
            fit_features=True,
        )
    raw = build_published_multi_collateral_gym(**kwargs)
    obs, _ = raw.reset()
    with_features, _ = train.reset()
    np.testing.assert_array_equal(obs, with_features[:-6])
    assert raw.environment_digest != train.environment_digest
    assert raw.context_payload()["schema"] == "local_multi_collateral_gym_context_v1"
    assert "feature_view" not in raw.context_payload()
    train.step([0])
    terminal, *_ = train.step([0])
    np.testing.assert_array_equal(terminal[-6:], np.zeros(6))
