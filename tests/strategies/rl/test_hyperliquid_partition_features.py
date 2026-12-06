"""Independent actor-window and published scoped feature/learning oracles."""

from dataclasses import replace
from fractions import Fraction as F

import numpy as np
import pytest

from tests.evaluation.test_hyperliquid_dataset_binding import _inputs, _rebind
from tests.simulation.test_hyperliquid_local_account import HOUR
from tests.simulation.test_hyperliquid_partition_risk import _config as weights
from tests.strategies.rl.test_hyperliquid_partition_bundle import _config, _fit, _load
from trade_rl.artifacts.hashing import content_digest
from trade_rl.data import publish_market_dataset_artifact
from trade_rl.evaluation.hyperliquid_dataset import hyperliquid_tape_provenance
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.simulation.product_accounts.isolated import HyperliquidCollateralPolicy
from trade_rl.simulation.stateful.hyperliquid_partition_episode import (
    HyperliquidPartitionEpisodeConfig,
)
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid


def _episode_config():
    return HyperliquidPartitionEpisodeConfig(weights(fee=F(1, 1000)), 1)


def _grid():
    return ExposureActionGrid(("BTC",), ((-0.5, 0.0, 0.5),))


def _data(
    *, shift=0, local=(1, 3, 100, 200), global_=(10, 14, 100, 200), failure=False, **kw
):
    d, t, rules = _inputs()
    events = tuple(
        replace(
            e,
            timestamp_ns=e.timestamp_ns + shift,
            available_at_ns=e.available_at_ns + shift,
            funding=tuple(
                replace(f, timestamp_ns=f.timestamp_ns + shift) for f in e.funding
            ),
            rows=tuple(replace(r, executable_quantity=F(0)) for r in e.rows)
            if failure and i >= 2
            else e.rows,
        )
        for i, e in enumerate(t.events)
    )
    t = HyperliquidEventTape(events)
    d = replace(
        d,
        **(
            dict(
                timestamps=d.timestamps + np.timedelta64(shift, "ns"),
                available_at=d.available_at + np.timedelta64(shift, "ns"),
                identity_payload_json=None,
                features=np.array(local, dtype=np.float32).reshape(4, 1, 1),
                global_features=np.array(global_, dtype=np.float32).reshape(4, 1),
                feature_config_digest="e" * 64,
                feature_staleness=None,
                feature_staleness_hours=None,
                global_feature_staleness_hours=None,
            )
            | kw
        ),
    ).with_content_identity(hyperliquid_tape_provenance(t))
    t = _rebind(t, d.dataset_id)
    p = HyperliquidCollateralPolicy(
        rules, d.dataset_id, F(1000), (5,), (("BTC", F(400)),)
    )
    return d, t, p


def _fit_transform(d, t, artifact="a" * 64):
    from trade_rl.strategies.rl.hyperliquid_partition_features import (
        fit_hyperliquid_partition_feature_transform,
    )

    return fit_hyperliquid_partition_feature_transform(
        d, t, dataset_artifact_digest=artifact, config=_episode_config()
    )


def _view(d, t, f, artifact="a" * 64):
    from trade_rl.strategies.rl.hyperliquid_partition_features import (
        HyperliquidPartitionFeatureView,
    )

    return HyperliquidPartitionFeatureView(d, t, artifact, f, _episode_config())


def _publish(root, **kw):
    from trade_rl.evaluation.runs.hyperliquid_partition_published import (
        PublishedHyperliquidPartitionInputs,
    )

    d, t, p = _data(**kw)
    a = publish_market_dataset_artifact(root, d)
    return PublishedHyperliquidPartitionInputs(
        a.root, a.artifact_digest, t, t.digest, p, p.digest
    )


def _env(inputs, *, fit=False, transform=None):
    from trade_rl.evaluation.runs.hyperliquid_partition_published import (
        build_published_hyperliquid_partition_env,
    )

    return build_published_hyperliquid_partition_env(
        inputs,
        config=_episode_config(),
        exposure_grid=_grid(),
        fit_features=fit,
        feature_transform=transform,
    )


def test_actor_only_fit_and_roundtrip():
    from trade_rl.strategies.rl.hyperliquid_partition_features import (
        HyperliquidPartitionFeatureTransform,
    )

    d, t, _ = _data()
    f = _fit_transform(d, t)
    assert (f.local.start_index, f.local.stop_index) == (0, 2)
    assert f.local.mean == (2.0,) and f.local.scale == (1.0,)
    assert f.global_mean == (12.0,) and f.global_scale == (2.0,)
    d2, t2, _ = _data(local=(1, 3, 999, 1000), global_=(10, 14, -999, -1000))
    other = _fit_transform(d2, t2)
    assert (
        f.local.mean == other.local.mean
        and f.global_scale == other.global_scale
        and f.digest != other.digest
    )
    assert (
        HyperliquidPartitionFeatureTransform.from_payload(
            f.payload(), expected_digest=f.digest
        )
        == f
    )
    bad = f.payload() | {"global_scale": [0.0]}
    with pytest.raises(ValueError):
        HyperliquidPartitionFeatureTransform.from_payload(
            bad, expected_digest=content_digest(bad)
        )


def test_frozen_later_current_row_only_and_refusal():
    d, t, _ = _data()
    f = _fit_transform(d, t)
    d2, t2, _ = _data(shift=2 * HOUR, local=(5, 7, 99, 100), global_=(18, 20, 99, 100))
    v = _view(d2, t2, f, "b" * 64)
    np.testing.assert_array_equal(v.observe(0, terminated=False), [3, 1, 0, 3, 1, 0])
    d3, t3, _ = _data(
        shift=2 * HOUR, local=(5, 700, 900, 1000), global_=(18, 200, 900, 1000)
    )
    other = _view(d3, t3, f, "c" * 64)
    np.testing.assert_array_equal(
        v.observe(0, terminated=False), other.observe(0, terminated=False)
    )
    assert v.semantic_payload() == other.semantic_payload()
    with pytest.raises(ValueError, match="own fitted"):
        v.require_training_fit()
    with pytest.raises(ValueError, match="actor window"):
        v.observe(2, terminated=False)
    np.testing.assert_array_equal(v.observe(3, terminated=True), np.zeros(6))
    d4, t4, _ = _data(shift=HOUR)
    with pytest.raises(ValueError, match="strictly later"):
        _view(d4, t4, f, "c" * 64)


def test_masks_pre_normalization_and_forged_statistics():
    d, t, _ = _data(
        local=(1, 999, 100, 200),
        global_=(10, 999, 100, 200),
        feature_available=np.array([True, False, True, True])[:, None, None],
        global_feature_available=np.array([True, False, True, True])[:, None],
    )
    f = _fit_transform(d, t)
    v = _view(d, t, f)
    assert (
        f.local.mean == (1.0,) and f.global_mean == (10.0,) and f.global_counts == (1,)
    )
    x = v.observe(1, terminated=False)
    assert x[0] == x[1] == x[3] == x[4] == 0
    with pytest.raises(ValueError, match="statistics"):
        _view(d, t, replace(f, global_mean=(999.0,))).require_training_fit()
    with pytest.raises(ValueError):
        _view(d, t, f, "b" * 64)
    bad, other, _ = _data(normalization_digest="1" * 64)
    with pytest.raises(ValueError, match="unnormalized"):
        _fit_transform(bad, other)


def test_published_gym_pins_prefix_and_eval_fit_rejected(tmp_path, monkeypatch):
    from trade_rl.strategies.rl import hyperliquid_partition_bundle as api

    train_inputs = _publish(tmp_path / "train")
    train = _env(train_inputs, fit=True)
    f = train.fitted_feature_transform
    assert f is not None
    raw = _env(train_inputs)
    a, _ = raw.reset()
    b, _ = train.reset()
    np.testing.assert_array_equal(a, b[:-6])
    np.testing.assert_array_equal(b[-6:], [-1, 1, 0, -1, 1, 0])
    train.step([0])
    terminal, *_ = train.step([0])
    np.testing.assert_array_equal(terminal[-6:], np.zeros(6))
    later = _env(
        _publish(
            tmp_path / "later",
            shift=2 * HOUR,
            local=(5, 7, 99, 100),
            global_=(18, 20, 99, 100),
        ),
        transform=f,
    )
    obs, _ = later.reset()
    np.testing.assert_array_equal(obs[-6:], [3, 1, 0, 3, 1, 0])
    assert train.semantic_payload() == later.semantic_payload()
    assert train.environment_digest != later.environment_digest
    monkeypatch.setattr(
        api, "runtime", lambda: pytest.fail("evaluation feature fit reached runtime")
    )
    with pytest.raises(ValueError, match="own fitted"):
        _fit(tmp_path / "forbidden", later)
    assert not (tmp_path / "forbidden").exists()
    with pytest.raises(ValueError, match="exclusive"):
        _env(train_inputs, fit=True, transform=f)
    with pytest.raises(ValueError, match="digest"):
        _env(replace(train_inputs, expected_dataset_artifact_digest="f" * 64), fit=True)


def test_real_partition_fitted_bundle_and_later_replay(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    train = _env(_publish(tmp_path / "train"), fit=True)
    f = train.fitted_feature_transform
    assert f is not None
    later_inputs = _publish(
        tmp_path / "later",
        shift=2 * HOUR,
        local=(5, 7, 99, 100),
        global_=(18, 20, 99, 100),
    )
    later = _env(later_inputs, transform=f)
    root = tmp_path / "bundle"
    receipt = _fit(root, train)
    assert receipt.actor_steps == _config().total_timesteps
    result = _load(root, train, later, receipt.manifest_digest).replay()
    assert (
        result.comparable
        and result.total_reward == (result.final_equity_quote - 1000) / 1000
    )
    assert (
        result.terminal_state_payload["session"]["published_dataset_artifact_digest"]
        == later_inputs.expected_dataset_artifact_digest
    )
    assert later.fitted_feature_transform.digest == f.digest
    with pytest.raises(ValueError, match="semantics"):
        _load(root, train, _env(later_inputs), receipt.manifest_digest)
