"""Synthetic actor-window credit feature contracts."""

from dataclasses import replace

import numpy as np
import pytest

from tests.evaluation.test_credit_dataset_binding import _inputs, _rebind
from tests.simulation.test_credit_event import DAY
from tests.strategies.rl.test_credit_gym import _env, _risk_config
from trade_rl.evaluation.credit_dataset import credit_tape_provenance
from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape


def _data(
    *,
    local=(1.0, 3.0, 100.0, 200.0),
    global_=(10.0, 14.0, 100.0, 200.0),
    shift=0,
    local_mask=None,
    global_mask=None,
    **changes,
):
    d, tape, policy, limits = _inputs()
    tape = CreditEventTape(
        tuple(
            replace(
                e,
                timestamp_ns=e.timestamp_ns + shift,
                available_at_ns=e.available_at_ns + shift,
            )
            for e in tape.events
        )
    )
    values = np.repeat(np.asarray(local, dtype=np.float32)[:, None, None], 2, axis=1)
    mask = (
        np.ones((4, 2, 1), dtype=bool)
        if local_mask is None
        else np.repeat(np.asarray(local_mask, dtype=bool)[:, None, None], 2, axis=1)
    )
    opts = dict(
        identity_payload_json=None,
        timestamps=d.timestamps + np.timedelta64(shift, "ns"),
        available_at=d.available_at + np.timedelta64(shift, "ns"),
        features=values,
        global_features=np.asarray(global_, dtype=np.float32)[:, None],
        feature_available=mask,
        feature_staleness=None,
        feature_staleness_hours=None,
        global_feature_available=np.ones((4, 1), dtype=bool)
        if global_mask is None
        else np.asarray(global_mask, dtype=bool)[:, None],
        global_feature_staleness_hours=None,
        feature_config_digest="e" * 64,
    )
    d = replace(d, **(opts | changes)).with_content_identity(
        credit_tape_provenance(tape, policy)
    )
    tape, policy = _rebind(tape, policy, d.dataset_id)
    return d, tape, policy, limits


def _fit(d, t, *, artifact="a" * 64):
    from trade_rl.strategies.rl.credit_features import fit_credit_feature_transform

    return fit_credit_feature_transform(
        d, t, dataset_artifact_digest=artifact, config=_risk_config()
    )


def _view(d, t, transform, *, artifact="a" * 64):
    from trade_rl.strategies.rl.credit_features import CreditFeatureView

    return CreditFeatureView(d, t, artifact, transform, _risk_config())


def test_fit_uses_only_actor_rows_and_balanced_symbols():
    d, t, _, _ = _data()
    f = _fit(d, t)
    assert (f.local.start_index, f.local.stop_index) == (0, 2)
    assert f.local.mean == (2.0,)
    assert f.local.scale == (1.0,)
    assert f.global_mean == (12.0,)
    assert f.global_scale == (2.0,)
    d2, t2, _, _ = _data(
        local=(1.0, 3.0, 900.0, 1000.0), global_=(10.0, 14.0, -900.0, -1000.0)
    )
    f2 = _fit(d2, t2)
    assert f2.local.mean == f.local.mean and f2.local.scale == f.local.scale
    assert f2.global_mean == f.global_mean and f2.global_scale == f.global_scale
    assert f.digest != f2.digest


def test_later_view_never_refits_and_masks_terminal():
    d, t, _, _ = _data()
    f = _fit(d, t)
    later, t2, p, limits = _data(
        local=(5.0, 7.0, 99.0, 100.0), global_=(18.0, 20.0, 99.0, 100.0), shift=10 * DAY
    )
    view = _view(later, t2, f, artifact="b" * 64)
    np.testing.assert_allclose(
        view.observe(0, terminated=False), [3.0, 3.0, 1.0, 1.0, 0.0, 0.0, 3.0, 1.0, 0.0]
    )
    changed, t3, _, _ = _data(
        local=(5.0, 700.0, 1000.0, 10000.0),
        global_=(18.0, 200.0, 999.0, 1000.0),
        shift=10 * DAY,
    )
    other = _view(changed, t3, f, artifact="c" * 64)
    np.testing.assert_array_equal(
        view.observe(0, terminated=False), other.observe(0, terminated=False)
    )
    assert view.semantic_payload() == other.semantic_payload()
    assert view.context_payload() != other.context_payload()
    with pytest.raises(ValueError):
        view.require_training_fit()
    with pytest.raises(ValueError):
        view.observe(2, terminated=False)
    np.testing.assert_array_equal(view.observe(3, terminated=True), np.zeros(9))
    env = _env(
        t2, p, limits, published_dataset_artifact_digest="b" * 64, feature_view=view
    )
    obs, _ = env.reset()
    np.testing.assert_array_equal(obs[-9:], view.observe(0, terminated=False))
    assert env.fresh().environment_digest == env.environment_digest
    with pytest.raises(ValueError):
        _env(t2, p, limits, feature_view=view)


def test_unavailable_and_forged_statistics_rejected_or_masked():
    d, t, _, _ = _data(
        local=(1.0, 999.0, 100.0, 200.0),
        global_=(10.0, 999.0, 100.0, 200.0),
        local_mask=(True, False, True, True),
        global_mask=(True, False, True, True),
    )
    f = _fit(d, t)
    assert f.local.usable_counts == ((1,), (1,))
    assert f.local.mean == (1.0,) and f.global_mean == (10.0,)
    view = _view(d, t, f)
    values = view.observe(1, terminated=False)
    assert list(values[:4]) == [0.0, 0.0, 0.0, 0.0]
    assert values[6] == values[7] == 0.0
    with pytest.raises(ValueError, match="statistics"):
        _view(d, t, replace(f, global_mean=(999.0,))).require_training_fit()
    with pytest.raises(ValueError):
        _view(d, t, f, artifact="b" * 64)
    later, t2, _, _ = _data(shift=10 * DAY, feature_config_digest="f" * 64)
    with pytest.raises(ValueError, match="schema"):
        _view(later, t2, f, artifact="b" * 64)


def test_fit_requires_observed_clock_and_rejects_retrospective_global_features():
    # Generic content identity refuses fabricated retrospective provenance
    # even before the credit feature-specific exclusion is reached.
    with pytest.raises(ValueError, match="cross-asset source provenance"):
        _data(global_feature_names=("xa_retrospective",))
    d, t, _, _ = _data()
    changed = CreditEventTape(
        (
            replace(t.events[0], available_at_ns=t.events[0].timestamp_ns - 1),
            *t.events[1:],
        )
    )
    with pytest.raises(ValueError, match="availability"):
        _fit(d, changed)


def test_feature_bundle_fit_refuses_eval_transform_before_runtime(
    tmp_path, monkeypatch
):
    from tests.strategies.rl.test_credit_bundle import _config as training_config
    from trade_rl.strategies.rl import credit_bundle

    d, t, _, _ = _data()
    transform = _fit(d, t)
    later, t2, policy, limits = _data(shift=10 * DAY)
    env = _env(
        t2,
        policy,
        limits,
        published_dataset_artifact_digest="b" * 64,
        feature_view=_view(later, t2, transform, artifact="b" * 64),
    )
    monkeypatch.setattr(
        credit_bundle,
        "runtime",
        lambda: pytest.fail("fit runtime invoked for evaluation view"),
    )
    with pytest.raises(ValueError, match="own fitted"):
        credit_bundle.fit_credit_ppo_bundle(
            tmp_path / "bundle",
            env,
            expected_environment_digest=env.environment_digest,
            config=training_config(),
        )
    assert not (tmp_path / "bundle").exists()
