"""M1 progressive margin policy is bound to actual Gym, training and replay."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from tests.simulation.test_symbol_margin_brackets import _schedule
from tests.strategies.rl.test_portfolio_env import _bound_clock, _dataset, _risk
from tests.strategies.rl.test_portfolio_strict_cross_margin import _cost
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation import MarketExecutor
from trade_rl.simulation.margin import FixedMarginSchedule
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid
from trade_rl.strategies.rl import portfolio_inference_bundle as bundle
from trade_rl.strategies.rl import portfolio_training as training
from trade_rl.strategies.rl.portfolio_env import SharedPortfolioGymEnv
from trade_rl.strategies.rl.portfolio_transform import (
    fit_portfolio_observation_transform,
)


def data():
    return _dataset(symbols=("AAA", "BBB")).with_content_identity(
        {"fixture": "tiered-ppo"}
    )


def grid():
    return ExposureActionGrid(("AAA", "BBB"), ((-1.6, 0.0, 1.6), (-0.125, 0.0, 0.125)))


def env(dataset, schedule, *, action_grid=None, **changes):
    args = dict(
        start_index=0,
        stop_index=5,
        bound=_bound_clock(),
        target_abs_weights=(1.6, 0.125),
        execution_cost=replace(_cost(), fee_rate=0.0),
        risk_config=replace(_risk(), max_gross=2.0, max_abs_weight=1.6),
        exposure_action_grid=action_grid,
        margin_schedule=schedule,
    )
    args.update(changes)
    return SharedPortfolioGymEnv(dataset, **args)


def test_fixed_schedule_payload_roundtrip_preserves_existing_digest():
    s = _schedule(data())
    expected = content_digest(
        {"schema_version": "fixed_progressive_margin_schedule_v1", "schedule": s}
    )
    assert s.digest == expected == content_digest(s.payload())
    assert FixedMarginSchedule.from_payload(s.payload(), expected_digest=expected) == s
    with pytest.raises(ValueError):
        FixedMarginSchedule.from_payload(s.payload(), expected_digest="0" * 64)


@pytest.mark.parametrize(
    "change",
    [
        "extra",
        "bool_time",
        "bool_rate",
        "integer_rate",
        "symbol_order",
        "tuple_rows",
        "integer_bound",
        "extra_bracket",
    ],
)
def test_schedule_payload_refuses_noncanonical_or_invalid_fields(change):
    s = _schedule(data())
    p = s.payload()
    q = p["schedule"]
    if change == "extra":
        q["extra"] = 1
    elif change == "bool_time":
        q["known_at_ns"] = False
    elif change == "bool_rate":
        q["symbols"][0]["long"][0]["initial_margin_rate"] = True
    elif change == "integer_rate":
        q["symbols"][0]["long"][-1]["initial_margin_rate"] = 1
    elif change == "symbol_order":
        q["symbols"].append(q["symbols"][0])
    elif change == "tuple_rows":
        q["symbols"] = tuple(q["symbols"])
    elif change == "integer_bound":
        q["symbols"][0]["long"][0]["upper_notional"] = 1000
    else:
        q["symbols"][0]["long"][0]["extra"] = 1
    with pytest.raises(ValueError):
        FixedMarginSchedule.from_payload(p, expected_digest=content_digest(p))


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("side", [1, -1])
def test_gym_applies_directional_progressive_margin_in_actual_order_path(dynamic, side):
    ds = data()
    s = _schedule(ds)
    e = env(ds, s, action_grid=grid() if dynamic else None)
    e.reset(seed=1)
    code = (3 if side > 0 else 1) if not dynamic else (3 if side > 0 else 1)
    # Legacy second symbol FLAT=2; dynamic explicit zero is also code 2 here.
    _, _, done, truncated, info = e.step(np.array([code, 2]))
    assert not done and not truncated
    assert (
        e._session.execution_policy_digest
        == MarketExecutor(
            ds, e.execution_cost, margin_schedule=s
        ).execution_policy_digest
    )
    assert info["target_weights"] == (side * 1.6, 0.0)
    assert e._session.book.exact_quantities == (
        (Fraction(-16), Fraction(0)) if side < 0 else (0, 0)
    )
    assert e._session.book.margin_used == (800.0 if side < 0 else 0.0)


@pytest.mark.parametrize(
    "change",
    [
        "dataset_id",
        "known_at_ns",
        "valid_until_ns",
        "quote_currency",
        "mode",
        "unverified",
    ],
)
def test_bad_schedule_fails_before_reset(change):
    ds = data()
    args = {}
    if change == "dataset_id":
        s = _schedule(ds, dataset_id="b" * 64)
    elif change == "known_at_ns":
        s = _schedule(ds, known_at_ns=int(ds.timestamps[0].astype(np.int64)) + 1)
    elif change == "valid_until_ns":
        s = _schedule(ds, valid_until_ns=int(ds.timestamps[-1].astype(np.int64)))
    elif change == "quote_currency":
        s = _schedule(ds, quote_currency="USDC")
    else:
        if change == "unverified":
            ds = _dataset(symbols=("AAA", "BBB"))
        else:
            args["execution_cost"] = replace(_cost(), margin_mode="cross")
        s = _schedule(ds)
    with pytest.raises(ValueError):
        env(ds, s, **args)


def test_transform_and_context_bind_same_schedule_before_reset():
    ds = data()
    s = _schedule(ds)
    changed = replace(s, source_sha256="f" * 64)
    a = env(ds, s)
    b = env(ds, changed)
    t = fit_portfolio_observation_transform(a)
    assert t.digest != fit_portfolio_observation_transform(b).digest
    with pytest.raises(ValueError, match="transform context"):
        t.validate_environment(b)
    assert training._context_payload(a, t)["margin_schedule"] == s.payload()
    assert training._context_payload(a, t)["margin_schedule_digest"] == s.digest
    assert "margin_schedule" not in training._context_payload(env(ds, None), t)


def test_changed_public_context_refuses_live_tiered_step():
    ds = data()
    e = env(ds, _schedule(ds))
    e.reset(seed=2)
    e.risk_config = replace(e.risk_config, max_turnover=0.5)
    with pytest.raises(ValueError, match="margin schedule context"):
        e.step(np.array([0, 0]))
    assert e._session.current_index == 0


def test_real_torch_sb3_tiered_dynamic_bundle_and_paired_replay(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    import json

    from tests.strategies.rl.test_portfolio_inference_bundle import (
        _dataset as data_factory,
    )
    from tests.strategies.rl.test_portfolio_inference_bundle import (
        _environment,
        _load,
        _publish,
    )
    from trade_rl.data.artifacts.publication import publish_market_dataset_artifact
    from trade_rl.evaluation.portfolio_inference import (
        run_published_portfolio_inference_replay,
    )

    ds = data_factory()
    spec = grid()
    s = _schedule(ds)

    def shell(start, stop, schedule):
        base = _environment(ds, start, stop)
        return env(
            ds,
            schedule,
            start_index=start,
            stop_index=stop,
            bound=base.bound,
            action_grid=spec,
        )

    train = shell(0, 5, s)
    t = fit_portfolio_observation_transform(train)
    config = training.SharedPortfolioPPOConfig(
        total_timesteps=8,
        n_steps=4,
        batch_size=2,
        n_epochs=1,
        reset_seed=29,
        ppo_seed=31,
    )
    result = training.fit_shared_portfolio_ppo(
        train, transform=t, output_root=tmp_path / "attempt", config=config
    )
    ctx = json.loads((result.output_root / "training_context.json").read_text())
    manifest = json.loads((result.output_root / "manifest.json").read_text())
    assert "tiered_margin" in ctx["schema"]
    for part in ("context", "financial_context"):
        assert ctx[part]["margin_schedule"] == s.payload()
        assert ctx[part]["margin_schedule_digest"] == s.digest
    bundle._validated_training_context(ctx, manifest)
    for key in ("margin_schedule", "margin_schedule_digest"):
        bad = deepcopy(ctx)
        bad["financial_context"][key] = None
        with pytest.raises(ValueError):
            bundle._validated_training_context(bad, manifest)
    publication = _publish(result, tmp_path / "bundle")
    forward = shell(5, 7, s)
    policy = _load(publication, forward)
    with pytest.raises(ValueError, match="margin schedule"):
        _load(publication, shell(5, 7, None))
    with pytest.raises(ValueError, match="margin schedule"):
        _load(publication, shell(5, 7, replace(s, source_sha256="f" * 64)))
    assert forward._session is None
    forward.reset(seed=33)
    snap = forward._snapshot()
    act = policy.predict(forward._encode_snapshot(snap))
    assert policy.decide_portfolio(snap) == spec.proposal(act, snap)
    expected = MarketExecutor(
        ds, forward.execution_cost, margin_schedule=s
    ).execution_policy_digest
    assert forward._session.execution_policy_digest == expected
    # Published paired replay must route the very same schedule to the one
    # actual native account, not only to the unreset validation shell.
    artifact = publish_market_dataset_artifact(tmp_path / "dataset", ds)
    loaded, replay = run_published_portfolio_inference_replay(
        dataset_artifact_root=artifact.root,
        expected_dataset_artifact_sha256=artifact.artifact_digest,
        bundle_root=publication.root,
        expected_bundle_sha256=publication.bundle_sha256,
        expected_manifest_sha256=publication.training_manifest_sha256,
        expected_completion_sha256=publication.training_completion_sha256,
        expected_training_context_sha256=publication.training_context_sha256,
        expected_checkpoint_sha256=publication.checkpoint_sha256,
        bound=forward.bound,
        start_index=5,
        stop_index=7,
        initial_capital=forward.initial_capital,
        target_abs_weights=forward.target_abs_weights,
        execution_cost=forward.execution_cost,
        risk_config=forward.risk_config,
        market_order_profile=None,
        capture_ledger_evidence=True,
        exposure_action_grid=spec,
        margin_schedule=s,
    )
    assert loaded.artifact_digest == artifact.artifact_digest
    assert replay.ledger_evidence is not None
    assert replay.ledger_evidence.intervals.execution_policy_digest == expected


@pytest.mark.parametrize(
    "field,value", [("start_index", 1), ("stop_index", 4), ("initial_capital", 2000.0)]
)
def test_tiered_public_window_and_capital_cannot_drift(field, value):
    ds = data()
    e = env(ds, _schedule(ds))
    setattr(e, field, value)
    with pytest.raises(ValueError, match="margin schedule context"):
        e.reset()
    assert e._session is None
