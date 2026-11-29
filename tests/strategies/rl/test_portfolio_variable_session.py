"""Synthetic explicit open-grid clock, reward, transform and forward binding."""

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from tests.strategies.rl.test_portfolio_session_elapsed import (
    _bound,
    _cost,
    _risk,
)
from tests.strategies.rl.test_portfolio_session_elapsed import (
    _dataset as _spot_base,
)
from tests.strategies.rl.test_portfolio_session_linear_carry import (
    _dataset as _signed_base,
)
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.objectives import BoundObjectiveClock
from trade_rl.strategies.rl import portfolio_inference_bundle
from trade_rl.strategies.rl.portfolio_env import (
    ACTION_FLAT,
    ACTION_HOLD,
    ACTION_LONG,
    ACTION_SHORT,
    SharedPortfolioGymEnv,
)
from trade_rl.strategies.rl.portfolio_transform import (
    PortfolioObservationRuntimeBinding,
    PortfolioObservationTransform,
    fit_portfolio_observation_transform,
)


def _dataset(signed=False):
    base = _signed_base() if signed else _spot_base()
    changes = (
        {}
        if signed
        else {
            "funding_rate": np.zeros_like(base.close),
            "funding_price_rate": np.zeros_like(base.close),
            "funding_due": np.zeros_like(base.close, dtype=bool),
            "funding_event_count": np.zeros_like(base.close, dtype=np.int32),
        }
    )
    span_seconds = int(
        (base.timestamps[-1] - base.timestamps[0]) / np.timedelta64(1, "s")
    )
    minutes = np.array([30, 45, 15, 60, 120, 30, 45, 15, 120, 30, 45, 90])
    return replace(
        base,
        session_open_at=base.timestamps - minutes * np.timedelta64(1, "m"),
        periods_per_year=Fraction((base.n_bars - 1) * 365 * 86400, span_seconds),
        nominal_bar_hours=None,
        identity_payload_json=None,
        **changes,
    ).with_content_identity({"fixture": "variable-session-ppo"})


def _ns(values):
    return tuple(int(x) for x in values.astype("datetime64[ns]").view(np.int64))


def _variable_bound(dataset, start=0, stop=5, **changes):
    bound = _bound(dataset, start, stop)
    return BoundObjectiveClock(
        bound.objective,
        replace(
            bound.clock,
            **(
                {
                    "nominal_bar_seconds": None,
                    "session_open_ns": _ns(dataset.session_open_at[start : stop + 1]),
                }
                | changes
            ),
        ),
    )


def _env(dataset, signed=False, start=0, stop=5, **changes):
    return SharedPortfolioGymEnv(
        dataset,
        **(
            {
                "start_index": start,
                "stop_index": stop,
                "bound": _variable_bound(dataset, start, stop),
                "target_abs_weights": (0.25, 0.25),
                "execution_cost": _cost(
                    allow_short=signed, borrow_rate_multiplier=float(signed)
                ),
                "risk_config": _risk(),
                "native_session_linear_carry": signed,
            }
            | changes
        ),
    )


@pytest.mark.parametrize("signed", [False, True])
def test_variable_session_reward_and_exact_clock_bindings(signed):
    dataset = _dataset(signed)
    env = _env(dataset, signed)
    clock = env.bound.clock
    assert clock.payload()["schema"] == "variable_session_financial_clock_v1"
    assert env.bound.payload()["schema"] == "bound_variable_session_objective_clock_v1"
    assert portfolio_inference_bundle._clock_from_payload(clock.payload()) == clock
    transform = fit_portfolio_observation_transform(env)
    assert transform.session_open_ns == clock.session_open_ns
    assert (
        PortfolioObservationTransform.from_payload(
            transform.to_payload(), expected_digest=transform.digest
        )
        == transform
    )
    raw, _ = env.reset(seed=42)
    raw, reward, done, truncated, _ = env.step(
        np.array([ACTION_LONG, ACTION_SHORT if signed else ACTION_FLAT])
    )
    assert not done and not truncated
    if signed:
        expected = (Fraction(7, 4) - Fraction(250, 24000) * Fraction(3, 4)) / 1000
    else:
        expected = (
            Fraction(1000) * Fraction(257, 4) / 24000
            + (Fraction(1000) - 250 - Fraction(1, 4)) * Fraction(3, 4) / 24000
            - Fraction(1, 4)
        ) / 1000
    assert reward == pytest.approx(float(expected), abs=1e-13)
    assert transform.transform_observation(raw)["clock"] == pytest.approx(
        [0.25, 0.75, 65 / 90]
    )
    rewards = [reward]
    while not done:
        _, reward, done, truncated, info = env.step(
            np.array([ACTION_HOLD, ACTION_HOLD])
        )
        rewards.append(reward)
    assert not truncated and info["objective_endpoint_valid"]
    assert env._session.book.exact_quantities == (0, 0)
    assert sum(rewards) == pytest.approx(env._session.book.portfolio_value / 1000 - 1)
    runtime = _env(dataset, signed, start=5, stop=10)
    binding = PortfolioObservationRuntimeBinding.create(transform, env.bound, runtime)
    assert binding.session_open_ns == runtime.bound.clock.session_open_ns
    assert (
        PortfolioObservationRuntimeBinding.from_payload(
            binding.to_payload(), expected_digest=binding.digest
        )
        == binding
    )
    forged_opens = list(binding.session_open_ns)
    forged_opens[2] += 10**9
    payload = binding.to_payload() | {"session_open_ns": forged_opens}
    forged = PortfolioObservationRuntimeBinding.from_payload(
        payload, expected_digest=content_digest(payload)
    )
    with pytest.raises(ValueError, match="binding"):
        forged.validate_environment(transform, env.bound, runtime)


@pytest.mark.parametrize(
    "bad",
    [
        "nominal",
        "missing",
        "boolean",
        "subsecond",
        "overlap",
        "equal_close",
        "wrong_valid_open",
    ],
)
def test_variable_session_clock_rejects_wrong_opens(bad):
    dataset = _dataset()
    opens = list(_ns(dataset.session_open_at[:6]))
    changes = {}
    if bad == "nominal":
        changes["nominal_bar_seconds"] = 3600
    elif bad == "missing":
        changes["session_open_ns"] = ()
    else:
        if bad == "boolean":
            opens[1] = True
        elif bad == "subsecond":
            opens[1] += 1
        elif bad == "overlap":
            opens[1] = int(dataset.timestamps[0].view(np.int64)) - 10**9
        elif bad == "equal_close":
            opens[1] = int(dataset.timestamps[1].view(np.int64))
        else:
            opens[1] += 10**9
        changes["session_open_ns"] = tuple(opens)
    with pytest.raises(ValueError):
        _env(dataset, bound=_variable_bound(dataset, **changes))


@pytest.mark.parametrize("signed", [False, True])
def test_actual_variable_session_ppo_bundle_and_paired_replay(tmp_path, signed):
    import json

    from tests.strategies.rl.test_portfolio_inference_bundle import _load, _publish
    from tests.strategies.rl.test_portfolio_native_fixed import _config
    from trade_rl.data.artifacts.publication import publish_market_dataset_artifact
    from trade_rl.evaluation.portfolio_inference import (
        run_published_portfolio_inference_replay,
    )
    from trade_rl.evaluation.series import SessionElapsedReturnSeries
    from trade_rl.strategies.rl.portfolio_training import fit_shared_portfolio_ppo

    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    dataset = _dataset(signed)
    env = _env(dataset, signed)
    transform = fit_portfolio_observation_transform(env)
    trained = fit_shared_portfolio_ppo(
        env, transform=transform, output_root=tmp_path / "attempt", config=_config()
    )
    assert trained.realized_timesteps == 8
    context = json.loads((trained.output_root / "training_context.json").read_bytes())
    expected_schema = (
        "shared_portfolio_variable_session_linear_carry_training_context_v1"
        if signed
        else "shared_portfolio_variable_session_training_context_v1"
    )
    assert context["schema"] == expected_schema
    manifest = json.loads((trained.output_root / "manifest.json").read_bytes())
    wrong_schema = (
        "shared_portfolio_session_linear_carry_training_context_v1"
        if signed
        else "shared_portfolio_session_training_context_v1"
    )
    with pytest.raises(ValueError, match="variable session"):
        portfolio_inference_bundle._validated_training_context(
            context | {"schema": wrong_schema}, manifest
        )
    bundle = _publish(trained, tmp_path / "bundle")
    runtime = _env(dataset, signed, start=5, stop=10)
    policy = _load(bundle, runtime)
    raw, _ = runtime.reset(seed=42)
    rewards = []
    done = False
    while not done:
        raw, reward, done, truncated, info = runtime.step(policy.predict(raw))
        rewards.append(reward)
    assert not truncated and info["objective_endpoint_valid"]
    artifact = publish_market_dataset_artifact(tmp_path / "dataset", dataset)
    _, replay = run_published_portfolio_inference_replay(
        dataset_artifact_root=artifact.root,
        expected_dataset_artifact_sha256=artifact.artifact_digest,
        bundle_root=bundle.root,
        expected_bundle_sha256=bundle.bundle_sha256,
        expected_manifest_sha256=bundle.training_manifest_sha256,
        expected_completion_sha256=bundle.training_completion_sha256,
        expected_training_context_sha256=bundle.training_context_sha256,
        expected_checkpoint_sha256=bundle.checkpoint_sha256,
        bound=runtime.bound,
        start_index=5,
        stop_index=10,
        initial_capital=1000.0,
        target_abs_weights=runtime.target_abs_weights,
        execution_cost=runtime.execution_cost,
        risk_config=_risk(),
        market_order_profile=None,
        capture_ledger_evidence=True,
        native_session_linear_carry=signed,
    )
    assert isinstance(replay.returns, SessionElapsedReturnSeries)
    assert replay.returns.boundaries_ns == runtime.bound.clock.boundaries_ns
    assert replay.book.portfolio_value == pytest.approx(1000 * (1 + sum(rewards)))
    assert replay.book.exact_quantities == (0, 0)


def test_variable_session_resealed_training_grid_cannot_authorize_forward():
    dataset = _dataset()
    env = _env(dataset)
    transform = fit_portfolio_observation_transform(env)
    runtime = _env(dataset, start=5, stop=10)
    opens = list(env.bound.clock.session_open_ns)
    opens[1] += 10**9
    changed_clock = replace(env.bound.clock, session_open_ns=tuple(opens))
    changed_bound = BoundObjectiveClock(env.bound.objective, changed_clock)
    payload = transform.to_payload() | {
        "session_open_ns": opens,
        "clock_digest": changed_clock.digest,
        "bound_digest": changed_bound.digest,
    }
    changed_transform = PortfolioObservationTransform.from_payload(
        payload, expected_digest=content_digest(payload)
    )
    with pytest.raises(ValueError, match="opens"):
        changed_transform.validate_environment(env)
    with pytest.raises(ValueError, match="training opens"):
        PortfolioObservationRuntimeBinding.create(
            changed_transform, changed_bound, runtime
        )


def test_variable_session_payloads_reject_cross_schema_and_bad_roster():
    env = _env(_dataset())
    transform = fit_portfolio_observation_transform(env)
    runtime = _env(env.dataset, start=5, stop=10)
    binding = PortfolioObservationRuntimeBinding.create(transform, env.bound, runtime)
    for item in (transform, binding):
        for bad in ([], [True] * 6, list(item.session_open_ns[:-1]), None):
            payload = item.to_payload() | {"session_open_ns": bad}
            with pytest.raises(ValueError):
                type(item).from_payload(
                    payload, expected_digest=content_digest(payload)
                )
    clock_payload = env.bound.clock.payload()
    for changes in (
        {"schema": "session_financial_clock_v1"},
        {"session_open_ns": []},
        {"nominal_bar_seconds": 3600},
    ):
        with pytest.raises(ValueError):
            portfolio_inference_bundle._clock_from_payload(clock_payload | changes)
    env.bound = _bound(env.dataset)
    with pytest.raises(ValueError, match="variable session"):
        env.reset()
