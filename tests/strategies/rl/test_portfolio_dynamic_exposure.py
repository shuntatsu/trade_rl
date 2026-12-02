"""Explicit asymmetric exposure choices; old action codes never reinterpret."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from tests.strategies.rl.test_portfolio_env import _bound_clock, _dataset, _risk
from tests.strategies.rl.test_portfolio_strict_cross_margin import _cost
from trade_rl.artifacts.hashing import content_digest
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid
from trade_rl.strategies.rl.portfolio_env import SharedPortfolioGymEnv
from trade_rl.strategies.rl.portfolio_training import _context_payload
from trade_rl.strategies.rl.portfolio_transform import (
    fit_portfolio_observation_transform,
)


def grid():
    return ExposureActionGrid(
        ("AAA", "BBB"), ((-1.0, -0.5, 0.0, 0.5, 1.5), (-0.75, 0.0, 0.25, 0.75))
    )


def env(spec=None, **overrides):
    args = dict(
        start_index=0,
        stop_index=5,
        bound=_bound_clock(),
        target_abs_weights=(1.5, 0.75),
        execution_cost=_cost(),
        risk_config=replace(_risk(), max_gross=2.0, max_abs_weight=1.5),
        exposure_action_grid=spec,
    )
    args.update(overrides)
    return SharedPortfolioGymEnv(_dataset(symbols=("AAA", "BBB")), **args)


def test_grid_roundtrip_codes_and_asymmetry():
    g = grid()
    assert g.action_counts == (6, 5)
    assert g.max_abs_weights == (1.5, 0.75)
    assert ExposureActionGrid.from_payload(g.payload()) == g
    e = env(g)
    e.reset()
    p = g.proposal((5, 1), e._snapshot())
    assert p.target_weights == (1.5, -0.75)
    assert p.hold_current_quantity_symbols == ()
    assert g.proposal((0, 2), e._snapshot()).hold_current_quantity_symbols == (0,)


@pytest.mark.parametrize(
    "row",
    [
        (0.0, 1.0),
        (-1.0, 0.0, 0.0, 1.0),
        (-1.0, 0.0, True),
        (-1.0, 0.0, float("inf")),
        (-1.0, -0.0, 1.0),
        (-1.0, 0.0, 11.0),
        (1.0, 0.0, -1.0),
    ],
)
def test_reject_invalid_grid(row):
    with pytest.raises(ValueError):
        ExposureActionGrid(("AAA",), (row,))


@pytest.mark.parametrize(
    "action",
    [
        (6, 0),
        (0, 5),
        (-1, 0),
        (True, 0),
        (1.0, 0.0),
        (1,),
        np.array([1, 0], dtype=np.float32),
    ],
)
def test_bad_action_before_state_mutation(action):
    e = env(grid())
    e.reset(seed=1)
    before = e._session.book.clone()
    with pytest.raises((ValueError, TypeError)):
        e.step(action)
    assert e._session.current_index == 0
    assert e._session.book.exact_quantities == before.exact_quantities
    assert e._session.book.cash == before.cash


def test_actual_execution_and_exact_hold():
    e = env(grid())
    e.reset(seed=2)
    assert tuple(e.action_space.nvec) == (6, 5)
    _, reward, done, truncated, info = e.step(np.array([4, 1]))
    assert not done and not truncated
    assert info["target_weights"] == (0.5, -0.75)
    assert e._session.book.exact_quantities == (Fraction(5), Fraction(-15, 2))
    assert reward == pytest.approx(-0.00125)
    _, _, done, _, info = e.step(np.array([0, 0]))
    assert not done and info["effective_hold_symbols"] == (0, 1)
    assert e._session.book.exact_quantities == (Fraction(5), Fraction(-15, 2))
    total_cost = e._session.book.total_cost
    _, _, _, _, info = e.step(np.array([3, 2]))
    assert info["target_weights"] == (0.0, 0.0)
    assert e._session.book.exact_quantities == (0, 0)
    assert e._session.book.total_cost > total_cost


def test_hard_risk_not_grid_is_final_authority():
    e = env(grid())
    e.reset()
    _, _, _, _, info = e.step(np.array([5, 4]))
    assert info["target_weights"] == (1.5, 0.75)
    assert e._session.book.gross_exposure <= 2.0 + 1e-8
    assert sum(abs(float(q)) * 100 for q in e._session.book.exact_quantities) <= 2000.0


@pytest.mark.parametrize(
    "changes",
    [
        {"target_abs_weights": (1.0, 0.75)},
        {"risk_config": replace(_risk(), max_gross=1.0, max_abs_weight=1.0)},
        {"execution_cost": replace(_cost(), margin_mode="cross")},
        {"execution_cost": replace(_cost(), allow_short=False)},
    ],
)
def test_grid_binding_refuses_incompatible_context(changes):
    with pytest.raises(ValueError):
        env(grid(), **changes)


def test_grid_semantics_bound_even_if_same_action_space():
    a = env(grid())
    b = env(
        ExposureActionGrid(
            ("AAA", "BBB"), ((-1.0, -0.25, 0.0, 0.5, 1.5), (-0.75, 0.0, 0.25, 0.75))
        )
    )
    t = fit_portfolio_observation_transform(a)
    assert a.action_space == b.action_space
    ca = _context_payload(a, t)
    cb = _context_payload(b, t)
    assert ca["exposure_action_grid"] == grid().payload()
    assert content_digest(ca) != content_digest(cb)
    assert "exposure_action_grid" not in _context_payload(env(), t)


def test_same_shape_runtime_grid_mutation_is_rejected():
    e = env(grid())
    e.action_space.nvec[0] = 4
    with pytest.raises(ValueError, match="action space"):
        e.reset()


def test_native_fixed_carry_dynamic_grid_uses_exact_hold_and_terminal_settlement():
    from tests.strategies.rl.test_portfolio_native_fixed_carry import (
        _dataset as data_factory,
    )
    from tests.strategies.rl.test_portfolio_native_fixed_carry import (
        _environment,
    )

    data = data_factory(funding=False)
    cost = _cost()
    base = _environment(data, cost=cost)
    spec = ExposureActionGrid(
        tuple(data.symbols), ((-1.0, 0.0, 0.5, 1.5), (-0.75, 0.0, 0.75))
    )
    e = SharedPortfolioGymEnv(
        data,
        start_index=0,
        stop_index=5,
        bound=base.bound,
        target_abs_weights=spec.max_abs_weights,
        execution_cost=cost,
        risk_config=replace(_risk(), max_gross=2.0, max_abs_weight=1.5),
        native_fixed_linear_carry=True,
        exposure_action_grid=spec,
    )
    e.reset(seed=2)
    _, reward, done, truncated, info = e.step(np.array([3, 1]))
    assert not done and not truncated
    assert info["target_weights"] == (0.5, -0.75)
    assert e._session.book.exact_quantities == (Fraction(5, 2), Fraction(-15, 8))
    rewards = [reward]
    while not done:
        _, reward, done, truncated, info = e.step(np.zeros(2, dtype=np.int64))
        rewards.append(reward)
        if not done:
            assert e._session.book.exact_quantities == (
                Fraction(5, 2),
                Fraction(-15, 8),
            )
    assert info["settlement_complete"] and not truncated
    assert e._session.book.exact_quantities == (0, 0)
    assert sum(rewards) == pytest.approx(-0.0025)


def test_inference_validation_binds_grid_values_before_model_load():
    from trade_rl.artifacts.canonical import to_json_value
    from trade_rl.strategies.rl.portfolio_inference_bundle import (
        _space_descriptor,
        _validate_runtime_environment,
    )

    train = env(grid())
    t = fit_portfolio_observation_transform(train)
    # Validate the forward policy shell without deserializing a checkpoint.
    forward = env(grid(), start_index=2, bound=_bound_clock(start_index=2))
    financial = {
        "initial_capital": train.initial_capital,
        "target_abs_weights": list(train.target_abs_weights),
        "execution_cost": to_json_value(train.execution_cost),
        "risk_config": to_json_value(train.risk_config),
        "market_order_profile": None,
        "exposure_action_grid": grid().payload(),
    }
    context = {
        "financial_context": financial,
        "policy_layout": {
            "observation_space": _space_descriptor(t.observation_space),
            "action_space": _space_descriptor(train.action_space),
        },
    }
    # The training/runtime transform also fences overlapping windows. Grid
    # mismatch must be detected before that later check.
    changed = env(
        ExposureActionGrid(
            ("AAA", "BBB"), ((-1.0, -0.25, 0.0, 0.5, 1.5), (-0.75, 0.0, 0.25, 0.75))
        ),
        start_index=2,
        bound=_bound_clock(start_index=2),
    )
    with pytest.raises(ValueError, match="exposure action grid"):
        _validate_runtime_environment(
            changed, transform=t, training_bound=train.bound, training_context=context
        )
    with pytest.raises(ValueError, match="exposure action grid"):
        _validate_runtime_environment(
            env(), transform=t, training_bound=train.bound, training_context=context
        )
    assert forward._session is None and changed._session is None


def test_dynamic_action_grid_roundtrip_and_training_context_tampering(tmp_path):
    """Real CPU PPO software smoke; CI PPO Runtime installs the optional stack."""
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    import json
    from copy import deepcopy

    from tests.strategies.rl.test_portfolio_inference_bundle import (
        _dataset as data_factory,
    )
    from tests.strategies.rl.test_portfolio_inference_bundle import (
        _environment,
        _load,
        _publish,
    )
    from trade_rl.strategies.rl.portfolio_inference_bundle import (
        _TRAINING_CONTEXT_SCHEMA,
        _dynamic_context_schema,
        _validated_training_context,
    )
    from trade_rl.strategies.rl.portfolio_training import (
        SharedPortfolioPPOConfig,
        fit_shared_portfolio_ppo,
    )

    data = data_factory()
    spec = grid()

    def shell(start, stop, action_grid):
        base = _environment(data, start, stop)
        return SharedPortfolioGymEnv(
            data,
            start_index=start,
            stop_index=stop,
            bound=base.bound,
            target_abs_weights=spec.max_abs_weights,
            execution_cost=_cost(),
            risk_config=replace(_risk(), max_gross=2.0, max_abs_weight=1.5),
            exposure_action_grid=action_grid,
        )

    train = shell(0, 5, spec)
    transform = fit_portfolio_observation_transform(train)
    result = fit_shared_portfolio_ppo(
        train,
        transform=transform,
        output_root=tmp_path / "attempt",
        config=SharedPortfolioPPOConfig(
            total_timesteps=8,
            n_steps=4,
            batch_size=2,
            n_epochs=1,
            reset_seed=29,
            ppo_seed=31,
        ),
    )
    ctx = json.loads((result.output_root / "training_context.json").read_text())
    manifest = json.loads((result.output_root / "manifest.json").read_text())
    assert ctx["schema"] == _dynamic_context_schema(_TRAINING_CONTEXT_SCHEMA)
    for section in ("context", "financial_context", "policy_layout"):
        assert ctx[section]["exposure_action_grid"] == spec.payload()
    assert ctx["policy_layout"]["action_codes"] == [list(range(6)), list(range(5))]
    assert ctx["policy_layout"]["action_space"]["nvec"] == [6, 5]
    for path in (result.output_root / "rollouts").glob(
        "*/policy-samples/manifest.json"
    ):
        assert json.loads(path.read_text())["action_space"]["nvec"] == [6, 5]
    assert (
        len(
            list(
                (result.output_root / "rollouts").glob("*/policy-samples/manifest.json")
            )
        )
        == 2
    )
    _validated_training_context(ctx, manifest)
    for section in ("financial_context", "policy_layout"):
        bad = deepcopy(ctx)
        bad[section]["exposure_action_grid"]["signed_targets"][0][1] = -0.25
        with pytest.raises(ValueError):
            _validated_training_context(bad, manifest)
    bad = deepcopy(ctx)
    bad["schema"] = _TRAINING_CONTEXT_SCHEMA
    with pytest.raises(ValueError):
        _validated_training_context(bad, manifest)
    bad = deepcopy(ctx)
    bad["observed_source_runtime"]["source_modules"].pop()
    with pytest.raises(ValueError):
        _validated_training_context(bad, manifest)
    publication = _publish(result, tmp_path / "bundle")
    forward = shell(5, 7, spec)
    policy = _load(publication, forward)
    forward.reset(seed=33)
    snap = forward._snapshot()
    action = policy.predict(forward._encode_snapshot(snap))
    assert policy.decide_portfolio(snap) == spec.proposal(action, snap)
    changed = ExposureActionGrid(
        spec.symbols, ((-1.0, -0.25, 0.0, 0.5, 1.5), spec.signed_targets[1])
    )
    with pytest.raises(ValueError, match="exposure action grid"):
        _load(publication, shell(5, 7, changed))
    with pytest.raises(ValueError, match="exposure action grid"):
        _load(publication, shell(5, 7, None))


def test_dynamic_training_declaration_without_optional_runtime(monkeypatch):
    """Actual declaration writer/parser, with an explicit source-runtime test fixture."""
    import hashlib
    from copy import deepcopy
    from pathlib import Path

    from trade_rl.strategies.rl import portfolio_inference_bundle as bundle
    from trade_rl.strategies.rl import portfolio_training as training

    e = env(
        grid(),
        bound=replace(
            _bound_clock(), clock=replace(_bound_clock().clock, rollout_steps=4)
        ),
    )
    transform = fit_portfolio_observation_transform(e)
    config = training.SharedPortfolioPPOConfig(
        total_timesteps=8,
        n_steps=4,
        batch_size=2,
        n_epochs=1,
        reset_seed=29,
        ppo_seed=31,
    )

    def fixture(*, dynamic_exposure=False):
        assert dynamic_exposure is True
        modules = []
        for name in bundle._DYNAMIC_SOURCE_MODULES:
            p = Path(*name.split(".")).with_suffix(".py")
            raw = p.read_bytes()
            modules.append(
                {
                    "module": name,
                    "origin": str(p.resolve()),
                    "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            )
        return {
            "scope": bundle._DYNAMIC_SOURCE_SCOPE,
            "runtime": {
                "python_version": "fixture",
                "python_implementation": "fixture",
                "platform_system": "fixture",
                "platform_release": "fixture",
                "platform_machine": "fixture",
                "packages": {
                    name: "fixture"
                    for name in ("numpy", "gymnasium", "stable_baselines3", "torch")
                },
            },
            "source_modules": modules,
        }

    monkeypatch.setattr(training, "capture_portfolio_source_runtime", fixture)
    digest, context = training._validate_inputs(e, transform, config)
    declaration, manifest = training._training_declarations(
        e, transform, config, context_digest=digest, context=context
    )
    bundle._validate_training_manifest(manifest)
    parsed, bound, source = bundle._validated_training_context(declaration, manifest)
    assert parsed == transform and bound == e.bound
    assert source == fixture(dynamic_exposure=True)
    assert e._session is None
    assert declaration["schema"] == bundle._dynamic_context_schema(
        bundle._TRAINING_CONTEXT_SCHEMA
    )
    for section in ("context", "financial_context", "policy_layout"):
        assert declaration[section]["exposure_action_grid"] == grid().payload()
    assert declaration["policy_layout"]["action_codes"] == [
        list(range(6)),
        list(range(5)),
    ]
    for key in ("financial_context", "policy_layout"):
        bad = deepcopy(declaration)
        bad[key]["exposure_action_grid"]["signed_targets"][0][1] = -0.25
        with pytest.raises(ValueError):
            bundle._validated_training_context(bad, manifest)
    bad = deepcopy(declaration)
    bad["schema"] = bundle._TRAINING_CONTEXT_SCHEMA
    with pytest.raises(ValueError):
        bundle._validated_training_context(bad, manifest)
    bad = deepcopy(declaration)
    bad["policy_layout"]["action_codes"][0][-1] = 6
    with pytest.raises(ValueError):
        bundle._validated_training_context(bad, manifest)
    bad = deepcopy(declaration)
    bad["observed_source_runtime"]["source_modules"].pop()
    with pytest.raises(ValueError):
        bundle._validated_training_context(bad, manifest)


def test_public_risk_replacement_refused_during_dynamic_episode():
    e = env(grid())
    e.reset()
    e.risk_config = replace(e.risk_config, max_turnover=0.5)
    with pytest.raises(ValueError, match="context changed"):
        e.step(np.array([0, 0]))
    assert e._session.current_index == 0


def test_dynamic_risk_cannot_exceed_execution_bound():
    with pytest.raises(ValueError, match="risk limits"):
        env(grid(), risk_config=replace(_risk(), max_gross=3.0, max_abs_weight=1.5))
