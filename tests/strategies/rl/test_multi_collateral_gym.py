"""Synthetic Gym parity, observation provenance and terminal failures."""

from dataclasses import replace
from fractions import Fraction as F

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from tests.simulation.test_futures_multi_collateral import _observation
from tests.simulation.test_multi_collateral_episode import _episode
from tests.simulation.test_multi_collateral_tape import _affordable_case, _session
from trade_rl.simulation.product_accounts.collateral_tape import (
    MultiCollateralEventTape,
)
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid


def _env(p=None, t=None, *, reserve=1):
    from trade_rl.strategies.rl.multi_collateral_env import MultiCollateralGymEnv

    if p is None:
        p, t = _affordable_case(limit=16)
    ep = _episode(p, t, reserve=reserve)
    return MultiCollateralGymEnv(
        _session(p, t),
        config=ep.config,
        exposure_grid=ExposureActionGrid(("X",), ((-0.6, 0.0, 0.6),)),
    )


def test_gym_native_episode_parity_and_observation_values():
    from trade_rl.strategies.rl.multi_collateral_env import (
        ACCOUNT_FIELDS,
        COLLATERAL_FIELDS,
        POSITION_FIELDS,
    )

    p, t = _affordable_case(limit=16)
    env = _env(p, t)
    direct = _episode(p, t)
    obs, info = env.reset(seed=7)
    assert env.observation_space.contains(obs)
    assert info["environment_digest"] == env.environment_digest
    assert env.flat_action == (2,)
    pos = dict(zip(POSITION_FIELDS, obs[: len(POSITION_FIELDS)], strict=True))
    assert pos["mark_price"] == 100
    assert pos["long_leverage"] == 5
    off = len(POSITION_FIELDS)
    btc = dict(
        zip(COLLATERAL_FIELDS, obs[off : off + len(COLLATERAL_FIELDS)], strict=True)
    )
    assert btc["owned_units"] == 2
    assert btc["initial_margin_ratio"] == 0.5
    assert btc["remaining_capacity_units"] == 2
    a = dict(zip(ACCOUNT_FIELDS, obs[-len(ACCOUNT_FIELDS) :], strict=True))
    assert a["wallet_per_capital"] == pytest.approx(0.2)
    assert a["economic_equity_per_capital"] == 1
    assert a["initial_margin_equity_per_capital"] == pytest.approx(0.66)
    assert a["maintenance_margin_equity_per_capital"] == pytest.approx(0.75)
    assert a["remaining_actor_events"] == 2
    total = F(0)
    for code, targets in ((3, (0.6,)), (0, (None,))):
        step = direct.step(targets)
        direct = step.after
        obs, reward, done, truncated, info = env.step(np.array([code], dtype=np.int64))
        assert env.episode.digest == direct.digest
        assert info["step_receipt"] == step.payload()
        assert info["step_digest"] == step.digest
        assert reward == float(step.reward)
        assert not truncated and done == step.terminated
        assert env.observation_space.contains(obs)
        total += step.reward
    assert done and info["settlement_complete"]
    assert total == F(-94, 500)
    with pytest.raises(RuntimeError):
        env.step([0])


def test_gym_causal_observation_and_independent_reset():
    p, t = _affordable_case(limit=16)
    e = t.events[-1]
    other = MultiCollateralEventTape(
        (
            *t.events[:-1],
            replace(
                e,
                collateral=_observation(p.collateral, e.index, btc=F(1), eur=F(1, 10)),
            ),
        )
    )
    x, y = _env(p, t), _env(p, other)
    first, _ = x.reset(seed=1)
    second, _ = y.reset(seed=1)
    np.testing.assert_array_equal(first, second)
    assert x.environment_digest != y.environment_digest
    o, r, _, _, i = x.step([3])
    oo, rr, _, _, ii = y.step([3])
    np.testing.assert_array_equal(o, oo)
    assert r == rr
    assert (
        i["step_receipt"]["actor"]["submitted_order_ids"]
        == ii["step_receipt"]["actor"]["submitted_order_ids"]
    )
    fresh = x.fresh()
    reset, _ = fresh.reset(seed=99)
    np.testing.assert_array_equal(reset, first)
    assert x.episode.actor_steps == 1 and fresh.episode.actor_steps == 0


def test_gym_incomplete_terminal_poisoned_endpoint():
    from trade_rl.strategies.rl.multi_collateral_env import (
        IncompleteMultiCollateralSettlement,
    )

    p, t = _affordable_case(limit=16, collateral_btc=F(100), collateral_eur=F(1))
    es = list(t.events)
    for i in (2, 3):
        es[i] = replace(
            es[i], rows=(replace(es[i].rows[0], executable_contracts=F(0)),)
        )
    env = _env(p, MultiCollateralEventTape(tuple(es)), reserve=2)
    env.reset()
    with pytest.raises(IncompleteMultiCollateralSettlement) as caught:
        env.step([3])
    result = caught.value.result
    assert result.terminated and not result.objective_endpoint_valid
    assert result.after.session.state.account.positions[0].quantity == 3
    assert env.episode.digest == result.after.digest
    with pytest.raises(RuntimeError, match="reset"):
        env.step([0])


def test_gym_context_space_validation_and_checker():
    env = _env()
    check_env(env, skip_render_check=True)
    env.reset()
    before = env.episode.digest
    for action in ([4], [True], [0, 1], [-1], [0.1]):
        with pytest.raises((TypeError, ValueError)):
            env.step(action)
        assert env.episode.digest == before
    env.action_space.nvec[0] += 1
    with pytest.raises(ValueError, match="space drift"):
        env.step([0])
    with pytest.raises(ValueError, match="space drift"):
        env.reset()


def test_gym_nonzero_float32_underflow_is_not_silently_zeroed():
    p, t = _affordable_case(limit=16)
    first = t.events[0]
    inv = first.collateral
    price = replace(inv.prices[0], executable_units=F(1, 10**50))
    tape = MultiCollateralEventTape(
        (
            replace(first, collateral=replace(inv, prices=(price, inv.prices[1]))),
            *t.events[1:],
        )
    )
    env = _env(p, tape)
    with pytest.raises(ValueError, match="representable"):
        env.reset()
    with pytest.raises(RuntimeError, match="reset"):
        env.step([0])


def test_real_sb3_ppo_learning_and_checkpoint_smoke(tmp_path):
    # Optional runtime in Lean Core; the PPO Runtime lane requires this case
    # to execute without skip. Only deterministic fabricated market inputs.
    pytest.importorskip("torch")
    sb3 = pytest.importorskip("stable_baselines3")
    from trade_rl.simulation.stateful.multi_collateral_episode import (
        verify_multi_collateral_episode_step,
    )

    env = _env()
    model = sb3.PPO(
        "MlpPolicy",
        env,
        n_steps=8,
        batch_size=4,
        n_epochs=1,
        seed=7,
        device="cpu",
        verbose=0,
    )
    before = {n: v.detach().clone() for n, v in model.policy.named_parameters()}
    model.learn(total_timesteps=16)
    assert model.num_timesteps == 16
    assert any(
        not v.detach().equal(before[n]) for n, v in model.policy.named_parameters()
    )
    path = tmp_path / "synthetic-multi-collateral-ppo"
    model.save(path)
    loaded = sb3.PPO.load(path, device="cpu")
    traces = []
    for actor in (model, loaded):
        replay = env.fresh()
        obs, _ = replay.reset()
        receipts = []
        reward = F(0)
        while replay.episode.remaining_actor_events:
            episode = replay.episode
            action, _ = actor.predict(obs, deterministic=True)
            obs, r, done, truncated, info = replay.step(action)
            step = verify_multi_collateral_episode_step(
                episode, info["step_receipt"], expected_digest=info["step_digest"]
            )
            assert step.after == replay.episode and float(step.reward) == r
            assert not truncated
            receipts.append(info["step_digest"])
            reward += step.reward
            if done:
                assert info["settlement_complete"]
                break
        assert replay.episode.terminated and replay.episode.settlement_complete
        assert reward == (replay.episode.session.state.account.equity_quote - 500) / 500
        traces.append((tuple(receipts), replay.episode.digest, reward))
    assert traces[0] == traces[1]


def test_published_dataset_gym_and_episode_checkpoint_replay(tmp_path):
    from tests.evaluation.test_multi_collateral_dataset import _open, _publish
    from tests.simulation.test_multi_collateral_tape import _weight_config
    from trade_rl.simulation.stateful.multi_collateral_episode import (
        MultiCollateralEpisode,
        MultiCollateralEpisodeConfig,
    )
    from trade_rl.strategies.rl.multi_collateral_env import MultiCollateralGymEnv

    artifact, p, t = _publish(tmp_path / "data", affordable_ioc=True)
    opening = _open(artifact, p, t)
    config = MultiCollateralEpisodeConfig(_weight_config(), 1)
    grid = ExposureActionGrid(("X",), ((-0.6, 0.0, 0.6),))
    env = MultiCollateralGymEnv(opening, config=config, exposure_grid=grid)
    assert (
        env.context_payload()["published_dataset_artifact_digest"]
        == artifact.artifact_digest
    )
    env.reset()
    env.step([3])
    e = env.episode
    kwargs = dict(
        tape=t,
        policy=p,
        config=config,
        expected_tape_digest=t.digest,
        expected_policy_digest=p.digest,
        expected_config_digest=config.digest,
        expected_digest=e.digest,
    )
    with pytest.raises(ValueError):
        MultiCollateralEpisode.from_payload(e.payload(), **kwargs)
    restored = MultiCollateralEpisode.from_payload(
        e.payload(), **kwargs, expected_dataset_artifact_digest=artifact.artifact_digest
    )
    assert restored == e
    _, r, done, truncated, info = env.step([0])
    result = restored.step((None,))
    assert done and not truncated
    assert r == float(result.reward)
    assert result.digest == info["step_digest"]
    assert (
        result.after.session.published_dataset_artifact_digest
        == artifact.artifact_digest
    )


def test_gym_action_grid_preserves_directional_leverage_limits():
    from tests.simulation.test_multi_collateral_tape import _weight_config
    from trade_rl.strategies.rl.multi_collateral_env import MultiCollateralGymEnv

    p, t = _affordable_case(limit=16)
    p = replace(p, contracts=(replace(p.contracts[0], short_leverage=F(1)),))
    t = MultiCollateralEventTape(
        tuple(replace(e, policy_digest=p.digest) for e in t.events)
    )
    opening = _session(p, t)
    config = _episode(p, t, config=_weight_config(cap=2.0)).config
    env = MultiCollateralGymEnv(
        opening,
        config=config,
        exposure_grid=ExposureActionGrid(("X",), ((-1.0, 0.0, 2.0),)),
    )
    env.reset()
    for row in ((-1.5, 0.0, 2.0), (-1.0, 0.0, 2.5)):
        with pytest.raises(ValueError, match="grid"):
            MultiCollateralGymEnv(
                opening, config=config, exposure_grid=ExposureActionGrid(("X",), (row,))
            )


def test_committed_nonrepresentable_observation_retains_native_step():
    from trade_rl.simulation.stateful.multi_collateral_episode import (
        verify_multi_collateral_episode_step,
    )

    p, t = _affordable_case(limit=16)
    row = t.events[1]
    prices = (
        replace(row.collateral.prices[0], executable_units=F(1, 10**50)),
        row.collateral.prices[1],
    )
    tape = MultiCollateralEventTape(
        (
            t.events[0],
            replace(row, collateral=replace(row.collateral, prices=prices)),
            *t.events[2:],
        )
    )
    env = _env(p, tape)
    env.reset()
    before = env.episode
    from trade_rl.strategies.rl.multi_collateral_env import (
        UnrepresentableMultiCollateralObservation,
    )

    with pytest.raises(
        UnrepresentableMultiCollateralObservation, match="representable"
    ) as caught:
        env.step([0])
    result = caught.value.result
    assert result is not None
    assert result.after == env.episode
    assert result.after.actor_steps == 1
    assert (
        verify_multi_collateral_episode_step(
            before, result.payload(), expected_digest=result.digest
        )
        == result
    )
    with pytest.raises(RuntimeError, match="reset"):
        env.step([0])
