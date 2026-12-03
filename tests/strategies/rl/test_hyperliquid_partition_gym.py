"""Scoped Gym parity, exact native receipts, and real synthetic PPO smoke."""

from dataclasses import replace
from fractions import Fraction as F

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from tests.simulation.test_hyperliquid_partition_episode import _episode, _opening
from tests.simulation.test_hyperliquid_partition_risk import _config
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid


def _env(opening=None, *, reserve=1, weights=None, grid=None):
    from trade_rl.strategies.rl.hyperliquid_partition_env import (
        HyperliquidPartitionGymEnv,
    )

    if opening is None:
        opening, _, _ = _opening(count=4)
    return HyperliquidPartitionGymEnv(
        opening,
        config=_episode(opening, reserve=reserve, weights=weights).config,
        exposure_grid=grid
        or ExposureActionGrid(("BTC", "ETH"), ((-0.5, 0.0, 0.5), (-0.5, 0.0, 0.5))),
    )


def test_observation_scope_mapping_and_exact_step_parity():
    from trade_rl.strategies.rl.hyperliquid_partition_env import (
        ACCOUNT_FIELDS,
        POSITION_FIELDS,
        SCOPE_FIELDS,
    )

    opening, _, _ = _opening(count=4, changes={2: {"btc": F(600)}})
    env = _env(opening)
    direct = _episode(opening)
    obs, info = env.reset(seed=2)
    assert env.observation_space.contains(obs)
    assert info["environment_digest"] == env.environment_digest
    assert env.flat_action == (2, 2)
    width = len(POSITION_FIELDS)
    btc = dict(zip(POSITION_FIELDS, obs[:width], strict=True))
    eth = dict(zip(POSITION_FIELDS, obs[width : 2 * width], strict=True))
    assert btc["scope_index"] == 1 and eth["scope_index"] == 0
    assert btc["mark_price"] == 1000 and eth["mark_price"] == 100
    assert btc["selected_leverage"] == 5 and btc["current_tier_max_leverage"] > 0
    offset = 2 * width
    cross = dict(
        zip(SCOPE_FIELDS, obs[offset : offset + len(SCOPE_FIELDS)], strict=True)
    )
    iso = dict(
        zip(
            SCOPE_FIELDS,
            obs[offset + len(SCOPE_FIELDS) : offset + 2 * len(SCOPE_FIELDS)],
            strict=True,
        )
    )
    assert cross["isolated"] == 0 and iso["isolated"] == 1
    assert cross["equity_per_capital"] == pytest.approx(0.6) and iso[
        "equity_per_capital"
    ] == pytest.approx(0.4)
    assert cross["available_margin_per_capital"] == pytest.approx(0.6)
    account = dict(zip(ACCOUNT_FIELDS, obs[-len(ACCOUNT_FIELDS) :], strict=True))
    assert (
        account["equity_per_capital"] == 1 and account["unallocated_per_capital"] == 0
    )
    assert account["remaining_actor_events"] == 2
    for codes, targets in (([3, 1], (0.5, -0.5)), ([0, 0], (None, None))):
        step = direct.step(targets)
        direct = step.after
        obs, reward, done, truncated, info = env.step(np.array(codes, dtype=np.int64))
        assert (
            info["step_receipt"] == step.payload()
            and info["step_digest"] == step.digest
        )
        assert env.episode == direct and reward == float(step.reward)
        assert done == step.terminated and not truncated
        assert env.observation_space.contains(obs)
    assert done and info["settlement_complete"]
    assert env.episode.max_drawdown == F(1, 5)


def test_causal_prefix_fresh_reset_and_pool_observation():
    from trade_rl.strategies.rl.hyperliquid_partition_env import ACCOUNT_FIELDS

    opening, _, _ = _opening(count=4, all_isolated=True)
    later, _, _ = _opening(count=4, all_isolated=True, changes={3: {"btc": F(400)}})
    x, y = _env(opening), _env(later)
    a, _ = x.reset(seed=1)
    b, _ = y.reset(seed=1)
    np.testing.assert_array_equal(a, b)
    values = dict(zip(ACCOUNT_FIELDS, a[-len(ACCOUNT_FIELDS) :], strict=True))
    assert values["unallocated_per_capital"] == pytest.approx(0.3)
    assert x.environment_digest != y.environment_digest
    a, r, _, _, i = x.step([3, 1])
    b, s, _, _, j = y.step([3, 1])
    np.testing.assert_array_equal(a, b)
    assert (
        r == s
        and i["step_receipt"]["actor"]["submitted_order_ids"]
        == j["step_receipt"]["actor"]["submitted_order_ids"]
    )
    fresh = x.fresh()
    fresh.reset()
    assert fresh.episode.actor_steps == 0 and x.episode.actor_steps == 1


def test_positive_parent_debt_poison_and_no_retry():
    from trade_rl.strategies.rl.hyperliquid_partition_env import (
        IncompleteHyperliquidPartitionSettlement,
    )

    opening, _, _ = _opening(changes={2: {"btc": F(500)}})
    env = _env(
        opening,
        grid=ExposureActionGrid(("BTC", "ETH"), ((-1.0, 0.0, 1.0), (-0.5, 0.0, 0.5))),
    )
    env.reset()
    env.step([3, 2])
    with pytest.raises(IncompleteHyperliquidPartitionSettlement) as caught:
        env.step([0, 0])
    result = caught.value.result
    assert env.episode.digest == result.after.digest
    assert result.after.session.portfolio.equity_quote == 500
    assert result.after.session.portfolio.realized_debt_quote == 100
    assert not result.objective_endpoint_valid
    with pytest.raises(RuntimeError, match="reset"):
        env.step([0, 0])


def test_invalid_actions_context_and_gym_checker():
    env = _env()
    check_env(env, skip_render_check=True)
    env.reset()
    before = env.episode.digest
    for invalid in ([4, 0], [True, False], [0], [0, 0.1], [-1, 0]):
        with pytest.raises((TypeError, ValueError)):
            env.step(invalid)
        assert env.episode.digest == before
    env.action_space.nvec[0] += 1
    with pytest.raises(ValueError, match="space drift"):
        env.step([0, 0])
    with pytest.raises(ValueError, match="space drift"):
        env.reset()


def test_nonzero_underflow_is_not_a_zero_observation():
    opening, tape, p = _opening(count=4)
    first = tape.events[0]
    events = (
        replace(
            first,
            rows=(
                replace(first.rows[0], executable_quantity=F(1, 10**50)),
                first.rows[1],
            ),
        ),
        *tape.events[1:],
    )
    t = HyperliquidEventTape(events)
    opening = type(opening).open(
        t, p, expected_tape_digest=t.digest, expected_policy_digest=p.digest
    )
    env = _env(opening)
    with pytest.raises(ValueError, match="representable"):
        env.reset()
    with pytest.raises(RuntimeError, match="reset"):
        env.step([0, 0])


def test_real_sb3_partition_ppo_learning_and_checkpoint_smoke(tmp_path):
    pytest.importorskip("torch")
    sb3 = pytest.importorskip("stable_baselines3")
    from trade_rl.simulation.stateful.hyperliquid_partition_episode import (
        verify_partition_episode_step,
    )

    env = _env()
    model = sb3.PPO(
        "MlpPolicy",
        env,
        n_steps=8,
        batch_size=4,
        n_epochs=1,
        seed=11,
        device="cpu",
        verbose=0,
    )
    before = {n: v.detach().clone() for n, v in model.policy.named_parameters()}
    model.learn(total_timesteps=16)
    assert model.num_timesteps == 16
    assert any(
        not v.detach().equal(before[n]) for n, v in model.policy.named_parameters()
    )
    path = tmp_path / "partition-ppo"
    model.save(path)
    restored = sb3.PPO.load(path, device="cpu")
    traces = []
    for actor in (model, restored):
        replay = env.fresh()
        obs, _ = replay.reset()
        total = F(0)
        receipts = []
        while replay.episode.remaining_actor_events:
            before = replay.episode
            action, _ = actor.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = replay.step(action)
            step = verify_partition_episode_step(
                before, info["step_receipt"], expected_digest=info["step_digest"]
            )
            assert (
                step.after == replay.episode
                and float(step.reward) == reward
                and not truncated
            )
            total += step.reward
            receipts.append(step.digest)
            if done:
                assert info["settlement_complete"]
                break
        assert replay.episode.terminated and replay.episode.settlement_complete
        assert total == (replay.episode.session.portfolio.equity_quote - 1000) / 1000
        traces.append((tuple(receipts), replay.episode.digest, total))
    assert traces[0] == traces[1]


def test_committed_unrepresentable_observation_keeps_step_receipt():
    from trade_rl.simulation.stateful.hyperliquid_partition_episode import (
        verify_partition_episode_step,
    )
    from trade_rl.strategies.rl.hyperliquid_partition_env import (
        UnrepresentablePartitionObservation,
    )

    opening, tape, p = _opening(count=4)
    row = tape.events[1]
    t = HyperliquidEventTape(
        (
            tape.events[0],
            replace(
                row,
                rows=(
                    replace(row.rows[0], executable_quantity=F(1, 10**50)),
                    row.rows[1],
                ),
            ),
            *tape.events[2:],
        )
    )
    opening = type(opening).open(
        t, p, expected_tape_digest=t.digest, expected_policy_digest=p.digest
    )
    env = _env(opening)
    env.reset()
    before = env.episode
    with pytest.raises(UnrepresentablePartitionObservation) as caught:
        env.step([2, 2])
    result = caught.value.result
    assert result is not None and result.after == env.episode
    assert (
        result.after.actor_steps == 1 and result.after.session.portfolio.mark_index == 1
    )
    assert (
        verify_partition_episode_step(
            before, result.payload(), expected_digest=result.digest
        )
        == result
    )
    with pytest.raises(RuntimeError, match="reset"):
        env.step([2, 2])


def test_published_partition_episode_and_gym_keep_independent_pins(tmp_path):
    from tests.evaluation.test_hyperliquid_dataset_binding import _inputs
    from trade_rl.data import publish_market_dataset_artifact
    from trade_rl.evaluation.hyperliquid_dataset import (
        build_published_hyperliquid_collateral_session,
    )
    from trade_rl.simulation.product_accounts.isolated import (
        HyperliquidCollateralPolicy,
    )
    from trade_rl.simulation.stateful.hyperliquid_partition_episode import (
        HyperliquidPartitionEpisode,
        HyperliquidPartitionEpisodeConfig,
        verify_partition_episode_step,
    )
    from trade_rl.strategies.rl.hyperliquid_partition_env import (
        HyperliquidPartitionGymEnv,
    )

    dataset, tape, rules = _inputs()
    artifact = publish_market_dataset_artifact(tmp_path / "data", dataset)
    p = HyperliquidCollateralPolicy(
        rules, dataset.dataset_id, F(1000), (5,), (("BTC", F(400)),)
    )
    opening = build_published_hyperliquid_collateral_session(
        dataset_artifact_root=artifact.root,
        expected_dataset_artifact_digest=artifact.artifact_digest,
        tape_payload=tape.payload(),
        expected_tape_digest=tape.digest,
        policy=p,
        expected_policy_digest=p.digest,
    )
    config = HyperliquidPartitionEpisodeConfig(_config(fee=F(1, 1000)), 1)
    env = HyperliquidPartitionGymEnv(
        opening,
        config=config,
        exposure_grid=ExposureActionGrid(("BTC",), ((-0.5, 0.0, 0.5),)),
    )
    assert (
        env.context_payload()["published_dataset_artifact_digest"]
        == artifact.artifact_digest
    )
    env.reset()
    before = env.episode
    _, reward, _, _, info = env.step([3])
    a = verify_partition_episode_step(
        before, info["step_receipt"], expected_digest=info["step_digest"]
    )
    assert float(a.reward) == reward and a.after == env.episode
    pins = dict(
        tape=tape,
        policy=p,
        config=config,
        expected_tape_digest=tape.digest,
        expected_policy_digest=p.digest,
        expected_config_digest=config.digest,
        expected_digest=a.after.digest,
    )
    with pytest.raises(ValueError):
        HyperliquidPartitionEpisode.from_payload(a.after.payload(), **pins)
    restored = HyperliquidPartitionEpisode.from_payload(
        a.after.payload(),
        **pins,
        expected_dataset_artifact_digest=artifact.artifact_digest,
    )
    b = restored.step((None,))
    _, reward, done, truncated, info = env.step([0])
    assert done and not truncated and info["settlement_complete"]
    assert info["terminal_reason"] == "actor_window"
    assert b.digest == info["step_digest"] and float(b.reward) == reward
    assert b.after.session.published_dataset_artifact_digest == artifact.artifact_digest
    assert a.reward + b.reward == (b.after.session.portfolio.equity_quote - 1000) / 1000
