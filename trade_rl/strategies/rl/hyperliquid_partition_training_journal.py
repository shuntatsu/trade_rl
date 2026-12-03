"""HyperliquidPartition PPO actor journal; replay joins the exact financial steps to SB3 facts."""

from __future__ import annotations

from typing import Any, BinaryIO

import gymnasium as gym
import numpy as np

from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.strategies.rl.hyperliquid_optimizer_lineage import (
    ActorFact,
    observation_digest,
)
from trade_rl.strategies.rl.hyperliquid_partition_env import HyperliquidPartitionGymEnv
from trade_rl.strategies.rl.portfolio_training import SharedPortfolioPPOConfig

MAX_STEPS = 100_000
MAX_JOURNAL_BYTES = 64 * 1024 * 1024
MAX_ROW_BYTES = 4 * 1024 * 1024


def _row(
    episode: int,
    step: int,
    codes: tuple[int, ...],
    before: np.ndarray,
    after: np.ndarray,
    reward: float,
    terminated: bool,
    truncated: bool,
    info: dict[str, object],
) -> dict[str, Any]:
    return {
        "schema": "hyperliquid_local_partition_ppo_actor_step_v1",
        "episode": episode,
        "step": step,
        "action": list(codes),
        "before_observation_sha256": observation_digest(before),
        "after_observation_sha256": observation_digest(after),
        "reward": reward,
        "terminated": terminated,
        "truncated": truncated,
        "step_digest": info["step_digest"],
        "step_receipt": info["step_receipt"],
    }


class HyperliquidPartitionJournalEnv(gym.Wrapper):
    """One private, fresh native environment; no synthetic actor or reward."""

    def __init__(self, env: HyperliquidPartitionGymEnv, stream: BinaryIO, *, seed: int):
        super().__init__(env)
        self._native = env
        self._stream = stream
        self._seed = seed
        self._observation: np.ndarray | None = None
        self._closed = True
        self._failed = False
        self._episode = -1
        self._step = 0
        self.actor_steps = 0
        self.completed_episodes = 0
        self._bytes = 0
        self.latest_fact: ActorFact | None = None

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[np.ndarray, dict[str, object]]:
        if self._failed or not self._closed:
            raise RuntimeError(
                "hyperliquid_partition training reset would discard an active episode"
            )
        obs, info = self._native.reset(seed=self._seed, options=options)
        self._observation = obs.copy()
        self._episode += 1
        self._step = 0
        self._closed = False
        return obs, info

    def current_observation_digest(self) -> str:
        if self._observation is None:
            raise RuntimeError("hyperliquid_partition journal requires reset")
        return observation_digest(self._observation)

    def step(
        self, action: object
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        if self._failed or self._closed or self._observation is None:
            raise RuntimeError("hyperliquid_partition journal requires reset")
        codes = self._native.decode_action(action)
        # A native commit followed by a journal failure cannot be retried.
        self._failed = True
        obs, reward, terminated, truncated, info = self._native.step(codes)
        if truncated:
            raise RuntimeError("unexpected hyperliquid_partition training truncation")
        row = _row(
            self._episode,
            self._step,
            codes,
            self._observation,
            obs,
            reward,
            terminated,
            truncated,
            info,
        )
        encoded = canonical_json_bytes(row) + b"\n"
        if (
            len(encoded) > MAX_ROW_BYTES
            or self._bytes + len(encoded) > MAX_JOURNAL_BYTES
            or self.actor_steps >= MAX_STEPS
        ):
            raise ValueError("hyperliquid_partition PPO journal exceeds bound")
        if self._stream.write(encoded) != len(encoded):
            raise OSError("hyperliquid_partition PPO journal short write")
        self.latest_fact = ActorFact.from_row(self.actor_steps, row)
        self._bytes += len(encoded)
        self.actor_steps += 1
        self._step += 1
        self._observation = obs.copy()
        self._closed = terminated
        self.completed_episodes += int(terminated)
        self._failed = False
        return obs, reward, terminated, truncated, info


def verify_hyperliquid_partition_journal(
    raw: bytes,
    env: HyperliquidPartitionGymEnv,
    config: SharedPortfolioPPOConfig,
    *,
    expected_completed: int,
) -> list[ActorFact]:
    if (
        len(raw) > MAX_JOURNAL_BYTES
        or not raw.endswith(b"\n")
        or raw.count(b"\n") != config.total_timesteps
    ):
        raise ValueError("hyperliquid_partition PPO journal step roster differs")
    native = env.fresh()
    obs, _ = native.reset(seed=config.reset_seed)
    episode = step = completed = 0
    facts = []
    for index, line in enumerate(raw[:-1].split(b"\n")):
        if len(line) > MAX_ROW_BYTES:
            raise ValueError("hyperliquid_partition PPO journal row exceeds bound")
        try:
            data = strict_json_loads(line.decode("utf-8"))
            if type(data) is not dict or canonical_json_bytes(data) != line:
                raise ValueError("noncanonical hyperliquid_partition journal row")
        except (ValueError, TypeError, RecursionError, UnicodeError) as error:
            raise ValueError("invalid hyperliquid_partition PPO journal row") from error
        action = data.get("action")
        if type(action) is not list or any(type(v) is not int for v in action):
            raise ValueError("invalid hyperliquid_partition PPO journal action")
        codes = native.decode_action(action)
        after, reward, terminated, truncated, info = native.step(codes)
        actual = _row(
            episode, step, codes, obs, after, reward, terminated, truncated, info
        )
        if canonical_json_bytes(actual) != line:
            raise ValueError("hyperliquid_partition PPO journal replay differs")
        facts.append(ActorFact.from_row(index, actual))
        obs = after
        step += 1
        if terminated:
            completed += 1
            episode += 1
            step = 0
            if index + 1 < config.total_timesteps:
                obs, _ = native.reset(seed=config.reset_seed)
    if (
        type(expected_completed) is not int
        or completed < 1
        or completed != expected_completed
    ):
        raise ValueError(
            "hyperliquid_partition PPO journal settled episode count differs"
        )
    return facts
