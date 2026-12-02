"""Observe real SB3 rollout samples and optimizer updates without replacing PPO.

Only a fresh, single-env CPU MultiDiscrete model is supported. The trace joins
the native actor journal, actual buffer contents, sampled minibatch indices,
evaluate_actions outputs and optimizer hooks. State/gradient hashes are
observed software evidence, not an independent reproduction of gradients.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

import numpy as np

from trade_rl._validation import require_sha256
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import record
from trade_rl.strategies.rl.portfolio_training import SharedPortfolioPPOConfig

MAX_LINEAGE_BYTES = 64 * 1024 * 1024
MAX_BATCHES = 100_000
MAX_BATCH_SAMPLE_USES = 1_000_000
_SCHEMA = "hyperliquid_ppo_rollout_lineage_v1"


def validate_lineage_budget(config: SharedPortfolioPPOConfig) -> None:
    if (
        config.total_timesteps * config.n_epochs > MAX_BATCH_SAMPLE_USES
        or config.total_timesteps // config.batch_size * config.n_epochs > MAX_BATCHES
    ):
        raise ValueError("product PPO optimizer lineage work exceeds bound")


def _array(value: Any) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        value = value.detach().cpu().numpy()
    if value.dtype.kind not in "biuf" or not np.isfinite(value).all():
        raise ValueError("optimizer lineage requires finite real tensor values")
    return value


def _tensor_payload(value: Any) -> dict[str, object]:
    a = _array(value)
    normalized = np.ascontiguousarray(a.astype(a.dtype.newbyteorder("<"), copy=False))
    return {
        "dtype": a.dtype.name,
        "shape": list(a.shape),
        "sha256": sha256(normalized.tobytes()).hexdigest(),
    }


def _state_payload(value: Any) -> object:
    if type(value) in (str, int, float, bool) or value is None:
        return value
    if isinstance(value, dict):
        if any(type(k) not in (str, int) for k in value):
            raise ValueError("optimizer lineage state contains unsupported key")
        keys = [str(k) for k in value]
        if len(set(keys)) != len(keys):
            raise ValueError("optimizer lineage state contains ambiguous keys")
        return {str(k): _state_payload(v) for k, v in value.items()}
    if type(value) in (tuple, list):
        return [_state_payload(v) for v in value]
    return _tensor_payload(value)


def training_state(model: Any) -> dict[str, str]:
    """Hash the exact policy and optimizer states, including Adam moments."""
    return {
        "policy": content_digest(_state_payload(model.policy.state_dict())),
        "optimizer": content_digest(
            _state_payload(model.policy.optimizer.state_dict())
        ),
    }


def _gradient_digest(model: Any) -> str:
    gradients = {name: param.grad for name, param in model.policy.named_parameters()}
    if not any(v is not None for v in gradients.values()):
        raise ValueError("optimizer lineage update has no gradients")
    return content_digest(_state_payload(gradients))


def observation_digest(value: Any) -> str:
    a = _array(value)
    if a.dtype != np.dtype("float32") or a.ndim != 1:
        raise ValueError("optimizer lineage observation must be one float32 vector")
    return sha256(a.astype("<f4", copy=False).tobytes()).hexdigest()


def _f32(value: object, field: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise ValueError(f"optimizer lineage {field} must be a finite native float")
    with np.errstate(over="ignore", invalid="ignore"):
        if float(np.float32(value)) != value:
            raise ValueError(f"optimizer lineage {field} is not exact float32")
    return value


def _scalars(value: Any, count: int) -> list[float]:
    a = _array(value)
    if (
        a.dtype != np.dtype("float32")
        or a.size != count
        or a.shape not in ((count,), (count, 1))
    ):
        raise ValueError("optimizer lineage scalar tensor shape or dtype differs")
    return [float(v) for v in a.reshape(-1)]


def _actions(value: Any, count: int) -> list[list[int]]:
    a = _array(value)
    if a.ndim != 2 or a.shape[0] != count or a.dtype.kind not in "iuf":
        raise ValueError("optimizer lineage action tensor differs")
    rows = [[int(v) for v in row] for row in a.tolist()]
    if not np.array_equal(a, rows):
        raise ValueError("optimizer lineage action is not integral")
    return rows


@dataclass(frozen=True, slots=True)
class ActorFact:
    actor_index: int
    actor_step_sha256: str
    observation_sha256: str
    after_observation_sha256: str
    action: tuple[int, ...]
    reward: float
    episode_start: bool
    terminated: bool

    @classmethod
    def from_row(cls, index: int, row: dict[str, Any]) -> ActorFact:
        return cls(
            index,
            content_digest(row),
            row["before_observation_sha256"],
            row["after_observation_sha256"],
            tuple(row["action"]),
            _f32(float(np.float32(row["reward"])), "reward"),
            row["step"] == 0,
            row["terminated"],
        )

    def payload(self) -> dict[str, object]:
        return {
            "actor_index": self.actor_index,
            "actor_step_sha256": self.actor_step_sha256,
            "observation_sha256": self.observation_sha256,
            "after_observation_sha256": self.after_observation_sha256,
            "action": list(self.action),
            "reward": self.reward,
            "episode_start": self.episode_start,
            "terminated": self.terminated,
        }


_SAMPLE_FIELDS = (
    "observation_sha256",
    "action",
    "old_value",
    "old_log_prob",
    "advantage",
    "return",
)


def _batch_digest(samples: list[dict[str, Any]]) -> str:
    return content_digest([{k: row[k] for k in _SAMPLE_FIELDS} for row in samples])


def _actual_batch(samples: Any, count: int) -> list[dict[str, Any]]:
    obs = _array(samples.observations)
    if obs.ndim != 2 or obs.shape[0] != count:
        raise ValueError("optimizer lineage batch observation shape differs")
    actions = _actions(samples.actions, count)
    columns = [
        _scalars(getattr(samples, field), count)
        for field in ("old_values", "old_log_prob", "advantages", "returns")
    ]
    return [
        {
            "observation_sha256": observation_digest(obs[i]),
            "action": actions[i],
            **{
                name: values[i]
                for name, values in zip(_SAMPLE_FIELDS[2:], columns, strict=True)
            },
        }
        for i in range(count)
    ]


def _state(value: object) -> dict[str, str]:
    p = record(value, {"policy", "optimizer"}, field="optimizer lineage state")
    for name in ("policy", "optimizer"):
        if type(p[name]) is not str:
            raise ValueError("optimizer lineage state digest must be native")
        require_sha256(p[name], field="optimizer lineage state")
    return {"policy": p["policy"], "optimizer": p["optimizer"]}


def _verify_gae(
    samples: list[dict[str, Any]],
    bootstrap_value: float,
    done: bool,
    config: SharedPortfolioPPOConfig,
) -> None:
    """Recompute SB3 2.3.2's single-env float32 GAE and lambda returns."""
    # Preserve the dtype/rounding of the native buffer, including its float64
    # terminal mask expression. This is not a replacement training algorithm.
    values = np.asarray([s["old_value"] for s in samples], dtype=np.float32)[:, None]
    rewards = np.asarray([s["reward"] for s in samples], dtype=np.float32)[:, None]
    starts = np.asarray([s["episode_start"] for s in samples], dtype=np.float32)[
        :, None
    ]
    advantages = np.empty_like(values)
    last = 0
    for i in reversed(range(len(samples))):
        if i == len(samples) - 1:
            active = 1.0 - np.asarray([done], dtype=np.bool_)
            next_value = np.asarray([bootstrap_value], dtype=np.float32)
        else:
            active = 1.0 - starts[i + 1]
            next_value = values[i + 1]
        delta = rewards[i] + next_value * active - values[i]
        last = delta + config.gae_lambda * active * last
        advantages[i] = last
    returns = advantages + values
    if (
        not np.isfinite(advantages).all()
        or not np.isfinite(returns).all()
        or any(
            s["advantage"] != float(advantages[i, 0])
            or s["return"] != float(returns[i, 0])
            for i, s in enumerate(samples)
        )
    ):
        raise ValueError("optimizer lineage advantage/return does not match GAE")


def _verify_rollout(
    value: object,
    facts: list[ActorFact],
    config: SharedPortfolioPPOConfig,
    *,
    rollout: int,
    prior_state: dict[str, str] | None,
    initial_observation_digest: str,
) -> tuple[dict[str, str], int]:
    row = record(
        value,
        {
            "schema",
            "rollout",
            "start_actor_index",
            "before",
            "after",
            "samples",
            "batches",
            "bootstrap_value",
            "bootstrap_observation_sha256",
            "bootstrap_done",
            "epochs",
        },
        field="optimizer lineage rollout",
    )
    start = rollout * config.n_steps
    if (
        row["schema"] != _SCHEMA
        or type(row["rollout"]) is not int
        or row["rollout"] != rollout
        or type(row["start_actor_index"]) is not int
        or row["start_actor_index"] != start
        or len(facts) != config.n_steps
        or type(row["samples"]) is not list
        or len(row["samples"]) != config.n_steps
        or type(row["epochs"]) is not int
        or not 1 <= row["epochs"] <= config.n_epochs
        or row["bootstrap_done"] is not facts[-1].terminated
    ):
        raise ValueError("optimizer lineage rollout identity or sample count differs")
    expected_bootstrap_observation = (
        initial_observation_digest
        if facts[-1].terminated
        else facts[-1].after_observation_sha256
    )
    if row["bootstrap_observation_sha256"] != expected_bootstrap_observation:
        raise ValueError("optimizer lineage bootstrap observation differs from replay")
    state = _state(row["before"])
    if prior_state is not None and state != prior_state:
        raise ValueError("optimizer lineage rollout state chain differs")
    samples: list[dict[str, Any]] = []
    for fact, raw in zip(facts, row["samples"], strict=True):
        expected = fact.payload()
        sample = record(
            raw,
            set(expected) | {"old_value", "old_log_prob", "advantage", "return"},
            field="optimizer lineage actor sample",
        )
        if canonical_json_bytes(
            {k: sample[k] for k in expected}
        ) != canonical_json_bytes(expected):
            raise ValueError(
                "optimizer lineage actor sample differs from native journal"
            )
        for field in ("old_value", "old_log_prob", "advantage", "return"):
            _f32(sample[field], field)
        samples.append(sample)
    _verify_gae(
        samples,
        _f32(row["bootstrap_value"], "bootstrap value"),
        row["bootstrap_done"],
        config,
    )
    batches = row["batches"]
    per_epoch = config.n_steps // config.batch_size
    if type(batches) is not list or not 1 <= len(batches) <= row["epochs"] * per_epoch:
        raise ValueError("optimizer lineage batch count differs")
    seen: set[int] = set()
    updates = 0
    stopped = False
    for i, raw in enumerate(batches):
        b = record(
            raw,
            {
                "epoch",
                "indices",
                "batch_digest",
                "evaluated_values",
                "evaluated_log_probs",
                "evaluated_entropy",
                "approx_kl",
                "update",
            },
            field="optimizer lineage minibatch",
        )
        epoch = i // per_epoch
        if i % per_epoch == 0:
            seen.clear()
        indices = b["indices"]
        if (
            type(b["epoch"]) is not int
            or b["epoch"] != epoch
            or type(indices) is not list
            or len(indices) != config.batch_size
            or any(type(j) is not int or not 0 <= j < config.n_steps for j in indices)
            or len(set(indices)) != len(indices)
            or seen.intersection(indices)
        ):
            raise ValueError("optimizer lineage batch indices/epoch differ")
        seen.update(indices)
        if b["batch_digest"] != _batch_digest([samples[j] for j in indices]):
            raise ValueError("optimizer lineage batch digest differs from samples")
        for key in ("evaluated_values", "evaluated_log_probs", "evaluated_entropy"):
            if type(b[key]) is not list or len(b[key]) != config.batch_size:
                raise ValueError("optimizer lineage evaluated batch shape differs")
            for item in b[key]:
                _f32(item, key)
        kl = _f32(b["approx_kl"], "approximate KL")
        # NumPy's exp/reduction and Torch's CPU kernels may round differently.
        # Independently check the logged evaluation within float32 tolerance.
        log_ratio = np.asarray(b["evaluated_log_probs"], dtype=np.float32) - np.asarray(
            [samples[j]["old_log_prob"] for j in indices], dtype=np.float32
        )
        with np.errstate(over="ignore", invalid="ignore"):
            estimated = float(((np.exp(log_ratio) - 1) - log_ratio).mean())
        if not math.isfinite(estimated) or not math.isclose(
            kl, estimated, rel_tol=2e-6, abs_tol=2e-7
        ):
            raise ValueError("optimizer lineage evaluated KL differs")
        stopped = config.target_kl is not None and kl > 1.5 * config.target_kl
        if stopped:
            if b["update"] is not None or i != len(batches) - 1:
                raise ValueError(
                    "optimizer lineage early-stop batch unexpectedly updated"
                )
        else:
            update = record(
                b["update"],
                {"before", "after", "gradient_sha256"},
                field="optimizer lineage update",
            )
            if _state(update["before"]) != state:
                raise ValueError("optimizer lineage optimizer state chain differs")
            if type(update["gradient_sha256"]) is not str:
                raise ValueError("optimizer lineage gradient digest must be native")
            require_sha256(
                update["gradient_sha256"], field="optimizer lineage gradient"
            )
            after = _state(update["after"])
            if after["optimizer"] == state["optimizer"]:
                raise ValueError("optimizer lineage optimizer state did not advance")
            state = after
            updates += 1
    if (
        row["epochs"] != (len(batches) - 1) // per_epoch + 1
        or (
            not stopped
            and (
                len(batches) != config.n_epochs * per_epoch
                or row["epochs"] != config.n_epochs
            )
        )
        or state != _state(row["after"])
    ):
        raise ValueError(
            "optimizer lineage incomplete epoch coverage or final state chain"
        )
    return state, updates


def verify_optimizer_lineage(
    raw: bytes,
    facts: list[ActorFact],
    config: SharedPortfolioPPOConfig,
    *,
    expected_optimizer_steps: int,
    expected_final_state: object,
) -> None:
    """Check the bounded trace against independently replayed actor facts."""
    validate_lineage_budget(config)
    n_rollouts = config.total_timesteps // config.n_steps
    if (
        len(raw) > MAX_LINEAGE_BYTES
        or not raw.endswith(b"\n")
        or raw.count(b"\n") != n_rollouts
        or len(facts) != config.total_timesteps
    ):
        raise ValueError("optimizer lineage rollout roster differs")
    state = None
    updates = 0
    for i, line in enumerate(raw[:-1].split(b"\n")):
        try:
            row = strict_json_loads(line.decode("utf-8"))
            if canonical_json_bytes(row) != line:
                raise ValueError("optimizer lineage row is not canonical")
        except (ValueError, TypeError, RecursionError, UnicodeError) as error:
            raise ValueError("invalid optimizer lineage row") from error
        start = i * config.n_steps
        state, count = _verify_rollout(
            row,
            facts[start : start + config.n_steps],
            config,
            rollout=i,
            prior_state=state,
            initial_observation_digest=facts[0].observation_sha256,
        )
        updates += count
    if (
        type(expected_optimizer_steps) is not int
        or updates != expected_optimizer_steps
        or updates < 1
        or state != _state(expected_final_state)
    ):
        raise ValueError(
            "optimizer lineage completion count or final training state differs"
        )
