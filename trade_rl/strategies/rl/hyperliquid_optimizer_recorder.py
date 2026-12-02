"""Runtime-only observation of SB3 collection and actual optimizer updates."""

from __future__ import annotations

from typing import Any, BinaryIO, Callable

import numpy as np

from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.strategies.rl.hyperliquid_optimizer_lineage import (
    _SCHEMA,
    MAX_LINEAGE_BYTES,
    ActorFact,
    _actions,
    _actual_batch,
    _array,
    _batch_digest,
    _gradient_digest,
    _scalars,
    _tensor_payload,
    observation_digest,
    training_state,
    validate_lineage_budget,
)
from trade_rl.strategies.rl.portfolio_training import SharedPortfolioPPOConfig


class OptimizerLineageRecorder:
    """Attach only to the freshly constructed private training model.

    SB3 still owns collection, GAE, minibatch shuffling and loss/backward.
    Instance hooks are removed even if the fit fails and are never serialized.
    """

    def __init__(
        self,
        model: Any,
        stream: BinaryIO,
        config: SharedPortfolioPPOConfig,
        latest_actor: Callable[[], ActorFact | None],
        current_observation: Callable[[], str],
    ) -> None:
        validate_lineage_budget(config)
        self.model = model
        self.buffer = model.rollout_buffer
        self.stream = stream
        self.config = config
        self.latest_actor = latest_actor
        self.current_observation = current_observation
        self.pending_bootstrap: tuple[str, float] | None = None
        self.originals: list[tuple[Any, str, Any]] = []
        self.handles: list[Any] = []
        self.row: dict[str, Any] | None = None
        self.pending_actor: dict[str, Any] | None = None
        self.pending_batch: dict[str, Any] | None = None
        self.pending_data: Any = None
        self.pending_update: dict[str, Any] | None = None
        self.state: dict[str, str] | None = None
        self.rollouts = 0
        self.actor_count = 0
        self.optimizer_steps = 0
        self.bytes_written = 0
        self.epoch = -1
        self.start_epochs = 0
        self._finished = False

    def _patch(self, owner: Any, name: str, wrapper: Callable[..., Any]) -> None:
        if name in vars(owner):
            raise ValueError(f"optimizer lineage unexpected instance override: {name}")
        original = getattr(owner, name)
        self.originals.append((owner, name, original))
        setattr(owner, name, lambda *a, **kw: wrapper(original, *a, **kw))

    def __enter__(self) -> OptimizerLineageRecorder:
        if (
            self.buffer.n_envs != 1
            or self.buffer.buffer_size != self.config.n_steps
            or self.buffer.gamma != 1.0
            or self.buffer.gae_lambda != self.config.gae_lambda
        ):
            raise ValueError(
                "optimizer lineage requires the declared single-env rollout buffer"
            )
        try:
            self._patch(self.buffer, "reset", self._reset)
            self._patch(self.buffer, "add", self._add)
            self._patch(self.buffer, "compute_returns_and_advantage", self._compute)
            self._patch(self.buffer, "get", self._get)
            self._patch(self.buffer, "_get_samples", self._get_samples)
            self._patch(self.model.policy, "evaluate_actions", self._evaluate)
            self._patch(self.model.policy, "predict_values", self._predict_values)
            self.handles.append(self.model.policy.register_forward_hook(self._forward))
            optimizer = self.model.policy.optimizer
            self.handles.append(optimizer.register_step_pre_hook(self._before_update))
            self.handles.append(optimizer.register_step_post_hook(self._after_update))
        except BaseException:
            self._close()
            raise
        return self

    def _close(self) -> None:
        for handle in reversed(self.handles):
            handle.remove()
        self.handles.clear()
        for owner, name, _ in reversed(self.originals):
            delattr(owner, name)
        self.originals.clear()

    def __exit__(self, *args: object) -> None:
        self._close()

    def _active(self) -> dict[str, Any]:
        if self.row is None or self._finished:
            raise RuntimeError("optimizer lineage has no active rollout")
        return self.row

    def _reset(self, original: Any) -> None:
        if self.row is not None:
            self._finish_rollout()
        original()
        self.state = training_state(self.model)
        self.row = {
            "schema": _SCHEMA,
            "rollout": self.rollouts,
            "start_actor_index": self.actor_count,
            "before": self.state,
            "samples": [],
            "batches": [],
        }
        self.epoch = -1
        self.start_epochs = int(self.model._n_updates)

    def _forward(self, module: Any, inputs: tuple[Any, ...], output: Any) -> None:
        row = self._active()
        if (
            module is not self.model.policy
            or self.pending_actor is not None
            or self.epoch != -1
            or "bootstrap_value" in row
            or len(inputs) != 1
            or type(output) is not tuple
            or len(output) != 3
        ):
            raise ValueError("optimizer lineage unexpected policy forward")
        obs = _array(inputs[0])
        if obs.ndim != 2 or obs.shape[0] != 1:
            raise ValueError("optimizer lineage actor observation shape differs")
        action, value, log_prob = output
        if _array(action).dtype.kind not in "iu":
            raise ValueError("optimizer lineage sampled action must be integer")
        self.pending_actor = {
            "observation_sha256": observation_digest(obs[0]),
            "action": _actions(action, 1)[0],
            "old_value": _scalars(value, 1)[0],
            "old_log_prob": _scalars(log_prob, 1)[0],
        }

    def _add(
        self,
        original: Any,
        obs: Any,
        action: Any,
        reward: Any,
        episode_start: Any,
        value: Any,
        log_prob: Any,
    ) -> None:
        row = self._active()
        actor = self.latest_actor()
        i = self.buffer.pos
        if (
            actor is None
            or actor.actor_index != self.actor_count
            or self.pending_actor is None
            or i != len(row["samples"])
            or "bootstrap_value" in row
        ):
            raise ValueError("optimizer lineage actor/rollout index differs")
        original(obs, action, reward, episode_start, value, log_prob)
        sample = {
            "observation_sha256": observation_digest(self.buffer.observations[i, 0]),
            "action": _actions(self.buffer.actions[i], 1)[0],
            "old_value": _scalars(self.buffer.values[i], 1)[0],
            "old_log_prob": _scalars(self.buffer.log_probs[i], 1)[0],
        }
        if (
            sample != self.pending_actor
            or sample["observation_sha256"] != actor.observation_sha256
            or sample["action"] != list(actor.action)
            or _scalars(self.buffer.rewards[i], 1)[0] != actor.reward
            or _scalars(self.buffer.episode_starts[i], 1)[0]
            != float(actor.episode_start)
        ):
            raise ValueError("optimizer lineage actual actor and buffer sample differ")
        row["samples"].append({**actor.payload(), **sample})
        self.pending_actor = None
        self.actor_count += 1

    def _predict_values(self, original: Any, observations: Any) -> Any:
        row = self._active()
        obs = _array(observations)
        if (
            self.pending_bootstrap is not None
            or not self.buffer.full
            or self.epoch != -1
            or "bootstrap_value" in row
            or obs.ndim != 2
            or obs.shape[0] != 1
        ):
            raise ValueError("optimizer lineage unexpected bootstrap prediction")
        digest = observation_digest(obs[0])
        if digest != self.current_observation():
            raise ValueError(
                "optimizer lineage bootstrap observation differs from current native observation"
            )
        result = original(observations)
        self.pending_bootstrap = (digest, _scalars(result, 1)[0])
        return result

    def _compute(self, original: Any, last_values: Any, dones: np.ndarray) -> None:
        row = self._active()
        if (
            self.pending_actor is not None
            or not self.buffer.full
            or len(row["samples"]) != self.config.n_steps
            or "bootstrap_value" in row
        ):
            raise ValueError("optimizer lineage incomplete rollout")
        if (
            dones.shape != (1,)
            or dones.dtype != np.dtype("bool")
            or bool(dones[0]) != row["samples"][-1]["terminated"]
        ):
            raise ValueError("optimizer lineage terminal bootstrap flag differs")
        if (
            self.pending_bootstrap is None
            or self.pending_bootstrap[1] != _scalars(last_values, 1)[0]
        ):
            raise ValueError(
                "optimizer lineage bootstrap value differs from actual policy prediction"
            )
        row["bootstrap_observation_sha256"], row["bootstrap_value"] = (
            self.pending_bootstrap
        )
        self.pending_bootstrap = None
        row["bootstrap_done"] = bool(dones[0])
        original(last_values, dones)
        for i, sample in enumerate(row["samples"]):
            sample["advantage"] = _scalars(self.buffer.advantages[i], 1)[0]
            sample["return"] = _scalars(self.buffer.returns[i], 1)[0]
        if training_state(self.model) != self.state:
            raise ValueError(
                "optimizer lineage training state changed during collection"
            )

    def _require_consumed(self) -> None:
        if self.pending_batch is not None and self.pending_batch.get("update") is None:
            raise ValueError("optimizer lineage skipped a batch before another sample")

    def _get(self, original: Any, batch_size: int | None = None) -> Any:
        row = self._active()
        self._require_consumed()
        if (
            "bootstrap_value" not in row
            or batch_size != self.config.batch_size
            or self.epoch + 1 >= self.config.n_epochs
        ):
            raise ValueError("optimizer lineage unexpected minibatch epoch")
        self.epoch += 1
        return original(batch_size)

    def _get_samples(
        self, original: Any, batch_inds: np.ndarray, env: Any = None
    ) -> Any:
        row = self._active()
        self._require_consumed()
        if (
            env is not None
            or self.epoch < 0
            or batch_inds.shape != (self.config.batch_size,)
            or batch_inds.dtype.kind not in "iu"
        ):
            raise ValueError("optimizer lineage unexpected minibatch index tensor")
        indices = [int(i) for i in batch_inds]
        if len(set(indices)) != len(indices) or any(
            not 0 <= i < self.config.n_steps for i in indices
        ):
            raise ValueError("optimizer lineage invalid minibatch indices")
        batch = original(batch_inds, env)
        actual = _batch_digest(_actual_batch(batch, len(indices)))
        if actual != _batch_digest([row["samples"][i] for i in indices]):
            raise ValueError(
                "optimizer lineage actual minibatch differs from indexed rollout samples"
            )
        self.pending_batch = {
            "epoch": self.epoch,
            "indices": indices,
            "batch_digest": actual,
            "update": None,
        }
        self.pending_data = batch
        row["batches"].append(self.pending_batch)
        return batch

    def _evaluate(self, original: Any, observations: Any, actions: Any) -> Any:
        batch = self.pending_batch
        if batch is None or "approx_kl" in batch or self.pending_data is None:
            raise ValueError("optimizer lineage unexpected evaluate_actions")
        data = self.pending_data
        self._check_pending_batch()
        if _tensor_payload(observations) != _tensor_payload(
            data.observations
        ) or _tensor_payload(actions) != _tensor_payload(data.actions):
            raise ValueError(
                "optimizer lineage evaluate_actions received different minibatch"
            )
        output = original(observations, actions)
        values, log_prob, entropy = output
        count = len(batch["indices"])
        batch["evaluated_values"] = _scalars(values, count)
        batch["evaluated_log_probs"] = _scalars(log_prob, count)
        batch["evaluated_entropy"] = _scalars(entropy, count)
        # Match the installed SB3 PPO.train KL expression, without changing it.
        log_ratio = log_prob.detach() - data.old_log_prob
        approx_kl = ((log_ratio.exp() - 1) - log_ratio).mean()
        batch["approx_kl"] = _scalars(approx_kl.reshape(1), 1)[0]
        return output

    def _check_pending_batch(self) -> None:
        batch = self.pending_batch
        if (
            batch is None
            or self.pending_data is None
            or _batch_digest(_actual_batch(self.pending_data, len(batch["indices"])))
            != batch["batch_digest"]
        ):
            raise ValueError(
                "optimizer lineage minibatch changed after buffer sampling"
            )

    def _before_update(self, optimizer: Any, *args: object) -> None:
        batch = self.pending_batch
        if (
            optimizer is not self.model.policy.optimizer
            or batch is None
            or "approx_kl" not in batch
            or batch["update"] is not None
            or self.pending_update is not None
            or training_state(self.model) != self.state
            or (
                self.config.target_kl is not None
                and batch["approx_kl"] > 1.5 * self.config.target_kl
            )
        ):
            raise ValueError(
                "optimizer lineage update is not bound to its evaluated minibatch"
            )
        self._check_pending_batch()
        self.pending_update = {
            "before": self.state,
            "gradient_sha256": _gradient_digest(self.model),
        }

    def _after_update(self, optimizer: Any, *args: object) -> None:
        if (
            optimizer is not self.model.policy.optimizer
            or self.pending_update is None
            or self.pending_batch is None
        ):
            raise ValueError("optimizer lineage unmatched optimizer completion")
        after = training_state(self.model)
        if self.state is None or after["optimizer"] == self.state["optimizer"]:
            raise ValueError("optimizer lineage optimizer state did not advance")
        self.state = after
        self.pending_batch["update"] = {**self.pending_update, "after": self.state}
        self.pending_update = None
        self.optimizer_steps += 1

    def _finish_rollout(self) -> None:
        row = self._active()
        if (
            self.pending_actor is not None
            or self.pending_bootstrap is not None
            or self.pending_update is not None
            or self.pending_batch is None
            or "approx_kl" not in self.pending_batch
            or "bootstrap_value" not in row
            or self.epoch < 0
            or training_state(self.model) != self.state
            or int(self.model._n_updates) - self.start_epochs != self.epoch + 1
        ):
            raise ValueError("optimizer lineage incomplete training block")
        row["epochs"] = self.epoch + 1
        row["after"] = self.state
        encoded = canonical_json_bytes(row) + b"\n"
        if self.bytes_written + len(encoded) > MAX_LINEAGE_BYTES:
            raise ValueError("optimizer lineage exceeds byte bound")
        self.stream.write(encoded)
        self.bytes_written += len(encoded)
        self.rollouts += 1
        self.row = self.pending_batch = self.pending_data = None

    def finish(self) -> dict[str, str]:
        self._finish_rollout()
        if (
            self.actor_count != self.config.total_timesteps
            or self.rollouts != self.config.total_timesteps // self.config.n_steps
            or self.optimizer_steps < 1
            or self.state is None
        ):
            raise ValueError("optimizer lineage training budget differs")
        self._finished = True
        return self.state
