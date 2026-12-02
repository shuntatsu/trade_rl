"""Write-once product-wallet PPO fit, replay-verified journal and frozen inference.

The training tape and evaluation tape are independently pinned. This is an
offline software artifact contract, not proof of data provenance or performance.
Trusted external manifest pins are required before loading SB3 pickle bytes.
"""

from __future__ import annotations

import hashlib
import importlib
import platform
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO

import gymnasium as gym
import numpy as np

from trade_rl._validation import require_sha256
from trade_rl.artifacts.atomic_write import atomic_rename_directory
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.artifacts.verified_file import (
    file_digest_and_size,
    read_regular_file_snapshot,
    read_verified_bytes,
    verified_private_copy,
)
from trade_rl.simulation.product_accounts._values import record
from trade_rl.strategies.rl.hyperliquid_env import (
    HyperliquidPortfolioGymEnv,
)
from trade_rl.strategies.rl.hyperliquid_optimizer_lineage import (
    MAX_LINEAGE_BYTES,
    ActorFact,
    training_state,
    validate_lineage_budget,
    verify_optimizer_lineage,
)
from trade_rl.strategies.rl.hyperliquid_optimizer_lineage import (
    observation_digest as _observation_digest,
)
from trade_rl.strategies.rl.hyperliquid_optimizer_recorder import (
    OptimizerLineageRecorder,
)
from trade_rl.strategies.rl.hyperliquid_replay import (
    HyperliquidPolicyReplay,
    replay_hyperliquid_actor,
)
from trade_rl.strategies.rl.portfolio_inference_bundle import _space_descriptor
from trade_rl.strategies.rl.portfolio_training import SharedPortfolioPPOConfig

_SCHEMA = "hyperliquid_product_ppo_bundle_v2"
_MAX_METADATA = 4 * 1024 * 1024
_MAX_JOURNAL = 64 * 1024 * 1024
_MAX_CHECKPOINT = 128 * 1024 * 1024
_MAX_STEPS = 100_000
_MEMBERS = {"manifest.json", "journal.jsonl", "policy.zip", "lineage.jsonl"}
# Explicit relevant implementation owners, not an attestation of the whole
# process, installed binaries, or all transitive Python dependencies.
_SOURCE_MODULES = (
    "trade_rl._array_snapshot",
    "trade_rl._validation",
    "trade_rl.artifacts.atomic_write",
    "trade_rl.artifacts.canonical",
    "trade_rl.artifacts.hashing",
    "trade_rl.artifacts.verified_file",
    "trade_rl.risk.pretrade",
    "trade_rl.simulation.margin",
    "trade_rl.simulation.orders.model",
    "trade_rl.simulation.product_accounts._values",
    "trade_rl.simulation.product_accounts.event",
    "trade_rl.simulation.product_accounts.event_tape",
    "trade_rl.simulation.product_accounts.futures",
    "trade_rl.simulation.product_accounts.hyperliquid",
    "trade_rl.simulation.product_accounts.liquidation",
    "trade_rl.simulation.product_accounts.reservation",
    "trade_rl.simulation.quantities",
    "trade_rl.simulation.stateful.hyperliquid_session",
    "trade_rl.strategies.portfolio_policy_codec",
    "trade_rl.data.market",
    "trade_rl.data.identity",
    "trade_rl.strategies.dataset_scope",
    "trade_rl.strategies.rl.ppo_normalization",
    "trade_rl.strategies.rl.hyperliquid_features",
    "trade_rl.strategies.rl.hyperliquid_env",
    "trade_rl.strategies.rl.hyperliquid_replay",
    "trade_rl.strategies.rl.hyperliquid_bundle",
    "trade_rl.strategies.rl.hyperliquid_optimizer_lineage",
    "trade_rl.strategies.rl.hyperliquid_optimizer_recorder",
    "trade_rl.strategies.rl.portfolio_inference_bundle",
    "trade_rl.strategies.rl.portfolio_training",
    # Bind the actual installed source owners of the observed call boundaries.
    "stable_baselines3.ppo.ppo",
    "stable_baselines3.common.on_policy_algorithm",
    "stable_baselines3.common.buffers",
    "stable_baselines3.common.policies",
    "stable_baselines3.common.distributions",
    "stable_baselines3.common.vec_env.dummy_vec_env",
    "torch.optim.adam",
    "torch.optim.optimizer",
)


def _pin(value: str, *, field: str) -> None:
    if type(value) is not str:
        raise ValueError(f"{field} digest must be native")
    require_sha256(value, field=f"{field} digest")


def _pinned_env(env: HyperliquidPortfolioGymEnv, digest: str) -> None:
    _pin(digest, field="environment")
    if type(env) is not HyperliquidPortfolioGymEnv or env.environment_digest != digest:
        raise ValueError("product environment digest mismatch")


def _runtime() -> tuple[Any, Any]:
    try:
        torch = importlib.import_module("torch")
        sb3 = importlib.import_module("stable_baselines3")
    except ImportError as error:
        raise RuntimeError("install the train-sb3 extra for product PPO") from error
    return torch, sb3


def _source_runtime() -> dict[str, object]:
    torch, sb3 = _runtime()
    sources = []
    for name in _SOURCE_MODULES:
        origin = getattr(importlib.import_module(name), "__file__", None)
        if type(origin) is not str or Path(origin).suffix != ".py":
            raise ValueError(f"product PPO source owner lacks Python origin: {name}")
        digest, size = file_digest_and_size(Path(origin), field=f"source owner {name}")
        sources.append({"module": name, "sha256": digest, "bytes": size})
    return {
        "schema": "hyperliquid_ppo_source_runtime_v1",
        "sources": sources,
        "runtime": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "machine": platform.machine(),
            "system": platform.system(),
            "numpy": str(np.__version__),
            "gymnasium": str(gym.__version__),
            "torch": str(torch.__version__),
            "stable_baselines3": str(sb3.__version__),
        },
    }


def _spaces(env: HyperliquidPortfolioGymEnv) -> dict[str, object]:
    return {
        "observation": _space_descriptor(env.observation_space),
        "action": _space_descriptor(env.action_space),
    }


def _row(
    *,
    episode: int,
    step: int,
    action: tuple[int, ...],
    before: np.ndarray,
    after: np.ndarray,
    reward: float,
    terminated: bool,
    truncated: bool,
    info: dict[str, object],
) -> dict[str, object]:
    return {
        "schema": "hyperliquid_ppo_actor_step_v1",
        "episode": episode,
        "step": step,
        "action": list(action),
        "before_observation_sha256": _observation_digest(before),
        "after_observation_sha256": _observation_digest(after),
        "reward": reward,
        "terminated": terminated,
        "truncated": truncated,
        "step_digest": info["step_digest"],
        "step_receipt": info["step_receipt"],
    }


class _JournalEnv(gym.Wrapper):
    """Journal actual actor actions and exact native session receipts."""

    def __init__(self, env: HyperliquidPortfolioGymEnv, stream: BinaryIO, *, seed: int):
        super().__init__(env)
        self._native = env
        self._stream = stream
        self._seed = seed
        self._observation: np.ndarray | None = None
        self._closed_episode = True
        self._episode = -1
        self._step = 0
        self.actor_steps = 0
        self.completed_episodes = 0
        self.bytes_written = 0
        self.latest_fact: ActorFact | None = None

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[np.ndarray, dict[str, object]]:
        if not self._closed_episode:
            raise RuntimeError("training reset would discard an active product episode")
        observation, info = self._native.reset(seed=self._seed, options=options)
        self._observation = observation.copy()
        self._episode += 1
        self._step = 0
        self._closed_episode = False
        return observation, info

    def current_observation_digest(self) -> str:
        if self._observation is None:
            raise RuntimeError("product journal requires a reset")
        return _observation_digest(self._observation)

    def step(
        self, action: object
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        if self._closed_episode or self._observation is None:
            raise RuntimeError("product journal requires a reset")
        codes = self._native.decode_action(action)
        obs, reward, terminated, truncated, info = self._native.step(codes)
        if truncated:
            raise RuntimeError("unexpected product training truncation")
        row = _row(
            episode=self._episode,
            step=self._step,
            action=codes,
            before=self._observation,
            after=obs,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )
        encoded = canonical_json_bytes(row) + b"\n"
        if (
            len(encoded) > _MAX_METADATA
            or self.bytes_written + len(encoded) > _MAX_JOURNAL
            or self.actor_steps >= _MAX_STEPS
        ):
            raise ValueError("product PPO journal exceeds its bounded size")
        self._stream.write(encoded)
        self.latest_fact = ActorFact.from_row(self.actor_steps, row)
        self.bytes_written += len(encoded)
        self.actor_steps += 1
        self._step += 1
        self._observation = obs.copy()
        self._closed_episode = terminated
        self.completed_episodes += int(terminated)
        return obs, reward, terminated, truncated, info


@dataclass(frozen=True, slots=True)
class HyperliquidPPOBundleReceipt:
    root: Path
    manifest_digest: str
    actor_steps: int
    completed_episodes: int
    optimizer_steps: int


def _bounded_config(config: SharedPortfolioPPOConfig) -> None:
    if (
        type(config) is not SharedPortfolioPPOConfig
        or config.total_timesteps > _MAX_STEPS
    ):
        raise ValueError("product PPO requires a native bounded training config")
    validate_lineage_budget(config)


def _validate_model(
    model: Any, env: HyperliquidPortfolioGymEnv, config: SharedPortfolioPPOConfig
) -> None:
    torch, sb3 = _runtime()
    policies = importlib.import_module("stable_baselines3.common.policies")
    layers = importlib.import_module("stable_baselines3.common.torch_layers")
    if (
        type(model) is not sb3.PPO
        or type(model.policy) is not policies.ActorCriticPolicy
        or type(model.policy.features_extractor) is not layers.FlattenExtractor
        or model.policy.activation_fn is not torch.nn.Tanh
        or model.gamma != 1.0
        or model.n_steps != config.n_steps
        or model.batch_size != config.batch_size
        or model.n_epochs != config.n_epochs
        or model.num_timesteps != config.total_timesteps
        or _space_descriptor(model.observation_space)
        != _space_descriptor(env.observation_space)
        or _space_descriptor(model.action_space) != _space_descriptor(env.action_space)
    ):
        raise ValueError("product PPO model differs from its training contract")
    for network in (
        model.policy.mlp_extractor.policy_net,
        model.policy.mlp_extractor.value_net,
    ):
        nodes = tuple(network.children())
        if (
            len(nodes) != 4
            or any(
                type(nodes[i]) is not torch.nn.Linear or nodes[i].out_features != 64
                for i in (0, 2)
            )
            or any(type(nodes[i]) is not torch.nn.Tanh for i in (1, 3))
        ):
            raise ValueError("product PPO architecture differs from declared MLP")
    if any(not bool(torch.isfinite(p).all()) for p in model.policy.parameters()):
        raise ValueError("product PPO policy has nonfinite parameters")


def _member(path: Path, *, max_bytes: int) -> dict[str, object]:
    digest, size = file_digest_and_size(path)
    if not 0 < size <= max_bytes:
        raise ValueError("product PPO member exceeds its bounded size")
    return {"sha256": digest, "bytes": size}


def _checkpoint_binding(manifest: dict[str, Any]) -> str:
    """Bind saved model metadata to its original training context and journal."""
    return content_digest(
        {
            "schema": "hyperliquid_ppo_checkpoint_binding_v2",
            "training_environment_digest": manifest["training_environment_digest"],
            "semantics": manifest["semantics"],
            "spaces": manifest["spaces"],
            "config": manifest["config"],
            "source_runtime": manifest["source_runtime"],
            "journal": manifest["journal"],
            "lineage": manifest["lineage"],
            "final_training_state": manifest["final_training_state"],
            "actor_steps": manifest["actor_steps"],
            "completed_episodes": manifest["completed_episodes"],
            "optimizer_steps": manifest["optimizer_steps"],
        }
    )


def fit_hyperliquid_ppo_bundle(
    root: Path,
    env: HyperliquidPortfolioGymEnv,
    *,
    expected_environment_digest: str,
    config: SharedPortfolioPPOConfig,
) -> HyperliquidPPOBundleReceipt:
    """Fit fresh CPU PPO, publish only a completed, replay-checked software bundle."""
    _pinned_env(env, expected_environment_digest)
    env.require_training_feature_scope()
    _bounded_config(config)
    root = Path(root).absolute()
    if ".." in root.parts or any(
        p.is_symlink() or p.is_junction() for p in root.parents
    ):
        raise ValueError(
            "product PPO destination parent must not traverse symlinks or parent components"
        )
    if root.exists() or root.is_symlink():
        raise FileExistsError(f"product PPO destination already exists: {root}")
    if not root.parent.is_dir() or root.parent.is_symlink():
        raise ValueError("product PPO destination parent must be a directory")
    torch, sb3 = _runtime()
    torch.set_num_threads(1)
    source_runtime = _source_runtime()
    context = env.context_payload()
    semantics = env.semantic_payload()
    spaces = _spaces(env)
    staging = Path(tempfile.mkdtemp(prefix=f".{root.name}.staging-", dir=root.parent))
    try:
        with (staging / "journal.jsonl").open("xb") as journal:
            wrapped = _JournalEnv(env.fresh(), journal, seed=config.reset_seed)
            model = sb3.PPO(
                "MlpPolicy",
                wrapped,
                gamma=1.0,
                n_steps=config.n_steps,
                batch_size=config.batch_size,
                n_epochs=config.n_epochs,
                learning_rate=config.learning_rate,
                gae_lambda=config.gae_lambda,
                clip_range=config.clip_range,
                ent_coef=config.ent_coef,
                vf_coef=config.vf_coef,
                max_grad_norm=config.max_grad_norm,
                target_kl=config.target_kl,
                seed=config.ppo_seed,
                device="cpu",
                policy_kwargs={
                    "net_arch": {"pi": [64, 64], "vf": [64, 64]},
                    "activation_fn": torch.nn.Tanh,
                },
                verbose=0,
            )
            with (staging / "lineage.jsonl").open("xb") as lineage:
                with OptimizerLineageRecorder(
                    model,
                    lineage,
                    config,
                    lambda: wrapped.latest_fact,
                    wrapped.current_observation_digest,
                ) as recorder:
                    model.learn(total_timesteps=config.total_timesteps)
                    final_state = recorder.finish()
                    optimizer_steps = recorder.optimizer_steps
            if (
                wrapped.actor_steps != config.total_timesteps
                or wrapped.completed_episodes < 1
                or optimizer_steps < 1
            ):
                raise ValueError(
                    "product PPO training did not complete a settled episode and optimizer steps"
                )
            _validate_model(model, env, config)
        _pinned_env(env, expected_environment_digest)
        if _source_runtime() != source_runtime:
            raise ValueError("product PPO source/runtime drift during fit")
        manifest = {
            "schema": _SCHEMA,
            "training_environment": context,
            "training_environment_digest": expected_environment_digest,
            "semantics": semantics,
            "spaces": spaces,
            "config": asdict(config),
            "source_runtime": source_runtime,
            "journal": _member(staging / "journal.jsonl", max_bytes=_MAX_JOURNAL),
            "lineage": _member(staging / "lineage.jsonl", max_bytes=MAX_LINEAGE_BYTES),
            "final_training_state": final_state,
            "actor_steps": wrapped.actor_steps,
            "completed_episodes": wrapped.completed_episodes,
            "optimizer_steps": optimizer_steps,
        }
        _verify_training_evidence(staging, manifest, env, config)
        # SB3 stores ordinary model metadata alongside parameters. The external
        # manifest pin remains the trust boundary for pickle deserialization.
        model._trade_rl_product_checkpoint_binding = _checkpoint_binding(manifest)
        model.save(str(staging / "policy.zip"))
        manifest["policy"] = _member(staging / "policy.zip", max_bytes=_MAX_CHECKPOINT)
        encoded = canonical_json_bytes(manifest)
        if len(encoded) > _MAX_METADATA:
            raise ValueError("product PPO manifest exceeds bounded size")
        with (staging / "manifest.json").open("xb") as stream:
            stream.write(encoded)
        digest = content_digest(manifest)
        atomic_rename_directory(staging, root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return HyperliquidPPOBundleReceipt(
        root,
        digest,
        wrapped.actor_steps,
        wrapped.completed_episodes,
        optimizer_steps,
    )


def _decode(raw: bytes, *, field: str) -> dict[str, Any]:
    try:
        value = strict_json_loads(raw.decode("utf-8"))
        if type(value) is not dict or canonical_json_bytes(value) != raw:
            raise ValueError(f"{field} is not a canonical JSON object")
    except (ValueError, TypeError, RecursionError, UnicodeError) as error:
        raise ValueError(f"invalid {field}") from error
    return value


def _member_contract(value: object, *, max_bytes: int) -> tuple[str, int]:
    p = record(value, {"sha256", "bytes"}, field="product PPO member")
    _pin(p["sha256"], field="member")
    size = p["bytes"]
    if type(size) is not int or not 0 < size <= max_bytes:
        raise ValueError("invalid product PPO member byte bound")
    return p["sha256"], size


def _verify_journal(
    root: Path,
    manifest: dict[str, Any],
    env: HyperliquidPortfolioGymEnv,
    config: SharedPortfolioPPOConfig,
) -> list[ActorFact]:
    facts: list[ActorFact] = []
    digest, size = _member_contract(manifest["journal"], max_bytes=_MAX_JOURNAL)
    raw = read_verified_bytes(
        root / "journal.jsonl",
        expected_digest=digest,
        expected_size_bytes=size,
        field="product PPO journal",
    )
    if not raw.endswith(b"\n"):
        raise ValueError("product PPO journal lacks final newline")
    count = raw.count(b"\n")
    if count != config.total_timesteps or count != manifest["actor_steps"]:
        raise ValueError("product PPO journal step count mismatch")
    lines = raw[:-1].split(b"\n")
    replay = env.fresh()
    obs, _ = replay.reset(seed=config.reset_seed)
    episode = step = completed = 0
    for index, line in enumerate(lines):
        if len(line) > _MAX_METADATA:
            raise ValueError("product PPO journal row exceeds bound")
        given = _decode(line, field="product PPO journal row")
        action = given.get("action")
        if type(action) is not list or any(type(code) is not int for code in action):
            raise ValueError("invalid product PPO journal action")
        codes = replay.decode_action(action)
        after, reward, terminated, truncated, info = replay.step(codes)
        actual = _row(
            episode=episode,
            step=step,
            action=codes,
            before=obs,
            after=after,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )
        if canonical_json_bytes(actual) != line:
            raise ValueError("product PPO journal replay differs from receipt")
        facts.append(ActorFact.from_row(index, actual))
        obs = after
        step += 1
        if terminated:
            completed += 1
            episode += 1
            step = 0
            if index + 1 < len(lines):
                obs, _ = replay.reset(seed=config.reset_seed)
    if completed < 1 or completed != manifest["completed_episodes"]:
        raise ValueError("product PPO journal settled episode count mismatch")
    return facts


def _verify_training_evidence(
    root: Path,
    manifest: dict[str, Any],
    env: HyperliquidPortfolioGymEnv,
    config: SharedPortfolioPPOConfig,
) -> None:
    facts = _verify_journal(root, manifest, env, config)
    digest, size = _member_contract(manifest["lineage"], max_bytes=MAX_LINEAGE_BYTES)
    raw = read_verified_bytes(
        root / "lineage.jsonl",
        expected_digest=digest,
        expected_size_bytes=size,
        field="optimizer lineage",
    )
    verify_optimizer_lineage(
        raw,
        facts,
        config,
        expected_optimizer_steps=manifest["optimizer_steps"],
        expected_final_state=manifest["final_training_state"],
    )


def _load_policy(path: Path) -> Any:
    torch, sb3 = _runtime()
    torch.set_num_threads(1)
    return sb3.PPO.load(str(path), device="cpu", print_system_info=False)


class HyperliquidFrozenPolicy:
    """Policy bound to an explicitly pinned evaluation environment."""

    def __init__(self, model: Any, env: HyperliquidPortfolioGymEnv, digest: str):
        self._model = model
        self._env = env.fresh()
        self._environment_digest = env.environment_digest
        self._manifest_digest = digest

    def _predict(self, observation: np.ndarray) -> object:
        action, _ = self._model.predict(observation, deterministic=True)
        return action

    def replay_outcome(self) -> HyperliquidPolicyReplay:
        """Retain unsuccessful terminal settlement as an explicit invalid outcome."""
        _pinned_env(self._env, self._environment_digest)
        return replay_hyperliquid_actor(
            self._env, self._predict, manifest_digest=self._manifest_digest
        )

    def replay(self) -> HyperliquidPolicyReplay:
        """Preserve the strict existing inference endpoint contract."""
        _pinned_env(self._env, self._environment_digest)
        return replay_hyperliquid_actor(
            self._env,
            self._predict,
            manifest_digest=self._manifest_digest,
            require_settled=True,
        )


def _verify_bundle_inputs(
    root: Path,
    *,
    expected_digest: str,
    training_env: HyperliquidPortfolioGymEnv,
    evaluation_env: HyperliquidPortfolioGymEnv,
    expected_evaluation_digest: str,
    expected_training_config: SharedPortfolioPPOConfig | None = None,
) -> tuple[dict[str, Any], SharedPortfolioPPOConfig, str, int]:
    """Verify both contexts and replay the training journal before deserialization."""
    _pin(expected_digest, field="manifest")
    _pinned_env(evaluation_env, expected_evaluation_digest)
    root = Path(root)
    if root.is_symlink() or root.is_junction() or not root.is_dir():
        raise ValueError("product PPO bundle must be a regular directory")
    members = {p.name for p in root.iterdir()}
    if members == _MEMBERS - {"lineage.jsonl"}:
        raise ValueError(
            "product PPO bundle roster lacks optimizer lineage; refit under bundle v2"
        )
    if members != _MEMBERS:
        raise ValueError("product PPO bundle member roster mismatch")
    raw = read_regular_file_snapshot(
        root / "manifest.json", field="product PPO manifest", max_bytes=_MAX_METADATA
    )
    if hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ValueError("product PPO manifest digest mismatch")
    manifest = record(
        _decode(raw, field="product PPO manifest"),
        {
            "schema",
            "training_environment",
            "training_environment_digest",
            "semantics",
            "spaces",
            "config",
            "source_runtime",
            "journal",
            "lineage",
            "final_training_state",
            "policy",
            "actor_steps",
            "completed_episodes",
            "optimizer_steps",
        },
        field="product PPO manifest",
    )
    if manifest["schema"] != _SCHEMA:
        raise ValueError("unsupported product PPO bundle schema")
    _pinned_env(training_env, manifest["training_environment_digest"])
    training_env.require_training_feature_scope()
    if (
        canonical_json_bytes(manifest["training_environment"])
        != canonical_json_bytes(training_env.context_payload())
        or canonical_json_bytes(manifest["semantics"])
        != canonical_json_bytes(training_env.semantic_payload())
        or canonical_json_bytes(manifest["semantics"])
        != canonical_json_bytes(evaluation_env.semantic_payload())
        or canonical_json_bytes(manifest["spaces"])
        != canonical_json_bytes(_spaces(training_env))
        or canonical_json_bytes(manifest["spaces"])
        != canonical_json_bytes(_spaces(evaluation_env))
    ):
        raise ValueError("product PPO training/evaluation context or semantics differ")
    if type(manifest["config"]) is not dict:
        raise ValueError("invalid product PPO training config")
    try:
        config = SharedPortfolioPPOConfig(**manifest["config"])
    except TypeError as error:
        raise ValueError("invalid product PPO training config") from error
    _bounded_config(config)
    if expected_training_config is not None:
        _bounded_config(expected_training_config)
        if canonical_json_bytes(asdict(config)) != canonical_json_bytes(
            asdict(expected_training_config)
        ):
            raise ValueError(
                "product PPO training config differs from registered seed contract"
            )
    if canonical_json_bytes(asdict(config)) != canonical_json_bytes(manifest["config"]):
        raise ValueError("product PPO config is not canonical")
    if (
        type(manifest["actor_steps"]) is not int
        or manifest["actor_steps"] != config.total_timesteps
        or type(manifest["completed_episodes"]) is not int
        or not 1 <= manifest["completed_episodes"] <= config.total_timesteps
        or type(manifest["optimizer_steps"]) is not int
        or manifest["optimizer_steps"] < 1
    ):
        raise ValueError("invalid product PPO training completion receipt")
    if canonical_json_bytes(manifest["source_runtime"]) != canonical_json_bytes(
        _source_runtime()
    ):
        raise ValueError("product PPO source/runtime differs from trained contract")
    _verify_training_evidence(root, manifest, training_env, config)
    digest, size = _member_contract(manifest["policy"], max_bytes=_MAX_CHECKPOINT)
    return manifest, config, digest, size


def verify_hyperliquid_ppo_bundle_inputs(
    root: Path,
    *,
    expected_digest: str,
    training_env: HyperliquidPortfolioGymEnv,
    evaluation_env: HyperliquidPortfolioGymEnv,
    expected_evaluation_digest: str,
    expected_training_config: SharedPortfolioPPOConfig | None = None,
) -> None:
    """Verify registered bundle inputs without deserializing the model."""
    root = Path(root)
    _, _, digest, size = _verify_bundle_inputs(
        root,
        expected_digest=expected_digest,
        training_env=training_env,
        evaluation_env=evaluation_env,
        expected_evaluation_digest=expected_evaluation_digest,
        expected_training_config=expected_training_config,
    )
    with verified_private_copy(
        root / "policy.zip",
        expected_digest=digest,
        expected_size_bytes=size,
        field="product PPO policy",
        filename="policy.zip",
    ):
        pass


def load_hyperliquid_ppo_bundle(
    root: Path,
    *,
    expected_digest: str,
    training_env: HyperliquidPortfolioGymEnv,
    evaluation_env: HyperliquidPortfolioGymEnv,
    expected_evaluation_digest: str,
    expected_training_config: SharedPortfolioPPOConfig | None = None,
) -> HyperliquidFrozenPolicy:
    """Verify contexts and replay the journal before model deserialization."""
    root = Path(root)
    manifest, config, digest, size = _verify_bundle_inputs(
        root,
        expected_digest=expected_digest,
        training_env=training_env,
        evaluation_env=evaluation_env,
        expected_evaluation_digest=expected_evaluation_digest,
        expected_training_config=expected_training_config,
    )
    with verified_private_copy(
        root / "policy.zip",
        expected_digest=digest,
        expected_size_bytes=size,
        field="product PPO policy",
        filename="policy.zip",
    ) as verified:
        model = _load_policy(verified)
    _validate_model(model, evaluation_env, config)
    binding = getattr(model, "_trade_rl_product_checkpoint_binding", None)
    if type(binding) is not str or binding != _checkpoint_binding(manifest):
        raise ValueError("product PPO checkpoint training binding mismatch")
    if training_state(model) != manifest["final_training_state"]:
        raise ValueError(
            "product PPO final training state differs from optimizer lineage"
        )
    return HyperliquidFrozenPolicy(model, evaluation_env, expected_digest)
