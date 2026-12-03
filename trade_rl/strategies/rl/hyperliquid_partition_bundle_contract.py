"""Bounded hyperliquid_partition PPO manifest, runtime and checkpoint contracts."""

from __future__ import annotations

import importlib
import platform
from dataclasses import asdict
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.artifacts.verified_file import file_digest_and_size
from trade_rl.simulation.product_accounts._values import record
from trade_rl.simulation.product_accounts.event import _digest as _pin
from trade_rl.strategies.rl.hyperliquid_optimizer_lineage import validate_lineage_budget
from trade_rl.strategies.rl.hyperliquid_partition_env import HyperliquidPartitionGymEnv
from trade_rl.strategies.rl.hyperliquid_partition_training_journal import MAX_STEPS
from trade_rl.strategies.rl.portfolio_inference_bundle import _space_descriptor
from trade_rl.strategies.rl.portfolio_training import SharedPortfolioPPOConfig

SCHEMA = "hyperliquid_local_partition_ppo_bundle_v1"
MAX_METADATA = 4 * 1024 * 1024
MAX_CHECKPOINT = 128 * 1024 * 1024
MEMBERS = {"manifest.json", "journal.jsonl", "lineage.jsonl", "policy.zip"}
# Relevant execution, observation, training and deserialization owners.
# This is not attestation of the entire process or native binaries.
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
    "trade_rl.simulation.quantities",
    "trade_rl.simulation.product_accounts._values",
    "trade_rl.simulation.product_accounts.futures",
    "trade_rl.simulation.product_accounts.reservation",
    "trade_rl.simulation.product_accounts.liquidation",
    "trade_rl.simulation.product_accounts.hyperliquid",
    "trade_rl.simulation.product_accounts.event",
    "trade_rl.simulation.product_accounts.event_tape",
    "trade_rl.simulation.product_accounts.collateral",
    "trade_rl.simulation.product_accounts.isolated",
    "trade_rl.simulation.product_accounts.isolated_event",
    "trade_rl.simulation.stateful.hyperliquid_collateral_session",
    "trade_rl.simulation.stateful.hyperliquid_partition_episode",
    "trade_rl.strategies.portfolio_policy_codec",
    "trade_rl.strategies.rl.hyperliquid_partition_env",
    "trade_rl.strategies.rl.hyperliquid_partition_features",
    "trade_rl.strategies.rl.ppo_normalization",
    "trade_rl.strategies.dataset_scope",
    "trade_rl.data.market",
    "trade_rl.data.identity",
    "trade_rl.strategies.rl.hyperliquid_partition_replay",
    "trade_rl.strategies.rl.hyperliquid_partition_training_journal",
    "trade_rl.strategies.rl.hyperliquid_partition_bundle_contract",
    "trade_rl.strategies.rl.hyperliquid_partition_bundle",
    "trade_rl.strategies.rl.portfolio_inference_bundle",
    "trade_rl.strategies.rl.portfolio_training",
    "trade_rl.strategies.rl.hyperliquid_optimizer_lineage",
    "trade_rl.strategies.rl.hyperliquid_optimizer_recorder",
    "stable_baselines3.ppo.ppo",
    "stable_baselines3.common.on_policy_algorithm",
    "stable_baselines3.common.buffers",
    "stable_baselines3.common.policies",
    "stable_baselines3.common.distributions",
    "stable_baselines3.common.vec_env.dummy_vec_env",
    "torch.optim.adam",
    "torch.optim.optimizer",
)


def pinned_env(env: HyperliquidPartitionGymEnv, digest: str) -> None:
    _pin(digest, "hyperliquid_partition PPO environment")
    if type(env) is not HyperliquidPartitionGymEnv or env.environment_digest != digest:
        raise ValueError("hyperliquid_partition PPO environment digest mismatch")


def bounded_config(config: SharedPortfolioPPOConfig) -> None:
    if (
        type(config) is not SharedPortfolioPPOConfig
        or config.total_timesteps > MAX_STEPS
    ):
        raise ValueError(
            "hyperliquid_partition PPO requires native bounded training config"
        )
    validate_lineage_budget(config)


def runtime() -> tuple[Any, Any]:
    try:
        return importlib.import_module("torch"), importlib.import_module(
            "stable_baselines3"
        )
    except ImportError as error:
        raise RuntimeError(
            "install train-sb3 extra for hyperliquid_partition PPO"
        ) from error


def source_runtime() -> dict[str, object]:
    torch, sb3 = runtime()
    sources = []
    for name in _SOURCE_MODULES:
        origin = getattr(importlib.import_module(name), "__file__", None)
        if type(origin) is not str or Path(origin).suffix != ".py":
            raise ValueError(
                f"hyperliquid_partition PPO source owner lacks Python origin: {name}"
            )
        sha, size = file_digest_and_size(Path(origin), field=f"source owner {name}")
        sources.append({"module": name, "sha256": sha, "bytes": size})
    return {
        "schema": "hyperliquid_local_partition_ppo_source_runtime_v1",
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


def spaces(env: HyperliquidPartitionGymEnv) -> dict[str, object]:
    return {
        "observation": _space_descriptor(env.observation_space),
        "action": _space_descriptor(env.action_space),
    }


def validate_model(
    model: Any, env: HyperliquidPartitionGymEnv, config: SharedPortfolioPPOConfig
) -> None:
    torch, sb3 = runtime()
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
        or model.gae_lambda != config.gae_lambda
        or model.ent_coef != config.ent_coef
        or model.vf_coef != config.vf_coef
        or model.max_grad_norm != config.max_grad_norm
        or model.target_kl != config.target_kl
        or model.num_timesteps != config.total_timesteps
        or model.seed != config.ppo_seed
        or model.learning_rate != config.learning_rate
        or model.clip_range(1.0) != config.clip_range
        or _space_descriptor(model.observation_space)
        != _space_descriptor(env.observation_space)
        or _space_descriptor(model.action_space) != _space_descriptor(env.action_space)
    ):
        raise ValueError(
            "hyperliquid_partition PPO model differs from training contract"
        )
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
            raise ValueError("hyperliquid_partition PPO architecture differs")
    if any(not bool(torch.isfinite(p).all()) for p in model.policy.parameters()):
        raise ValueError("hyperliquid_partition PPO nonfinite parameters")


def member(path: Path, *, max_bytes: int) -> dict[str, object]:
    digest, size = file_digest_and_size(path)
    if not 0 < size <= max_bytes:
        raise ValueError("hyperliquid_partition PPO member exceeds bound")
    return {"sha256": digest, "bytes": size}


def member_contract(value: object, *, max_bytes: int) -> tuple[str, int]:
    p = record(value, {"sha256", "bytes"}, field="hyperliquid_partition PPO member")
    _pin(p["sha256"], "hyperliquid_partition PPO member")
    if type(p["bytes"]) is not int or not 0 < p["bytes"] <= max_bytes:
        raise ValueError("invalid hyperliquid_partition PPO member byte bound")
    return p["sha256"], p["bytes"]


def decode_manifest(raw: bytes) -> dict[str, Any]:
    try:
        value = strict_json_loads(raw.decode("utf-8"))
        if type(value) is not dict or canonical_json_bytes(value) != raw:
            raise ValueError("noncanonical hyperliquid_partition PPO manifest")
    except (ValueError, TypeError, RecursionError, UnicodeError) as error:
        raise ValueError("invalid hyperliquid_partition PPO manifest") from error
    manifest = record(
        value,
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
            "actor_steps",
            "completed_episodes",
            "optimizer_steps",
            "policy",
        },
        field="hyperliquid_partition PPO manifest",
    )
    if manifest["schema"] != SCHEMA:
        raise ValueError("unsupported hyperliquid_partition PPO bundle schema")
    return manifest


def config_from_manifest(value: object) -> SharedPortfolioPPOConfig:
    if type(value) is not dict:
        raise ValueError("invalid hyperliquid_partition PPO config")
    try:
        config = SharedPortfolioPPOConfig(**value)
    except TypeError as error:
        raise ValueError("invalid hyperliquid_partition PPO config") from error
    bounded_config(config)
    if canonical_json_bytes(asdict(config)) != canonical_json_bytes(value):
        raise ValueError("noncanonical hyperliquid_partition PPO config")
    return config


def checkpoint_binding(manifest: dict[str, Any]) -> str:
    # Bind every manifest field except the checkpoint bytes themselves.
    return content_digest(
        {
            "schema": "hyperliquid_local_partition_ppo_checkpoint_binding_v1",
            "manifest_without_policy": {
                k: v for k, v in manifest.items() if k != "policy"
            },
        }
    )
