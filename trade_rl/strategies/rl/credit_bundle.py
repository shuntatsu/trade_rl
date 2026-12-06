"""Write-once, replay-verified credit PPO bundle over one native credit Gym.

External trusted manifest pins are required before unsafe SB3 deserialization.
This is software evidence, not a data authenticity or economic research gate.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from trade_rl.artifacts.atomic_write import atomic_rename_directory
from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.artifacts.hashing import content_digest
from trade_rl.artifacts.verified_file import (
    read_regular_file_snapshot,
    read_verified_bytes,
    verified_private_copy,
)
from trade_rl.simulation.product_accounts.credit_event import _pin
from trade_rl.strategies.rl.credit_bundle_contract import (
    MAX_CHECKPOINT,
    MAX_METADATA,
    MEMBERS,
    SCHEMA,
    bounded_config,
    checkpoint_binding,
    config_from_manifest,
    decode_manifest,
    member,
    member_contract,
    pinned_env,
    runtime,
    source_runtime,
    spaces,
    validate_model,
)
from trade_rl.strategies.rl.credit_env import CreditPortfolioGymEnv
from trade_rl.strategies.rl.credit_replay import CreditPolicyReplay, replay_credit_actor
from trade_rl.strategies.rl.credit_training_journal import (
    MAX_JOURNAL_BYTES,
    CreditJournalEnv,
    verify_credit_journal,
)
from trade_rl.strategies.rl.hyperliquid_optimizer_lineage import (
    MAX_LINEAGE_BYTES,
    training_state,
    verify_optimizer_lineage,
)
from trade_rl.strategies.rl.hyperliquid_optimizer_recorder import (
    OptimizerLineageRecorder,
)
from trade_rl.strategies.rl.portfolio_training import SharedPortfolioPPOConfig


@dataclass(frozen=True, slots=True)
class CreditPPOBundleReceipt:
    root: Path
    manifest_digest: str
    actor_steps: int
    completed_episodes: int
    optimizer_steps: int


def _require_source_runtime(expected: object, stage: str) -> None:
    if canonical_json_bytes(expected) != canonical_json_bytes(source_runtime()):
        raise ValueError(f"credit PPO source/runtime drift {stage}")


def _require_bound_inputs(
    manifest: dict[str, Any],
    training_env: CreditPortfolioGymEnv,
    evaluation_env: CreditPortfolioGymEnv,
    expected_evaluation_digest: str,
    stage: str,
) -> None:
    pinned_env(training_env, manifest["training_environment_digest"])
    pinned_env(evaluation_env, expected_evaluation_digest)
    _require_source_runtime(manifest["source_runtime"], stage)


def _verify_training_evidence(
    root: Path,
    manifest: dict[str, Any],
    env: CreditPortfolioGymEnv,
    config: SharedPortfolioPPOConfig,
) -> None:
    if (
        type(manifest["actor_steps"]) is not int
        or manifest["actor_steps"] != config.total_timesteps
        or type(manifest["completed_episodes"]) is not int
        or not 1 <= manifest["completed_episodes"] <= config.total_timesteps
        or type(manifest["optimizer_steps"]) is not int
        or manifest["optimizer_steps"] < 1
    ):
        raise ValueError("invalid credit PPO completion counters")
    digest, size = member_contract(manifest["journal"], max_bytes=MAX_JOURNAL_BYTES)
    facts = verify_credit_journal(
        read_verified_bytes(
            root / "journal.jsonl",
            expected_digest=digest,
            expected_size_bytes=size,
            field="credit PPO journal",
        ),
        env,
        config,
        expected_completed=manifest["completed_episodes"],
    )
    digest, size = member_contract(manifest["lineage"], max_bytes=MAX_LINEAGE_BYTES)
    verify_optimizer_lineage(
        read_verified_bytes(
            root / "lineage.jsonl",
            expected_digest=digest,
            expected_size_bytes=size,
            field="credit PPO optimizer lineage",
        ),
        facts,
        config,
        expected_optimizer_steps=manifest["optimizer_steps"],
        expected_final_state=manifest["final_training_state"],
    )


def fit_credit_ppo_bundle(
    root: Path,
    env: CreditPortfolioGymEnv,
    *,
    expected_environment_digest: str,
    config: SharedPortfolioPPOConfig,
) -> CreditPPOBundleReceipt:
    pinned_env(env, expected_environment_digest)
    env.require_training_feature_scope()
    bounded_config(config)
    root = Path(root).absolute()
    if ".." in root.parts or any(
        p.is_symlink() or p.is_junction() for p in root.parents
    ):
        raise ValueError("credit PPO destination parent must be a regular path")
    if root.exists() or root.is_symlink() or root.is_junction():
        raise FileExistsError(f"credit PPO destination already exists: {root}")
    if not root.parent.is_dir():
        raise ValueError("credit PPO destination requires an existing directory parent")
    torch, sb3 = runtime()
    torch.set_num_threads(1)
    provenance = source_runtime()
    context, semantics, descriptors = (
        env.context_payload(),
        env.semantic_payload(),
        spaces(env),
    )
    staging = Path(tempfile.mkdtemp(prefix=f".{root.name}.staging-", dir=root.parent))
    try:
        with (staging / "journal.jsonl").open("xb") as journal:
            wrapped = CreditJournalEnv(env.fresh(), journal, seed=config.reset_seed)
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
            validate_model(model, env, config)
        pinned_env(env, expected_environment_digest)
        if provenance != source_runtime():
            raise ValueError("credit PPO source/runtime drift during fit")
        manifest = {
            "schema": SCHEMA,
            "training_environment": context,
            "training_environment_digest": expected_environment_digest,
            "semantics": semantics,
            "spaces": descriptors,
            "config": asdict(config),
            "source_runtime": provenance,
            "journal": member(staging / "journal.jsonl", max_bytes=MAX_JOURNAL_BYTES),
            "lineage": member(staging / "lineage.jsonl", max_bytes=MAX_LINEAGE_BYTES),
            "final_training_state": final_state,
            "actor_steps": wrapped.actor_steps,
            "completed_episodes": wrapped.completed_episodes,
            "optimizer_steps": optimizer_steps,
        }
        _verify_training_evidence(staging, manifest, env, config)
        if training_state(model) != final_state:
            raise ValueError("credit PPO final model state differs from lineage")
        model._trade_rl_credit_checkpoint_binding = checkpoint_binding(manifest)
        model.save(str(staging / "policy.zip"))
        manifest["policy"] = member(staging / "policy.zip", max_bytes=MAX_CHECKPOINT)
        encoded = canonical_json_bytes(manifest)
        if len(encoded) > MAX_METADATA:
            raise ValueError("credit PPO manifest exceeds bound")
        with (staging / "manifest.json").open("xb") as stream:
            if stream.write(encoded) != len(encoded):
                raise OSError("credit PPO manifest short write")
        digest = content_digest(manifest)
        pinned_env(env, expected_environment_digest)
        _require_source_runtime(provenance, "before publication")
        atomic_rename_directory(staging, root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return CreditPPOBundleReceipt(
        root, digest, wrapped.actor_steps, wrapped.completed_episodes, optimizer_steps
    )


def _verify_inputs(
    root: Path,
    *,
    expected_digest: str,
    training_env: CreditPortfolioGymEnv,
    evaluation_env: CreditPortfolioGymEnv,
    expected_evaluation_digest: str,
    expected_training_config: SharedPortfolioPPOConfig | None,
) -> tuple[dict[str, Any], SharedPortfolioPPOConfig, str, int]:
    _pin(expected_digest, "credit PPO manifest")
    pinned_env(evaluation_env, expected_evaluation_digest)
    if root.is_symlink() or root.is_junction() or not root.is_dir():
        raise ValueError("credit PPO bundle must be a regular directory")
    # Stop enumerating at the first unexpected member.
    seen = set()
    for path in root.iterdir():
        if path.name not in MEMBERS:
            raise ValueError("credit PPO member roster differs")
        seen.add(path.name)
    if seen != MEMBERS:
        raise ValueError("credit PPO member roster differs")
    raw = read_regular_file_snapshot(
        root / "manifest.json", field="credit PPO manifest", max_bytes=MAX_METADATA
    )
    if hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ValueError("credit PPO manifest digest mismatch")
    manifest = decode_manifest(raw)
    pinned_env(training_env, manifest["training_environment_digest"])
    training_env.require_training_feature_scope()
    if training_env.time_window_ns[1] >= evaluation_env.time_window_ns[0]:
        raise ValueError("credit PPO evaluation must be strictly later than training")
    expected = canonical_json_bytes(manifest["semantics"])
    if (
        canonical_json_bytes(manifest["training_environment"])
        != canonical_json_bytes(training_env.context_payload())
        or expected != canonical_json_bytes(training_env.semantic_payload())
        or expected != canonical_json_bytes(evaluation_env.semantic_payload())
        or canonical_json_bytes(manifest["spaces"])
        != canonical_json_bytes(spaces(training_env))
        or canonical_json_bytes(manifest["spaces"])
        != canonical_json_bytes(spaces(evaluation_env))
    ):
        raise ValueError("credit PPO training/evaluation semantics differ")
    config = config_from_manifest(manifest["config"])
    if expected_training_config is not None:
        bounded_config(expected_training_config)
        if canonical_json_bytes(
            asdict(expected_training_config)
        ) != canonical_json_bytes(asdict(config)):
            raise ValueError("credit PPO registered training config differs")
    _require_source_runtime(manifest["source_runtime"], "before evidence verification")
    _verify_training_evidence(root, manifest, training_env, config)
    _require_bound_inputs(
        manifest,
        training_env,
        evaluation_env,
        expected_evaluation_digest,
        "during evidence verification",
    )
    digest, size = member_contract(manifest["policy"], max_bytes=MAX_CHECKPOINT)
    return manifest, config, digest, size


def verify_credit_ppo_bundle_inputs(
    root: Path,
    *,
    expected_digest: str,
    training_env: CreditPortfolioGymEnv,
    evaluation_env: CreditPortfolioGymEnv,
    expected_evaluation_digest: str,
    expected_training_config: SharedPortfolioPPOConfig | None = None,
) -> None:
    """Read-only admission, with no pickle deserialization."""
    root = Path(root)
    manifest, _, digest, size = _verify_inputs(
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
        field="credit PPO policy",
        filename="policy.zip",
    ):
        _require_bound_inputs(
            manifest,
            training_env,
            evaluation_env,
            expected_evaluation_digest,
            "during read-only admission",
        )
    _require_bound_inputs(
        manifest,
        training_env,
        evaluation_env,
        expected_evaluation_digest,
        "after read-only admission",
    )


def _load_policy(path: Path) -> Any:
    torch, sb3 = runtime()
    torch.set_num_threads(1)
    return sb3.PPO.load(str(path), device="cpu", print_system_info=False)


class CreditFrozenPolicy:
    def __init__(
        self,
        model: Any,
        env: CreditPortfolioGymEnv,
        manifest_digest: str,
        *,
        source_runtime_digest: str,
    ):
        _pin(manifest_digest, "credit PPO manifest")
        _pin(source_runtime_digest, "credit PPO source/runtime")
        self._source_runtime_digest = source_runtime_digest
        self._model = model
        self._env = env.fresh()
        self._environment_digest = env.environment_digest
        self._manifest_digest = manifest_digest
        self._training_state_digest = content_digest(training_state(model))
        self._require_frozen()

    def _predict(self, observation: np.ndarray) -> object:
        return self._model.predict(observation, deterministic=True)[0]

    def _require_frozen(self) -> None:
        pinned_env(self._env, self._environment_digest)
        if content_digest(source_runtime()) != self._source_runtime_digest:
            raise ValueError("credit PPO frozen source/runtime changed")
        if content_digest(training_state(self._model)) != self._training_state_digest:
            raise ValueError("credit PPO frozen model or optimizer state changed")

    def _replay(self, *, require_settled: bool) -> CreditPolicyReplay:
        self._require_frozen()
        result = replay_credit_actor(
            self._env,
            self._predict,
            require_settled=require_settled,
        )
        self._require_frozen()
        return replace(result, manifest_digest=self._manifest_digest)

    def replay_outcome(self) -> CreditPolicyReplay:
        return self._replay(require_settled=False)

    def replay(self) -> CreditPolicyReplay:
        return self._replay(require_settled=True)


def load_credit_ppo_bundle(
    root: Path,
    *,
    expected_digest: str,
    training_env: CreditPortfolioGymEnv,
    evaluation_env: CreditPortfolioGymEnv,
    expected_evaluation_digest: str,
    expected_training_config: SharedPortfolioPPOConfig | None = None,
) -> CreditFrozenPolicy:
    root = Path(root)
    manifest, config, digest, size = _verify_inputs(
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
        field="credit PPO policy",
        filename="policy.zip",
    ) as verified:
        _require_bound_inputs(
            manifest,
            training_env,
            evaluation_env,
            expected_evaluation_digest,
            "before checkpoint load",
        )
        model = _load_policy(verified)
    _require_bound_inputs(
        manifest,
        training_env,
        evaluation_env,
        expected_evaluation_digest,
        "during checkpoint load",
    )
    validate_model(model, evaluation_env, config)
    binding = getattr(model, "_trade_rl_credit_checkpoint_binding", None)
    if type(binding) is not str or binding != checkpoint_binding(manifest):
        raise ValueError("credit PPO checkpoint training binding differs")
    if training_state(model) != manifest["final_training_state"]:
        raise ValueError("credit PPO checkpoint final optimizer/policy state differs")
    _require_bound_inputs(
        manifest,
        training_env,
        evaluation_env,
        expected_evaluation_digest,
        "after checkpoint validation",
    )
    return CreditFrozenPolicy(
        model,
        evaluation_env,
        expected_digest,
        source_runtime_digest=content_digest(manifest["source_runtime"]),
    )
