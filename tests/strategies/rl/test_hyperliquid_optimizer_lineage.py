"""Actual rollout-buffer and optimizer lineage, synthetic software verification."""

from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256

import pytest

from tests.strategies.rl.test_hyperliquid_bundle import (
    _load,
    _read_manifest,
    _refuse_loader,
    _replace_manifest,
    _train_config,
)
from tests.strategies.rl.test_hyperliquid_gym import _env, _tape
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads


@pytest.fixture
def trained(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from tests.strategies.rl.test_hyperliquid_bundle import _fit, _synthetic_env

    env = _synthetic_env()
    root = tmp_path / "bundle"
    return root, env, _fit(root, env)


def _lineage(root):
    path = root / "lineage.jsonl"
    return path, [
        strict_json_loads(line.decode()) for line in path.read_bytes().splitlines()
    ]


def test_actual_lineage_joins_actor_samples_and_every_optimizer_batch(trained):
    root, env, receipt = trained
    manifest = _read_manifest(root)
    assert manifest["schema"] == "hyperliquid_product_ppo_bundle_v2"
    _, rows = _lineage(root)
    actors = (root / "journal.jsonl").read_bytes().splitlines()
    assert len(rows) == 2
    assert [row["start_actor_index"] for row in rows] == [0, 4]
    assert rows[0]["after"] == rows[1]["before"]
    assert rows[-1]["after"] == manifest["final_training_state"]
    calls = 0
    for row in rows:
        start = row["start_actor_index"]
        assert len(row["samples"]) == 4
        assert [x["actor_step_sha256"] for x in row["samples"]] == [
            sha256(line).hexdigest() for line in actors[start : start + 4]
        ]
        assert sorted(i for b in row["batches"] for i in b["indices"]) == list(range(4))
        for b in row["batches"]:
            assert b["update"] is not None
            assert b["update"]["gradient_sha256"]
            calls += 1
    assert calls == manifest["optimizer_steps"] == receipt.optimizer_steps == 4
    assert _load(root, env, env, receipt.manifest_digest).replay().actor_steps == 4


@pytest.mark.parametrize(
    "change", ["actor", "indices", "batch", "advantage", "update_chain", "missing"]
)
def test_resealed_lineage_is_rejected_before_deserialization(
    trained, monkeypatch, change
):
    root, env, receipt = trained
    manifest = _read_manifest(root)
    path, rows = _lineage(root)
    if change == "actor":
        rows[0]["samples"][0]["actor_step_sha256"] = "f" * 64
    elif change == "indices":
        rows[0]["batches"][0]["indices"][0] = rows[0]["batches"][0]["indices"][1]
    elif change == "batch":
        rows[0]["batches"][0]["batch_digest"] = "f" * 64
    elif change == "advantage":
        rows[0]["samples"][0]["advantage"] += 1
    elif change == "update_chain":
        rows[0]["batches"][0]["update"]["after"]["policy"] = "f" * 64
    else:
        rows.pop()
    raw = b"".join(canonical_json_bytes(r) + b"\n" for r in rows)
    path.write_bytes(raw)
    manifest["lineage"] = {"sha256": sha256(raw).hexdigest(), "bytes": len(raw)}
    pin = _replace_manifest(root, manifest)
    assert pin != receipt.manifest_digest
    _refuse_loader(monkeypatch)
    with pytest.raises(ValueError, match="lineage|actor|batch|rollout|advantage|state"):
        _load(root, env, env, pin)


def test_kl_early_stop_records_unapplied_batch(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.strategies.rl.hyperliquid_bundle import fit_hyperliquid_ppo_bundle

    tape, rules = _tape(prices=(1000,) * 8, fee=F(0))
    env = _env(tape, rules)
    config = replace(_train_config(), n_epochs=4, learning_rate=0.01, target_kl=1e-6)
    root = tmp_path / "early"
    receipt = fit_hyperliquid_ppo_bundle(
        root, env, expected_environment_digest=env.environment_digest, config=config
    )
    _, rows = _lineage(root)
    unused = [b for r in rows for b in r["batches"] if b["update"] is None]
    assert unused
    assert all(b["approx_kl"] > 1.5 * config.target_kl for b in unused)
    assert (
        sum(b["update"] is not None for r in rows for b in r["batches"])
        == receipt.optimizer_steps
    )
    assert _load(root, env, env, receipt.manifest_digest).replay().actor_steps == 6


def test_final_checkpoint_state_matches_lineage_not_only_embedded_metadata(
    trained, monkeypatch
):
    from trade_rl.strategies.rl import hyperliquid_bundle as bundle

    root, env, receipt = trained
    load = bundle._load_policy

    def changed(path):
        model = load(path)
        import torch

        with torch.no_grad():
            next(model.policy.parameters()).add_(0.01)
        return model

    monkeypatch.setattr(bundle, "_load_policy", changed)
    with pytest.raises(ValueError, match="final training state"):
        _load(root, env, env, receipt.manifest_digest)


def test_mutated_sample_after_buffer_read_is_rejected(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.buffers import RolloutBuffer

    from tests.strategies.rl.test_hyperliquid_bundle import _fit, _synthetic_env

    original = RolloutBuffer.get

    def mutate_after_get(self, batch_size=None):
        for sample in original(self, batch_size):
            sample.advantages.add_(1.0)
            yield sample

    monkeypatch.setattr(RolloutBuffer, "get", mutate_after_get)
    root = tmp_path / "bundle"
    with pytest.raises(ValueError, match="minibatch"):
        _fit(root, _synthetic_env())
    assert not root.exists()


def test_optimizer_no_op_is_rejected(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from tests.strategies.rl.test_hyperliquid_bundle import _fit, _synthetic_env

    # Use Torch's real optimizer step-hook decorator around a no-op body.
    def noop(self, closure=None):
        return None

    # Let Adam attach the hook wrapper exactly once during construction.
    monkeypatch.setattr(torch.optim.Adam, "step", noop)
    root = tmp_path / "bundle"
    with pytest.raises(ValueError, match="optimizer lineage.*(state|advance)"):
        _fit(root, _synthetic_env())
    assert not root.exists()


def test_bootstrap_value_must_match_actual_policy_prediction(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm

    from tests.strategies.rl.test_hyperliquid_bundle import _fit, _synthetic_env

    original = OnPolicyAlgorithm.collect_rollouts

    def corrupt_bootstrap(self, *args, **kwargs):
        # The recorder must observe the real predict_values call, not simply
        # accept the supplied bootstrap value and recompute GAE from that.
        original_compute = self.rollout_buffer.compute_returns_and_advantage

        def substitute(last_values, dones):
            return original_compute(last_values + 1, dones)

        self.rollout_buffer.compute_returns_and_advantage = substitute
        try:
            return original(self, *args, **kwargs)
        finally:
            self.rollout_buffer.compute_returns_and_advantage = original_compute

    monkeypatch.setattr(OnPolicyAlgorithm, "collect_rollouts", corrupt_bootstrap)
    root = tmp_path / "bundle"
    with pytest.raises(ValueError, match="bootstrap"):
        _fit(root, _synthetic_env())
    assert not root.exists()


def test_instrumented_training_matches_unmodified_sb3_exactly(tmp_path):
    from io import BytesIO

    torch = pytest.importorskip("torch")
    sb3 = pytest.importorskip("stable_baselines3")
    from trade_rl.strategies.rl.hyperliquid_bundle import (
        _JournalEnv,
        fit_hyperliquid_ppo_bundle,
    )
    from trade_rl.strategies.rl.hyperliquid_optimizer_lineage import training_state

    # Five actor steps per episode, so rollouts cross nonterminal boundaries
    # and include episode resets at different positions.
    env = _env(*_tape(prices=(1000, 1002, 1003, 1006, 1005, 1004, 1004), fee=F(0)))
    config = replace(_train_config(), total_timesteps=12, n_epochs=2)
    root = tmp_path / "traced"
    fit_hyperliquid_ppo_bundle(
        root, env, expected_environment_digest=env.environment_digest, config=config
    )
    torch.set_num_threads(1)
    native = BytesIO()
    wrapped = _JournalEnv(env.fresh(), native, seed=config.reset_seed)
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
    model.learn(total_timesteps=config.total_timesteps)
    assert training_state(model) == _read_manifest(root)["final_training_state"]
    assert native.getvalue() == (root / "journal.jsonl").read_bytes()
    _, rows = _lineage(root)
    assert any(not r["bootstrap_done"] for r in rows)
    assert all(r["epochs"] == 2 for r in rows)
    assert sum(len(r["batches"]) for r in rows) == 12


def test_lineage_work_bound_refused_before_runtime(tmp_path, monkeypatch):
    from tests.strategies.rl.test_hyperliquid_bundle import _synthetic_env
    from trade_rl.strategies.rl import hyperliquid_bundle

    env = _synthetic_env()

    def forbidden(*args, **kwargs):
        pytest.fail("runtime used after oversized lineage request")

    monkeypatch.setattr(hyperliquid_bundle, "_runtime", forbidden)
    root = tmp_path / "too-big"
    with pytest.raises(ValueError, match="lineage work"):
        hyperliquid_bundle.fit_hyperliquid_ppo_bundle(
            root,
            env,
            expected_environment_digest=env.environment_digest,
            config=replace(_train_config(), n_epochs=1000000),
        )
    assert not root.exists()
