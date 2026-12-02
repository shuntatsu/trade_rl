"""Synthetic software verification of product-specific PPO artifact boundaries."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.strategies.rl.test_hyperliquid_gym import _config, _env, _tape
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid
from trade_rl.strategies.rl.portfolio_training import SharedPortfolioPPOConfig


def _train_config():
    return SharedPortfolioPPOConfig(
        total_timesteps=8,
        n_steps=4,
        batch_size=2,
        n_epochs=1,
        reset_seed=1,
        ppo_seed=2,
    )


def _synthetic_env():
    tape, rules = _tape(prices=(1000,) * 6, fee=F(0))
    return _env(tape, rules)


def _fit(root, env):
    from trade_rl.strategies.rl.hyperliquid_bundle import fit_hyperliquid_ppo_bundle

    return fit_hyperliquid_ppo_bundle(
        root,
        env,
        expected_environment_digest=env.environment_digest,
        config=_train_config(),
    )


@pytest.fixture
def trained(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    env = _synthetic_env()
    root = tmp_path / "bundle"
    receipt = _fit(root, env)
    return root, env, receipt


def _load(root, train, evaluation, digest):
    from trade_rl.strategies.rl.hyperliquid_bundle import load_hyperliquid_ppo_bundle

    return load_hyperliquid_ppo_bundle(
        root,
        expected_digest=digest,
        training_env=train,
        evaluation_env=evaluation,
        expected_evaluation_digest=evaluation.environment_digest,
    )


def _read_manifest(root):
    value = strict_json_loads((root / "manifest.json").read_text())
    assert type(value) is dict
    return value


def _replace_manifest(root, manifest):
    (root / "manifest.json").write_bytes(canonical_json_bytes(manifest))
    return content_digest(manifest)


def _refuse_loader(monkeypatch):
    from trade_rl.strategies.rl import hyperliquid_bundle

    def forbidden(*args, **kwargs):
        pytest.fail("unsafe model loader called before verification")

    monkeypatch.setattr(hyperliquid_bundle, "_load_policy", forbidden)


def test_context_recomputed_and_space_drift_refused():
    env = _synthetic_env()
    clone = env.fresh()
    assert env.context_payload() == clone.context_payload()
    assert content_digest(env.context_payload()) == env.environment_digest
    assert env.semantic_payload() == clone.semantic_payload()
    env._grid = ExposureActionGrid(("BTC",), ((-0.5, 0.0, 0.5),))
    with pytest.raises(ValueError, match="context"):
        env.reset()
    env = _synthetic_env()
    env.action_space.nvec[0] = 5
    with pytest.raises(ValueError, match="space"):
        env.reset()


def test_fit_checks_pin_before_creating_destination(tmp_path):
    from trade_rl.strategies.rl.hyperliquid_bundle import fit_hyperliquid_ppo_bundle

    env = _synthetic_env()
    root = tmp_path / "bad"
    with pytest.raises(ValueError, match="digest"):
        fit_hyperliquid_ppo_bundle(
            root, env, expected_environment_digest="f" * 64, config=_train_config()
        )
    assert not root.exists()


def test_real_fit_journal_and_distinct_pinned_evaluation_tape(trained):
    root, train, receipt = trained
    tape, rules = _tape(prices=(1000, 1000, 1005, 1010, 1010, 1010), fee=F(0))
    evaluation = _env(tape, rules)
    assert train.environment_digest != evaluation.environment_digest
    assert train.semantic_payload() == evaluation.semantic_payload()
    assert receipt.actor_steps == 8 and receipt.completed_episodes == 2
    loaded = _load(root, train, evaluation, receipt.manifest_digest)
    result = loaded.replay()
    assert result.environment_digest == evaluation.environment_digest
    assert result.terminal_account_digest
    assert result.actor_steps == 4
    assert result.total_reward == F(result.final_equity_quote - 1000, 1000)
    assert result == loaded.replay()
    assert not train._session and not evaluation._session
    with pytest.raises(FileExistsError):
        _fit(root, train)


@pytest.mark.parametrize(
    "change", ["grid", "risk", "leverage", "capital", "training_tape"]
)
def test_same_shape_semantic_drift_precedes_model_deserialization(
    trained, monkeypatch, change
):
    root, train, receipt = trained
    tape, rules = _tape(prices=(1000,) * 6, fee=F(0))
    eval_env = _env(tape, rules)
    if change == "grid":
        eval_env = _env(
            tape, rules, grid=ExposureActionGrid(("BTC",), ((-0.5, 0.0, 0.5),))
        )
    elif change == "risk":
        config = _config()
        eval_env = _env(
            tape,
            rules,
            config=replace(
                config, risk_config=replace(config.risk_config, max_turnover=1.5)
            ),
        )
    elif change == "leverage":
        eval_env = _env(tape, rules, config=replace(_config(), selected_leverages=(4,)))
    elif change == "capital":
        eval_env = _env(tape, rules, config=replace(_config(), initial_wallet=F(2000)))
    else:
        train = _env(*_tape(prices=(1001,) * 6, fee=F(0)))
    _refuse_loader(monkeypatch)
    with pytest.raises(ValueError, match="context|semantics|digest"):
        _load(root, train, eval_env, receipt.manifest_digest)


def test_tampered_journal_even_resealed_is_replayed_before_deserialization(
    trained, monkeypatch
):
    from hashlib import sha256

    root, train, receipt = trained
    manifest = _read_manifest(root)
    path = root / "journal.jsonl"
    lines = path.read_bytes().splitlines()
    row = strict_json_loads(lines[0].decode())
    row["step_receipt"]["reward"] = "123"
    lines[0] = canonical_json_bytes(row)
    raw = b"\n".join(lines) + b"\n"
    path.write_bytes(raw)
    manifest["journal"]["sha256"] = sha256(raw).hexdigest()
    manifest["journal"]["bytes"] = len(raw)
    pin = _replace_manifest(root, manifest)
    _refuse_loader(monkeypatch)
    with pytest.raises(ValueError, match="journal"):
        _load(root, train, train, pin)


def test_corrupt_policy_rejected_before_loader(trained, monkeypatch):
    root, train, receipt = trained
    (root / "policy.zip").write_bytes(b"tampered")
    _refuse_loader(monkeypatch)
    with pytest.raises(ValueError):
        _load(root, train, train, receipt.manifest_digest)


def test_wrong_manifest_pin_and_extra_member_refused(trained, monkeypatch):
    root, train, receipt = trained
    _refuse_loader(monkeypatch)
    with pytest.raises(ValueError, match="digest"):
        _load(root, train, train, "f" * 64)
    (root / "extra").write_text("not part of bundle")
    with pytest.raises(ValueError, match="roster"):
        _load(root, train, train, receipt.manifest_digest)


def test_symlinked_policy_refused(trained, monkeypatch, tmp_path):
    root, train, receipt = trained
    original = tmp_path / "copy.zip"
    (root / "policy.zip").rename(original)
    try:
        (root / "policy.zip").symlink_to(original)
    except OSError:
        pytest.skip("symlink creation unavailable")
    _refuse_loader(monkeypatch)
    with pytest.raises(ValueError, match="symlink|regular"):
        _load(root, train, train, receipt.manifest_digest)


def test_wrong_same_shape_checkpoint_even_resealed_refused(trained, tmp_path):
    from hashlib import sha256

    root, train, receipt = trained
    other = _env(*_tape(prices=(1000, 1001, 1001, 1001, 1001, 1001), fee=F(0)))
    other_root = tmp_path / "other"
    _fit(other_root, other)
    policy = (other_root / "policy.zip").read_bytes()
    (root / "policy.zip").write_bytes(policy)
    manifest = _read_manifest(root)
    manifest["policy"] = {"sha256": sha256(policy).hexdigest(), "bytes": len(policy)}
    pin = _replace_manifest(root, manifest)
    assert pin != receipt.manifest_digest
    with pytest.raises(ValueError, match="binding"):
        _load(root, train, train, pin)


def test_runtime_and_source_mismatch_before_loader(trained, monkeypatch):
    root, train, receipt = trained
    manifest = _read_manifest(root)
    manifest["source_runtime"]["runtime"]["torch"] = "other"
    pin = _replace_manifest(root, manifest)
    assert pin != receipt.manifest_digest
    _refuse_loader(monkeypatch)
    with pytest.raises(ValueError, match="source/runtime"):
        _load(root, train, train, pin)


def test_insufficient_episode_training_never_publishes(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.strategies.rl.hyperliquid_bundle import fit_hyperliquid_ppo_bundle

    env = _env(*_tape(prices=(1000,) * 20, fee=F(0)))
    root = tmp_path / "incomplete"
    with pytest.raises(ValueError, match="settled episode"):
        fit_hyperliquid_ppo_bundle(
            root,
            env,
            expected_environment_digest=env.environment_digest,
            config=_train_config(),
        )
    assert not root.exists()
    assert not list(tmp_path.iterdir())


def test_evaluation_pin_mismatch_before_model_read(trained, monkeypatch):
    from trade_rl.strategies.rl.hyperliquid_bundle import load_hyperliquid_ppo_bundle

    root, train, receipt = trained
    _refuse_loader(monkeypatch)
    with pytest.raises(ValueError, match="digest"):
        load_hyperliquid_ppo_bundle(
            root,
            expected_digest=receipt.manifest_digest,
            training_env=train,
            evaluation_env=train,
            expected_evaluation_digest="f" * 64,
        )
