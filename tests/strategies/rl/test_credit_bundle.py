"""Synthetic credit PPO bundle, exact receipt and unsafe-load boundaries."""

import hashlib
from dataclasses import replace

import pytest

from tests.simulation.test_credit_event import DAY
from tests.simulation.test_credit_target_session import _tape
from tests.strategies.rl.test_credit_gym import _env
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts.credit_tape import CreditEventTape
from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid
from trade_rl.strategies.rl.portfolio_training import SharedPortfolioPPOConfig


def _config():
    return SharedPortfolioPPOConfig(
        total_timesteps=8, n_steps=4, batch_size=2, n_epochs=1, reset_seed=1, ppo_seed=2
    )


def _later():
    tape, policy, limits = _tape(count=6, prices=(100,) * 6)
    tape = CreditEventTape(
        tuple(
            replace(
                e,
                timestamp_ns=e.timestamp_ns + 20 * DAY,
                available_at_ns=e.available_at_ns + 20 * DAY,
            )
            for e in tape.events
        )
    )
    return _env(tape, policy, limits)


def _fit(root, env):
    from trade_rl.strategies.rl.credit_bundle import fit_credit_ppo_bundle

    return fit_credit_ppo_bundle(
        root, env, expected_environment_digest=env.environment_digest, config=_config()
    )


def _load(root, train, evaluation, digest):
    from trade_rl.strategies.rl.credit_bundle import load_credit_ppo_bundle

    return load_credit_ppo_bundle(
        root,
        expected_digest=digest,
        training_env=train,
        evaluation_env=evaluation,
        expected_evaluation_digest=evaluation.environment_digest,
    )


def test_bad_pin_and_weight_semantics_fail_before_fit(tmp_path):
    from trade_rl.strategies.rl.credit_bundle import fit_credit_ppo_bundle

    env = _env()
    root = tmp_path / "bundle"
    with pytest.raises(ValueError, match="digest"):
        fit_credit_ppo_bundle(
            root, env, expected_environment_digest="f" * 64, config=_config()
        )
    assert not root.exists()


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    tape, policy, limits = _tape(count=6, prices=(100,) * 6)
    train = _env(tape, policy, limits)
    root = tmp_path_factory.mktemp("credit-bundle") / "bundle"
    receipt = _fit(root, train)
    return root, train, receipt


def test_real_credit_bundle_fit_and_verified_later_replay(bundle):
    root, train, receipt = bundle
    assert receipt.actor_steps == 8 and receipt.completed_episodes == 2
    assert receipt.optimizer_steps == 4
    evaluation = _later()
    loaded = _load(root, train, evaluation, receipt.manifest_digest)
    replay = loaded.replay()
    assert (
        replay.comparable and replay.environment_digest == evaluation.environment_digest
    )
    assert replay.total_reward == (replay.final_equity_quote - 1000) / 1000
    assert replay.manifest_digest == receipt.manifest_digest
    assert loaded.replay().digest == replay.digest
    assert train._session is None and evaluation._session is None
    with pytest.raises(FileExistsError):
        _fit(root, train)


@pytest.mark.parametrize(
    "change", ["manifest", "journal", "lineage", "policy", "overlap", "grid", "extra"]
)
def test_rejects_tampering_before_checkpoint_load(
    bundle, tmp_path, monkeypatch, change
):
    import shutil

    from trade_rl.strategies.rl import credit_bundle

    source, train, receipt = bundle
    root = tmp_path / "copy"
    shutil.copytree(source, root)
    digest = receipt.manifest_digest
    evaluation = _later()
    if change == "manifest":
        digest = "f" * 64
    elif change in ("journal", "lineage", "policy"):
        file = root / ("policy.zip" if change == "policy" else change + ".jsonl")
        raw = file.read_bytes()
        if change == "policy":
            file.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        else:
            rows = [strict_json_loads(line.decode()) for line in raw.splitlines()]
            if change == "journal":
                rows[0]["reward"] += 0.125
            else:
                # Preserve valid JSON, roster and byte-level identity; the
                # lineage verifier must reject a changed recorded rollout.
                rows[0]["start_actor_index"] += 1
            file.write_bytes(
                b"".join(canonical_json_bytes(row) + b"\n" for row in rows)
            )
        if change != "policy":
            # Reseal canonical JSON, not just a malformed byte stream.
            m = strict_json_loads((root / "manifest.json").read_text())
            m[change] = {
                "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                "bytes": file.stat().st_size,
            }
            (root / "manifest.json").write_bytes(canonical_json_bytes(m))
            digest = content_digest(m)
    elif change == "overlap":
        evaluation = train
    elif change == "grid":
        tape, policy, limits = _tape(count=6)
        tape = CreditEventTape(
            tuple(
                replace(
                    e,
                    timestamp_ns=e.timestamp_ns + 20 * DAY,
                    available_at_ns=e.available_at_ns + 20 * DAY,
                )
                for e in tape.events
            )
        )
        evaluation = _env(
            tape,
            policy,
            limits,
            grid=ExposureActionGrid(
                ("AAA", "BBB"), ((-0.25, 0.0, 0.25), (-0.5, -0.25, 0.0, 0.25, 0.5))
            ),
        )
    else:
        (root / "unexpected").write_text("x")
    monkeypatch.setattr(
        credit_bundle,
        "_load_policy",
        lambda *a: pytest.fail("unsafe model deserialization before checks"),
    )
    with pytest.raises((ValueError, OSError)):
        _load(root, train, evaluation, digest)


def test_bundle_readonly_admission_and_config_pin(bundle, monkeypatch):
    from trade_rl.strategies.rl import credit_bundle

    root, train, receipt = bundle
    evaluation = _later()
    monkeypatch.setattr(
        credit_bundle,
        "_load_policy",
        lambda *a: pytest.fail("read-only admission deserialized"),
    )
    kwargs = dict(
        expected_digest=receipt.manifest_digest,
        training_env=train,
        evaluation_env=evaluation,
        expected_evaluation_digest=evaluation.environment_digest,
    )
    credit_bundle.verify_credit_ppo_bundle_inputs(
        root, **kwargs, expected_training_config=_config()
    )
    with pytest.raises(ValueError, match="registered training"):
        credit_bundle.verify_credit_ppo_bundle_inputs(
            root, **kwargs, expected_training_config=replace(_config(), ppo_seed=11)
        )


def test_failed_fit_without_complete_episode_does_not_publish(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.strategies.rl.credit_bundle import fit_credit_ppo_bundle

    tape, policy, limits = _tape(count=12)
    train = _env(tape, policy, limits)
    root = tmp_path / "bundle"
    with pytest.raises(ValueError, match="completion"):
        fit_credit_ppo_bundle(
            root,
            train,
            expected_environment_digest=train.environment_digest,
            config=replace(_config(), total_timesteps=4),
        )
    assert not root.exists()
    assert not list(tmp_path.glob(".bundle.staging-*"))


def test_resealed_checkpoint_from_another_real_fit_is_not_accepted(bundle, tmp_path):
    import shutil

    from trade_rl.strategies.rl.credit_bundle import fit_credit_ppo_bundle

    source, train, receipt = bundle
    other = tmp_path / "other"
    fit_credit_ppo_bundle(
        other,
        train,
        expected_environment_digest=train.environment_digest,
        config=replace(_config(), ppo_seed=19),
    )
    root = tmp_path / "copy"
    shutil.copytree(source, root)
    shutil.copyfile(other / "policy.zip", root / "policy.zip")
    manifest = strict_json_loads((root / "manifest.json").read_text())
    raw = (root / "policy.zip").read_bytes()
    manifest["policy"] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    (root / "manifest.json").write_bytes(canonical_json_bytes(manifest))
    with pytest.raises(ValueError, match="contract|binding|state"):
        _load(root, train, _later(), content_digest(manifest))


def test_frozen_policy_refuses_changed_loaded_parameters(bundle):
    root, train, receipt = bundle
    loaded = _load(root, train, _later(), receipt.manifest_digest)
    import torch

    with torch.no_grad():
        next(loaded._model.policy.parameters()).add_(1.0)
    with pytest.raises(ValueError, match="frozen"):
        loaded.replay()


def test_journal_short_write_poisoning_preserves_native_commit():
    import io

    from trade_rl.strategies.rl.credit_training_journal import CreditJournalEnv

    class ShortWriter(io.BytesIO):
        def write(self, value):
            return 0

    env = _env()
    wrapped = CreditJournalEnv(env, ShortWriter(), seed=1)
    wrapped.reset()
    with pytest.raises(OSError, match="short write"):
        wrapped.step([0, 0])
    assert env.state.account.mark_index == 1
    assert wrapped.actor_steps == 0 and wrapped.latest_fact is None
    with pytest.raises(RuntimeError):
        wrapped.step([0, 0])
    with pytest.raises(RuntimeError):
        wrapped.reset()


@pytest.mark.parametrize("entry", ["load", "verify"])
def test_credit_source_drift_during_native_evidence_is_refused_before_deserialization(
    bundle, monkeypatch, entry
):
    from trade_rl.strategies.rl import credit_bundle as api

    root, train, receipt = bundle
    evaluation = _later()
    original = api._verify_training_evidence
    drift = api.source_runtime() | {"unexpected_change": True}

    def verify_with_drift(*args):
        original(*args)
        monkeypatch.setattr(api, "source_runtime", lambda: drift)

    monkeypatch.setattr(api, "_verify_training_evidence", verify_with_drift)
    monkeypatch.setattr(
        api,
        "_load_policy",
        lambda *args: pytest.fail("deserialized after source drift"),
    )
    method = (
        api.load_credit_ppo_bundle
        if entry == "load"
        else api.verify_credit_ppo_bundle_inputs
    )
    with pytest.raises(ValueError, match="source/runtime"):
        method(
            root,
            expected_digest=receipt.manifest_digest,
            training_env=train,
            evaluation_env=evaluation,
            expected_evaluation_digest=evaluation.environment_digest,
        )


@pytest.mark.parametrize("entry", ["load", "verify"])
def test_credit_source_drift_during_verified_copy_is_refused(
    bundle, monkeypatch, entry
):
    from contextlib import contextmanager

    from trade_rl.strategies.rl import credit_bundle as api

    root, train, receipt = bundle
    evaluation = _later()
    original = api.verified_private_copy
    drift = api.source_runtime() | {"unexpected_change": True}

    @contextmanager
    def copy_with_drift(*args, **kwargs):
        with original(*args, **kwargs) as path:
            monkeypatch.setattr(api, "source_runtime", lambda: drift)
            yield path

    monkeypatch.setattr(api, "verified_private_copy", copy_with_drift)
    monkeypatch.setattr(
        api,
        "_load_policy",
        lambda *args: pytest.fail("deserialized after source drift"),
    )
    method = (
        api.load_credit_ppo_bundle
        if entry == "load"
        else api.verify_credit_ppo_bundle_inputs
    )
    with pytest.raises(ValueError, match="source/runtime"):
        method(
            root,
            expected_digest=receipt.manifest_digest,
            training_env=train,
            evaluation_env=evaluation,
            expected_evaluation_digest=evaluation.environment_digest,
        )


def test_credit_source_drift_during_checkpoint_load_is_refused(bundle, monkeypatch):
    from trade_rl.strategies.rl import credit_bundle as api

    root, train, receipt = bundle
    original = api._load_policy
    drift = api.source_runtime() | {"unexpected_change": True}

    def load_with_drift(path):
        model = original(path)
        monkeypatch.setattr(api, "source_runtime", lambda: drift)
        return model

    monkeypatch.setattr(api, "_load_policy", load_with_drift)
    with pytest.raises(ValueError, match="source/runtime"):
        _load(root, train, _later(), receipt.manifest_digest)


@pytest.mark.parametrize("when", ["before", "during"])
def test_credit_frozen_source_drift_is_refused(bundle, monkeypatch, when):
    from trade_rl.strategies.rl import credit_bundle as api

    root, train, receipt = bundle
    loaded = _load(root, train, _later(), receipt.manifest_digest)
    drift = api.source_runtime() | {"unexpected_change": True}
    if when == "before":
        monkeypatch.setattr(api, "source_runtime", lambda: drift)
        monkeypatch.setattr(
            api,
            "replay_credit_actor",
            lambda *args, **kw: pytest.fail("replay started after source drift"),
        )
    else:
        original = api.replay_credit_actor

        def replay_with_drift(*args, **kwargs):
            result = original(*args, **kwargs)
            monkeypatch.setattr(api, "source_runtime", lambda: drift)
            return result

        monkeypatch.setattr(api, "replay_credit_actor", replay_with_drift)
    with pytest.raises(ValueError, match="source/runtime"):
        loaded.replay()


def test_credit_fit_source_drift_during_final_evidence_does_not_publish(
    tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.strategies.rl import credit_bundle as api

    train = _env(*_tape(count=6))
    root = tmp_path / "bundle"
    original = api._verify_training_evidence
    drift = api.source_runtime() | {"unexpected_change": True}

    def verify_with_drift(*args):
        original(*args)
        monkeypatch.setattr(api, "source_runtime", lambda: drift)

    monkeypatch.setattr(api, "_verify_training_evidence", verify_with_drift)
    with pytest.raises(ValueError, match="source/runtime"):
        _fit(root, train)
    assert not root.exists()
    assert not list(tmp_path.glob(".bundle.staging-*"))


@pytest.mark.parametrize("entry", ["load", "verify"])
def test_credit_environment_drift_during_verified_copy_is_refused(
    bundle, monkeypatch, entry
):
    from contextlib import contextmanager

    from trade_rl.strategies.rl import credit_bundle as api

    root, train, receipt = bundle
    evaluation = _later()
    original = api.verified_private_copy

    @contextmanager
    def copy_with_drift(*args, **kwargs):
        with original(*args, **kwargs) as path:
            # Actual environment identity mutation, not an altered receipt or
            # a replacement validator.
            monkeypatch.setattr(evaluation, "_expected_tape_digest", "f" * 64)
            yield path

    monkeypatch.setattr(api, "verified_private_copy", copy_with_drift)
    monkeypatch.setattr(
        api,
        "_load_policy",
        lambda *args: pytest.fail("deserialized after environment drift"),
    )
    method = (
        api.load_credit_ppo_bundle
        if entry == "load"
        else api.verify_credit_ppo_bundle_inputs
    )
    with pytest.raises(ValueError, match="context drift|environment digest"):
        method(
            root,
            expected_digest=receipt.manifest_digest,
            training_env=train,
            evaluation_env=evaluation,
            expected_evaluation_digest=evaluation.environment_digest,
        )


def test_credit_manifest_short_write_does_not_publish(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from contextlib import contextmanager
    from pathlib import Path

    train = _env(*_tape(count=6))
    root = tmp_path / "bundle"
    original = Path.open

    class ShortManifest:
        def __init__(self, stream):
            self.stream = stream

        def write(self, data):
            return self.stream.write(data[:-1])

    @contextmanager
    def short_open(path, *args, **kwargs):
        with original(path, *args, **kwargs) as stream:
            yield ShortManifest(stream)

    def open_file(path, *args, **kwargs):
        if path.name == "manifest.json" and args == ("xb",):
            return short_open(path, *args, **kwargs)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_file)
    with pytest.raises(OSError, match="manifest short write"):
        _fit(root, train)
    assert not root.exists()
    assert not list(tmp_path.glob(".bundle.staging-*"))
