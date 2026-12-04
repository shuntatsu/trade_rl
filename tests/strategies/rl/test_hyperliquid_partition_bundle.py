"""Synthetic partition PPO bundle, provenance and replay boundaries."""

import hashlib
from dataclasses import replace
from fractions import Fraction as F

import pytest

from tests.simulation.test_hyperliquid_local_account import HOUR
from tests.simulation.test_hyperliquid_partition_episode import _opening
from tests.strategies.rl.test_hyperliquid_partition_gym import _env
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts.event_tape import HyperliquidEventTape
from trade_rl.strategies.rl.portfolio_training import SharedPortfolioPPOConfig


def _config():
    return SharedPortfolioPPOConfig(
        total_timesteps=8, n_steps=4, batch_size=2, n_epochs=1, reset_seed=1, ppo_seed=2
    )


def _later(*, change=None):
    opening, tape, p = _opening(count=4)
    if change == "allocation":
        p = replace(p, isolated_allocations=(("BTC", F(410)),))
    elif change == "rules":
        p = replace(p, rules=replace(p.rules, valid_until_ns=6 * HOUR))
    # Later timestamps remain within the independently pinned rule validity window.
    p = replace(p, dataset_id="c" * 64)
    delta = HOUR
    events = tuple(
        replace(
            e,
            dataset_id=p.dataset_id,
            rules_digest=p.rules.digest,
            timestamp_ns=e.timestamp_ns + delta,
            available_at_ns=e.available_at_ns + delta,
            funding=tuple(
                replace(f, dataset_id=p.dataset_id, timestamp_ns=f.timestamp_ns + delta)
                for f in e.funding
            ),
        )
        for e in tape.events
    )
    t = HyperliquidEventTape(events)
    return _env(
        type(opening).open(
            t, p, expected_tape_digest=t.digest, expected_policy_digest=p.digest
        )
    )


def _fit(root, env, config=None):
    from trade_rl.strategies.rl.hyperliquid_partition_bundle import (
        fit_hyperliquid_partition_ppo_bundle,
    )

    return fit_hyperliquid_partition_ppo_bundle(
        root,
        env,
        expected_environment_digest=env.environment_digest,
        config=config or _config(),
    )


def _load(root, train, evaluation, digest):
    from trade_rl.strategies.rl.hyperliquid_partition_bundle import (
        load_hyperliquid_partition_ppo_bundle,
    )

    return load_hyperliquid_partition_ppo_bundle(
        root,
        expected_digest=digest,
        training_env=train,
        evaluation_env=evaluation,
        expected_evaluation_digest=evaluation.environment_digest,
        expected_training_config=_config(),
    )


def test_bundle_bad_pin_rejected_before_fit(tmp_path):
    from trade_rl.strategies.rl.hyperliquid_partition_bundle import (
        fit_hyperliquid_partition_ppo_bundle,
    )

    root = tmp_path / "bundle"
    with pytest.raises(ValueError, match="digest"):
        fit_hyperliquid_partition_ppo_bundle(
            root, _env(), expected_environment_digest="f" * 64, config=_config()
        )
    assert not root.exists()


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    train = _env()
    root = tmp_path_factory.mktemp("partition-bundle") / "bundle"
    return root, train, _fit(root, train)


def test_real_partition_bundle_fit_verified_later_replay(bundle):
    root, train, receipt = bundle
    assert receipt.actor_steps == 8 and receipt.completed_episodes == 4
    assert receipt.optimizer_steps == 4
    evaluation = _later()
    loaded = _load(root, train, evaluation, receipt.manifest_digest)
    result = loaded.replay()
    assert result.comparable
    assert result.manifest_digest == receipt.manifest_digest
    assert result.environment_digest == evaluation.environment_digest
    assert result.total_reward == (result.final_equity_quote - 1000) / 1000
    assert loaded.replay().digest == result.digest
    assert train._episode is None and evaluation._episode is None
    with pytest.raises(FileExistsError):
        _fit(root, train)


@pytest.mark.parametrize(
    "change",
    [
        "manifest",
        "journal",
        "lineage",
        "policy",
        "overlap",
        "allocation",
        "rules",
        "source",
        "extra",
    ],
)
def test_hyperliquid_partition_bundle_refuses_tampering_before_deserialization(
    bundle, tmp_path, monkeypatch, change
):
    import shutil

    from trade_rl.strategies.rl import hyperliquid_partition_bundle as api

    source, train, receipt = bundle
    root = tmp_path / "copy"
    shutil.copytree(source, root)
    evaluation = _later()
    digest = receipt.manifest_digest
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
                rows[0]["start_actor_index"] += 1
            file.write_bytes(
                b"".join(canonical_json_bytes(row) + b"\n" for row in rows)
            )
            m = strict_json_loads((root / "manifest.json").read_text())
            m[change] = {
                "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                "bytes": file.stat().st_size,
            }
            (root / "manifest.json").write_bytes(canonical_json_bytes(m))
            digest = content_digest(m)
    elif change == "overlap":
        evaluation = train
    elif change in ("allocation", "rules"):
        evaluation = _later(change=change)
    elif change == "source":
        m = strict_json_loads((root / "manifest.json").read_text())
        m["source_runtime"]["sources"][0]["sha256"] = "f" * 64
        (root / "manifest.json").write_bytes(canonical_json_bytes(m))
        digest = content_digest(m)
    else:
        (root / "extra").write_text("x")
    monkeypatch.setattr(
        api, "_load_policy", lambda *a: pytest.fail("unsafe load before verification")
    )
    with pytest.raises((ValueError, OSError)):
        _load(root, train, evaluation, digest)


def test_readonly_bundle_inputs_and_registered_config(bundle, monkeypatch):
    from trade_rl.strategies.rl import hyperliquid_partition_bundle as api

    root, train, receipt = bundle
    evaluation = _later()
    monkeypatch.setattr(
        api, "_load_policy", lambda *a: pytest.fail("read-only admission deserialized")
    )
    kwargs = dict(
        expected_digest=receipt.manifest_digest,
        training_env=train,
        evaluation_env=evaluation,
        expected_evaluation_digest=evaluation.environment_digest,
    )
    api.verify_hyperliquid_partition_ppo_bundle_inputs(
        root, **kwargs, expected_training_config=_config()
    )
    with pytest.raises(ValueError, match="registered training"):
        api.verify_hyperliquid_partition_ppo_bundle_inputs(
            root, **kwargs, expected_training_config=replace(_config(), ppo_seed=11)
        )


def test_bundle_frozen_model_mutation_refused(bundle):
    import torch

    root, train, receipt = bundle
    frozen = _load(root, train, _later(), receipt.manifest_digest)
    with torch.no_grad():
        next(frozen._model.policy.parameters()).add_(1.0)
    with pytest.raises(ValueError, match="frozen"):
        frozen.replay()


def test_resealed_checkpoint_from_other_fit_rejected(bundle, tmp_path):
    import shutil

    source, train, receipt = bundle
    other = tmp_path / "other"
    _fit(other, train, replace(_config(), ppo_seed=19))
    root = tmp_path / "copy"
    shutil.copytree(source, root)
    shutil.copyfile(other / "policy.zip", root / "policy.zip")
    manifest = strict_json_loads((root / "manifest.json").read_text())
    raw = (root / "policy.zip").read_bytes()
    manifest["policy"] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    (root / "manifest.json").write_bytes(canonical_json_bytes(manifest))
    with pytest.raises(ValueError, match="contract|binding|state"):
        _load(root, train, _later(), content_digest(manifest))


def test_training_journal_short_write_poisoning():
    import io

    from trade_rl.strategies.rl.hyperliquid_partition_training_journal import (
        HyperliquidPartitionJournalEnv,
    )

    class ShortWriter(io.BytesIO):
        def write(self, value):
            return 0

    env = _env()
    wrapped = HyperliquidPartitionJournalEnv(env, ShortWriter(), seed=1)
    wrapped.reset()
    with pytest.raises(OSError, match="short write"):
        wrapped.step([0, 0])
    assert env.episode.session.portfolio.mark_index == 1
    assert wrapped.actor_steps == 0 and wrapped.latest_fact is None
    with pytest.raises(RuntimeError):
        wrapped.step([0, 0])
    with pytest.raises(RuntimeError):
        wrapped.reset()


def test_incomplete_replay_retains_scope_debt_and_refuses_comparison():
    from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid
    from trade_rl.strategies.rl.hyperliquid_partition_env import (
        IncompleteHyperliquidPartitionSettlement,
    )
    from trade_rl.strategies.rl.hyperliquid_partition_replay import (
        replay_hyperliquid_partition_actor,
    )

    opening, _, _ = _opening(changes={2: {"btc": F(500)}})
    env = _env(
        opening,
        grid=ExposureActionGrid(("BTC", "ETH"), ((-1.0, 0.0, 1.0), (-0.5, 0.0, 0.5))),
    )
    actions = iter(([3, 2], [0, 0]))
    r = replay_hyperliquid_partition_actor(env, lambda _: next(actions))
    assert r.full_window and not r.comparable and not r.settlement_complete
    assert r.final_equity_quote == 500 and r.total_reward == -F(1, 2)
    scopes = r.terminal_state_payload["session"]["portfolio"]["scopes"]
    # Wallet is derived by the native account owner, not a redundant serialized balance.
    from trade_rl.simulation.product_accounts.futures import FuturesAccount

    wallet = scopes[1]["state"]["account"]
    assert (
        FuturesAccount.from_payload(
            wallet, expected_digest=content_digest(wallet)
        ).wallet_quote
        == -100
    )
    actions = iter(([3, 2], [0, 0]))
    with pytest.raises(IncompleteHyperliquidPartitionSettlement):
        replay_hyperliquid_partition_actor(
            env, lambda _: next(actions), require_settled=True
        )
    assert env._episode is None


def test_failed_fit_with_incomplete_settlement_never_publishes(tmp_path):
    from trade_rl.strategies.rl.hyperliquid_partition_env import (
        IncompleteHyperliquidPartitionSettlement,
    )

    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    opening, _, _ = _opening(
        count=4,
        changes={
            2: {"btc_capacity": F(0), "eth_capacity": F(0)},
            3: {"btc_capacity": F(0), "eth_capacity": F(0)},
        },
    )
    env = _env(opening, reserve=2)
    root = tmp_path / "bundle"
    with pytest.raises(IncompleteHyperliquidPartitionSettlement):
        _fit(root, env)
    assert not root.exists()
    assert not list(tmp_path.glob(".bundle.staging-*"))


def test_real_published_partition_bundle_with_independent_dataset_pins(tmp_path):
    import numpy as np

    from tests.evaluation.test_hyperliquid_dataset_binding import _inputs, _rebind
    from tests.simulation.test_hyperliquid_partition_risk import _config as weights
    from trade_rl.data import publish_market_dataset_artifact
    from trade_rl.evaluation.hyperliquid_dataset import (
        build_published_hyperliquid_collateral_session,
        hyperliquid_tape_provenance,
    )
    from trade_rl.simulation.product_accounts.isolated import (
        HyperliquidCollateralPolicy,
    )
    from trade_rl.simulation.stateful.hyperliquid_partition_episode import (
        HyperliquidPartitionEpisodeConfig,
    )
    from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid
    from trade_rl.strategies.rl.hyperliquid_partition_env import (
        HyperliquidPartitionGymEnv,
    )

    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    config = HyperliquidPartitionEpisodeConfig(weights(fee=F(1, 1000)), 1)
    grid = ExposureActionGrid(("BTC",), ((-0.5, 0.0, 0.5),))

    def published_env(root, shift):
        ds, t, rules = _inputs()
        if shift:
            t = HyperliquidEventTape(
                tuple(
                    replace(
                        e,
                        timestamp_ns=e.timestamp_ns + shift,
                        available_at_ns=e.available_at_ns + shift,
                        funding=tuple(
                            replace(f, timestamp_ns=f.timestamp_ns + shift)
                            for f in e.funding
                        ),
                    )
                    for e in t.events
                )
            )
            ds = replace(
                ds,
                timestamps=ds.timestamps + np.timedelta64(shift, "ns"),
                available_at=ds.available_at + np.timedelta64(shift, "ns"),
                identity_payload_json=None,
            ).with_content_identity(hyperliquid_tape_provenance(t))
            t = _rebind(t, ds.dataset_id)
        a = publish_market_dataset_artifact(root, ds)
        p = HyperliquidCollateralPolicy(
            rules, ds.dataset_id, F(1000), (5,), (("BTC", F(400)),)
        )
        opening = build_published_hyperliquid_collateral_session(
            dataset_artifact_root=a.root,
            expected_dataset_artifact_digest=a.artifact_digest,
            tape_payload=t.payload(),
            expected_tape_digest=t.digest,
            policy=p,
            expected_policy_digest=p.digest,
        )
        return (
            HyperliquidPartitionGymEnv(opening, config=config, exposure_grid=grid),
            a,
            p,
        )

    train, a, p = published_env(tmp_path / "train", 0)
    later, b, q = published_env(tmp_path / "eval", 2 * HOUR)
    assert a.artifact_digest != b.artifact_digest and p.dataset_id != q.dataset_id
    assert train.semantic_payload() == later.semantic_payload()
    root = tmp_path / "bundle"
    receipt = _fit(root, train)
    r = _load(root, train, later, receipt.manifest_digest).replay()
    assert r.comparable and r.total_reward == (r.final_equity_quote - 1000) / 1000
    assert (
        r.terminal_state_payload["session"]["published_dataset_artifact_digest"]
        == b.artifact_digest
    )
    raw = HyperliquidPartitionGymEnv(
        replace(later._opening, published_dataset_artifact_digest=None),
        config=config,
        exposure_grid=grid,
    )
    assert raw.time_window_ns == later.time_window_ns
    with pytest.raises(ValueError, match="semantics"):
        _load(root, train, raw, receipt.manifest_digest)


def test_bundle_rejects_symlinked_parent_before_deserialization(
    bundle, tmp_path, monkeypatch
):
    import os

    from trade_rl.strategies.rl import hyperliquid_partition_bundle as api

    if os.name == "nt":
        pytest.skip("symlink creation may require Windows developer mode")
    root, train, receipt = bundle
    alias = tmp_path / "alias"
    alias.symlink_to(root.parent, target_is_directory=True)
    monkeypatch.setattr(
        api,
        "_load_policy",
        lambda *a: pytest.fail("unsafe load before path verification"),
    )
    with pytest.raises(ValueError, match="regular"):
        _load(alias / root.name, train, _later(), receipt.manifest_digest)


def test_source_drift_during_checkpoint_load_is_rejected(bundle, monkeypatch):
    from trade_rl.strategies.rl import hyperliquid_partition_bundle as api

    root, train, receipt = bundle
    original = api._load_policy
    source = api.source_runtime

    def drift(path):
        model = original(path)
        monkeypatch.setattr(
            api, "source_runtime", lambda: source() | {"unexpected_change": True}
        )
        return model

    monkeypatch.setattr(api, "_load_policy", drift)
    with pytest.raises(ValueError, match="source/runtime"):
        _load(root, train, _later(), receipt.manifest_digest)


def test_frozen_source_drift_before_replay_is_rejected(bundle, monkeypatch):
    from trade_rl.strategies.rl import hyperliquid_partition_bundle as api

    root, train, receipt = bundle
    frozen = _load(root, train, _later(), receipt.manifest_digest)
    source = api.source_runtime
    monkeypatch.setattr(
        api, "source_runtime", lambda: source() | {"unexpected_change": True}
    )
    with pytest.raises(ValueError, match="frozen source/runtime"):
        frozen.replay()


def test_partition_replay_classifies_untrusted_json_projection():
    from trade_rl.strategies.rl.hyperliquid_partition_replay import (
        replay_hyperliquid_partition_actor,
    )

    r = replay_hyperliquid_partition_actor(_env(), lambda _: [2, 2])
    nested = b"[" * 20000 + b"0" + b"]" * 20000
    for corrupted in (
        replace(r, terminal_state_bytes=nested),
        replace(r, step_receipts=(b"[]",)),
        replace(r, step_receipts=(nested,)),
    ):
        with pytest.raises(ValueError):
            _ = corrupted.digest


@pytest.mark.parametrize("entry", ["load", "verify"])
@pytest.mark.parametrize(
    "boundary", ["evidence_environment", "copy_source", "copy_environment", "copy_exit"]
)
def test_bundle_rechecks_bound_inputs_at_verified_copy(
    bundle, monkeypatch, entry, boundary
):
    from contextlib import contextmanager

    from trade_rl.strategies.rl import hyperliquid_partition_bundle as api

    root, train, receipt = bundle
    evaluation = _later()
    pin = evaluation.environment_digest
    source = api.source_runtime
    verify = api._verify_training_evidence
    copy = api.verified_private_copy

    def change_source():
        monkeypatch.setattr(
            api, "source_runtime", lambda: source() | {"unexpected_change": True}
        )

    def verify_with_drift(*args):
        verify(*args)
        if boundary == "evidence_environment":
            evaluation.action_space.nvec[0] += 1

    @contextmanager
    def copy_with_drift(*args, **kwargs):
        with copy(*args, **kwargs) as path:
            if boundary == "copy_source":
                change_source()
            elif boundary == "copy_environment":
                evaluation.action_space.nvec[0] += 1
            yield path
        if boundary == "copy_exit":
            change_source()

    monkeypatch.setattr(api, "_verify_training_evidence", verify_with_drift)
    monkeypatch.setattr(api, "verified_private_copy", copy_with_drift)
    # copy_exit is after load, so a genuine checkpoint load is allowed here;
    # all other drift must be rejected before the unsafe boundary.
    if boundary != "copy_exit":
        monkeypatch.setattr(
            api,
            "_load_policy",
            lambda *a: pytest.fail("checkpoint deserialized after input drift"),
        )
    method = (
        api.load_hyperliquid_partition_ppo_bundle
        if entry == "load"
        else api.verify_hyperliquid_partition_ppo_bundle_inputs
    )
    with pytest.raises(ValueError, match="source/runtime|space drift"):
        method(
            root,
            expected_digest=receipt.manifest_digest,
            training_env=train,
            evaluation_env=evaluation,
            expected_evaluation_digest=pin,
        )
