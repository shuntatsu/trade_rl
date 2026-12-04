"""Synthetic multi-collateral PPO bundle, provenance and replay boundaries."""

import hashlib
from dataclasses import replace

import pytest

from tests.simulation.test_multi_collateral_tape import _affordable_case
from tests.strategies.rl.test_multi_collateral_gym import _env
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts.collateral_tape import (
    MultiCollateralEventTape,
)
from trade_rl.strategies.rl.portfolio_training import SharedPortfolioPPOConfig


def _config():
    return SharedPortfolioPPOConfig(
        total_timesteps=8, n_steps=4, batch_size=2, n_epochs=1, reset_seed=1, ppo_seed=2
    )


def _later(*, change=None):
    p, t = _affordable_case(limit=16)
    if change == "limit":
        p = replace(p, affordable_ioc_lot_limit=15)
    delta = 20 * 86400 * 10**9
    events = tuple(
        replace(
            e,
            policy_digest=p.digest,
            timestamp_ns=e.timestamp_ns + delta,
            available_at_ns=e.available_at_ns + delta,
        )
        for e in t.events
    )
    return _env(p, MultiCollateralEventTape(events))


def _fit(root, env, config=None):
    from trade_rl.strategies.rl.multi_collateral_bundle import (
        fit_multi_collateral_ppo_bundle,
    )

    return fit_multi_collateral_ppo_bundle(
        root,
        env,
        expected_environment_digest=env.environment_digest,
        config=config or _config(),
    )


def _load(root, train, evaluation, digest):
    from trade_rl.strategies.rl.multi_collateral_bundle import (
        load_multi_collateral_ppo_bundle,
    )

    return load_multi_collateral_ppo_bundle(
        root,
        expected_digest=digest,
        training_env=train,
        evaluation_env=evaluation,
        expected_evaluation_digest=evaluation.environment_digest,
        expected_training_config=_config(),
    )


def test_bundle_bad_pin_rejected_before_fit(tmp_path):
    from trade_rl.strategies.rl.multi_collateral_bundle import (
        fit_multi_collateral_ppo_bundle,
    )

    root = tmp_path / "bundle"
    with pytest.raises(ValueError, match="digest"):
        fit_multi_collateral_ppo_bundle(
            root, _env(), expected_environment_digest="f" * 64, config=_config()
        )
    assert not root.exists()


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    train = _env()
    root = tmp_path_factory.mktemp("multi-collateral-bundle") / "bundle"
    return root, train, _fit(root, train)


def test_real_multi_collateral_bundle_fit_verified_later_replay(bundle):
    root, train, receipt = bundle
    assert receipt.actor_steps == 8 and receipt.completed_episodes == 4
    assert receipt.optimizer_steps == 4
    evaluation = _later()
    loaded = _load(root, train, evaluation, receipt.manifest_digest)
    result = loaded.replay()
    assert result.comparable
    assert result.manifest_digest == receipt.manifest_digest
    assert result.environment_digest == evaluation.environment_digest
    assert result.total_reward == (result.final_equity_quote - 500) / 500
    assert loaded.replay().digest == result.digest
    assert train._episode is None and evaluation._episode is None
    with pytest.raises(FileExistsError):
        _fit(root, train)


@pytest.mark.parametrize(
    "change",
    ["manifest", "journal", "lineage", "policy", "overlap", "limit", "source", "extra"],
)
def test_multi_collateral_bundle_refuses_tampering_before_deserialization(
    bundle, tmp_path, monkeypatch, change
):
    import shutil

    from trade_rl.strategies.rl import multi_collateral_bundle as api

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
    elif change == "limit":
        evaluation = _later(change="limit")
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
    from trade_rl.strategies.rl import multi_collateral_bundle as api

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
    api.verify_multi_collateral_ppo_bundle_inputs(
        root, **kwargs, expected_training_config=_config()
    )
    with pytest.raises(ValueError, match="registered training"):
        api.verify_multi_collateral_ppo_bundle_inputs(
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

    from trade_rl.strategies.rl.multi_collateral_training_journal import (
        MultiCollateralJournalEnv,
    )

    class ShortWriter(io.BytesIO):
        def write(self, value):
            return 0

    env = _env()
    wrapped = MultiCollateralJournalEnv(env, ShortWriter(), seed=1)
    wrapped.reset()
    with pytest.raises(OSError, match="short write"):
        wrapped.step([0])
    assert env.episode.session.state.mark_index == 1
    assert wrapped.actor_steps == 0 and wrapped.latest_fact is None
    with pytest.raises(RuntimeError):
        wrapped.step([0])
    with pytest.raises(RuntimeError):
        wrapped.reset()


def test_incomplete_replay_retains_native_evidence_and_refuses_comparison():
    from fractions import Fraction as F

    from trade_rl.strategies.rl.multi_collateral_env import (
        IncompleteMultiCollateralSettlement,
    )
    from trade_rl.strategies.rl.multi_collateral_replay import (
        replay_multi_collateral_actor,
    )

    p, t = _affordable_case(limit=16, collateral_btc=F(100), collateral_eur=F(1))
    es = list(t.events)
    for i in (2, 3):
        es[i] = replace(
            es[i], rows=(replace(es[i].rows[0], executable_contracts=F(0)),)
        )
    env = _env(p, MultiCollateralEventTape(tuple(es)), reserve=2)
    r = replay_multi_collateral_actor(env, lambda _: [3])
    assert r.full_window and not r.comparable and not r.settlement_complete
    assert r.total_reward == (r.final_equity_quote - 500) / 500
    assert (
        r.terminal_state_payload["session"]["state"]["account"]["positions"][0][
            "quantity"
        ]
        == "3"
    )
    with pytest.raises(IncompleteMultiCollateralSettlement):
        replay_multi_collateral_actor(env, lambda _: [3], require_settled=True)
    assert env._episode is None


def test_failed_fit_with_incomplete_settlement_never_publishes(tmp_path):
    from fractions import Fraction as F

    from trade_rl.strategies.rl.multi_collateral_env import (
        IncompleteMultiCollateralSettlement,
    )

    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    p, t = _affordable_case(limit=16, collateral_btc=F(100), collateral_eur=F(1))
    es = list(t.events)
    for i in (1, 2, 3):
        es[i] = replace(
            es[i],
            collateral=replace(
                es[i].collateral,
                prices=tuple(
                    replace(x, executable_units=F(0)) for x in es[i].collateral.prices
                ),
            ),
        )
    env = _env(p, MultiCollateralEventTape(tuple(es)), reserve=2)
    root = tmp_path / "bundle"
    with pytest.raises(IncompleteMultiCollateralSettlement):
        _fit(root, env)
    assert not root.exists()
    assert not list(tmp_path.glob(".bundle.staging-*"))


def test_real_published_multi_collateral_bundle_with_independent_dataset_pins(tmp_path):
    from tests.evaluation.test_multi_collateral_dataset import _open, _publish
    from tests.simulation.test_multi_collateral_tape import _weight_config
    from trade_rl.simulation.stateful.multi_collateral_episode import (
        MultiCollateralEpisodeConfig,
    )
    from trade_rl.strategies.portfolio_policy_codec import ExposureActionGrid
    from trade_rl.strategies.rl.multi_collateral_env import MultiCollateralGymEnv

    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    config = MultiCollateralEpisodeConfig(_weight_config(), 1)
    grid = ExposureActionGrid(("X",), ((-0.6, 0.0, 0.6),))

    def published_env(root, shift):
        a, p, t = _publish(root, affordable_ioc=True, time_shift_ns=shift)
        return (
            MultiCollateralGymEnv(_open(a, p, t), config=config, exposure_grid=grid),
            a,
            p,
        )

    train, a, p = published_env(tmp_path / "train", 0)
    evaluation, b, q = published_env(tmp_path / "eval", 20 * 86400 * 10**9)
    assert a.artifact_digest != b.artifact_digest and p.dataset_id != q.dataset_id
    assert train.semantic_payload() == evaluation.semantic_payload()
    root = tmp_path / "bundle"
    receipt = _fit(root, train)
    r = _load(root, train, evaluation, receipt.manifest_digest).replay()
    assert r.comparable
    assert (
        r.terminal_state_payload["session"]["published_dataset_artifact_digest"]
        == b.artifact_digest
    )
    assert r.total_reward == (r.final_equity_quote - 500) / 500
    with pytest.raises(ValueError, match="semantics"):
        _load(root, train, _later(), receipt.manifest_digest)


def test_bundle_rejects_symlinked_parent_before_deserialization(
    bundle, tmp_path, monkeypatch
):
    import os

    from trade_rl.strategies.rl import multi_collateral_bundle as api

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


@pytest.mark.parametrize("entry", ["load", "verify"])
@pytest.mark.parametrize(
    "boundary", ["evidence_environment", "copy_source", "copy_environment", "copy_exit"]
)
def test_bundle_rechecks_bound_inputs_at_verified_copy(
    bundle, monkeypatch, entry, boundary
):
    from contextlib import contextmanager

    from trade_rl.strategies.rl import multi_collateral_bundle as api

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
        api.load_multi_collateral_ppo_bundle
        if entry == "load"
        else api.verify_multi_collateral_ppo_bundle_inputs
    )
    with pytest.raises(ValueError, match="source/runtime|space drift"):
        method(
            root,
            expected_digest=receipt.manifest_digest,
            training_env=train,
            evaluation_env=evaluation,
            expected_evaluation_digest=pin,
        )
