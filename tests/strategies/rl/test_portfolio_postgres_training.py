"""Native PPO + dedicated PostgreSQL evidence, separate from market data."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from tests.strategies.rl.test_portfolio_inference_bundle import (
    _dataset,
    _environment,
)
from tests.strategies.rl.test_portfolio_training import _config
from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.strategies.rl import _portfolio_postgres_store as storage
from trade_rl.strategies.rl import portfolio_postgres_training as postgres
from trade_rl.strategies.rl.portfolio_inference_bundle import (
    publish_portfolio_inference_bundle,
)
from trade_rl.strategies.rl.portfolio_training import fit_shared_portfolio_ppo
from trade_rl.strategies.rl.portfolio_transform import (
    fit_portfolio_observation_transform,
)


def _fit(root: Path, url: str | None = None, *, use_postgres: bool = False):
    env = _environment(_dataset(), 0, 5)
    config = _config(total_timesteps=8, n_epochs=1)
    transform = fit_portfolio_observation_transform(env)
    if use_postgres:
        return postgres.fit_shared_portfolio_ppo_postgres(
            env, transform=transform, output_root=root, config=config, url=url
        )
    return fit_shared_portfolio_ppo(
        env, transform=transform, output_root=root, config=config
    )


def _json(path: Path):
    return json.loads(path.read_bytes())


def _legacy_records(root: Path):
    # Physical file order is not transaction order. Reconstruct actual writer
    # order through a separate explicit file-backed native fit below.
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*.json")
        if storage._is_hot_record(p.relative_to(root).as_posix())
    }


def test_market_database_rejected_without_connection_or_root(tmp_path: Path):
    root = tmp_path / "attempt"
    with pytest.raises(ValueError, match="separate ppo_evidence database"):
        _fit(root, "postgresql://invalid@127.0.0.1:1/market_store", use_postgres=True)
    assert not root.exists()


def test_file_backed_semantic_oracle_rejects_rehashed_bool(tmp_path: Path):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from trade_rl.artifacts.atomic_write import atomic_write_bytes
    from trade_rl.strategies.rl.portfolio_training import _fit_shared_portfolio_ppo

    root = tmp_path / "legacy"
    records: dict[str, bytes] = {}
    env = _environment(_dataset(), 0, 5)

    def write(path, raw):
        name = path.relative_to(root).as_posix()
        if storage._is_hot_record(name):
            records[name] = raw
        return atomic_write_bytes(path, raw)

    _fit_shared_portfolio_ppo(
        env,
        transform=fit_portfolio_observation_transform(env),
        output_root=root,
        config=_config(total_timesteps=8, n_epochs=1),
        record_writer=write,
    )
    manifest, completion = (
        _json(root / "manifest.json"),
        _json(root / "completion.json"),
    )
    postgres._verify_records(root, manifest, completion, records)
    join_name = "joins/events/transition-000000000000.json"
    join = json.loads(records[join_name])
    join["sequence"] = False
    mutated = dict(records)
    mutated[join_name] = canonical_json_bytes(join)
    with pytest.raises(ValueError, match="join sequence"):
        postgres._verify_records(root, manifest, completion, mutated)
    actor = join["actor_sample"]["path"]
    # The same bytes reordered cannot constitute a causal write sequence.
    order = list(records)
    order.remove(actor)
    order.append(actor)
    with pytest.raises(ValueError, match="order reference"):
        postgres._verify_records(
            root, manifest, completion, {n: records[n] for n in order}
        )


@pytest.fixture
def url():
    value = os.environ.get("TRADE_RL_TEST_PPO_EVIDENCE_URL")
    if not value:
        pytest.skip("dedicated PPO PostgreSQL test URL not set")
    postgres.initialize_postgres_ppo_evidence(value)
    return value


def test_real_postgres_ppo_fit_and_verification(tmp_path: Path, url: str):
    pytest.importorskip("torch")
    sb3 = pytest.importorskip("stable_baselines3")
    import torch

    legacy = tmp_path / "legacy"
    pg = tmp_path / "postgres"
    old = _fit(legacy)
    receipt = _fit(pg, url, use_postgres=True)
    verified = postgres.verify_postgres_ppo_attempt(pg, receipt=receipt, url=url)
    assert not _legacy_records(pg)
    physical = _legacy_records(legacy)
    actual = {name: verified.read(ref) for name, ref in verified.references.items()}
    assert set(actual) == set(physical)
    assert len([name for name in actual if name.startswith("joins/events/")]) == 8
    # Compare exact native bytes and normalize policy ZIP hash references only
    # after both paths' individual reference/digest validation.
    for name in physical:
        a, b = json.loads(physical[name]), json.loads(actual[name])
        if "/samples/sample-" in name:
            a.pop("policy_version")
            b.pop("policy_version")
        if name.startswith("joins/events/"):
            a["actor_sample"].pop("sha256")
            b["actor_sample"].pop("sha256")
        assert canonical_json_bytes(a) == canonical_json_bytes(b)
    for path in sorted((legacy / "checkpoints").glob("*.zip")):
        m1 = sb3.PPO.load(path, device="cpu")
        m2 = sb3.PPO.load(pg / "checkpoints" / path.name, device="cpu")

        def same(a, b):
            if isinstance(a, torch.Tensor):
                assert (
                    isinstance(b, torch.Tensor)
                    and a.dtype == b.dtype
                    and a.shape == b.shape
                    and torch.equal(a, b)
                )
            elif isinstance(a, dict):
                assert a.keys() == b.keys()
                for k in a:
                    same(a[k], b[k])
            elif isinstance(a, (tuple, list)):
                assert type(a) is type(b) and len(a) == len(b)
                for x, y in zip(a, b, strict=True):
                    same(x, y)
            else:
                assert a == b

        same(m1.get_parameters(), m2.get_parameters())
    ref = next(iter(verified.references.values()))
    with pytest.raises(ValueError, match="unbound"):
        verified.read(replace(ref, completion_sha256="0" * 64))
    with pytest.raises(ValueError, match="digest differs"):
        postgres.verify_postgres_ppo_attempt(
            pg, receipt=replace(receipt, completion_sha256="0" * 64), url=url
        )
    dst = tmp_path / "old-publisher"
    with pytest.raises(ValueError, match="training manifest"):
        publish_portfolio_inference_bundle(
            pg,
            dst,
            expected_manifest_sha256=receipt.manifest_sha256,
            expected_completion_sha256=receipt.completion_sha256,
            expected_training_context_sha256=old.training_context_sha256,
            expected_checkpoint_sha256=old.final_checkpoint_sha256,
        )
    assert not dst.exists()
    # A second attempt in the same database has separate rows and identity.
    second = _fit(tmp_path / "second", url, use_postgres=True)
    assert second.attempt_id != receipt.attempt_id
    assert len(
        postgres.verify_postgres_ppo_attempt(pg, receipt=receipt, url=url).references
    ) == len(actual)


@pytest.mark.parametrize("phase", ["actor", "native", "join"])
def test_real_postgres_commit_ack_loss_fails_attempt(
    tmp_path: Path, url: str, monkeypatch: pytest.MonkeyPatch, phase: str
):
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    original = storage.PostgresRecordStore.append

    def append(self, name, payload):
        original(self, name, payload)
        match = (
            (phase == "actor" and "/samples/sample-" in name)
            or (
                phase == "native"
                and name.startswith("native/events/")
                and json.loads(payload)["event"] == "step_result"
            )
            or (phase == "join" and name.startswith("joins/events/"))
        )
        if match:
            raise OSError("real committed record ACK lost")

    monkeypatch.setattr(storage.PostgresRecordStore, "append", append)
    root = tmp_path / "failed"
    with pytest.raises(OSError, match="ACK lost"):
        _fit(root, url, use_postgres=True)
    assert not (root / "completion.json").exists()
    manifest = _json(root / "manifest.json")
    failure = _json(root / "failure.json")
    assert failure["schema"] == "shared_portfolio_ppo_postgres_failure_v1"
    assert failure["trainer"]["joined_transition_count"] == 0
    with storage._connect(url) as c:
        count, sealed = c.execute(
            "SELECT count,sealed FROM ppo_evidence_v1.attempts WHERE id=%s",
            (manifest["attempt_id"],),
        ).fetchone()
        assert count == {"actor": 3, "native": 5, "join": 6}[phase] and sealed is False
