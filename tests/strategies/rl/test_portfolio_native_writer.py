"""Explicit attempt-scoped persistence must not rely on global writer patches."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tests.strategies.rl.test_portfolio_training import _config, _environment
from trade_rl.artifacts.atomic_write import atomic_write_bytes
from trade_rl.artifacts.canonical import canonical_json_bytes
from trade_rl.strategies.rl import (
    portfolio_episode_journal,
    portfolio_policy_sample_journal,
    portfolio_training,
)
from trade_rl.strategies.rl.portfolio_transform import (
    fit_portfolio_observation_transform,
)


def _fit(root: Path, writer):
    env = _environment()
    return portfolio_training._fit_shared_portfolio_ppo(
        env,
        transform=fit_portfolio_observation_transform(env),
        output_root=root,
        config=_config(total_timesteps=8),
        record_writer=writer,
    )


def test_explicit_writer_receives_every_original_canonical_record(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    root = tmp_path / "attempt"
    writes: list[tuple[str, bytes]] = []
    modules = (
        portfolio_training,
        portfolio_episode_journal,
        portfolio_policy_sample_journal,
    )
    originals = tuple(m.atomic_write_bytes for m in modules)

    def write(path: Path, payload: bytes) -> Path:
        assert tuple(m.atomic_write_bytes for m in modules) == originals
        assert canonical_json_bytes(json.loads(payload)) == payload
        assert not path.exists()
        writes.append((path.relative_to(root).as_posix(), payload))
        return atomic_write_bytes(path, payload)

    result = _fit(root, write)
    by_path = dict(writes)
    assert len(by_path) == len(writes)
    assert set(by_path) == {
        p.relative_to(root).as_posix() for p in root.rglob("*.json")
    }
    assert all((root / name).read_bytes() == payload for name, payload in writes)
    assert writes[-1][0] == "completion.json"
    assert (
        result.manifest_sha256 == hashlib.sha256(by_path["manifest.json"]).hexdigest()
    )
    assert (
        result.completion_sha256
        == hashlib.sha256(by_path["completion.json"]).hexdigest()
    )
    assert (
        result.training_context_sha256
        == hashlib.sha256(by_path["training_context.json"]).hexdigest()
    )
    order = {name: i for i, (name, _) in enumerate(writes)}
    joins = [
        json.loads(payload)
        for name, payload in writes
        if name.startswith("joins/events/")
    ]
    assert len(joins) == 8
    for i, join in enumerate(joins):
        actor = join["actor_sample"]
        native = join["native_event"]
        assert (
            order[actor["path"]]
            < order[native["path"]]
            < order[f"joins/events/transition-{i:012d}.json"]
        )
        assert actor["sha256"] == hashlib.sha256(by_path[actor["path"]]).hexdigest()
        assert native["sha256"] == hashlib.sha256(by_path[native["path"]]).hexdigest()


@pytest.mark.parametrize("phase", ["actor", "native", "join"])
def test_explicit_writer_failure_preserves_primary_error_and_failed_receipt(
    tmp_path: Path, phase: str
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    root = tmp_path / "failed"
    matched: list[str] = []

    def write(path: Path, payload: bytes) -> Path:
        name = path.relative_to(root).as_posix()
        fail = (
            (phase == "actor" and "/samples/sample-" in name)
            or (
                phase == "native"
                and name.startswith("native/events/")
                and json.loads(payload)["event"] == "step_result"
            )
            or (phase == "join" and name.startswith("joins/events/"))
        )
        # Actual committed bytes with a lost acknowledgement.
        result = atomic_write_bytes(path, payload)
        if fail:
            matched.append(name)
            raise OSError("explicit writer ACK lost")
        return result

    with pytest.raises(OSError, match="explicit writer ACK lost"):
        _fit(root, write)
    assert len(matched) == 1 and (root / matched[0]).is_file()
    assert not (root / "completion.json").exists()
    failure = json.loads((root / "failure.json").read_bytes())
    assert failure["status"] == "failed"
    assert failure["joined_transition_count"] == 0
    assert failure["realized_timesteps"] == 0
    assert failure["completed_rollouts"] == []
    assert failure["error_message"] == "explicit writer ACK lost"
    # A failed internal attempt cannot contaminate a later public file fit.
    env = _environment()
    fresh = tmp_path / "fresh"
    result = portfolio_training.fit_shared_portfolio_ppo(
        env,
        transform=fit_portfolio_observation_transform(env),
        output_root=fresh,
        config=_config(total_timesteps=4),
    )
    assert result.realized_timesteps == 4
    assert (fresh / "completion.json").is_file()
    assert len(list((fresh / "joins/events").glob("*.json"))) == 4


def test_noncallable_writer_refused_before_root_reservation(tmp_path: Path) -> None:
    env = _environment()
    root = tmp_path / "attempt"
    with pytest.raises(TypeError, match="record writer"):
        portfolio_training._fit_shared_portfolio_ppo(
            env,
            transform=fit_portfolio_observation_transform(env),
            output_root=root,
            config=_config(),
            record_writer=object(),
        )
    assert not root.exists()
    assert env._session is None


@pytest.mark.parametrize("fault", [None, "actor", "native", "join"])
def test_native_writer_with_actual_transactional_store(
    tmp_path: Path, fault: str | None
) -> None:
    """Native writer routing, real commit/ACK fault, no published legacy facade."""
    from dataclasses import asdict

    from trade_rl.strategies.rl import _portfolio_transactional_store as storage

    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    root = tmp_path / "attempt"
    store = None
    inner_completion = None
    failed = False
    committed: list[str] = []
    run = "c" * 32

    def write(path: Path, payload: bytes) -> Path:
        nonlocal store, inner_completion, failed
        name = path.relative_to(root).as_posix()
        if name == "failure.json":
            return atomic_write_bytes(
                path,
                canonical_json_bytes(
                    {
                        "schema": "test_transactional_failure_v1",
                        "trainer": json.loads(payload),
                    }
                ),
            )
        if failed:
            raise RuntimeError("test writer poisoned")
        if name == "manifest.json":
            atomic_write_bytes(
                path,
                canonical_json_bytes(
                    {
                        "schema": "test_transactional_manifest_v1",
                        "attempt_id": run,
                        "trainer": json.loads(payload),
                    }
                ),
            )
            store = storage._TransactionalRecordStore(root / "journal", attempt_id=run)
            return path
        if name == "completion.json":
            inner_completion = payload
            return path
        if storage._is_hot_record(name):
            assert store is not None
            store.append(name, payload)
            committed.append(name)
            match = (
                (fault == "actor" and "/samples/sample-" in name)
                or (
                    fault == "native"
                    and name.startswith("native/events/")
                    and json.loads(payload)["event"] == "step_result"
                )
                or (fault == "join" and name.startswith("joins/events/"))
            )
            if match:
                failed = True
                raise OSError("transaction committed but ACK lost")
            return path
        return atomic_write_bytes(path, payload)

    try:
        if fault is not None:
            with pytest.raises(OSError, match="transaction committed but ACK lost"):
                _fit(root, write)
            assert store is not None and failed
            assert not (root / "completion.json").exists()
            failure = json.loads((root / "failure.json").read_bytes())
            assert failure["schema"] == "test_transactional_failure_v1"
            assert failure["trainer"]["joined_transition_count"] == 0
            assert failure["trainer"]["realized_timesteps"] == 0
            assert len(store.snapshot().records) == len(committed)
            return
        result = _fit(root, write)
        assert result.realized_timesteps == 8
        assert store is not None and inner_completion is not None
        assert not (root / "completion.json").exists()
        snapshot = store.snapshot()
        assert list(snapshot.records) == committed
        joins = [
            (name, json.loads(raw))
            for name, raw in snapshot.records.items()
            if name.startswith("joins/events/")
        ]
        assert len(joins) == 8
        for _, record in joins:
            for key in ("actor_sample", "native_event"):
                ref = record[key]
                assert (
                    hashlib.sha256(snapshot.records[ref["path"]]).hexdigest()
                    == ref["sha256"]
                )
        seal = store.seal(snapshot)
        assert storage._read_closed_store(store.path, seal) == snapshot
        atomic_write_bytes(
            root / "completion.json",
            canonical_json_bytes(
                {
                    "schema": "test_transactional_completion_v1",
                    "store": asdict(seal),
                    "trainer": json.loads(inner_completion),
                }
            ),
        )
        assert not any(
            storage._is_hot_record(p.relative_to(root).as_posix())
            for p in root.rglob("*.json")
        )
    finally:
        if store is not None:
            store.close()
