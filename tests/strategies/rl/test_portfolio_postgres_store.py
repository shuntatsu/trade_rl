"""Dedicated PostgreSQL contract tests; no market-data database access."""

from __future__ import annotations

import os
import uuid
from dataclasses import replace

import pytest

from trade_rl.strategies.rl import _portfolio_postgres_store as store


def test_pin_and_path_contract() -> None:
    run = uuid.uuid4().hex
    assert store._is_hot_record("native/events/event-00000000.json")
    assert not store._is_hot_record("../native/events/event-00000000.json")
    assert not store._is_hot_record("manifest.json")
    with pytest.raises(ValueError):
        store.StorePin(run, True, "a" * 64, 1)
    with pytest.raises(ValueError):
        store.StorePin(run, 1, "A" * 64, 1)


@pytest.fixture
def url():
    value = os.environ.get("TRADE_RL_TEST_PPO_EVIDENCE_URL")
    if not value:
        pytest.skip("dedicated PPO PostgreSQL test URL not set")
    store.initialize_postgres_ppo_evidence(value)
    return value


def test_reusable_database_and_exact_snapshot(url):
    first = "native/events/event-00000000.json"
    second = "joins/events/transition-000000000000.json"
    run = uuid.uuid4().hex
    with store.PostgresRecordStore(url, run) as writer:
        writer.append(first, b'{"x":1}')
        writer.append(second, b'{"x":2}')
        snapshot = writer.snapshot()
        pin = writer.seal(snapshot)
        with pytest.raises(RuntimeError):
            writer.append(first, b"{}")
    assert dict(store.read_closed_store(url, pin)) == {
        first: b'{"x":1}',
        second: b'{"x":2}',
    }
    with pytest.raises(ValueError):
        store.read_closed_store(url, replace(pin, chain_sha256="0" * 64))
    with pytest.raises(ValueError):
        store.read_closed_store(url, replace(pin, count=3))
    from psycopg.errors import UniqueViolation

    with pytest.raises(UniqueViolation):
        store.PostgresRecordStore(url, run)
    with store.PostgresRecordStore(url, uuid.uuid4().hex) as other:
        other.append(first, b"{}")
        assert dict(other.snapshot().records) == {first: b"{}"}


def test_duplicate_and_stale_snapshot_fail_closed(url):
    name = "native/events/event-00000000.json"
    with store.PostgresRecordStore(url, uuid.uuid4().hex) as writer:
        writer.append(name, b"{}")
        from psycopg.errors import UniqueViolation

        with pytest.raises(UniqueViolation):
            writer.append(name, b"[]")
        with pytest.raises(RuntimeError):
            writer.snapshot()
    with store.PostgresRecordStore(url, uuid.uuid4().hex) as writer:
        writer.append(name, b"{}")
        stale = writer.snapshot()
        writer.append("native/events/event-00000001.json", b"{}")
        with pytest.raises(ValueError, match="frontier"):
            writer.seal(stale)
        with pytest.raises(RuntimeError):
            writer.snapshot()


def test_re_pinned_database_row_mutation_and_attempt_isolation(url):
    name = "native/events/event-00000000.json"
    run = uuid.uuid4().hex
    with store.PostgresRecordStore(url, run) as writer:
        writer.append(name, b"{}")
        pin = writer.seal(writer.snapshot())
    with store._connect(url) as c:
        c.execute(
            "UPDATE ppo_evidence_v1.records SET payload=%s WHERE attempt=%s AND seq=0",
            (b"[]", run),
        )
    with pytest.raises(ValueError, match="digest"):
        store.read_closed_store(url, pin)
    with store.PostgresRecordStore(url, uuid.uuid4().hex) as other:
        other.append(name, b"{}")
        assert dict(other.snapshot().records) == {name: b"{}"}


def test_actual_process_kill_keeps_committed_prefix_unsealed(url):
    import selectors
    import subprocess
    import sys

    run = uuid.uuid4().hex
    script = """
import os,sys
from trade_rl.strategies.rl._portfolio_postgres_store import PostgresRecordStore
writer=PostgresRecordStore(os.environ["TRADE_RL_TEST_PPO_EVIDENCE_URL"],sys.argv[1])
writer.append("native/events/event-00000000.json",b"{}")
print("committed",flush=True)
sys.stdin.read(1)
"""
    with subprocess.Popen(
        [sys.executable, "-c", script, run],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as child:
        try:
            assert child.stdout is not None
            with selectors.DefaultSelector() as selector:
                selector.register(child.stdout, selectors.EVENT_READ)
                assert selector.select(timeout=15), "PPO child did not acknowledge"
                assert child.stdout.readline().strip() == "committed"
            child.kill()
            assert child.wait(timeout=10) == -9
        finally:
            if child.poll() is None:
                child.kill()
    with store._connect(url) as c:
        assert c.execute(
            "SELECT count,sealed FROM ppo_evidence_v1.attempts WHERE id=%s", (run,)
        ).fetchone() == (1, False)
        assert c.execute(
            "SELECT name,payload FROM ppo_evidence_v1.records WHERE attempt=%s", (run,)
        ).fetchall() == [("native/events/event-00000000.json", b"{}")]
    from psycopg.errors import UniqueViolation

    with pytest.raises(UniqueViolation):
        store.PostgresRecordStore(url, run)
