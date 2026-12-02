"""Real SQLite tests for the private, bounded, single-use journal store."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from trade_rl.strategies.rl import _portfolio_transactional_store as storage

_RUN = "a" * 32
_FIRST = "native/events/event-00000000.json"
_SECOND = "joins/events/transition-000000000000.json"


def test_sealed_store_reads_exact_ordered_payloads(tmp_path: Path) -> None:
    with storage._TransactionalRecordStore(
        tmp_path / "journal", attempt_id=_RUN
    ) as writer:
        writer.append(_FIRST, b'{"x":1}')
        writer.append(_SECOND, b'{"x":2}')
        snapshot = writer.snapshot()
        assert list(snapshot.records.items()) == [
            (_FIRST, b'{"x":1}'),
            (_SECOND, b'{"x":2}'),
        ]
        with pytest.raises(TypeError):
            snapshot.records[_FIRST] = b"changed"
        receipt = writer.seal(snapshot)
        assert receipt.attempt_id == _RUN
        assert receipt.count == 2
        assert receipt.chain_sha256 == snapshot.chain_sha256
        with pytest.raises(RuntimeError, match="closed"):
            writer.append(_FIRST, b"{}")
    path = tmp_path / "journal/events.sqlite"
    assert receipt.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert receipt.size_bytes == path.stat().st_size
    assert storage._read_closed_store(path, receipt) == snapshot
    assert not path.with_name(path.name + "-wal").exists()


def test_duplicate_poison_preserves_committed_prefix(tmp_path: Path) -> None:
    path = tmp_path / "journal"
    with storage._TransactionalRecordStore(path, attempt_id=_RUN) as writer:
        writer.append(_FIRST, b"{}")
        snapshot = writer.snapshot()
        with pytest.raises(sqlite3.IntegrityError):
            writer.append(_FIRST, b"[]")
        with pytest.raises(RuntimeError, match="poisoned"):
            writer.append(_SECOND, b"{}")
        with pytest.raises(RuntimeError, match="poisoned"):
            writer.seal(snapshot)
    with closing(
        sqlite3.connect((path / "events.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as c:
        assert c.execute("SELECT count,sealed FROM frontier").fetchone() == (1, 0)
        assert c.execute("SELECT name,payload FROM records").fetchall() == [
            (_FIRST, b"{}")
        ]


@pytest.mark.parametrize(
    "name,payload",
    [
        ("../escape.json", b"{}"),
        ("manifest.json", b"{}"),
        (_FIRST, b""),
        (_FIRST, b"x" * (4 * 1024 * 1024 + 1)),
    ],
)
def test_invalid_record_poison_does_not_commit(
    tmp_path: Path, name: str, payload: bytes
) -> None:
    path = tmp_path / "journal"
    with storage._TransactionalRecordStore(path, attempt_id=_RUN) as writer:
        with pytest.raises(ValueError):
            writer.append(name, payload)
        with pytest.raises(RuntimeError, match="poisoned"):
            writer.snapshot()
    with closing(
        sqlite3.connect((path / "events.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as c:
        assert c.execute("SELECT count,sealed FROM frontier").fetchone() == (0, 0)


def test_stale_snapshot_cannot_seal(tmp_path: Path) -> None:
    path = tmp_path / "journal"
    with storage._TransactionalRecordStore(path, attempt_id=_RUN) as writer:
        writer.append(_FIRST, b"{}")
        stale = writer.snapshot()
        writer.append(_SECOND, b"{}")
        with pytest.raises(ValueError, match="frontier"):
            writer.seal(stale)
        with pytest.raises(RuntimeError, match="poisoned"):
            writer.snapshot()
    with closing(
        sqlite3.connect((path / "events.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as c:
        assert c.execute("SELECT count,sealed FROM frontier").fetchone() == (2, 0)


def test_closed_reader_rejects_wrong_pin_and_mutation(tmp_path: Path) -> None:
    path = tmp_path / "journal"
    with storage._TransactionalRecordStore(path, attempt_id=_RUN) as writer:
        writer.append(_FIRST, b"{}")
        receipt = writer.seal(writer.snapshot())
    db = path / "events.sqlite"
    for invalid in (
        replace(receipt, attempt_id="b" * 32),
        replace(receipt, count=2),
        replace(receipt, chain_sha256="0" * 64),
        replace(receipt, sha256="0" * 64),
        replace(receipt, size_bytes=receipt.size_bytes + 1),
    ):
        with pytest.raises(ValueError):
            storage._read_closed_store(db, invalid)
    with closing(sqlite3.connect(db)) as c:
        c.execute("UPDATE records SET payload=x'5B5D'")
        c.commit()
    with pytest.raises(ValueError):
        storage._read_closed_store(db, receipt)


def test_exclusive_root_and_nonempty_seal(tmp_path: Path) -> None:
    root = tmp_path / "journal"
    root.mkdir()
    marker = root / "keep"
    marker.write_bytes(b"unchanged")
    with pytest.raises(FileExistsError):
        storage._TransactionalRecordStore(root, attempt_id=_RUN)
    assert marker.read_bytes() == b"unchanged"
    with storage._TransactionalRecordStore(
        tmp_path / "empty", attempt_id=_RUN
    ) as writer:
        with pytest.raises(ValueError, match="empty"):
            writer.seal(writer.snapshot())


def test_actual_page_quota_rollback(tmp_path: Path) -> None:
    path = tmp_path / "quota"
    with storage._TransactionalRecordStore(path, attempt_id=_RUN) as writer:
        c = writer._connection
        pages = c.execute("PRAGMA page_count").fetchone()[0]
        assert c.execute(f"PRAGMA max_page_count={pages}").fetchone() == (pages,)
        with pytest.raises(sqlite3.OperationalError) as failure:
            writer.append(_FIRST, b"x" * (1024 * 1024))
        assert failure.value.sqlite_errorcode == sqlite3.SQLITE_FULL
        with pytest.raises(RuntimeError, match="poisoned"):
            writer.snapshot()
    with closing(
        sqlite3.connect((path / "events.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as c:
        assert c.execute("SELECT count,sealed FROM frontier").fetchone() == (0, 0)
        assert c.execute("SELECT count(*) FROM records").fetchone() == (0,)


def test_chain_has_independent_literal_oracle(tmp_path: Path) -> None:
    import struct

    rows = [(_FIRST, b'{"x":1}'), (_SECOND, b'{"x":2}')]
    chain = bytes(32)
    for i, (name, payload) in enumerate(rows):
        encoded = name.encode()
        chain = hashlib.sha256(
            b"portfolio-sqlite-hot-record-v1\0"
            + chain
            + struct.pack(">QII", i, len(encoded), len(payload))
            + encoded
            + hashlib.sha256(payload).digest()
        ).digest()
    with storage._TransactionalRecordStore(
        tmp_path / "chain", attempt_id=_RUN
    ) as writer:
        for name, payload in rows:
            writer.append(name, payload)
        assert writer.snapshot().chain_sha256 == chain.hex()


def test_no_follow_parent_and_closed_sidecars(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    parent.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(parent, target_is_directory=True)
    with pytest.raises(OSError):
        storage._TransactionalRecordStore(alias / "journal", attempt_id=_RUN)
    assert not (parent / "journal").exists()
    with storage._TransactionalRecordStore(
        parent / "journal", attempt_id=_RUN
    ) as writer:
        writer.append(_FIRST, b"{}")
        receipt = writer.seal(writer.snapshot())
    db = parent / "journal/events.sqlite"
    db.with_name(db.name + "-wal").write_bytes(b"")
    with pytest.raises(ValueError, match="sidecar"):
        storage._read_closed_store(db, receipt)


def test_other_thread_cannot_write_or_close(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    with storage._TransactionalRecordStore(
        tmp_path / "journal", attempt_id=_RUN
    ) as writer:
        with ThreadPoolExecutor(max_workers=1) as executor:
            for action in (lambda: writer.append(_FIRST, b"{}"), writer.close):
                with pytest.raises(RuntimeError, match="different process or thread"):
                    executor.submit(action).result()
        writer.append(_FIRST, b"{}")
        assert len(writer.snapshot().records) == 1


def test_real_process_kill_keeps_committed_prefix_unsealed(tmp_path: Path) -> None:
    import selectors
    import subprocess
    import sys

    root = tmp_path / "journal"
    script = """
import sys
from pathlib import Path
from trade_rl.strategies.rl._portfolio_transactional_store import _TransactionalRecordStore
store = _TransactionalRecordStore(Path(sys.argv[1]), attempt_id="a"*32)
store.append("native/events/event-00000000.json", b"{}")
print("committed", flush=True)
sys.stdin.read(1)
"""
    with subprocess.Popen(
        [sys.executable, "-c", script, str(root)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            assert process.stdout is not None
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                assert selector.select(timeout=10), (
                    "child commit acknowledgement timed out"
                )
                assert process.stdout.readline().strip() == "committed"
            process.kill()
            assert process.wait(timeout=10) == -9
        finally:
            if process.poll() is None:
                process.kill()
    db = root / "events.sqlite"
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as c:
        assert c.execute("SELECT count,sealed FROM frontier").fetchone() == (1, 0)
        assert c.execute("SELECT name,payload FROM records").fetchall() == [
            (_FIRST, b"{}")
        ]
    with pytest.raises(FileExistsError):
        storage._TransactionalRecordStore(root, attempt_id=_RUN)


@pytest.mark.parametrize(
    "statement",
    [
        "PRAGMA application_id=0",
        "PRAGMA user_version=2",
        "CREATE TABLE unexpected (value TEXT)",
        "UPDATE frontier SET sealed=0",
        "UPDATE records SET chain=zeroblob(32)",
        "UPDATE records SET name='../escape.json'",
    ],
)
def test_reader_refuses_re_pinned_invalid_database(
    tmp_path: Path, statement: str
) -> None:
    with storage._TransactionalRecordStore(
        tmp_path / "journal", attempt_id=_RUN
    ) as writer:
        writer.append(_FIRST, b"{}")
        receipt = writer.seal(writer.snapshot())
    db = tmp_path / "journal/events.sqlite"
    with closing(sqlite3.connect(db)) as c:
        c.execute(statement)
        c.commit()
    raw = db.read_bytes()
    # A caller-provided pin alone does not make an invalid schema or row valid.
    invalid = replace(
        receipt, size_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()
    )
    with pytest.raises(ValueError):
        storage._read_closed_store(db, invalid)


def test_unsupported_platform_refused_before_reserving_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "journal"
    with monkeypatch.context() as patch:
        patch.setattr(storage.sys, "platform", "win32")
        with pytest.raises(RuntimeError, match="requires Linux"):
            storage._TransactionalRecordStore(root, attempt_id=_RUN)
    assert not root.exists()


def test_seal_checkpoint_contention_is_not_acknowledged_completion(
    tmp_path: Path,
) -> None:
    """Committed seal bits are not evidence that seal returned successfully."""
    root = tmp_path / "journal"
    payload = b'{"synthetic":1}'
    with storage._TransactionalRecordStore(root, attempt_id=_RUN) as writer:
        with closing(sqlite3.connect(writer.path, isolation_level=None)) as reader:
            # Actual WAL snapshot predates the appended record. It prevents
            # the seal's TRUNCATE checkpoint, not the seal transaction itself.
            reader.execute("BEGIN")
            assert reader.execute("SELECT count,sealed FROM frontier").fetchone() == (
                0,
                0,
            )
            writer.append(_FIRST, payload)
            snapshot = writer.snapshot()
            assert list(snapshot.records.items()) == [(_FIRST, payload)]
            with pytest.raises(ValueError, match="WAL checkpoint incomplete"):
                writer.seal(snapshot)
            assert reader.execute("SELECT count,sealed FROM frontier").fetchone() == (
                0,
                0,
            )
            for op in (
                lambda: writer.append(_SECOND, payload),
                writer.snapshot,
                lambda: writer.seal(snapshot),
            ):
                with pytest.raises(RuntimeError, match="poisoned"):
                    op()
            reader.execute("ROLLBACK")

    # Last connection close can checkpoint the committed seal bit. Deliberately
    # derive a pin from the failed attempt, NOT from a successful seal return.
    # This demonstrates why a structural storage reader cannot attest the
    # higher-level attempt lifecycle or a trustworthy external completion pin.
    path = root / "events.sqlite"
    raw = path.read_bytes()
    for suffix in ("-wal", "-shm", "-journal"):
        assert not path.with_name(path.name + suffix).exists()
    with closing(
        sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as conn:
        assert conn.execute("SELECT count,sealed,head FROM frontier").fetchone() == (
            1,
            1,
            bytes.fromhex(snapshot.chain_sha256),
        )
    self_derived = storage._ClosedStorePin(
        _RUN, 1, snapshot.chain_sha256, len(raw), hashlib.sha256(raw).hexdigest()
    )
    assert storage._read_closed_store(path, self_derived) == snapshot
    assert path.read_bytes() == raw
    with pytest.raises(FileExistsError):
        storage._TransactionalRecordStore(root, attempt_id=_RUN)
