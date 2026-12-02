"""Private bounded hot-record store for the prospective versioned PPO attempt.

Storage closure is not training completion, an acknowledgement, or an
authenticated receipt. A higher-level attempt owner must validate lifecycle
and retain the expected pin independently of the closed database.

This single-use writer assumes a trusted, private local Linux attempt root
with no concurrent external filesystem or SQLite writers. It does not resume,
repair, truncate a failed attempt, or promise machine power-loss recovery.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import struct
import sys
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, TracebackType

from trade_rl._validation import require_sha256
from trade_rl.artifacts.atomic_write import _fsync_directory
from trade_rl.artifacts.verified_file import (
    _open_directory_descriptor_nofollow,
    read_regular_file_snapshot,
    verified_private_copy,
)

_MAX_PAYLOAD_BYTES = 4 * 1024 * 1024
_MAX_DATABASE_BYTES = 64 * 1024 * 1024
_MAX_WAL_BYTES = 128 * 1024 * 1024
_MAX_RECORDS = 4096
_APP_ID = 0x54524A31
_USER_VERSION = 1
_ZERO = bytes(32)
_DB_NAME = "events.sqlite"
_RUN_RE = re.compile(r"[0-9a-f]{32}")
_HOT_RE = re.compile(
    r"(?:native/events/event-[0-9]{8}|joins/events/transition-[0-9]{12}|"
    r"rollouts/rollout-[0-9]{6}/policy-samples/samples/sample-[0-9]{12})\.json"
)
_FRONTIER_SQL = (
    "CREATE TABLE frontier (id INTEGER PRIMARY KEY CHECK(id=1), "
    "run TEXT NOT NULL, count INTEGER NOT NULL CHECK(count>=0), "
    "head BLOB NOT NULL CHECK(length(head)=32), "
    "sealed INTEGER NOT NULL CHECK(sealed IN (0,1))) STRICT"
)
_RECORDS_SQL = (
    "CREATE TABLE records (seq INTEGER PRIMARY KEY CHECK(seq>=0), "
    "name TEXT NOT NULL UNIQUE, payload BLOB NOT NULL CHECK(length(payload)>0), "
    "digest BLOB NOT NULL CHECK(length(digest)=32), "
    "chain BLOB NOT NULL CHECK(length(chain)=32)) STRICT"
)
_SCHEMA = (
    ("table", "frontier", "frontier", _FRONTIER_SQL),
    ("table", "records", "records", _RECORDS_SQL),
    ("index", "sqlite_autoindex_records_1", "records", None),
)


def _require_attempt_id(value: object) -> str:
    if type(value) is not str or _RUN_RE.fullmatch(value) is None:
        raise ValueError("attempt ID must be 32 lowercase hexadecimal digits")
    return value


def _is_hot_record(name: object) -> bool:
    return type(name) is str and _HOT_RE.fullmatch(name) is not None


def _require_payload(name: str, payload: bytes) -> None:
    if not _is_hot_record(name):
        raise ValueError("unsupported logical hot record path")
    if type(payload) is not bytes or not 0 < len(payload) <= _MAX_PAYLOAD_BYTES:
        raise ValueError("hot record exceeds its payload budget or is not bytes")


def _sha(payload: bytes) -> bytes:
    return hashlib.sha256(payload).digest()


def _next_chain(previous: bytes, sequence: int, name: str, payload: bytes) -> bytes:
    # Length-framed domain-separated content identity; the enclosing frontier
    # and receipt bind the separate attempt ID.
    encoded = name.encode("utf-8")
    return _sha(
        b"portfolio-sqlite-hot-record-v1\0"
        + previous
        + struct.pack(">QII", sequence, len(encoded), len(payload))
        + encoded
        + _sha(payload)
    )


def _require_count(value: object, *, allow_empty: bool) -> int:
    if type(value) is not int or not (0 if allow_empty else 1) <= value <= _MAX_RECORDS:
        raise ValueError("record count exceeds the storage budget")
    return value


@dataclass(frozen=True, slots=True)
class _RecordSnapshot:
    attempt_id: str
    chain_sha256: str
    records: Mapping[str, bytes]


@dataclass(frozen=True, slots=True)
class _ClosedStorePin:
    """Producer-declared storage identity, not independent completion authority."""

    attempt_id: str
    count: int
    chain_sha256: str
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        _require_attempt_id(self.attempt_id)
        _require_count(self.count, allow_empty=False)
        require_sha256(self.chain_sha256, field="store chain")
        require_sha256(self.sha256, field="store database")
        if (
            type(self.size_bytes) is not int
            or not 0 < self.size_bytes <= _MAX_DATABASE_BYTES
        ):
            raise ValueError("database size exceeds its budget")


def _require_platform() -> None:
    if sys.platform != "linux" or sqlite3.sqlite_version_info < (3, 37, 0):
        raise RuntimeError(
            "transactional portfolio store requires Linux and SQLite STRICT support"
        )


def _require_no_sidecars(path: Path) -> None:
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = path.with_name(path.name + suffix)
        if sidecar.exists() or sidecar.is_symlink():
            raise ValueError("closed transactional database has a sidecar")


def _read_snapshot(
    connection: sqlite3.Connection,
    *,
    attempt_id: str,
    count: int,
    head: bytes,
    sealed: bool,
) -> _RecordSnapshot:
    _require_count(count, allow_empty=not sealed)
    frontier = connection.execute(
        "SELECT id,run,count,head,sealed FROM frontier LIMIT 2"
    ).fetchall()
    if frontier != [(1, attempt_id, count, head, int(sealed))]:
        raise ValueError("transactional store frontier differs from expected identity")
    if connection.execute("SELECT count(*) FROM records").fetchone() != (count,):
        raise ValueError("transactional store record count differs from frontier")
    if connection.execute(
        "SELECT count(*) FROM records WHERE length(payload)>? OR length(name)>256 OR length(payload)<1",
        (_MAX_PAYLOAD_BYTES,),
    ).fetchone() != (0,):
        raise ValueError("transactional record exceeds its budget")
    previous = _ZERO
    total = 0
    records: dict[str, bytes] = {}
    for i, (sequence, name, payload, digest, claimed) in enumerate(
        connection.execute(
            "SELECT seq,name,payload,digest,chain FROM records ORDER BY seq"
        )
    ):
        if sequence != i or not _is_hot_record(name) or name in records:
            raise ValueError("transactional record identity differs")
        _require_payload(name, payload)
        total += len(payload)
        if total > _MAX_DATABASE_BYTES or _sha(payload) != digest:
            raise ValueError("transactional record digest or aggregate budget differs")
        previous = _next_chain(previous, i, name, payload)
        if claimed != previous:
            raise ValueError("transactional record chain differs")
        records[name] = payload
    if len(records) != count or previous != head:
        raise ValueError("transactional record roster does not close")
    return _RecordSnapshot(attempt_id, head.hex(), MappingProxyType(records))


def _configure_reader(connection: sqlite3.Connection) -> None:
    connection.execute("PRAGMA query_only=ON")
    connection.execute("PRAGMA trusted_schema=OFF")
    connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, _MAX_PAYLOAD_BYTES + 8192)
    remaining = 25_000

    def progress() -> int:
        nonlocal remaining
        remaining -= 1
        return int(remaining < 0)

    connection.set_progress_handler(progress, 1000)


def _read_closed_store(path: Path, pin: _ClosedStorePin) -> _RecordSnapshot:
    """Verify exact closed bytes before SQLite opens a private immutable copy."""
    _require_platform()
    if type(pin) is not _ClosedStorePin:
        raise TypeError("expected closed-store pin is required")
    _require_no_sidecars(path)
    with verified_private_copy(
        path,
        expected_digest=pin.sha256,
        expected_size_bytes=pin.size_bytes,
        field="closed transactional store",
        filename=_DB_NAME,
    ) as private:
        connection = sqlite3.connect(
            private.as_uri() + "?mode=ro&immutable=1", uri=True, isolation_level=None
        )
        try:
            _configure_reader(connection)
            connection.execute("BEGIN")
            if connection.execute("PRAGMA application_id").fetchone() != (
                _APP_ID,
            ) or connection.execute("PRAGMA user_version").fetchone() != (
                _USER_VERSION,
            ):
                raise ValueError("transactional database version differs")
            pages = connection.execute("PRAGMA page_count").fetchone()[0]
            page_size = connection.execute("PRAGMA page_size").fetchone()[0]
            if pages * page_size != pin.size_bytes:
                raise ValueError("transactional database page closure differs")
            if (
                tuple(
                    connection.execute(
                        "SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY name LIMIT 4"
                    )
                )
                != _SCHEMA
            ):
                raise ValueError("transactional database schema differs")
            if connection.execute("PRAGMA quick_check(1)").fetchall() != [("ok",)]:
                raise ValueError("transactional database integrity check failed")
            snapshot = _read_snapshot(
                connection,
                attempt_id=pin.attempt_id,
                count=pin.count,
                head=bytes.fromhex(pin.chain_sha256),
                sealed=True,
            )
        finally:
            connection.close()
    _require_no_sidecars(path)
    return snapshot


class _TransactionalRecordStore:
    """Exclusive single-use store; each successful append commits one record."""

    def __init__(self, root: Path, *, attempt_id: str) -> None:
        _require_platform()
        self.attempt_id = _require_attempt_id(attempt_id)
        self.root = Path(root).absolute()
        self.path = self.root / _DB_NAME
        self._owner = (os.getpid(), threading.get_ident())
        self._count = 0
        self._head = _ZERO
        self._payload_bytes = 0
        self._state = "open"
        # Require an existing no-follow parent; no creation on an arbitrary
        # symlinked path. Concurrent malicious renames are out of this
        # trusted-private-root contract.
        parent_fd = _open_directory_descriptor_nofollow(self.root.parent)
        os.close(parent_fd)
        self.root.mkdir(mode=0o700, parents=False, exist_ok=False)
        _fsync_directory(self.root.parent)
        with self.path.open("xb"):
            pass
        connection = sqlite3.connect(self.path, isolation_level=None, timeout=2)
        self._connection = connection
        try:
            connection.execute("PRAGMA trusted_schema=OFF")
            if connection.execute("PRAGMA journal_mode=WAL").fetchone() != ("wal",):
                raise RuntimeError("SQLite WAL unavailable")
            connection.execute("PRAGMA synchronous=FULL")
            if connection.execute("PRAGMA synchronous").fetchone() != (2,):
                raise RuntimeError("SQLite FULL synchronization unavailable")
            connection.execute("PRAGMA wal_autocheckpoint=0")
            page_size = connection.execute("PRAGMA page_size").fetchone()[0]
            max_pages = _MAX_DATABASE_BYTES // page_size
            if connection.execute(f"PRAGMA max_page_count={max_pages}").fetchone() != (
                max_pages,
            ):
                raise RuntimeError("SQLite page limit unavailable")
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(f"PRAGMA application_id={_APP_ID}")
            connection.execute(f"PRAGMA user_version={_USER_VERSION}")
            connection.execute(_FRONTIER_SQL)
            connection.execute(_RECORDS_SQL)
            connection.execute(
                "INSERT INTO frontier VALUES(1,?,0,?,0)", (self.attempt_id, _ZERO)
            )
            connection.execute("COMMIT")
            _fsync_directory(self.root)
        except BaseException as error:
            self._state = "poisoned"
            try:
                connection.close()
            except BaseException as close_error:
                error.add_note(f"SQLite close also failed: {close_error}")
            raise

    def _require_owner(self) -> None:
        if self._owner != (os.getpid(), threading.get_ident()):
            raise RuntimeError(
                "transactional store belongs to a different process or thread"
            )

    def _require_open(self) -> None:
        self._require_owner()
        if self._state != "open":
            raise RuntimeError(f"transactional store is {self._state}")

    def _poison(self, error: BaseException) -> None:
        self._state = "poisoned"
        # A COMMIT error can have an uncertain outcome. Never infer rollback
        # from an exception, retry, or append further records.
        try:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")
        except BaseException as rollback_error:
            error.add_note(f"SQLite rollback also failed: {rollback_error}")

    def _check_wal_budget(self) -> None:
        wal = self.path.with_name(self.path.name + "-wal")
        if wal.stat().st_size > _MAX_WAL_BYTES:
            raise ValueError("transactional WAL budget exceeded")

    def append(self, name: str, payload: bytes) -> None:
        self._require_open()
        try:
            _require_payload(name, payload)
            _require_count(self._count + 1, allow_empty=False)
            if self._payload_bytes + len(payload) > _MAX_DATABASE_BYTES:
                raise ValueError("transactional payload aggregate budget exceeded")
            self._check_wal_budget()
            head = _next_chain(self._head, self._count, name, payload)
            c = self._connection
            c.execute("BEGIN IMMEDIATE")
            current = c.execute(
                "SELECT run,count,head,sealed FROM frontier WHERE id=1"
            ).fetchone()
            if current != (self.attempt_id, self._count, self._head, 0):
                raise ValueError("stale transactional frontier")
            c.execute(
                "INSERT INTO records VALUES(?,?,?,?,?)",
                (self._count, name, payload, _sha(payload), head),
            )
            if (
                c.execute(
                    "UPDATE frontier SET count=?,head=? WHERE id=1 AND run=? AND count=? AND head=? AND sealed=0",
                    (self._count + 1, head, self.attempt_id, self._count, self._head),
                ).rowcount
                != 1
            ):
                raise ValueError("transactional frontier CAS failed")
            c.execute("COMMIT")
            # Oversized post-commit WAL is a failed attempt, not permission to
            # report the committed row as an acknowledged transition.
            self._check_wal_budget()
            self._count += 1
            self._head = head
            self._payload_bytes += len(payload)
        except BaseException as error:
            self._poison(error)
            raise

    def snapshot(self) -> _RecordSnapshot:
        self._require_open()
        try:
            self._connection.execute("BEGIN")
            result = _read_snapshot(
                self._connection,
                attempt_id=self.attempt_id,
                count=self._count,
                head=self._head,
                sealed=False,
            )
            self._connection.execute("COMMIT")
            return result
        except BaseException as error:
            self._poison(error)
            raise

    def seal(self, expected: _RecordSnapshot) -> _ClosedStorePin:
        """Close a validated exact snapshot; does not attest training success."""
        self._require_open()
        try:
            if not self._count:
                raise ValueError("cannot seal an empty transactional store")
            if type(expected) is not _RecordSnapshot or expected != self.snapshot():
                raise ValueError("expected snapshot differs from current frontier")
            c = self._connection
            c.execute("BEGIN IMMEDIATE")
            if (
                c.execute(
                    "UPDATE frontier SET sealed=1 WHERE id=1 AND run=? AND count=? AND head=? AND sealed=0",
                    (self.attempt_id, self._count, self._head),
                ).rowcount
                != 1
            ):
                raise ValueError("transactional seal frontier mismatch")
            c.execute("COMMIT")
            checkpoint = c.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if checkpoint != (0, 0, 0):
                raise ValueError("transactional WAL checkpoint incomplete")
            c.close()
            self._state = "closed"
            _fsync_directory(self.root)
            _require_no_sidecars(self.path)
            payload = read_regular_file_snapshot(
                self.path,
                field="closed transactional database",
                max_bytes=_MAX_DATABASE_BYTES,
            )
            return _ClosedStorePin(
                self.attempt_id,
                self._count,
                self._head.hex(),
                len(payload),
                _sha(payload).hex(),
            )
        except BaseException as error:
            if self._state != "closed":
                self._poison(error)
            raise

    def close(self) -> None:
        """Close without granting a seal; retain failed-attempt evidence."""
        self._require_owner()
        if self._state == "closed":
            return
        self._state = "closed"
        self._connection.close()
        _fsync_directory(self.root)

    def __enter__(self) -> _TransactionalRecordStore:
        self._require_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            self.close()
        except BaseException as close_error:
            if exc is None:
                raise
            exc.add_note(f"Transactional store close also failed: {close_error}")
