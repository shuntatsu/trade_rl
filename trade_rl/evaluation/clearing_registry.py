"""Local transactional journal for a trusted fixed-clock clearing batch.

The designated database serializes cooperating writers using SQLite. It is
not a venue service, account-identity oracle or protection against restoring
an older database/using another root. Original typed plan and trusted pins
are required; balances are derived by native replay, never a second ledger.
"""

from __future__ import annotations

import shutil
import sqlite3
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from trade_rl.artifacts.atomic_write import _fsync_directory, atomic_rename_directory
from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.simulation.product_accounts._values import record
from trade_rl.simulation.product_accounts.collateral import _pin
from trade_rl.simulation.stateful.clearing_batch import (
    ClearingBatchPlan,
    ClearingCommit,
    ClearingRequest,
    ClearingSnapshot,
    apply_clearing_request,
)

_DB = "clearing.sqlite"
_MAX_ROW_BYTES = 2 * 1024 * 1024
_MAX_JOURNAL_BYTES = 64 * 1024 * 1024
_GENESIS = "CREATE TABLE genesis (singleton INTEGER PRIMARY KEY CHECK (singleton=1), plan BLOB NOT NULL)"
_JOURNAL = "CREATE TABLE journal (sequence INTEGER PRIMARY KEY CHECK (sequence>0), operation_id TEXT NOT NULL UNIQUE, digest TEXT NOT NULL, payload BLOB NOT NULL)"


def _plan_bytes(plan: ClearingBatchPlan, expected_plan_digest: str) -> bytes:
    _pin(expected_plan_digest, "clearing plan")
    if type(plan) is not ClearingBatchPlan or plan.digest != expected_plan_digest:
        raise ValueError("clearing plan digest differs")
    raw = canonical_json_bytes(plan.payload())
    if len(raw) > _MAX_ROW_BYTES:
        raise ValueError("clearing plan byte bound exceeded")
    return raw


def _path(path: Path) -> Path:
    source = Path(path)
    if ".." in source.parts:
        raise ValueError("clearing path cannot contain parent traversal")
    source = source.absolute()
    if source == Path(source.anchor):
        raise ValueError("clearing requires a dedicated directory")
    for parent in (source, *source.parents):
        if parent.is_symlink() or parent.is_junction():
            raise ValueError("clearing path cannot contain links")
    return source


def _identity(path: Path, *, directory: bool) -> tuple[int, int]:
    status = path.lstat()
    if directory:
        valid = stat.S_ISDIR(status.st_mode)
    else:
        valid = stat.S_ISREG(status.st_mode) and status.st_nlink == 1
    if not valid or path.is_junction():
        raise ValueError("clearing requires a regular unaliased database and directory")
    return status.st_dev, status.st_ino


def _insert_commit(
    connection: sqlite3.Connection, result: ClearingCommit, raw: bytes
) -> None:
    connection.execute(
        "INSERT INTO journal(sequence,operation_id,digest,payload) VALUES (?,?,?,?)",
        (result.sequence, result.request.operation_id, result.digest, raw),
    )


class ClearingRegistry:
    """One append-only batch at an operator-designated trusted local root."""

    def __init__(
        self, root: Path, plan: ClearingBatchPlan, *, expected_plan_digest: str
    ) -> None:
        self._plan_bytes = _plan_bytes(plan, expected_plan_digest)
        self._plan = plan
        self._plan_digest = expected_plan_digest
        self._root = _path(root)
        self._database = self._root / _DB
        self._root_identity = _identity(self._root, directory=True)
        self._database_identity = _identity(self._database, directory=False)

    @classmethod
    def create(
        cls, root: Path, plan: ClearingBatchPlan, *, expected_plan_digest: str
    ) -> ClearingRegistry:
        raw = _plan_bytes(plan, expected_plan_digest)
        destination = _path(root)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError("clearing registry already exists")
        _identity(destination.parent, directory=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{destination.name}.staging-", dir=destination.parent
            )
        )
        try:
            connection = sqlite3.connect(staging / _DB, isolation_level=None)
            try:
                connection.execute("PRAGMA journal_mode=DELETE")
                connection.execute("PRAGMA synchronous=FULL")
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(_GENESIS)
                connection.execute(_JOURNAL)
                connection.execute("INSERT INTO genesis VALUES (1,?)", (raw,))
                connection.commit()
            finally:
                connection.close()
            _fsync_directory(staging)
            atomic_rename_directory(staging, destination)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        # Publication consumed the staging name. A post-publication durability
        # error must not delete the new database or retry creation.
        _fsync_directory(destination.parent)
        return cls(destination, plan, expected_plan_digest=expected_plan_digest)

    def _require_identity(self) -> None:
        if (
            _path(self._root) != self._root
            or _identity(self._root, directory=True) != self._root_identity
            or _identity(self._database, directory=False) != self._database_identity
        ):
            raise ValueError("clearing registry identity changed")
        for suffix in ("-journal", "-wal", "-shm"):
            sidecar = self._database.with_name(_DB + suffix)
            try:
                _identity(sidecar, directory=False)
            except FileNotFoundError:
                # Rollback-journal creation/removal by another cooperating
                # writer is normal. A present link or special file is not.
                pass
        if _plan_bytes(self._plan, self._plan_digest) != self._plan_bytes:
            raise ValueError("clearing registry plan drift")

    @contextmanager
    def _connection(self, *, writable: bool) -> Iterator[sqlite3.Connection]:
        self._require_identity()
        mode = "rw" if writable else "ro"
        connection = sqlite3.connect(
            f"{self._database.as_uri()}?mode={mode}",
            uri=True,
            isolation_level=None,
            timeout=10,
        )
        try:
            connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 2 * _MAX_ROW_BYTES)
            connection.execute("PRAGMA trusted_schema=OFF")
            if writable:
                connection.execute("PRAGMA synchronous=FULL")
            else:
                connection.execute("PRAGMA query_only=ON")
            connection.execute("BEGIN IMMEDIATE" if writable else "BEGIN")
            self._require_identity()
            if connection.execute("PRAGMA journal_mode").fetchone() != ("delete",):
                raise ValueError("clearing registry journal mode differs")
            schema = connection.execute(
                "SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY name"
            ).fetchall()
            if schema != [
                ("table", "genesis", "genesis", _GENESIS),
                ("table", "journal", "journal", _JOURNAL),
                ("index", "sqlite_autoindex_journal_1", "journal", None),
            ]:
                raise ValueError("clearing registry schema differs")
            if connection.execute("SELECT singleton,plan FROM genesis").fetchall() != [
                (1, self._plan_bytes)
            ]:
                raise ValueError("clearing registry plan differs")
            yield connection
        finally:
            try:
                if connection.in_transaction:
                    connection.rollback()
            finally:
                connection.close()

    def _replay(
        self, connection: sqlite3.Connection, operation_id: str | None = None
    ) -> tuple[ClearingSnapshot, ClearingCommit | None, int]:
        count, size = connection.execute(
            "SELECT COUNT(*),COALESCE(SUM(length(payload)),0) FROM journal"
        ).fetchone()
        if count > self._plan.max_operations or size > _MAX_JOURNAL_BYTES:
            raise ValueError("clearing registry journal bound exceeded")
        snapshot = self._plan.initial_snapshot()
        found = None
        seen: set[str] = set()
        actual_bytes = 0
        cursor = connection.execute(
            "SELECT sequence,operation_id,digest,payload FROM journal ORDER BY sequence"
        )
        for sequence, key, digest, raw in cursor:
            if (
                type(sequence) is not int
                or sequence != snapshot.sequence + 1
                or type(key) is not str
                or key in seen
                or type(digest) is not str
                or type(raw) is not bytes
                or not 0 < len(raw) <= _MAX_ROW_BYTES
            ):
                raise ValueError("clearing registry replay row differs")
            actual_bytes += len(raw)
            if actual_bytes > _MAX_JOURNAL_BYTES:
                raise ValueError("clearing registry journal byte bound exceeded")
            try:
                value = strict_json_loads(raw.decode("utf-8"))
                p = record(
                    value,
                    {
                        "schema",
                        "plan_digest",
                        "sequence",
                        "request",
                        "receipt",
                        "receipt_digest",
                        "members",
                    },
                    field="clearing commit",
                )
                request = ClearingRequest.from_payload(p["request"])
                result = apply_clearing_request(self._plan, snapshot, request)
                if (
                    key != request.operation_id
                    or result.digest != digest
                    or canonical_json_bytes(result.payload()) != raw
                ):
                    raise ValueError("clearing replay differs")
            except (ValueError, TypeError, UnicodeError, RecursionError) as error:
                raise ValueError(
                    "clearing registry replay differs from native history"
                ) from error
            snapshot = result.after
            seen.add(key)
            if key == operation_id:
                found = result
        if snapshot.sequence != count or actual_bytes != size:
            raise ValueError("clearing registry replay count/size differs")
        return snapshot, found, actual_bytes

    def read(self, *, expected_head_digest: str | None = None) -> ClearingSnapshot:
        """Rebuild the committed prefix, optionally enforcing an external head pin."""
        if expected_head_digest is not None:
            _pin(expected_head_digest, "clearing registry head")
        with self._connection(writable=False) as connection:
            state, _, _ = self._replay(connection)
            self._require_identity()
            if (
                expected_head_digest is not None
                and state.head_digest != expected_head_digest
            ):
                raise ValueError("clearing registry head differs")
            return state

    def commit(
        self, request: ClearingRequest, *, expected_request_digest: str
    ) -> ClearingCommit:
        """Compare-and-append, or return the exact previously committed operation."""
        _pin(expected_request_digest, "clearing request")
        if (
            type(request) is not ClearingRequest
            or request.digest != expected_request_digest
        ):
            raise ValueError("clearing request digest differs")
        with self._connection(writable=True) as connection:
            state, previous, size = self._replay(connection, request.operation_id)
            if previous is not None:
                if previous.request != request:
                    raise ValueError(
                        "clearing idempotency key was reused with different contents"
                    )
                self._require_identity()
                connection.commit()
                return previous
            result = apply_clearing_request(self._plan, state, request)
            raw = canonical_json_bytes(result.payload())
            if len(raw) > _MAX_ROW_BYTES or size + len(raw) > _MAX_JOURNAL_BYTES:
                raise ValueError("clearing registry journal byte bound exceeded")
            _insert_commit(connection, result, raw)
            self._require_identity()
            connection.commit()
            return result
