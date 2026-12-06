"""Dedicated PostgreSQL journal for trusted native clearing batches.

Each capital roster has one locked frontier row; journal and frontier commit
together. Balances remain native replay results, not a second ledger.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from trade_rl.artifacts.canonical import canonical_json_bytes, strict_json_loads
from trade_rl.artifacts.hashing import content_digest
from trade_rl.simulation.product_accounts._values import record
from trade_rl.simulation.product_accounts.collateral import _pin
from trade_rl.simulation.stateful.clearing_batch import (
    ClearingBatchPlan,
    ClearingCapitalTransferRequest,
    ClearingClockRequest,
    ClearingCollateralSaleRequest,
    ClearingCommit,
    ClearingMembershipRequest,
    ClearingOperation,
    ClearingRankedAdlRequest,
    ClearingRequest,
    ClearingSnapshot,
    apply_clearing_request,
    decode_clearing_operation,
)

if TYPE_CHECKING:
    import psycopg

URL_ENV = "TRADE_RL_CLEARING_REGISTRY_URL"
DATABASE = "clearing_registry"
SCHEMA = "clearing_registry_v1"
_DATABASE_NAME = re.compile(r"clearing_registry(?:_test_[0-9a-f]{32})?")
_MAX_ROW_BYTES = 2 * 1024 * 1024
_MAX_JOURNAL_BYTES = 64 * 1024 * 1024
_MAX_OPERATIONS = 1024
_DDL = (
    "CREATE TABLE clearing_registry_v1.version (id integer PRIMARY KEY CHECK(id=1), digest text NOT NULL)",
    f"""CREATE TABLE clearing_registry_v1.batches (
        id text COLLATE "C" PRIMARY KEY,
        plan bytea NOT NULL CHECK(octet_length(plan) BETWEEN 1 AND {_MAX_ROW_BYTES}),
        count integer NOT NULL CHECK(count BETWEEN 0 AND {_MAX_OPERATIONS}),
        head text NOT NULL CHECK(head ~ '^[0-9a-f]{{64}}$'),
        total bigint NOT NULL CHECK(total BETWEEN 0 AND {_MAX_JOURNAL_BYTES})
    )""",
    """CREATE TABLE clearing_registry_v1.claims (
        account_id text COLLATE "C" PRIMARY KEY,
        opening_digest text COLLATE "C" NOT NULL UNIQUE CHECK(opening_digest ~ '^[0-9a-f]{64}$'),
        batch_id text COLLATE "C" NOT NULL REFERENCES clearing_registry_v1.batches(id)
    )""",
    f"""CREATE TABLE clearing_registry_v1.journal (
        batch_id text COLLATE "C" NOT NULL REFERENCES clearing_registry_v1.batches(id),
        sequence integer NOT NULL CHECK(sequence BETWEEN 1 AND {_MAX_OPERATIONS}),
        operation_id text COLLATE "C" NOT NULL,
        digest text NOT NULL CHECK(digest ~ '^[0-9a-f]{{64}}$'),
        payload bytea NOT NULL CHECK(octet_length(payload) BETWEEN 1 AND {_MAX_ROW_BYTES}),
        PRIMARY KEY(batch_id,sequence), UNIQUE(batch_id,operation_id)
    )""",
)
_DDL_DIGEST = content_digest(list(_DDL))


def _connect(url: str | None) -> psycopg.Connection[tuple[Any, ...]]:
    import psycopg
    from psycopg.conninfo import conninfo_to_dict

    dsn = url if url is not None else os.environ.get(URL_ENV)
    if type(dsn) is not str or not dsn:
        raise ValueError(f"set {URL_ENV} to a dedicated clearing database URL")
    try:
        database = conninfo_to_dict(dsn).get("dbname", "")
    except psycopg.Error:
        raise ValueError("invalid clearing database configuration") from None
    if type(database) is not str or not _DATABASE_NAME.fullmatch(database):
        raise ValueError("clearing requires the separate clearing_registry database")
    try:
        connection = psycopg.connect(dsn, autocommit=True, connect_timeout=5)
    except psycopg.Error:
        raise RuntimeError("dedicated clearing PostgreSQL connection failed") from None
    try:
        if connection.execute(
            "SELECT current_database(), pg_is_in_recovery()"
        ).fetchone() != (database, False):
            raise ValueError("clearing database identity or primary differs")
        connection.execute("SET search_path TO pg_catalog")
        connection.execute("SET statement_timeout TO '60s'")
        connection.execute("SET lock_timeout TO '15s'")
        connection.execute("SET idle_in_transaction_session_timeout TO '60s'")
        connection.execute("SET default_transaction_isolation TO 'read committed'")
        connection.execute("SET synchronous_commit TO on")
        for setting in ("fsync", "full_page_writes", "synchronous_commit"):
            if connection.execute(
                "SELECT current_setting(%s)", (setting,)
            ).fetchone() != ("on",):
                raise ValueError("clearing requires durable PostgreSQL settings")
        return connection
    except BaseException:
        connection.close()
        raise


def _check_schema(connection: psycopg.Connection[tuple[Any, ...]]) -> None:
    if connection.execute(
        "SELECT id,digest FROM clearing_registry_v1.version LIMIT 2"
    ).fetchall() != [(1, _DDL_DIGEST)]:
        raise ValueError("clearing registry schema version differs")
    tables = connection.execute(
        """SELECT cls.relname,cls.relkind::text,cls.relpersistence::text,
                  cls.relrowsecurity,cls.relforcerowsecurity,cls.relhasrules
           FROM pg_class cls JOIN pg_namespace ns ON cls.relnamespace=ns.oid
           WHERE ns.nspname=%s AND cls.relkind IN ('r','p','v','m','f','S')
           ORDER BY cls.relname""",
        (SCHEMA,),
    ).fetchall()
    if tables != [
        (name, "r", "p", False, False, False)
        for name in ("batches", "claims", "journal", "version")
    ]:
        raise ValueError("clearing registry schema or logged table roster differs")
    # Version metadata alone cannot certify the key constraints.
    constraints = connection.execute(
        """SELECT c.relname,k.contype::text,pg_get_constraintdef(k.oid),
                  k.convalidated,k.condeferrable,
                  CASE WHEN k.contype IN ('p','u') THEN
                    coalesce(i.indisvalid AND i.indisunique AND i.indisready,false)
                  ELSE true END
           FROM pg_constraint k JOIN pg_class c ON c.oid=k.conrelid
           JOIN pg_namespace n ON n.oid=c.relnamespace
           LEFT JOIN pg_index i ON i.indexrelid=k.conindid
           WHERE n.nspname=%s AND k.contype IN ('p','u','f')""",
        (SCHEMA,),
    ).fetchall()
    expected = {
        ("version", "p", "PRIMARY KEY (id)"),
        ("batches", "p", "PRIMARY KEY (id)"),
        ("claims", "p", "PRIMARY KEY (account_id)"),
        ("claims", "u", "UNIQUE (opening_digest)"),
        (
            "claims",
            "f",
            "FOREIGN KEY (batch_id) REFERENCES clearing_registry_v1.batches(id)",
        ),
        ("journal", "p", "PRIMARY KEY (batch_id, sequence)"),
        ("journal", "u", "UNIQUE (batch_id, operation_id)"),
        (
            "journal",
            "f",
            "FOREIGN KEY (batch_id) REFERENCES clearing_registry_v1.batches(id)",
        ),
    }
    if (
        len(constraints) != len(expected)
        or {
            (table, kind, definition)
            for table, kind, definition, valid, deferred, index_valid in constraints
            if valid is True and deferred is False and index_valid is True
        }
        != expected
    ):
        raise ValueError("clearing registry schema key constraints differ")
    if (
        connection.execute(
            """SELECT 1 FROM pg_trigger t JOIN pg_class c ON c.oid=t.tgrelid
           JOIN pg_namespace n ON n.oid=c.relnamespace
           WHERE n.nspname=%s AND NOT t.tgisinternal LIMIT 1""",
            (SCHEMA,),
        ).fetchone()
        is not None
    ):
        raise ValueError("clearing registry schema contains unexpected triggers")


def initialize_postgres_clearing_registry(url: str | None = None) -> None:
    """Explicit idempotent initialization on the dedicated trusted primary."""
    with _connect(url) as connection, connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(17340002)")
        if (
            connection.execute(
                "SELECT 1 FROM pg_namespace WHERE nspname=%s", (SCHEMA,)
            ).fetchone()
            is None
        ):
            connection.execute("CREATE SCHEMA clearing_registry_v1")
            for ddl in _DDL:
                connection.execute(ddl)
            connection.execute(
                "INSERT INTO clearing_registry_v1.version VALUES (1,%s)", (_DDL_DIGEST,)
            )
        _check_schema(connection)


def _plan_bytes(plan: ClearingBatchPlan, expected_plan_digest: str) -> bytes:
    _pin(expected_plan_digest, "clearing plan")
    if type(plan) is not ClearingBatchPlan or plan.digest != expected_plan_digest:
        raise ValueError("clearing plan digest differs")
    raw = canonical_json_bytes(plan.payload())
    if len(raw) > _MAX_ROW_BYTES:
        raise ValueError("clearing plan byte bound exceeded")
    return raw


def _insert_commit(
    connection: psycopg.Connection[tuple[Any, ...]],
    batch_id: str,
    result: ClearingCommit,
    raw: bytes,
) -> None:
    row = connection.execute(
        """INSERT INTO clearing_registry_v1.journal
           (batch_id,sequence,operation_id,digest,payload) VALUES (%s,%s,%s,%s,%s)
           RETURNING sequence,operation_id,digest,payload""",
        (batch_id, result.sequence, result.request.operation_id, result.digest, raw),
    ).fetchone()
    if row != (result.sequence, result.request.operation_id, result.digest, raw):
        raise ValueError("clearing journal insert readback differs")


class ClearingRegistry:
    """PostgreSQL-only registry; no implicit SQLite fallback."""

    def __init__(
        self, url: str | None, plan: ClearingBatchPlan, *, expected_plan_digest: str
    ) -> None:
        self._plan_bytes = _plan_bytes(plan, expected_plan_digest)
        self._plan = plan
        self._plan_digest = expected_plan_digest
        self._url = url if url is not None else os.environ.get(URL_ENV)

    @classmethod
    def create(
        cls, url: str | None, plan: ClearingBatchPlan, *, expected_plan_digest: str
    ) -> ClearingRegistry:
        from psycopg.errors import UniqueViolation

        store = cls(url, plan, expected_plan_digest=expected_plan_digest)
        if store._url is None:
            raise ValueError(f"set {URL_ENV} to a dedicated clearing database URL")
        try:
            with _connect(store._url) as connection, connection.transaction():
                _check_schema(connection)
                connection.execute(
                    "INSERT INTO clearing_registry_v1.batches VALUES (%s,%s,0,%s,0)",
                    (plan.batch_id, store._plan_bytes, expected_plan_digest),
                )
                for member in plan.members:
                    connection.execute(
                        "INSERT INTO clearing_registry_v1.claims VALUES (%s,%s,%s)",
                        (member.account_id, member.state.digest, plan.batch_id),
                    )
                if store._frontier(connection, writable=False) != (
                    0,
                    expected_plan_digest,
                    0,
                ):
                    raise ValueError("clearing genesis readback differs")
        except UniqueViolation:
            raise ValueError("clearing batch or capital already registered") from None
        return store

    def _frontier(
        self, connection: psycopg.Connection[tuple[Any, ...]], *, writable: bool
    ) -> tuple[int, str, int]:
        query = (
            "SELECT plan,count,head,total FROM clearing_registry_v1.batches WHERE id=%s FOR UPDATE"
            if writable
            else "SELECT plan,count,head,total FROM clearing_registry_v1.batches WHERE id=%s"
        )
        row = connection.execute(query, (self._plan.batch_id,)).fetchone()
        if row is None or row[0] != self._plan_bytes:
            raise ValueError("clearing registry plan differs or is not registered")
        _, count, head, total = row
        if (
            type(count) is not int
            or not 0 <= count <= self._plan.max_operations
            or type(total) is not int
            or not 0 <= total <= _MAX_JOURNAL_BYTES
        ):
            raise ValueError("clearing registry frontier bound exceeded")
        _pin(head, "clearing registry frontier")
        claims = connection.execute(
            "SELECT account_id,opening_digest FROM clearing_registry_v1.claims WHERE batch_id=%s ORDER BY account_id",
            (self._plan.batch_id,),
        ).fetchall()
        if claims != [(m.account_id, m.state.digest) for m in self._plan.members]:
            raise ValueError("clearing registry capital claims differ")
        return count, head, total

    @contextmanager
    def _connection(
        self, *, writable: bool
    ) -> Iterator[psycopg.Connection[tuple[Any, ...]]]:
        if _plan_bytes(self._plan, self._plan_digest) != self._plan_bytes:
            raise ValueError("clearing registry plan drift")
        if self._url is None:
            raise ValueError(f"set {URL_ENV} to a dedicated clearing database URL")
        with _connect(self._url) as connection, connection.transaction():
            # After waiting for the frontier row, a writer reads the newly
            # committed row and journal. Readers get a stable MVCC snapshot.
            connection.execute(
                "SET TRANSACTION ISOLATION LEVEL READ COMMITTED"
                if writable
                else "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"
            )
            _check_schema(connection)
            yield connection

    def _replay(
        self,
        connection: psycopg.Connection[tuple[Any, ...]],
        frontier: tuple[int, str, int],
        operation_id: str | None = None,
    ) -> tuple[ClearingSnapshot, ClearingCommit | None]:
        count, head, size = frontier
        stats = connection.execute(
            """SELECT count(*),coalesce(sum(octet_length(payload)),0),
                      coalesce(max(octet_length(payload)),0)
               FROM clearing_registry_v1.journal WHERE batch_id=%s""",
            (self._plan.batch_id,),
        ).fetchone()
        if stats is None or stats[:2] != (count, size) or stats[2] > _MAX_ROW_BYTES:
            raise ValueError("clearing registry replay count/size differs")
        snapshot = self._plan.initial_snapshot()
        found = None
        seen: set[str] = set()
        actual_bytes = 0
        with connection.cursor(name="clearing_registry_replay") as cursor:
            cursor.itersize = 16
            cursor.execute(
                """SELECT sequence,operation_id,digest,payload
                   FROM clearing_registry_v1.journal WHERE batch_id=%s ORDER BY sequence""",
                (self._plan.batch_id,),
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
                        }
                        | ({"lifecycle"} if self._plan.reserve_account_ids else set()),
                        field="clearing commit",
                    )
                    request = decode_clearing_operation(p["request"])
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
        if (snapshot.sequence, snapshot.head_digest, actual_bytes) != (
            count,
            head,
            size,
        ):
            raise ValueError("clearing registry replay frontier differs")
        return snapshot, found

    def read(self, *, expected_head_digest: str | None = None) -> ClearingSnapshot:
        if expected_head_digest is not None:
            _pin(expected_head_digest, "clearing registry head")
        with self._connection(writable=False) as connection:
            state, _ = self._replay(
                connection, self._frontier(connection, writable=False)
            )
            if (
                expected_head_digest is not None
                and state.head_digest != expected_head_digest
            ):
                raise ValueError("clearing registry head differs")
            return state

    def commit(
        self, request: ClearingOperation, *, expected_request_digest: str
    ) -> ClearingCommit:
        """Atomically compare-and-append, or return the exact prior commit."""
        _pin(expected_request_digest, "clearing request")
        if (
            type(request)
            not in (
                ClearingRequest,
                ClearingClockRequest,
                ClearingCollateralSaleRequest,
                ClearingCapitalTransferRequest,
                ClearingMembershipRequest,
                ClearingRankedAdlRequest,
            )
            or request.digest != expected_request_digest
        ):
            raise ValueError("clearing request digest differs")
        with self._connection(writable=True) as connection:
            frontier = self._frontier(connection, writable=True)
            state, previous = self._replay(connection, frontier, request.operation_id)
            if previous is not None:
                if previous.request != request:
                    raise ValueError(
                        "clearing idempotency key was reused with different contents"
                    )
                return previous
            result = apply_clearing_request(self._plan, state, request)
            raw = canonical_json_bytes(result.payload())
            count, head, total = frontier
            if len(raw) > _MAX_ROW_BYTES or total + len(raw) > _MAX_JOURNAL_BYTES:
                raise ValueError("clearing registry journal byte bound exceeded")
            _insert_commit(connection, self._plan.batch_id, result, raw)
            next_frontier = (result.sequence, result.digest, total + len(raw))
            row = connection.execute(
                """UPDATE clearing_registry_v1.batches SET count=%s,head=%s,total=%s
                   WHERE id=%s AND count=%s AND head=%s AND total=%s
                   RETURNING count,head,total""",
                (*next_frontier, self._plan.batch_id, count, head, total),
            ).fetchone()
            if row != next_frontier:
                raise ValueError("clearing registry frontier compare-and-swap differs")
            return result
