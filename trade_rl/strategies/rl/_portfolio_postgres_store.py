"""Dedicated PostgreSQL store for versioned PPO evidence, not market data.

One acknowledged record per synchronous transaction. An uncertain commit
consumes the writer; never retry or reopen an existing attempt for writing.
The database owner and local artifact root are trusted. Hashes detect changes
against a separately retained pin; they do not authenticate the producer.
"""

from __future__ import annotations

import hashlib
import os
import re
import struct
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType, TracebackType
from typing import TYPE_CHECKING, Any

from trade_rl._validation import require_sha256

if TYPE_CHECKING:
    import psycopg

URL_ENV = "TRADE_RL_PPO_EVIDENCE_URL"
DATABASE = "ppo_evidence"
SCHEMA = "ppo_evidence_v1"
MAX_PAYLOAD = 4 * 1024 * 1024
MAX_RECORDS = 16384
MAX_TOTAL = 256 * 1024 * 1024
_ZERO = bytes(32)
_RUN = re.compile(r"[0-9a-f]{32}")
_HOT = re.compile(
    r"(?:native/events/event-[0-9]{8}|joins/events/transition-[0-9]{12}|"
    r"rollouts/rollout-[0-9]{6}/policy-samples/samples/sample-[0-9]{12})\.json"
)
_DDL = (
    "CREATE TABLE ppo_evidence_v1.version (id integer PRIMARY KEY CHECK(id=1), digest text NOT NULL)",
    f"""CREATE TABLE ppo_evidence_v1.attempts (
        id text PRIMARY KEY CHECK(id ~ '^[0-9a-f]{{32}}$'),
        count integer NOT NULL CHECK(count BETWEEN 0 AND {MAX_RECORDS}),
        head bytea NOT NULL CHECK(octet_length(head)=32),
        total bigint NOT NULL CHECK(total BETWEEN 0 AND {MAX_TOTAL}),
        sealed boolean NOT NULL DEFAULT false
    )""",
    f"""CREATE TABLE ppo_evidence_v1.records (
        attempt text NOT NULL REFERENCES ppo_evidence_v1.attempts(id),
        seq integer NOT NULL CHECK(seq >= 0 AND seq < {MAX_RECORDS}),
        name text NOT NULL CHECK(octet_length(name) BETWEEN 1 AND 256),
        payload bytea NOT NULL CHECK(octet_length(payload) BETWEEN 1 AND {MAX_PAYLOAD}),
        digest bytea NOT NULL CHECK(octet_length(digest)=32),
        chain bytea NOT NULL CHECK(octet_length(chain)=32),
        PRIMARY KEY(attempt,seq), UNIQUE(attempt,name)
    )""",
)
_DDL_DIGEST = hashlib.sha256("\n".join(_DDL).encode()).hexdigest()


def _require_run(value: object) -> str:
    if type(value) is not str or _RUN.fullmatch(value) is None:
        raise ValueError("attempt ID must be 32 lowercase hexadecimal digits")
    return value


def _is_hot_record(name: object) -> bool:
    return type(name) is str and _HOT.fullmatch(name) is not None


def _sha(raw: bytes) -> bytes:
    return hashlib.sha256(raw).digest()


def _chain(previous: bytes, seq: int, name: str, payload: bytes) -> bytes:
    encoded = name.encode("utf-8")
    return _sha(
        b"portfolio-postgres-record-v1\0"
        + previous
        + struct.pack(">QII", seq, len(encoded), len(payload))
        + encoded
        + _sha(payload)
    )


@dataclass(frozen=True, slots=True)
class StorePin:
    attempt_id: str
    count: int
    chain_sha256: str
    total_bytes: int

    def __post_init__(self) -> None:
        _require_run(self.attempt_id)
        if type(self.count) is not int or not 1 <= self.count <= MAX_RECORDS:
            raise ValueError("record count exceeds budget")
        if type(self.chain_sha256) is not str:
            raise ValueError("chain digest must be a string")
        require_sha256(self.chain_sha256, field="record chain")
        if type(self.total_bytes) is not int or not 1 <= self.total_bytes <= MAX_TOTAL:
            raise ValueError("record byte budget exceeded")


@dataclass(frozen=True, slots=True)
class Snapshot:
    attempt_id: str
    chain_sha256: str
    total_bytes: int
    records: Mapping[str, bytes]


def _connect(url: str | None) -> psycopg.Connection[tuple[Any, ...]]:
    import psycopg

    dsn = url if url is not None else os.environ.get(URL_ENV)
    if type(dsn) is not str or not dsn:
        raise ValueError(f"set {URL_ENV} to the dedicated PPO database URL")
    # Refuse non-PPO destinations before any DDL or training write.
    from psycopg.conninfo import conninfo_to_dict

    try:
        params = conninfo_to_dict(dsn)
    except psycopg.Error:
        raise ValueError("invalid PPO evidence connection configuration") from None
    if params.get("dbname") != DATABASE:
        raise ValueError("PPO evidence requires the separate ppo_evidence database")
    try:
        connection = psycopg.connect(dsn, autocommit=True, connect_timeout=5)
    except psycopg.Error:
        raise RuntimeError("dedicated PPO PostgreSQL connection failed") from None
    try:
        if connection.execute(
            "SELECT current_database(), pg_is_in_recovery()"
        ).fetchone() != (DATABASE, False):
            raise ValueError("PPO evidence database identity or primary differs")
        connection.execute("SET search_path TO pg_catalog")
        connection.execute("SET statement_timeout TO '30s'")
        connection.execute("SET lock_timeout TO '5s'")
        connection.execute("SET idle_in_transaction_session_timeout TO '30s'")
        connection.execute("SET synchronous_commit TO on")
        for setting in ("fsync", "full_page_writes", "synchronous_commit"):
            if connection.execute(
                "SELECT current_setting(%s)", (setting,)
            ).fetchone() != ("on",):
                raise ValueError("PPO evidence requires synchronous durable PostgreSQL")
        return connection
    except BaseException:
        connection.close()
        raise


def _check_schema(c: psycopg.Connection[tuple[Any, ...]]) -> None:
    if c.execute(
        "SELECT id,digest FROM ppo_evidence_v1.version LIMIT 2"
    ).fetchall() != [(1, _DDL_DIGEST)]:
        raise ValueError("PPO evidence schema version differs")
    tables = c.execute(
        """SELECT cls.relname,cls.relkind::text,cls.relpersistence::text
        FROM pg_class cls JOIN pg_namespace ns ON cls.relnamespace=ns.oid
        WHERE ns.nspname=%s AND cls.relkind IN ('r','p','v','m','f')
        ORDER BY cls.relname""",
        (SCHEMA,),
    ).fetchall()
    if tables != [("attempts", "r", "p"), ("records", "r", "p"), ("version", "r", "p")]:
        raise ValueError("PPO evidence requires the expected logged table roster")


def initialize_postgres_ppo_evidence(url: str | None = None) -> None:
    """Explicit idempotent initialization of the separate service; never migrate market DB."""
    with _connect(url) as c:
        with c.transaction():
            c.execute("SELECT pg_advisory_xact_lock(17340001)")
            exists = c.execute(
                "SELECT 1 FROM pg_namespace WHERE nspname=%s", (SCHEMA,)
            ).fetchone()
            if exists is None:
                c.execute("CREATE SCHEMA ppo_evidence_v1")
                for ddl in _DDL:
                    c.execute(ddl)
                c.execute(
                    "INSERT INTO ppo_evidence_v1.version VALUES (1,%s)", (_DDL_DIGEST,)
                )
            _check_schema(c)


def _snapshot(
    c: psycopg.Connection[tuple[Any, ...]],
    attempt: str,
    count: int,
    head: bytes,
    total: int,
    sealed: bool,
) -> Snapshot:
    if not 0 <= count <= MAX_RECORDS or not 0 <= total <= MAX_TOTAL:
        raise ValueError("frontier budget")
    row = c.execute(
        "SELECT count,head,total,sealed FROM ppo_evidence_v1.attempts WHERE id=%s",
        (attempt,),
    ).fetchone()
    if row != (count, head, total, sealed):
        raise ValueError("frontier differs from pinned identity")
    stats = c.execute(
        "SELECT count(*),coalesce(sum(octet_length(payload)),0),coalesce(max(octet_length(payload)),0) FROM ppo_evidence_v1.records WHERE attempt=%s",
        (attempt,),
    ).fetchone()
    if stats is None or stats[:2] != (count, total) or stats[2] > MAX_PAYLOAD:
        raise ValueError("record roster or byte budget differs")
    records: dict[str, bytes] = {}
    previous = _ZERO
    observed = 0
    # Stream bounded records rather than loading an unbounded database result.
    with c.cursor(name="ppo_evidence_snapshot") as cursor:
        cursor.itersize = 32
        cursor.execute(
            "SELECT seq,name,payload,digest,chain FROM ppo_evidence_v1.records WHERE attempt=%s ORDER BY seq",
            (attempt,),
        )
        for i, (seq, name, payload, digest, chain) in enumerate(cursor):
            if (
                seq != i
                or not _is_hot_record(name)
                or name in records
                or type(payload) is not bytes
                or not 0 < len(payload) <= MAX_PAYLOAD
                or _sha(payload) != digest
            ):
                raise ValueError("record identity or payload digest differs")
            previous = _chain(previous, i, name, payload)
            if chain != previous:
                raise ValueError("record chain differs")
            records[name] = payload
            observed += len(payload)
    if len(records) != count or previous != head or observed != total:
        raise ValueError("record closure differs")
    return Snapshot(attempt, head.hex(), total, MappingProxyType(records))


def read_closed_store(url: str | None, pin: StorePin) -> Mapping[str, bytes]:
    if type(pin) is not StorePin:
        raise TypeError("external StorePin required")
    with _connect(url) as c:
        with c.transaction():
            c.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            _check_schema(c)
            return _snapshot(
                c,
                pin.attempt_id,
                pin.count,
                bytes.fromhex(pin.chain_sha256),
                pin.total_bytes,
                True,
            ).records


class PostgresRecordStore:
    """Single owner, single-use attempt; multiple independent attempts share one service."""

    def __init__(self, url: str | None, attempt_id: str) -> None:
        self.attempt_id = _require_run(attempt_id)
        self._owner = (os.getpid(), threading.get_ident())
        self._count = 0
        self._head = _ZERO
        self._total = 0
        self._state = "open"
        self._connection = _connect(url)
        try:
            with self._connection.transaction():
                _check_schema(self._connection)
                self._connection.execute(
                    "INSERT INTO ppo_evidence_v1.attempts VALUES(%s,0,%s,0,false)",
                    (self.attempt_id, _ZERO),
                )
        except BaseException:
            self._connection.close()
            raise

    def _require_owner(self) -> None:
        if self._owner != (os.getpid(), threading.get_ident()):
            raise RuntimeError("PPO store belongs to a different process or thread")

    def _require_open(self) -> None:
        self._require_owner()
        if self._state != "open":
            raise RuntimeError(f"PPO store is {self._state}")

    def append(self, name: str, payload: bytes) -> None:
        self._require_open()
        try:
            if (
                not _is_hot_record(name)
                or type(payload) is not bytes
                or not 0 < len(payload) <= MAX_PAYLOAD
            ):
                raise ValueError("invalid hot record path or payload")
            count = self._count + 1
            total = self._total + len(payload)
            if count > MAX_RECORDS or total > MAX_TOTAL:
                raise ValueError("PPO evidence record budget exceeded")
            head = _chain(self._head, self._count, name, payload)
            c = self._connection
            with c.transaction():
                c.execute("SET LOCAL synchronous_commit TO on")
                changed = c.execute(
                    """UPDATE ppo_evidence_v1.attempts SET count=%s,head=%s,total=%s
                    WHERE id=%s AND count=%s AND head=%s AND total=%s AND NOT sealed""",
                    (
                        count,
                        head,
                        total,
                        self.attempt_id,
                        self._count,
                        self._head,
                        self._total,
                    ),
                ).rowcount
                if changed != 1:
                    raise ValueError("stale PPO frontier")
                c.execute(
                    "INSERT INTO ppo_evidence_v1.records VALUES(%s,%s,%s,%s,%s,%s)",
                    (self.attempt_id, self._count, name, payload, _sha(payload), head),
                )
            self._count, self._head, self._total = count, head, total
        except BaseException:
            # Includes an uncertain COMMIT. Never retry or assume rollback.
            self._state = "poisoned"
            raise

    def snapshot(self) -> Snapshot:
        self._require_open()
        try:
            with self._connection.transaction():
                self._connection.execute(
                    "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"
                )
                return _snapshot(
                    self._connection,
                    self.attempt_id,
                    self._count,
                    self._head,
                    self._total,
                    False,
                )
        except BaseException:
            self._state = "poisoned"
            raise

    def seal(self, expected: Snapshot) -> StorePin:
        self._require_open()
        try:
            if (
                not self._count
                or type(expected) is not Snapshot
                or expected != self.snapshot()
            ):
                raise ValueError("seal frontier differs or is empty")
            with self._connection.transaction():
                self._connection.execute("SET LOCAL synchronous_commit TO on")
                changed = self._connection.execute(
                    """UPDATE ppo_evidence_v1.attempts SET sealed=true
                    WHERE id=%s AND count=%s AND head=%s AND total=%s AND NOT sealed""",
                    (self.attempt_id, self._count, self._head, self._total),
                ).rowcount
                if changed != 1:
                    raise ValueError("stale PPO seal frontier")
            self._state = "sealed"
            return StorePin(self.attempt_id, self._count, self._head.hex(), self._total)
        except BaseException:
            self._state = "poisoned"
            raise

    def close(self) -> None:
        self._require_owner()
        self._connection.close()
        self._state = "closed"

    def __enter__(self) -> PostgresRecordStore:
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
        except BaseException as error:
            if exc is None:
                raise
            exc.add_note(f"PPO PostgreSQL close also failed: {type(error).__name__}")
