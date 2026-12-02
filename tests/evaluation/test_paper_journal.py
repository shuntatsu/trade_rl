import hashlib
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from trade_rl.artifacts import canonical_json_bytes
from trade_rl.evaluation.paper.store import PaperJournal


def initialized(tmp_path):
    root = tmp_path / "account"
    digest = PaperJournal.initialize(
        root, {"purpose": "test only", "initial_capital": 10000}
    )
    return root, digest, PaperJournal(root, expected_protocol_sha256=digest)


def test_protocol_bound_restart_recovers_exact_committed_events(tmp_path):
    root, digest, journal = initialized(tmp_path)
    assert journal.events() == []
    first = journal.append(
        "intent-1", "decision", {"lots": [17, -17]}, expected_parent=digest
    )
    second = journal.append(
        "observation-1",
        "observation",
        {"snapshot_sha256": "a" * 64},
        expected_parent=first["sha256"],
    )
    resumed = PaperJournal(root, expected_protocol_sha256=digest)
    assert resumed.events() == [first, second]
    assert first["event"]["sequence"] == 0 and second["event"]["sequence"] == 1
    assert second["event"]["parent"] == first["sha256"]
    assert (
        first["sha256"]
        == hashlib.sha256(canonical_json_bytes(first["event"])).hexdigest()
    )


def test_identical_command_retries_do_not_create_additional_events(tmp_path):
    root, digest, journal = initialized(tmp_path)
    first = journal.append(
        "intent-1", "decision", {"lots": [17, -17]}, expected_parent=digest
    )
    second = journal.append("obs-1", "observation", {}, expected_parent=first["sha256"])
    assert (
        journal.append(
            "intent-1", "decision", {"lots": [17, -17]}, expected_parent=digest
        )
        == first
    )
    assert PaperJournal(root, expected_protocol_sha256=digest).events() == [
        first,
        second,
    ]
    with pytest.raises(ValueError, match="idempotency"):
        journal.append(
            "intent-1", "decision", {"lots": [18, -18]}, expected_parent=digest
        )
    with pytest.raises(ValueError, match="idempotency"):
        journal.append(
            "intent-1",
            "decision",
            {"lots": [17, -17]},
            expected_parent=second["sha256"],
        )


def test_stale_parent_never_appends(tmp_path):
    _, digest, journal = initialized(tmp_path)
    first = journal.append("one", "decision", {}, expected_parent=digest)
    with pytest.raises(ValueError, match="parent"):
        journal.append("two", "observation", {}, expected_parent=digest)
    assert journal.events() == [first]


def test_two_writers_from_same_tip_have_one_winner(tmp_path):
    root, digest, journal = initialized(tmp_path)

    def write(key):
        try:
            return PaperJournal(root, expected_protocol_sha256=digest).append(
                key, "decision", {}, expected_parent=digest
            )
        except ValueError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        values = list(pool.map(write, ["one", "two"]))
    assert sum(value is not None for value in values) == 1
    assert len(journal.events()) == 1


def test_concurrent_exact_retries_share_one_event(tmp_path):
    root, digest, journal = initialized(tmp_path)

    def write(_):
        return PaperJournal(root, expected_protocol_sha256=digest).append(
            "one", "decision", {}, expected_parent=digest
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        values = list(pool.map(write, range(2)))
    assert values[0] == values[1] and journal.events() == [values[0]]


def test_initialization_and_open_never_overwrite_or_create_wrong_root(tmp_path):
    root, digest, journal = initialized(tmp_path)
    before = (root / "protocol.json").read_bytes()
    with pytest.raises(FileExistsError):
        PaperJournal.initialize(root, {"changed": True})
    with pytest.raises(ValueError, match="protocol"):
        PaperJournal(root, expected_protocol_sha256="0" * 64)
    missing = tmp_path / "missing"
    with pytest.raises(ValueError):
        PaperJournal(missing, expected_protocol_sha256=digest)
    assert not missing.exists()
    assert (root / "protocol.json").read_bytes() == before and journal.events() == []


def test_tampered_protocol_fails_before_database_write(tmp_path):
    root, digest, journal = initialized(tmp_path)
    (root / "protocol.json").write_text("{}")
    with pytest.raises(ValueError, match="protocol"):
        journal.append("one", "decision", {}, expected_parent=digest)


def test_updates_and_deletes_are_rejected_by_database(tmp_path):
    root, digest, journal = initialized(tmp_path)
    journal.append("one", "decision", {}, expected_parent=digest)
    with sqlite3.connect(root / "journal.sqlite") as db:
        with pytest.raises(sqlite3.DatabaseError):
            db.execute("DELETE FROM events")
        with pytest.raises(sqlite3.DatabaseError):
            db.execute("UPDATE events SET sha256='bad'")
    assert len(journal.events()) == 1


def test_database_rejects_gap_insertion_and_sql_replace(tmp_path):
    root, digest, journal = initialized(tmp_path)
    first = journal.append("one", "decision", {}, expected_parent=digest)
    with sqlite3.connect(root / "journal.sqlite") as db:
        with pytest.raises(sqlite3.DatabaseError):
            db.execute("INSERT INTO events VALUES(5,?,?,?)", ("gap", "a" * 64, b"{}"))
        with pytest.raises(sqlite3.DatabaseError):
            db.execute(
                "INSERT OR REPLACE INTO events VALUES(0,?,?,?)",
                ("one", "a" * 64, b"{}"),
            )
        with pytest.raises(sqlite3.DatabaseError):
            db.execute(
                "INSERT OR REPLACE INTO events VALUES(1,?,?,?)",
                ("one", "a" * 64, b"{}"),
            )
        with pytest.raises(sqlite3.DatabaseError):
            db.execute(
                "INSERT OR REPLACE INTO events VALUES(1,?,?,?)",
                ("two", first["sha256"], b"{}"),
            )
    assert journal.events() == [first]


def test_external_event_corruption_is_detected_on_rebuild(tmp_path):
    root, digest, journal = initialized(tmp_path)
    journal.append("one", "decision", {}, expected_parent=digest)
    with sqlite3.connect(root / "journal.sqlite") as db:
        db.execute("DROP TRIGGER events_no_update")
        db.execute("UPDATE events SET body=?", (b"{}",))
    with pytest.raises(ValueError, match="event|digest"):
        journal.events()


def test_process_death_before_commit_leaves_only_committed_prefix(tmp_path):
    root, digest, journal = initialized(tmp_path)
    first = journal.append("one", "decision", {}, expected_parent=digest)
    code = """
import os,sqlite3,sys
db=sqlite3.connect(sys.argv[1],isolation_level=None)
db.execute('BEGIN IMMEDIATE')
db.execute('INSERT INTO events(sequence,event_key,sha256,body) VALUES(1,?,?,?)',('interrupted','x'*64,b'{}'))
os._exit(7)
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(root / "journal.sqlite")],
        capture_output=True,
        check=False,
    )
    assert result.returncode == 7, result.stderr
    assert journal.events() == [first]
    second = journal.append(
        "interrupted", "observation", {}, expected_parent=first["sha256"]
    )
    assert second["event"]["sequence"] == 1
    assert len(PaperJournal(root, expected_protocol_sha256=digest).events()) == 2


def test_restart_recovers_hot_rollback_journal_after_dirty_pages_reach_disk(tmp_path):
    root, digest, journal = initialized(tmp_path)
    first = journal.append("one", "decision", {}, expected_parent=digest)
    code = """
import os,sqlite3,sys
db=sqlite3.connect(sys.argv[1],isolation_level=None)
db.execute('PRAGMA cache_size=1')
db.execute('BEGIN IMMEDIATE')
db.execute('INSERT INTO events(sequence,event_key,sha256,body) VALUES(1,?,?,?)',('interrupted','x'*64,b'x'*1000000))
os._exit(7)
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(root / "journal.sqlite")],
        capture_output=True,
        check=False,
    )
    assert result.returncode == 7, result.stderr
    assert (root / "journal.sqlite-journal").stat().st_size > 512
    resumed = PaperJournal(root, expected_protocol_sha256=digest)
    assert resumed.events() == [first]
    resumed.append("interrupted", "observation", {}, expected_parent=first["sha256"])
    assert len(resumed.events()) == 2


@pytest.mark.parametrize(
    "key,kind,payload",
    [
        ("", "decision", {}),
        ("x", "", {}),
        ("x", "INVALID", {}),
        ("x", "decision", {"bad": float("nan")}),
        ("x", "decision", []),
    ],
)
def test_invalid_event_cannot_modify_journal(tmp_path, key, kind, payload):
    _, digest, journal = initialized(tmp_path)
    with pytest.raises((TypeError, ValueError)):
        journal.append(key, kind, payload, expected_parent=digest)
    assert journal.events() == []


def test_verified_event_iterator_rejects_invalid_tail_before_yielding_prefix(tmp_path):
    root, digest, journal = initialized(tmp_path)
    first = journal.append("one", "observation", {}, expected_parent=digest)
    journal.append("two", "observation", {}, expected_parent=first["sha256"])
    with sqlite3.connect(root / "journal.sqlite") as connection:
        connection.execute("DROP TRIGGER events_no_update")
        connection.execute("UPDATE events SET body=? WHERE sequence=1", (b"{}",))

    with pytest.raises(ValueError, match="digest"):
        next(journal.iter_events())


def test_verified_event_iterator_holds_one_read_snapshot_until_closed(tmp_path):
    root, digest, journal = initialized(tmp_path)
    with sqlite3.connect(root / "journal.sqlite") as connection:
        connection.execute("PRAGMA journal_mode=WAL")
    first = journal.append("one", "observation", {}, expected_parent=digest)
    second = journal.append("two", "observation", {}, expected_parent=first["sha256"])
    stream = journal.iter_events()
    assert next(stream) == first

    third = journal.append("three", "observation", {}, expected_parent=second["sha256"])
    assert list(stream) == [second]
    assert journal.events() == [first, second, third]


def _nested_journal(
    tmp_path, member, nested, *, invalid_digest=False, invalid_schema=False
):
    root, digest, _ = initialized(tmp_path)
    if member == "protocol":
        raw = (
            b'{"protocol":{"nested":'
            + nested
            + b'},"schema":"paper_journal_protocol_v1"}'
        )
        if invalid_schema:
            raw = raw.replace(b"paper_journal_protocol_v1", b"invalid_protocol")
        path = root / "protocol.json"
        path.write_bytes(raw)
        digest = "0" * 64 if invalid_digest else hashlib.sha256(raw).hexdigest()
    else:
        raw = (
            b'{"key":"one","kind":"observation","parent":"'
            + digest.encode()
            + b'","payload":{"nested":'
            + nested
            + b'},"schema":"paper_journal_event_v1","sequence":0}'
        )
        if invalid_schema:
            raw = raw.replace(b"paper_journal_event_v1", b"invalid_event")
        path = root / "journal.sqlite"
        with sqlite3.connect(path) as db:
            db.execute(
                "INSERT INTO events VALUES(0,?,?,?)",
                (
                    "one",
                    "0" * 64 if invalid_digest else hashlib.sha256(raw).hexdigest(),
                    raw,
                ),
            )
    return root, digest


def _journal_bytes(root):
    return {path.name: path.read_bytes() for path in root.iterdir()}


@pytest.mark.parametrize("member", ["protocol", "event"])
@pytest.mark.parametrize("opening,closing", [(b"[", b"]"), (b'{"x":', b"}")])
def test_nested_journal_decoder_error_is_classified(tmp_path, member, opening, closing):
    nested = opening * 10000 + b"0" + closing * 10000
    root, digest = _nested_journal(tmp_path, member, nested)
    before = _journal_bytes(root)
    with pytest.raises(
        ValueError, match=f"paper {member} exceeds JSON recursion limit"
    ) as caught:
        PaperJournal(root, expected_protocol_sha256=digest, read_only=True)
    assert isinstance(caught.value.__cause__, RecursionError)
    assert _journal_bytes(root) == before


@pytest.mark.parametrize("member", ["protocol", "event"])
@pytest.mark.parametrize("invalid_schema", [False, True])
def test_nested_journal_canonical_error_is_classified(tmp_path, member, invalid_schema):
    nested = b'{"x":' * 300 + b"0" + b"}" * 300
    root, digest = _nested_journal(
        tmp_path, member, nested, invalid_schema=invalid_schema
    )
    before = _journal_bytes(root)
    code = """
import json, sqlite3, sys, traceback
from pathlib import Path
sys.path.insert(0, sys.argv[4])
from trade_rl.artifacts import canonical_json_bytes
from trade_rl.evaluation.paper.store import PaperJournal
root, digest, member = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
if member == "protocol":
    raw = (root / "protocol.json").read_bytes()
else:
    with sqlite3.connect((root / "journal.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        raw = db.execute("SELECT body FROM events").fetchone()[0]
sys.setrecursionlimit(500)
decoded = json.loads(raw)
try:
    canonical_json_bytes(decoded)
except RecursionError:
    pass
else:
    raise AssertionError("canonical recursion precondition absent")
try:
    PaperJournal(root, expected_protocol_sha256=digest, read_only=True)
except ValueError as error:
    if sys.argv[5] == "bad_schema":
        expected = (
            "paper protocol schema or canonical bytes mismatch"
            if member == "protocol" else "paper event schema mismatch"
        )
        assert str(error) == expected, str(error)
        assert error.__cause__ is None
    else:
        assert str(error) == f"paper {member} exceeds JSON recursion limit"
        assert isinstance(error.__cause__, RecursionError)
        frames = {
            (frame.f_globals.get("__name__"), frame.f_code.co_name)
            for frame, _ in traceback.walk_tb(error.__cause__.__traceback__)
        }
        expected = "_protocol" if member == "protocol" else "_record"
        assert ("trade_rl.evaluation.paper.store", expected) in frames, frames
        assert any(name == "canonical_json_bytes" for _, name in frames), frames
else:
    raise AssertionError("malformed journal accepted")
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(root),
            digest,
            member,
            str(Path(__file__).resolve().parents[2]),
            "bad_schema" if invalid_schema else "valid_schema",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert _journal_bytes(root) == before


@pytest.mark.parametrize("member", ["protocol", "event"])
def test_nested_journal_digest_mismatch_precedes_decode(tmp_path, member):
    nested = b'{"x":' * 10000 + b"0" + b"}" * 10000
    root, digest = _nested_journal(tmp_path, member, nested, invalid_digest=True)
    before = _journal_bytes(root)
    with pytest.raises(ValueError, match=f"^paper {member} digest mismatch$") as caught:
        PaperJournal(root, expected_protocol_sha256=digest, read_only=True)
    assert caught.value.__cause__ is None
    assert _journal_bytes(root) == before
