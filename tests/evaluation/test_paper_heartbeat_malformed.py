"""Read-only malformed heartbeat regression tests on fabricated status files."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from trade_rl.evaluation.paper import watchdog

DIGEST = "a" * 64
NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _collector_bytes(root: Path) -> bytes:
    watchdog.write_heartbeat(
        root,
        protocol_sha256=DIGEST,
        state="sleeping",
        pid=123,
        at=NOW,
        last_command_at=None,
        cycles=2,
    )
    return (root / watchdog.HEARTBEAT_NAME).read_bytes()


def _supervisor_bytes(root: Path) -> bytes:
    assert watchdog.write_supervisor_heartbeat(
        root,
        protocol_sha256=DIGEST,
        state="monitoring",
        pid=123,
        at=NOW,
        child_launched_at=NOW,
        startup_grace_seconds=300.0,
        poll_seconds=5.0,
    )
    return (root / watchdog.SUPERVISOR_HEARTBEAT_NAME).read_bytes()


def _assert_supervisor_valid(root: Path) -> None:
    heartbeat = watchdog.read_supervisor_heartbeat(root, DIGEST)
    assert heartbeat == watchdog.SupervisorHeartbeat(
        state="monitoring",
        pid=123,
        written_at=NOW,
        child_launched_at=NOW,
        startup_grace_seconds=300.0,
        poll_seconds=5.0,
    )


@pytest.mark.parametrize("bad_state", [[], {}])
def test_collector_rejects_unhashable_state(tmp_path: Path, bad_state: object) -> None:
    original = _collector_bytes(tmp_path)
    path = tmp_path / watchdog.HEARTBEAT_NAME
    malformed = json.loads(original)
    malformed["state"] = bad_state
    invalid = json.dumps(malformed).encode()
    path.write_bytes(invalid)
    with pytest.raises(ValueError, match="malformed"):
        watchdog.read_heartbeat(tmp_path, DIGEST)
    assert path.read_bytes() == invalid
    path.write_bytes(original)
    heartbeat = watchdog.read_heartbeat(tmp_path, DIGEST)
    assert heartbeat is not None and heartbeat.state == "sleeping"


@pytest.mark.parametrize("bad_value", [[], {}])
@pytest.mark.parametrize(
    "field", ["state", "pid", "startup_grace_seconds", "poll_seconds"]
)
def test_supervisor_rejects_unhashable_fields(tmp_path: Path, field, bad_value) -> None:
    original = _supervisor_bytes(tmp_path)
    _assert_supervisor_valid(tmp_path)
    path = tmp_path / watchdog.SUPERVISOR_HEARTBEAT_NAME
    malformed = json.loads(original)
    malformed[field] = bad_value
    invalid = json.dumps(malformed).encode()
    path.write_bytes(invalid)
    assert watchdog.read_supervisor_heartbeat(tmp_path, DIGEST) is None
    assert path.read_bytes() == invalid
    path.write_bytes(original)
    _assert_supervisor_valid(tmp_path)


@pytest.mark.parametrize(("opening", "closing"), [(b"[", b"]"), (b'{"x":', b"}")])
@pytest.mark.parametrize("supervisor", [False, True])
def test_heartbeat_rejects_excessive_json_nesting(
    tmp_path: Path, opening: bytes, closing: bytes, supervisor: bool
) -> None:
    name = watchdog.SUPERVISOR_HEARTBEAT_NAME if supervisor else watchdog.HEARTBEAT_NAME
    path = tmp_path / name
    original = _supervisor_bytes(tmp_path) if supervisor else _collector_bytes(tmp_path)
    if supervisor:
        _assert_supervisor_valid(tmp_path)
    else:
        assert watchdog.read_heartbeat(tmp_path, DIGEST) is not None
    invalid = opening * 10000 + b"0" + closing * 10000
    with pytest.raises(RecursionError):
        json.loads(invalid)
    path.write_bytes(invalid)
    if supervisor:
        assert watchdog.read_supervisor_heartbeat(tmp_path, DIGEST) is None
    else:
        with pytest.raises(ValueError, match="unreadable") as error:
            watchdog.read_heartbeat(tmp_path, DIGEST)
        assert isinstance(error.value.__cause__, RecursionError)
    assert path.read_bytes() == invalid
    path.write_bytes(original)
    if supervisor:
        _assert_supervisor_valid(tmp_path)
    else:
        heartbeat = watchdog.read_heartbeat(tmp_path, DIGEST)
        assert heartbeat is not None and heartbeat.state == "sleeping"


def test_supervisor_does_not_hide_unexpected_reader_failure(tmp_path, monkeypatch):
    original = _supervisor_bytes(tmp_path)
    path = tmp_path / watchdog.SUPERVISOR_HEARTBEAT_NAME
    _assert_supervisor_valid(tmp_path)
    failure = RuntimeError("synthetic unexpected reader failure")

    def fail_read(self):
        assert self == path
        raise failure

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", fail_read)
        with pytest.raises(RuntimeError) as caught:
            watchdog.read_supervisor_heartbeat(tmp_path, DIGEST)
        assert caught.value is failure
    assert path.read_bytes() == original
    _assert_supervisor_valid(tmp_path)
    path.unlink()
    assert watchdog.read_supervisor_heartbeat(tmp_path, DIGEST) is None
