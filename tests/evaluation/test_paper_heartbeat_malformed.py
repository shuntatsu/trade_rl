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


@pytest.mark.parametrize(("opening", "closing"), [(b"[", b"]"), (b'{"x":', b"}")])
@pytest.mark.parametrize("supervisor", [False, True])
def test_heartbeat_rejects_excessive_json_nesting(
    tmp_path: Path, opening: bytes, closing: bytes, supervisor: bool
) -> None:
    name = watchdog.SUPERVISOR_HEARTBEAT_NAME if supervisor else watchdog.HEARTBEAT_NAME
    path = tmp_path / name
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
