"""Read-only malformed heartbeat regression tests on fabricated status files."""

import json
import math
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


@pytest.mark.parametrize(
    ("field", "token"),
    [
        ("pid", "1e400"),
        ("pid", "-1e400"),
        ("pid", "true"),
        ("pid", "1.5"),
        ("pid", "0"),
        ("pid", "-1"),
        ("pid", '"123"'),
        ("poll_seconds", "1e400"),
        ("poll_seconds", "1e308"),
        ("poll_seconds", "NaN"),
        ("poll_seconds", "true"),
        ("poll_seconds", "0"),
        ("poll_seconds", "-5"),
        ("poll_seconds", '"5"'),
        ("poll_seconds", "1" + "0" * 400),
        ("startup_grace_seconds", "1e400"),
        ("startup_grace_seconds", "NaN"),
        ("startup_grace_seconds", "true"),
        ("startup_grace_seconds", "0"),
        ("startup_grace_seconds", "-1"),
        ("startup_grace_seconds", '"300"'),
        ("startup_grace_seconds", "901"),
    ],
)
def test_supervisor_rejects_invalid_numeric_fields(tmp_path, field, token):
    original = _supervisor_bytes(tmp_path)
    path = tmp_path / watchdog.SUPERVISOR_HEARTBEAT_NAME
    record = json.loads(original)
    record[field] = "invalid_numeric_token"
    invalid = json.dumps(record).replace('"invalid_numeric_token"', token).encode()
    path.write_bytes(invalid)
    assert watchdog.read_supervisor_heartbeat(tmp_path, DIGEST) is None
    assert path.read_bytes() == invalid
    path.write_bytes(original)
    _assert_supervisor_valid(tmp_path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("poll_seconds", float("inf")),
        ("poll_seconds", 1e308),
        ("poll_seconds", 10**400),
        ("poll_seconds", float("nan")),
        ("poll_seconds", True),
        ("poll_seconds", "5"),
        ("startup_grace_seconds", float("inf")),
        ("startup_grace_seconds", float("nan")),
        ("startup_grace_seconds", True),
        ("startup_grace_seconds", "300"),
    ],
)
def test_watchdog_policy_rejects_invalid_supervisor_timing(field, value):
    with pytest.raises(ValueError, match="finite|positive|grace"):
        watchdog.WatchdogPolicy(**{field: value})


def test_supervisor_accepts_native_integer_timing_and_grace_boundary(tmp_path):
    original = _supervisor_bytes(tmp_path)
    path = tmp_path / watchdog.SUPERVISOR_HEARTBEAT_NAME
    record = json.loads(original)
    record.update(startup_grace_seconds=900, poll_seconds=5)
    path.write_text(json.dumps(record))
    heartbeat = watchdog.read_supervisor_heartbeat(tmp_path, DIGEST)
    assert heartbeat is not None
    assert heartbeat.startup_grace_seconds == 900.0
    assert heartbeat.poll_seconds == 5.0
    assert watchdog.WatchdogPolicy(startup_grace_seconds=900, poll_seconds=5)


@pytest.mark.parametrize(
    "field",
    [
        "stale_seconds",
        "restart_margin_seconds",
        "terminate_grace_seconds",
        "restart_delay_seconds",
    ],
)
@pytest.mark.parametrize("value", [float("inf"), float("nan"), True, "5", 10**400])
def test_policy_rejects_nonfinite_or_nonnative_other_intervals(field, value):
    with pytest.raises(ValueError, match="finite|positive|negative"):
        watchdog.WatchdogPolicy(**{field: value})


@pytest.mark.parametrize("value", [True, 0.5, float("inf"), float("nan"), "5"])
def test_policy_requires_native_nonnegative_restart_count(value):
    with pytest.raises(ValueError, match="integer|negative"):
        watchdog.WatchdogPolicy(max_restarts=value)


def test_policy_accepts_zero_restart_delay_and_count():
    policy = watchdog.WatchdogPolicy(restart_delay_seconds=0, max_restarts=0)
    assert policy.restart_delay_seconds == 0
    assert policy.max_restarts == 0


@pytest.mark.parametrize(
    "field", ["poll_seconds", "restart_delay_seconds", "terminate_grace_seconds"]
)
@pytest.mark.parametrize("value", [math.nextafter(900.0, math.inf), 1e10, 5e307])
def test_policy_refuses_out_of_domain_finite_os_waits(field, value):
    assert math.isfinite(value) and value > 900
    with pytest.raises(ValueError, match=field):
        watchdog.WatchdogPolicy(**{field: value})


@pytest.mark.parametrize(
    "field", ["poll_seconds", "restart_delay_seconds", "terminate_grace_seconds"]
)
@pytest.mark.parametrize("value", [900, 900.0, 0.25])
def test_policy_accepts_os_wait_boundary_without_coercion(field, value):
    policy = watchdog.WatchdogPolicy(**{field: value})
    assert getattr(policy, field) == value
    assert type(getattr(policy, field)) is type(value)


@pytest.mark.parametrize("value", [math.nextafter(900.0, math.inf), 901, 5e307])
def test_supervisor_reader_refuses_out_of_domain_finite_poll(tmp_path, value):
    original = _supervisor_bytes(tmp_path)
    path = tmp_path / watchdog.SUPERVISOR_HEARTBEAT_NAME
    malformed = json.loads(original)
    malformed["poll_seconds"] = value
    invalid = json.dumps(malformed).encode()
    path.write_bytes(invalid)
    try:
        assert watchdog.read_supervisor_heartbeat(tmp_path, DIGEST) is None
        assert path.read_bytes() == invalid
    finally:
        path.write_bytes(original)
    _assert_supervisor_valid(tmp_path)


@pytest.mark.parametrize("value", [900, 900.0])
def test_supervisor_reader_accepts_poll_wait_boundary(tmp_path, value):
    original = _supervisor_bytes(tmp_path)
    path = tmp_path / watchdog.SUPERVISOR_HEARTBEAT_NAME
    record = json.loads(original)
    record["poll_seconds"] = value
    path.write_text(json.dumps(record))
    heartbeat = watchdog.read_supervisor_heartbeat(tmp_path, DIGEST)
    assert heartbeat is not None
    assert heartbeat.poll_seconds == 900.0
