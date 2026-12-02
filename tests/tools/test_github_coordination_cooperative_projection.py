"""Registry-bound human Issue projection HTTP and durable intent oracles."""

from __future__ import annotations

import hashlib
import io
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from copy import deepcopy
from dataclasses import replace

import pytest

from tests.tools.test_github_coordination_cooperative_enrollment import GitHub
from tests.tools.test_github_coordination_enrollment_transaction import AFTER, ISSUE
from tools import github_coordination_cooperative_projection as p
from tools.agent_repo.coordination.github_state import render_status_comment
from tools.agent_repo.coordination.model import TaskCondition

URL = "https://api.github.com/repos/shuntatsu/trade_rl"
OWNER = 148511409
TASK = "T1067-P0"
pytestmark = pytest.mark.skipif(
    not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"),
    reason="POSIX journal",
)


class Server(GitHub):
    def __init__(self):
        super().__init__()
        self.oid = AFTER
        self.comments = []
        self.issue["comments"] = 0
        self.comment_writes = []
        self.projection_mode = ""
        self.comment_reads = 0
        self.drift_after = None
        self.journal_dir = None

    def old_comment(self):
        status = replace(
            self.status, condition=TaskCondition.BLOCKED, blocking_reason="old"
        )
        self.comments = [self.comment(71, render_status_comment(status))]
        self.issue["comments"] = 1

    def comment(self, id, body, author=OWNER):
        return {
            "id": id,
            "user": {"id": author},
            "body": body,
            "updated_at": "2026-11-23T00:00:00Z",
            "issue_url": URL + f"/issues/{ISSUE}",
        }

    def open(self, req, timeout):
        method, url = req.get_method(), req.full_url
        prefix = URL + f"/issues/{ISSUE}/comments"
        if url.startswith(prefix + "?"):
            assert method == "GET" and req.get_header("Authorization") == "Bearer token"
            query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
            assert query["per_page"] == ["100"]
            page = int(query["page"][0])
            self.comment_reads += 1
            value = deepcopy(self.comments[(page - 1) * 100 : page * 100])
            if self.projection_mode == "edit_during_scan" and self.comment_reads == 2:
                value[0]["body"] += " drift"
            if self.projection_mode == "ref_during_scan" and self.comment_reads == 2:
                self.oid = "f" * 40
            self.calls.append((method, url))
            return io.BytesIO(json.dumps(value).encode())
        if (method == "POST" and url == prefix) or (
            method == "PATCH" and url.startswith(URL + "/issues/comments/")
        ):
            self.comment_writes.append((method, url))
            assert req.get_header("Authorization") == "Bearer token"
            data = json.loads(req.data)
            assert data == {"body": render_status_comment(self.status)}
            journal = (
                self.journal_dir / f"projection-{self.oid}-{self.status.task_id}.jsonl"
            )
            assert [
                json.loads(line)["stage"] for line in journal.read_text().splitlines()
            ] == ["PREPARED", "DISPATCH-INTENT"]
            if method == "POST":
                value = self.comment(73, data["body"])
                self.comments.append(value)
            else:
                comment_id = int(url.rsplit("/", 1)[-1])
                assert self.comments[0]["id"] == comment_id
                value = self.comment(comment_id, data["body"])
                self.comments[0] = value
            self.issue["comments"] = len(self.comments)
            self.issue["updated_at"] = "2026-11-23T00:01:00Z"
            if self.drift_after:
                self.drift_after(self)
            if self.projection_mode == "lost":
                raise urllib.error.URLError("lost reply")
            result = deepcopy(value)
            if self.projection_mode == "wrong_id":
                result["id"] = 99
            elif self.projection_mode == "wrong_author":
                result["user"]["id"] = 999
            return io.BytesIO(json.dumps(result).encode())
        return super().open(req, timeout)


@pytest.fixture
def server(monkeypatch, tmp_path):
    g = Server()
    tmp_path.chmod(0o700)
    g.journal_dir = tmp_path
    monkeypatch.setattr(urllib.request, "build_opener", lambda *a: g)
    return g


def preview(server):
    return p.preview_cooperative_projection(
        "token", expected_registry_oid=AFTER, task_id=server.status.task_id
    )


def publish(server, expected, **kw):
    args = dict(expected=expected, journal_directory=server.journal_dir, apply=True)
    args.update(kw)
    return p.publish_cooperative_projection("token", **args)


def test_initial_empty_issue_and_actual_post_then_noop(server):
    plan = preview(server)
    assert plan.action == "create" and plan.comment_id is None
    assert plan.body == render_status_comment(server.status)
    assert not server.comment_writes
    result = publish(server, plan)
    assert result["projection_published"] is True and result["comment_id"] == 73
    assert result["issue_readback_verified"] is True
    assert not result["authoritative_registry_established"]
    assert not result["task_registry_complete"]
    assert not result["cleanup_authorized"]
    assert preview(server).action == "unchanged"
    assert len(server.comment_writes) == 1
    assert not server.mutations


def test_refresh_requires_exact_old_comment(server):
    server.old_comment()
    plan = preview(server)
    assert plan.action == "update" and plan.comment_id == 71
    assert (
        plan.previous_body_sha256
        == hashlib.sha256(server.comments[0]["body"].encode()).hexdigest()
    )
    result = publish(server, plan)
    assert result["comment_id"] == 71 and len(server.comments) == 1
    assert server.comment_writes == [("PATCH", URL + "/issues/comments/71")]
    assert preview(server).action == "unchanged"


@pytest.mark.parametrize(
    "mode",
    [
        "closed",
        "wrong_node",
        "wrong_repo",
        "foreign_author",
        "duplicate",
        "malformed",
        "unknown",
        "missing_task",
        "ref",
        "bad_count",
    ],
)
def test_malformed_source_or_roster_refuses(server, mode):
    if mode == "closed":
        server.issue["state"] = "closed"
    elif mode == "wrong_node":
        server.issue["node_id"] = "wrong"
    elif mode == "wrong_repo":
        server.repo["id"] = 1
    elif mode == "foreign_author":
        server.comments = [
            server.comment(71, render_status_comment(server.status), 999)
        ]
    elif mode == "duplicate":
        server.comments = [
            server.comment(71, render_status_comment(server.status)),
            server.comment(72, render_status_comment(server.status)),
        ]
    elif mode == "malformed":
        server.comments = [server.comment(71, "<!-- agent-coordination:T1067-P0 -->")]
    elif mode == "unknown":
        server.comments = [
            server.comment(
                71,
                render_status_comment(
                    replace(
                        server.status,
                        task_id="OTHER",
                        lease_branch="agent/OTHER/e0001-worker-a",
                    )
                ),
            )
        ]
    elif mode == "missing_task":
        with pytest.raises(ValueError):
            p.preview_cooperative_projection(
                "token", expected_registry_oid=AFTER, task_id="UNREGISTERED"
            )
        assert not server.comment_writes
        return
    elif mode == "ref":
        server.oid = "f" * 40
    server.issue["comments"] = len(server.comments)
    if mode == "bad_count":
        server.issue["comments"] = True
    with pytest.raises((ValueError, RuntimeError)):
        preview(server)
    assert not server.comment_writes


def test_preview_pins_exact_full_roster(server):
    plan = preview(server)
    server.comments.append(server.comment(88, "ordinary discussion", 999))
    server.issue["comments"] = 1
    with pytest.raises(ValueError, match="changed"):
        publish(server, plan)
    assert not server.comment_writes


def test_stale_update_before_image_refuses(server):
    server.old_comment()
    plan = preview(server)
    server.comments[0]["body"] = render_status_comment(server.status)
    with pytest.raises(ValueError, match="changed"):
        publish(server, plan)
    assert not server.comment_writes


@pytest.mark.parametrize("mode", ["lost", "wrong_id", "wrong_author"])
def test_unconfirmed_write_or_readback_requires_no_retry(server, mode):
    plan = preview(server)
    server.projection_mode = mode
    with pytest.raises((p.ProjectionMutationUnconfirmed, p.ProjectionReadbackFailed)):
        publish(server, plan)
    assert len(server.comment_writes) == 1
    assert preview(server).action == "unchanged"
    with pytest.raises((FileExistsError, ValueError)):
        publish(server, plan)
    assert len(server.comment_writes) == 1


@pytest.mark.parametrize("field", ["oid", "issue", "comment"])
def test_post_ack_drift_is_not_success(server, field):
    plan = preview(server)

    def drift(s):
        if field == "oid":
            s.oid = "f" * 40
        elif field == "issue":
            s.issue["state"] = "closed"
        else:
            s.comments.append(s.comment(74, render_status_comment(s.status)))
            s.issue["comments"] = 2

    server.drift_after = drift
    with pytest.raises(p.ProjectionReadbackFailed):
        publish(server, plan)
    assert len(server.comment_writes) == 1


@pytest.mark.parametrize("apply", [False, 1, None])
def test_explicit_apply_required_before_network(server, apply):
    plan = preview(server)
    count = len(server.calls)
    with pytest.raises(ValueError):
        publish(server, plan, apply=apply)
    assert len(server.calls) == count and not server.comment_writes


def test_existing_journal_blocks_before_network(server):
    plan = preview(server)
    (
        server.journal_dir / f"projection-{AFTER}-{server.status.task_id}.jsonl"
    ).write_text("retained")
    count = len(server.calls)
    with pytest.raises(FileExistsError):
        publish(server, plan)
    assert len(server.calls) == count and not server.comment_writes


def test_ref_drift_during_comment_scan_refuses(server):
    server.projection_mode = "ref_during_scan"
    with pytest.raises(ValueError):
        preview(server)
    assert not server.comment_writes


def test_foreign_fence_is_not_overwritten(server):
    server.comments = [
        server.comment(
            71, render_status_comment(replace(server.status, task_revision=2))
        )
    ]
    server.issue["comments"] = 1
    with pytest.raises(ValueError, match="different Task fence"):
        preview(server)
    assert not server.comment_writes


def test_prior_uncertain_journal_blocks_new_registry_version(server):
    plan = preview(server)
    f = server.journal_dir / f"projection-{'e' * 40}-{server.status.task_id}.jsonl"
    f.write_text('{"stage":"PREPARED"}\n')
    f.chmod(0o600)
    count = len(server.calls)
    with pytest.raises(ValueError, match="unresolved earlier"):
        publish(server, plan)
    assert len(server.calls) == count and not server.comment_writes


def test_local_directory_lock_refuses_concurrent_publisher(server):
    import fcntl

    plan = preview(server)
    fd = os.open(server.journal_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        count = len(server.calls)
        with pytest.raises(BlockingIOError):
            publish(server, plan)
        assert len(server.calls) == count and not server.comment_writes
    finally:
        os.close(fd)


def test_drift_after_fsync_prevents_dispatch(server, monkeypatch):
    plan = preview(server)
    record = p._record

    def drift(stream, stage, **fields):
        record(stream, stage, **fields)
        if stage == "DISPATCH-INTENT":
            server.oid = "f" * 40

    monkeypatch.setattr(p, "_record", drift)
    with pytest.raises(ValueError, match="changed"):
        publish(server, plan)
    assert not server.comment_writes
    assert [
        json.loads(line)["stage"]
        for line in next(server.journal_dir.glob("projection-*.jsonl"))
        .read_text()
        .splitlines()
    ] == ["PREPARED", "DISPATCH-INTENT"]


def test_stable_existing_comment_pagination(server):
    server.old_comment()
    for i in range(99):
        server.comments.append(server.comment(100 + i, "ordinary discussion", 99))
    server.issue["comments"] = 100
    plan = preview(server)
    assert plan.action == "update" and server.comment_reads == 4


def test_duplicate_json_fields_in_comment_list_refuse(server, monkeypatch):
    original = server.open

    def open_bad(req, timeout):
        if "/comments?" in req.full_url:
            return io.BytesIO(b'[{"id":1,"id":2}]')
        return original(req, timeout)

    monkeypatch.setattr(server, "open", open_bad)
    with pytest.raises(ValueError):
        preview(server)
    assert not server.comment_writes


def test_verified_prior_journal_allows_new_same_fence_status_refresh(server):
    from tools.agent_repo.coordination.registry import REGISTRY_V2, CoordinatorRegistry

    plan = preview(server)
    first = publish(server, plan)
    assert first["comment_id"] == 73
    old_journal = (
        server.journal_dir / f"projection-{AFTER}-{server.status.task_id}.jsonl"
    )
    old_bytes = old_journal.read_bytes()
    server.status = replace(
        server.status,
        condition=TaskCondition.BLOCKED,
        blocking_reason="verified state update",
    )
    entry = replace(server.after.entries[0], status=server.status)
    next_registry = CoordinatorRegistry(
        server.after.repository, (entry,), schema_version=REGISTRY_V2
    )
    server.oid = "e" * 40
    server.store(server.oid, next_registry.canonical_bytes(), [{"sha": AFTER}])
    next_plan = p.preview_cooperative_projection(
        "token", expected_registry_oid=server.oid, task_id=server.status.task_id
    )
    assert next_plan.action == "update" and next_plan.comment_id == 73
    result = publish(server, next_plan)
    assert result["comment_id"] == 73 and len(server.comments) == 1
    assert old_journal.read_bytes() == old_bytes
    assert len(server.comment_writes) == 2
    assert not server.mutations


def _inspect(server, **overrides):
    args = dict(
        expected_registry_oid=AFTER,
        task_id=server.status.task_id,
        journal_directory=server.journal_dir,
    )
    args.update(overrides)
    return p.inspect_cooperative_projection("token", **args)


def _journal(server):
    return server.journal_dir / f"projection-{AFTER}-{server.status.task_id}.jsonl"


def _assert_observation_only(result):
    for field in (
        "mutation_attempted",
        "retry_authorized",
        "rollback_authorized",
        "writer_attribution_verified",
        "transaction_outcome_proven",
        "authoritative_registry_established",
        "task_registry_complete",
        "lease_reassignment_authorized",
        "cleanup_authorized",
        "server_comment_cas_verified",
    ):
        assert result[field] is False


def test_inspect_lost_create_ack_without_retry(server):
    plan = preview(server)
    server.projection_mode = "lost"
    with pytest.raises(p.ProjectionMutationUnconfirmed):
        publish(server, plan)
    journal = _journal(server)
    original = journal.read_bytes()
    result = _inspect(server)
    assert result["classification"] == "AFTER_OBSERVED_UNATTRIBUTED"
    assert result["observed_comment_id"] == 73
    assert result["journal_stage"] == "DISPATCH-INTENT"
    assert result["journal_sha256"] == hashlib.sha256(original).hexdigest()
    _assert_observation_only(result)
    assert journal.read_bytes() == original
    assert len(server.comment_writes) == 1 and not server.mutations


def test_inspect_observed_before_is_not_proof_unapplied(server, monkeypatch):
    plan = preview(server)

    def fail(*args):
        raise TimeoutError("unconfirmed before local observation")

    monkeypatch.setattr(p._ProjectionApi, "publish", fail)
    with pytest.raises(p.ProjectionMutationUnconfirmed):
        publish(server, plan)
    result = _inspect(server)
    assert result["classification"] == "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED"
    assert result["observed_comment_id"] is None
    _assert_observation_only(result)
    assert not server.comment_writes


def test_inspect_conflicting_comment_after_lost_update(server):
    server.old_comment()
    plan = preview(server)
    server.projection_mode = "lost"
    with pytest.raises(p.ProjectionMutationUnconfirmed):
        publish(server, plan)
    server.comments[0]["body"] = render_status_comment(
        replace(
            server.status, condition=TaskCondition.BLOCKED, blocking_reason="different"
        )
    )
    result = _inspect(server)
    assert result["classification"] == "CONFLICTING_PROJECTION_OBSERVED"
    _assert_observation_only(result)
    assert len(server.comment_writes) == 1


def test_inspect_wrong_ack_id_is_conflict_even_when_body_matches(server):
    plan = preview(server)
    server.projection_mode = "wrong_id"
    with pytest.raises(p.ProjectionReadbackFailed):
        publish(server, plan)
    result = _inspect(server)
    assert result["classification"] == "CONFLICTING_PROJECTION_OBSERVED"
    assert result["observed_comment_id"] == 73
    _assert_observation_only(result)
    assert len(server.comment_writes) == 1


def test_inspect_verified_journal_without_mutation(server):
    publish(server, preview(server))
    original = _journal(server).read_bytes()
    result = _inspect(server)
    assert result["classification"] == "AFTER_OBSERVED_UNATTRIBUTED"
    assert result["journal_stage"] == "VERIFIED"
    _assert_observation_only(result)
    assert _journal(server).read_bytes() == original
    assert len(server.comment_writes) == 1


@pytest.mark.parametrize(
    "change",
    [
        "intent_extra",
        "dispatch_digest",
        "dispatch_float",
        "receipt_false",
        "receipt_id",
        "receipt_extra",
        "bad_stage",
        "truncated",
        "duplicate_key",
    ],
)
def test_inspect_rejects_malformed_journal_before_network(server, change):
    publish(server, preview(server))
    journal = _journal(server)
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    if change == "intent_extra":
        rows[0]["other"] = "unknown"
    elif change == "dispatch_digest":
        rows[1]["body_sha256"] = "1" * 64
    elif change == "dispatch_float":
        rows[1]["issue_number"] = float(rows[1]["issue_number"])
    elif change == "receipt_false":
        rows[3]["receipt"]["retry_authorized"] = True
    elif change == "receipt_id":
        rows[3]["receipt"]["comment_id"] = 99
    elif change == "receipt_extra":
        rows[3]["receipt"]["other"] = 1
    elif change == "bad_stage":
        rows[2]["stage"] = "PREPARED"
    raw = b"".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        for row in rows
    )
    if change == "truncated":
        raw = raw[:-1]
    elif change == "duplicate_key":
        raw = raw.replace(
            b'"stage":"PREPARED"', b'"stage":"PREPARED","stage":"PREPARED"'
        )
    journal.write_bytes(raw)
    calls = len(server.calls)
    with pytest.raises(ValueError):
        _inspect(server)
    assert len(server.calls) == calls and len(server.comment_writes) == 1
    assert journal.read_bytes() == raw


def test_inspect_binds_intent_to_registry_payload(server):
    publish(server, preview(server))
    journal = _journal(server)
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    for row in rows[:2]:
        row["body_sha256"] = "1" * 64
    rows[3]["receipt"]["body_sha256"] = "1" * 64
    journal.write_bytes(
        b"".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n"
            for row in rows
        )
    )
    with pytest.raises(ValueError, match="intent differs"):
        _inspect(server)
    assert len(server.comment_writes) == 1


def test_inspect_ref_move_does_not_authorize_recovery(server):
    publish(server, preview(server))
    server.oid = "f" * 40
    with pytest.raises(ValueError, match="registry ref changed"):
        _inspect(server)
    assert len(server.comment_writes) == 1


def test_inspect_requires_private_journal(server):
    publish(server, preview(server))
    _journal(server).chmod(0o644)
    calls = len(server.calls)
    with pytest.raises(ValueError):
        _inspect(server)
    assert len(server.calls) == calls


def test_prior_corrupt_verified_receipt_blocks_new_version(server):
    publish(server, preview(server))
    journal = _journal(server)
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    rows[-1]["receipt"]["comment_id"] = 999
    journal.write_bytes(
        b"".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n"
            for row in rows
        )
    )
    from tools.agent_repo.coordination.registry import REGISTRY_V2, CoordinatorRegistry

    server.status = replace(
        server.status, condition=TaskCondition.BLOCKED, blocking_reason="update"
    )
    entry = replace(server.after.entries[0], status=server.status)
    new_registry = CoordinatorRegistry(
        server.after.repository, (entry,), schema_version=REGISTRY_V2
    )
    server.oid = "e" * 40
    server.store(server.oid, new_registry.canonical_bytes(), [{"sha": AFTER}])
    plan = p.preview_cooperative_projection(
        "token", expected_registry_oid=server.oid, task_id=server.status.task_id
    )
    assert plan.action == "update"
    calls = len(server.calls)
    with pytest.raises(ValueError, match="exact verified receipt"):
        publish(server, plan)
    assert len(server.calls) == calls and len(server.comment_writes) == 1


def test_inspect_rejects_concurrent_publisher(server):
    import fcntl

    publish(server, preview(server))
    fd = os.open(server.journal_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        calls = len(server.calls)
        with pytest.raises(BlockingIOError):
            _inspect(server)
        assert len(server.calls) == calls
    finally:
        os.close(fd)
