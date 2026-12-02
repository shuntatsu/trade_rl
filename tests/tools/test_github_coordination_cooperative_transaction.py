"""Cooperative enrollment transaction: HTTP fixture, real local intent journal."""

from __future__ import annotations

import io
import json
import os
import urllib.error
import urllib.request
from datetime import timedelta

import pytest

from tests.tools.test_github_coordination_cooperative_enrollment import GitHub
from tests.tools.test_github_coordination_enrollment_transaction import (
    AFTER,
    BEFORE,
    MAIN,
    NOW,
)
from tools import github_coordination_cooperative_enrollment as preview
from tools import github_coordination_cooperative_transaction as tx
from tools.github_coordination_ref_cas import CASMutationUnconfirmed, CASReadbackFailed

URL = "https://api.github.com/graphql"
REF = "refs/heads/coordination/task-registry"
NODE = "R_kgDOQb6Xog"

pytestmark = pytest.mark.skipif(
    not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"),
    reason="POSIX journal contract",
)


class Server(GitHub):
    def __init__(self):
        super().__init__()
        self.on_dispatch = None
        self.on_after_read = None
        self.expected_candidate = AFTER
        self.journal = None

    def open(self, request, timeout):
        if request.full_url == URL:
            wire = json.loads(request.data)
            if wire["query"].startswith("mutation UpdateCoordinationRef"):
                assert request.get_method() == "POST"
                assert request.get_header("Authorization") == "Bearer token"
                assert timeout == 30
                assert self.journal is not None
                # Real file, read before the simulated server applies CAS.
                rows = [json.loads(x) for x in self.journal.read_text().splitlines()]
                assert [x["stage"] for x in rows] == ["PREPARED", "DISPATCH-INTENT"]
                data = wire["variables"]["input"]
                assert data["repositoryId"] == NODE
                assert data["refUpdates"] == [
                    {
                        "name": REF,
                        "beforeOid": BEFORE,
                        "afterOid": self.expected_candidate,
                        "force": False,
                    }
                ]
                self.mutations.append(data)
                if self.mode == "conflict":
                    self.oid = "f" * 40
                    return io.BytesIO(b'{"errors":[{"message":"stale before OID"}]}')
                assert self.oid == BEFORE
                self.oid = self.expected_candidate
                if self.on_dispatch:
                    self.on_dispatch(self)
                if self.mode == "lost":
                    raise urllib.error.URLError("lost ACK")
                ack = "wrong" if self.mode == "wrong_ack" else data["clientMutationId"]
                return io.BytesIO(
                    json.dumps(
                        {"data": {"updateRefs": {"clientMutationId": ack}}}
                    ).encode()
                )
        if (
            self.oid == AFTER
            and self.on_after_read
            and "/git/commits/" + AFTER in request.full_url
        ):
            self.on_after_read(self)
        return super().open(request, timeout)


@pytest.fixture
def server(monkeypatch, tmp_path):
    tmp_path.chmod(0o700)
    g = Server()
    g.journal = tmp_path / f"{BEFORE}.jsonl"
    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: g)
    monkeypatch.setattr(preview, "_clock", lambda: NOW)
    return g


def _execute(g, **changes):
    args = dict(
        packet=g.packet,
        lease=g.lease,
        status=g.status,
        expected_issue_node_id="I_issue",
        expected_oid=BEFORE,
        candidate_oid=AFTER,
        journal_directory=g.journal.parent,
        apply=True,
    )
    args.update(changes)
    return tx.execute_cooperative_enrollment("token", **args)


def _rows(g):
    return [json.loads(x) for x in g.journal.read_text().splitlines()]


def test_write_exact_registry_once_and_durable_evidence(server):
    result = _execute(server)
    assert len(server.mutations) == 1
    assert server.oid == AFTER
    assert result["enrollment_persisted"] is True
    assert result["registry_readback_verified"] is True
    assert result["source_readback_verified"] is True
    assert result["before_oid"] == BEFORE
    assert result["after_oid"] == AFTER
    assert result["after_registry_digest"] == server.after.digest()
    for flag in (
        "authoritative_registry_established",
        "task_registry_complete",
        "lease_reassignment_authorized",
        "cleanup_authorized",
        "server_enforced_writer_isolation",
        "server_clock_fence_verified",
    ):
        assert result[flag] is False
    rows = _rows(server)
    assert [r["stage"] for r in rows] == [
        "PREPARED",
        "DISPATCH-INTENT",
        "ACKNOWLEDGED",
        "VERIFIED",
    ]
    assert rows[-1]["receipt"] == result
    assert server.journal.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("apply", [False, 1, "true", None])
def test_apply_requires_explicit_boolean_before_network(server, apply):
    with pytest.raises(ValueError, match="explicit"):
        _execute(server, apply=apply)
    assert not server.calls and not server.mutations
    assert not server.journal.exists()


def test_existing_intent_stops_before_network(server):
    server.journal.write_text("existing evidence\n")
    with pytest.raises((FileExistsError, ValueError)):
        _execute(server)
    assert not server.calls and not server.mutations
    assert server.journal.read_text() == "existing evidence\n"


def test_symlink_intent_stops_without_touching_target(server, tmp_path):
    target = tmp_path / "preserve"
    target.write_text("original")
    server.journal.symlink_to(target)
    with pytest.raises((FileExistsError, ValueError)):
        _execute(server)
    assert target.read_text() == "original"
    assert not server.calls and not server.mutations


@pytest.mark.parametrize("mode", ["conflict", "lost", "wrong_ack"])
def test_uncertain_result_preserves_intent_and_never_retries(server, mode):
    server.mode = mode
    with pytest.raises(CASMutationUnconfirmed):
        _execute(server)
    assert len(server.mutations) == 1
    assert [r["stage"] for r in _rows(server)] == ["PREPARED", "DISPATCH-INTENT"]
    assert server.journal.exists()
    with pytest.raises((FileExistsError, ValueError)):
        _execute(server)
    assert len(server.mutations) == 1


@pytest.mark.parametrize("field", ["main", "branch", "oid", "viewer", "issue"])
def test_drift_after_ack_never_returns_success(server, field):
    def drift(s):
        if field == "issue":
            s.issue["updated_at"] = "2026-11-23T00:01:00Z"
        elif field == "viewer":
            s.viewer = "worker"
        else:
            setattr(s, field, "f" * 40)

    server.on_dispatch = drift
    with pytest.raises(CASReadbackFailed):
        _execute(server)
    assert len(server.mutations) == 1
    assert [r["stage"] for r in _rows(server)] == [
        "PREPARED",
        "DISPATCH-INTENT",
        "ACKNOWLEDGED",
    ]


def test_drift_after_final_candidate_read_refuses(server):
    server.on_after_read = lambda s: setattr(s, "main", "f" * 40)
    with pytest.raises(CASReadbackFailed):
        _execute(server)
    assert len(server.mutations) == 1
    assert _rows(server)[-1]["stage"] == "ACKNOWLEDGED"


def test_bad_candidate_preflight_no_mutation(server):
    server.objects["git/commits/" + AFTER]["parents"] = [{"sha": MAIN}]
    with pytest.raises(ValueError):
        _execute(server)
    assert not server.mutations
    assert not server.journal.exists()


def test_expired_before_dispatch_does_not_mutate(server, monkeypatch):
    times = iter([NOW, NOW, NOW + timedelta(minutes=5)])
    monkeypatch.setattr(preview, "_clock", lambda: next(times))
    with pytest.raises(ValueError, match="expired"):
        _execute(server)
    assert not server.mutations
    assert _rows(server)[-1]["stage"] == "PREPARED"


def test_expiry_during_ack_readback_is_not_success(server, monkeypatch):
    times = iter([NOW, NOW, NOW, NOW, NOW + timedelta(minutes=5)])
    monkeypatch.setattr(preview, "_clock", lambda: next(times))
    with pytest.raises(CASReadbackFailed):
        _execute(server)
    assert len(server.mutations) == 1
    assert _rows(server)[-1]["stage"] == "ACKNOWLEDGED"


def test_read_only_reconciliation_never_attributes_or_retries(server):
    server.mode = "lost"
    with pytest.raises(CASMutationUnconfirmed):
        _execute(server)
    original = server.journal.read_bytes()
    result = tx.inspect_cooperative_enrollment(
        "token", expected_oid=BEFORE, candidate_oid=AFTER
    )
    assert result["classification"] == "AFTER_OBSERVED_UNATTRIBUTED"
    assert result["observed_oid"] == AFTER
    for key in (
        "retry_authorized",
        "rollback_authorized",
        "writer_attribution_verified",
        "transaction_outcome_proven",
        "authoritative_registry_established",
        "task_registry_complete",
        "lease_reassignment_authorized",
        "cleanup_authorized",
    ):
        assert result[key] is False
    assert len(server.mutations) == 1
    assert server.journal.read_bytes() == original


@pytest.mark.parametrize(
    "live,classification",
    [
        (BEFORE, "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED"),
        ("f" * 40, "CONFLICTING_OID_OBSERVED"),
    ],
)
def test_inspection_before_or_conflict_is_not_permission(server, live, classification):
    server.oid = live
    result = tx.inspect_cooperative_enrollment(
        "token", expected_oid=BEFORE, candidate_oid=AFTER
    )
    assert result["classification"] == classification
    assert not result["retry_authorized"]
    assert not server.mutations


def test_journal_race_cannot_overwrite_another_caller(server, monkeypatch):
    original = tx._prepare_cooperative_enrollment

    def race(*args, **kwargs):
        prepared = original(*args, **kwargs)
        server.journal.write_text("competing caller\n")
        return prepared

    monkeypatch.setattr(tx, "_prepare_cooperative_enrollment", race)
    with pytest.raises(FileExistsError):
        _execute(server)
    assert server.journal.read_text() == "competing caller\n"
    assert not server.mutations


def test_intent_fsync_failure_prevents_network_mutation(server, monkeypatch):
    original = tx.os.fsync
    count = 0

    def fail(fd):
        nonlocal count
        count += 1
        if count == 3:
            raise OSError("intent not durable")
        original(fd)

    monkeypatch.setattr(tx.os, "fsync", fail)
    with pytest.raises(OSError, match="not durable"):
        _execute(server)
    assert not server.mutations
    assert server.journal.exists()


def test_ack_journal_failure_after_mutation_is_reconciliation_required(
    server, monkeypatch
):
    original = tx._record

    def fail(stream, stage, **data):
        if stage == "ACKNOWLEDGED":
            raise OSError("cannot record acknowledgement")
        original(stream, stage, **data)

    monkeypatch.setattr(tx, "_record", fail)
    with pytest.raises(CASReadbackFailed):
        _execute(server)
    assert len(server.mutations) == 1 and server.oid == AFTER
    assert _rows(server)[-1]["stage"] == "DISPATCH-INTENT"


def test_clock_expiry_after_intent_but_before_dispatch(server, monkeypatch):
    times = iter([NOW, NOW, NOW, NOW + timedelta(minutes=5)])
    monkeypatch.setattr(preview, "_clock", lambda: next(times))
    with pytest.raises(ValueError, match="expired"):
        _execute(server)
    assert not server.mutations
    assert _rows(server)[-1]["stage"] == "DISPATCH-INTENT"


def test_readback_payload_corruption_after_ack_refuses(server):
    def corrupt(s):
        from tests.tools.test_github_coordination_cooperative_enrollment import _tree

        blob = _tree(s.after.canonical_bytes())[0]
        s.objects["git/blobs/" + blob]["content"] = "AAAA"

    server.on_dispatch = corrupt
    with pytest.raises(CASReadbackFailed):
        _execute(server)
    assert len(server.mutations) == 1


def test_directory_permissions_are_checked_before_network(server):
    server.journal.parent.chmod(0o755)
    try:
        with pytest.raises(ValueError, match="private"):
            _execute(server)
        assert not server.calls and not server.mutations
    finally:
        server.journal.parent.chmod(0o700)


@pytest.mark.parametrize(
    "before,after", [(BEFORE, BEFORE), ("0" * 40, AFTER), (BEFORE, "0" * 40)]
)
def test_no_zero_or_noop_mutations(server, before, after):
    with pytest.raises(ValueError):
        _execute(server, expected_oid=before, candidate_oid=after)
    assert not server.calls and not server.mutations


def test_inspection_rejects_candidate_wrong_parent(server):
    server.objects["git/commits/" + AFTER]["parents"] = [{"sha": MAIN}]
    with pytest.raises(ValueError, match="direct child"):
        tx.inspect_cooperative_enrollment(
            "token", expected_oid=BEFORE, candidate_oid=AFTER
        )
    assert not server.mutations


def test_inspection_rejects_drift_after_object_read(server):
    server.drift = lambda s: setattr(s, "oid", "f" * 40)
    with pytest.raises(ValueError, match="changed"):
        tx.inspect_cooperative_enrollment(
            "token", expected_oid=BEFORE, candidate_oid=AFTER
        )
    assert not server.mutations


def test_uncertain_before_slot_blocks_a_different_candidate(server):
    server.mode = "conflict"
    with pytest.raises(CASMutationUnconfirmed):
        _execute(server)
    original = server.journal.read_bytes()
    # Even if a later read observes the old tip, another candidate is not
    # permitted to reuse that expected-OID slot in this journal directory.
    server.oid = BEFORE
    calls = len(server.calls)
    with pytest.raises(FileExistsError):
        _execute(server, candidate_oid="e" * 40)
    assert len(server.mutations) == 1
    assert len(server.calls) == calls
    assert server.journal.read_bytes() == original


def test_same_epoch_renewal_persists_exact_lifetime(server):
    from dataclasses import replace

    from tools.agent_repo.coordination.leases import LeaseTiming
    from tools.agent_repo.coordination.registry import REGISTRY_V2, CoordinatorRegistry

    prior = server.after
    server.store(BEFORE, prior.canonical_bytes(), [{"sha": "1" * 40}])
    server.lease = replace(
        server.lease, last_heartbeat_at=NOW, expires_at=NOW + timedelta(minutes=10)
    )
    entry = replace(prior.entries[0], lease_timing=LeaseTiming.from_lease(server.lease))
    server.after = CoordinatorRegistry(
        prior.repository, (entry,), schema_version=REGISTRY_V2
    )
    server.store(AFTER, server.after.canonical_bytes(), [{"sha": BEFORE}])
    result = _execute(server)
    assert result["operation"] == "update"
    assert result["lease_epoch"] == 1
    assert result["lease_timing"] == entry.lease_timing.canonical_payload()
    assert len(server.mutations) == 1
