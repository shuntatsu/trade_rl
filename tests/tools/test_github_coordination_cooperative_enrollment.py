"""Production-target read-only enrollment preview: literal HTTP and Git oracles."""

from __future__ import annotations

import base64
import io
import json
import urllib.request
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta

import pytest

from tests.tools.test_github_coordination_cooperative_bootstrap import (
    REPO_URL,
    HttpGitHub,
    git_hash,
)
from tests.tools.test_github_coordination_enrollment_transaction import (
    AFTER,
    BEFORE,
    BRANCH,
    ISSUE,
    MAIN,
    NOW,
    packet_and_lease,
)
from tools import github_coordination_cooperative_enrollment as e
from tools.agent_repo.coordination.enrollment import EnrollmentProjection
from tools.agent_repo.coordination.leases import LeaseTiming
from tools.agent_repo.coordination.registry import REGISTRY_V2, CoordinatorRegistry

REPO = "shuntatsu/trade_rl"


def _tree(raw):
    blob = git_hash(b"blob", raw)
    sub = git_hash(b"tree", b"100644 registry.json\0" + bytes.fromhex(blob))
    root = git_hash(b"tree", b"40000 coordination\0" + bytes.fromhex(sub))
    return blob, sub, root


class GitHub(HttpGitHub):
    def __init__(self):
        super().__init__()
        self.main = MAIN
        self.oid = BEFORE
        self.packet, self.lease, self.status = packet_and_lease()
        self.issue = {
            "id": 12345,
            "number": ISSUE,
            "node_id": "I_issue",
            "state": "open",
            "repository_url": REPO_URL,
            "updated_at": "2026-11-23T00:00:00Z",
        }
        self.branch = BRANCH
        self.objects = {}
        self.before = CoordinatorRegistry(REPO, schema_version=REGISTRY_V2)
        entry = EnrollmentProjection(
            REPO, ISSUE, "I_issue", self.status, LeaseTiming.from_lease(self.lease)
        )
        self.after = CoordinatorRegistry(REPO, (entry,), schema_version=REGISTRY_V2)
        self.store(BEFORE, self.before.canonical_bytes(), [])
        self.store(AFTER, self.after.canonical_bytes(), [{"sha": BEFORE}])
        self.drift = None
        self.hit = 0

    def store(self, oid, raw, parents):
        blob, sub, root = _tree(raw)
        self.objects["git/commits/" + oid] = {
            "sha": oid,
            "parents": parents,
            "tree": {"sha": root},
        }
        self.objects["git/trees/" + root + "?recursive=1"] = {
            "sha": root,
            "truncated": False,
            "tree": [
                {"path": "coordination", "mode": "040000", "type": "tree", "sha": sub},
                {
                    "path": "coordination/registry.json",
                    "mode": "100644",
                    "type": "blob",
                    "sha": blob,
                    "size": len(raw),
                },
            ],
        }
        self.objects["git/blobs/" + blob] = {
            "sha": blob,
            "encoding": "base64",
            "size": len(raw),
            "content": base64.b64encode(raw).decode(),
        }

    def open(self, request, timeout):
        url = request.full_url
        if url.startswith(REPO_URL + "/"):
            suffix = url.removeprefix(REPO_URL + "/")
            if suffix == f"issues/{ISSUE}":
                value = self.issue
            elif suffix == "git/ref/heads/" + self.lease.lease_branch:
                value = {
                    "ref": "refs/heads/" + self.lease.lease_branch,
                    "object": {"type": "commit", "sha": self.branch},
                }
            elif suffix in self.objects:
                value = self.objects[suffix]
            else:
                return super().open(request, timeout)
            assert request.get_method() == "GET"
            assert request.get_header("Authorization") == "Bearer token"
            self.calls.append(("GET", url))
            if suffix == "git/commits/" + AFTER and self.drift:
                self.hit += 1
                self.drift(self)
            return io.BytesIO(json.dumps(value).encode())
        return super().open(request, timeout)


@pytest.fixture
def server(monkeypatch):
    g = GitHub()
    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: g)
    monkeypatch.setattr(e, "_clock", lambda: NOW)
    return g


def _run(g, **overrides):
    args = dict(
        packet=g.packet,
        lease=g.lease,
        status=g.status,
        expected_issue_node_id="I_issue",
        expected_oid=BEFORE,
    )
    args.update(overrides)
    return e.preview_cooperative_enrollment("token", **args)


def test_plan_only_and_candidate_readback(server):
    preview = _run(server)
    assert preview.audit.plan.operation == "create"
    assert preview.audit.plan.after_registry == server.after
    assert preview.candidate_oid is None
    assert preview.candidate_tree_oid == _tree(server.after.canonical_bytes())[2]
    assert preview.candidate_commit_verified is False
    candidate = _run(server, candidate_oid=AFTER)
    assert candidate.audit.plan == preview.audit.plan
    assert candidate.candidate_commit_verified is True
    assert candidate.candidate_oid == AFTER
    for flag in (
        "enrollment_persisted",
        "authoritative_registry_established",
        "task_registry_complete",
        "lease_reassignment_authorized",
        "cleanup_authorized",
    ):
        assert getattr(candidate.audit, flag) is False
    assert server.oid == BEFORE
    assert server.mutations == []


@pytest.mark.parametrize(
    "problem",
    [
        "principal",
        "repo",
        "viewer",
        "node",
        "missing",
        "wrong_ref",
        "closed",
        "issue_node",
        "main",
        "branch",
        "v1",
    ],
)
def test_source_failure_refuses_without_mutation(server, problem):
    if problem == "principal":
        server.user["id"] = 1
    elif problem == "repo":
        server.repo["id"] = 1
    elif problem == "viewer":
        server.viewer = "worker"
    elif problem == "node":
        server.node = "wrong"
    elif problem == "missing":
        server.oid = "0" * 40
    elif problem == "wrong_ref":
        server.oid = "e" * 40
    elif problem == "closed":
        server.issue["state"] = "closed"
    elif problem == "issue_node":
        server.issue["node_id"] = "I_wrong"
    elif problem == "main":
        server.main = "f" * 40
    elif problem == "branch":
        server.branch = "f" * 40
    else:
        server.store(BEFORE, CoordinatorRegistry(REPO).canonical_bytes(), [])
    with pytest.raises((ValueError, RuntimeError)):
        _run(server, candidate_oid=AFTER)
    assert not server.mutations


@pytest.mark.parametrize(
    "problem",
    [
        "same",
        "zero",
        "wrong_parent",
        "two_parents",
        "root_commit",
        "extra_tree",
        "wrong_tree",
        "wrong_payload",
        "before_tree",
    ],
)
def test_candidate_must_be_exact_direct_child_and_registry_only(server, problem):
    kwargs = {"candidate_oid": AFTER}
    commit = server.objects["git/commits/" + AFTER]
    if problem == "same":
        kwargs["candidate_oid"] = BEFORE
    elif problem == "zero":
        kwargs["candidate_oid"] = "0" * 40
    elif problem == "wrong_parent":
        commit["parents"] = [{"sha": MAIN}]
    elif problem == "two_parents":
        commit["parents"].append({"sha": MAIN})
    elif problem == "root_commit":
        commit["parents"] = []
    elif problem == "extra_tree":
        server.objects[
            "git/trees/" + _tree(server.after.canonical_bytes())[2] + "?recursive=1"
        ]["tree"].append(
            {
                "path": "extra",
                "type": "blob",
                "mode": "100644",
                "sha": "f" * 40,
                "size": 1,
            }
        )
    elif problem == "wrong_tree":
        tree = deepcopy(
            server.objects[
                "git/trees/" + _tree(server.after.canonical_bytes())[2] + "?recursive=1"
            ]
        )
        tree["sha"] = MAIN
        server.objects["git/trees/" + MAIN + "?recursive=1"] = tree
        commit["tree"]["sha"] = MAIN
    elif problem == "wrong_payload":
        server.store(AFTER, server.before.canonical_bytes(), [{"sha": BEFORE}])
    else:
        tree = deepcopy(
            server.objects[
                "git/trees/"
                + _tree(server.before.canonical_bytes())[2]
                + "?recursive=1"
            ]
        )
        tree["sha"] = MAIN
        server.objects["git/trees/" + MAIN + "?recursive=1"] = tree
        server.objects["git/commits/" + BEFORE]["tree"]["sha"] = MAIN
    with pytest.raises((ValueError, RuntimeError)):
        _run(server, **kwargs)
    assert not server.mutations


@pytest.mark.parametrize("field", ["main", "branch", "oid", "viewer", "issue"])
def test_final_reobservation_after_candidate_read_rejects_drift(server, field):
    def drift(s):
        if field == "issue":
            s.issue["updated_at"] = "2026-11-23T00:01:00Z"
        elif field == "viewer":
            s.viewer = "worker"
        else:
            setattr(s, field, "f" * 40)

    server.drift = drift
    with pytest.raises((ValueError, RuntimeError)):
        _run(server, candidate_oid=AFTER)
    assert server.hit > 0
    assert not server.mutations


@pytest.mark.parametrize(
    "end", [NOW - timedelta(microseconds=1), NOW + timedelta(minutes=5)]
)
def test_clock_regression_or_expiry_during_reads(server, monkeypatch, end):
    times = iter([NOW, end])
    monkeypatch.setattr(e, "_clock", lambda: next(times))
    with pytest.raises(ValueError, match="clock|expired"):
        _run(server, candidate_oid=AFTER)
    assert not server.mutations


def test_persisted_lease_expiry_prevents_renewal(server, monkeypatch):
    prior = server.after
    server.store(BEFORE, prior.canonical_bytes(), [{"sha": "1" * 40}])
    lease = replace(
        server.lease,
        last_heartbeat_at=NOW + timedelta(minutes=4),
        expires_at=NOW + timedelta(minutes=14),
    )
    server.lease = lease
    new = replace(prior.entries[0], lease_timing=LeaseTiming.from_lease(lease))
    server.store(
        AFTER,
        CoordinatorRegistry(REPO, (new,), schema_version=REGISTRY_V2).canonical_bytes(),
        [{"sha": BEFORE}],
    )
    monkeypatch.setattr(e, "_clock", lambda: NOW + timedelta(minutes=5))
    with pytest.raises(ValueError, match="stored lease"):
        _run(server, candidate_oid=AFTER)
    assert not server.mutations


def test_transport_denies_unbound_reads_and_mutations(server):
    api = e._EnrollmentReadApi(
        "token", issue_number=ISSUE, lease_branch=server.lease.lease_branch
    )
    for method, suffix, query in [
        ("POST", "", None),
        ("DELETE", "git/refs", None),
        ("GET", "issues/1", None),
        ("GET", "git/ref/heads/other", None),
        ("GET", f"issues/{ISSUE}", {"page": "1"}),
        ("GET", f"git/ref/heads/{server.lease.lease_branch}", {}),
    ]:
        with pytest.raises(ValueError):
            api._request_json(method, suffix, query=query)
    assert server.calls == []


def test_native_inputs_before_network(server):
    for kwargs in (
        {"packet": object()},
        {"lease": object()},
        {"status": object()},
        {"expected_oid": "0" * 40},
        {"expected_issue_node_id": ""},
        {"candidate_oid": True},
    ):
        with pytest.raises(ValueError):
            _run(server, **kwargs)
    assert server.calls == []


def test_same_epoch_renewal_with_exact_parent(server):
    prior = server.after
    server.store(BEFORE, prior.canonical_bytes(), [{"sha": "1" * 40}])
    lease = replace(
        server.lease, last_heartbeat_at=NOW, expires_at=NOW + timedelta(minutes=10)
    )
    server.lease = lease
    renewed = replace(prior.entries[0], lease_timing=LeaseTiming.from_lease(lease))
    expected = CoordinatorRegistry(REPO, (renewed,), schema_version=REGISTRY_V2)
    server.store(AFTER, expected.canonical_bytes(), [{"sha": BEFORE}])
    result = _run(server, candidate_oid=AFTER)
    assert result.audit.plan.operation == "update"
    assert result.audit.plan.after_registry == expected
    assert result.candidate_commit_verified
    assert not server.mutations


def test_nonempty_parentless_before_registry_is_not_bootstrap(server):
    server.store(BEFORE, server.after.canonical_bytes(), [])
    server.lease = replace(
        server.lease, last_heartbeat_at=NOW, expires_at=NOW + timedelta(minutes=10)
    )
    with pytest.raises(ValueError, match="parentless"):
        _run(server)
    assert not server.mutations


@pytest.mark.parametrize(
    "branch",
    [
        "../main",
        "agent/x/e1-a?bad",
        "agent/x/e1-a#bad",
        "agent/x/e1-a%2fmain",
        "agent/x/e1-a/extra",
    ],
)
def test_transport_ref_grammar(server, branch):
    with pytest.raises(ValueError):
        e._EnrollmentReadApi("token", issue_number=ISSUE, lease_branch=branch)
    assert server.calls == []
