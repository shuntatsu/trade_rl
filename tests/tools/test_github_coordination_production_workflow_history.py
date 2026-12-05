"""Production owner readback uses only pinned GET paths; never write authority."""

import base64
import io
import json
import urllib.parse
import urllib.request
from dataclasses import replace

import pytest

from tests.tools.test_github_lease_reconciliation_integration import _actual_inputs
from tools.agent_repo.coordination.leases import LeaseTiming, lease_branch_name
from tools.agent_repo.coordination.registry import REGISTRY_V2, CoordinatorRegistry
from tools.github_coordination_cooperative_bootstrap import (
    OWNER_ID,
    OWNER_LOGIN,
    OWNER_NODE_ID,
    REGISTRY_PATH,
    REGISTRY_REF,
    REPOSITORY,
    REPOSITORY_ID,
    REPOSITORY_NODE_ID,
)
from tools.github_coordination_cooperative_enrollment import _registry_tree
from tools.github_coordination_production_workflow_history import (
    _ProductionHistoryReadApi,
    observe_production_workflow_history,
)

TOKEN = "synthetic-only"
TASK = "test-owner-history"
BRANCH = lease_branch_name(TASK, 1, OWNER_LOGIN)
HEAD = "b" * 40
OID = "c" * 40
PREFIX = f"/repos/{REPOSITORY}"


class Wire:
    def __init__(self, monkeypatch, fault=None):
        self.fault = fault
        self.calls = []
        self.owner_reads = 0
        self.registry_reads = 0
        self.owner = {
            "id": OWNER_ID,
            "node_id": OWNER_NODE_ID,
            "login": OWNER_LOGIN,
            "type": "User",
        }
        self.repo = {
            "id": REPOSITORY_ID,
            "node_id": REPOSITORY_NODE_ID,
            "full_name": REPOSITORY,
            "default_branch": "main",
            "archived": False,
            "disabled": False,
            "fork": False,
            "owner": self.owner,
            "permissions": {"admin": True, "pull": True, "push": True},
        }
        snapshot, lease, _ = _actual_inputs()
        entry = snapshot.registry.entries[0]
        entry = replace(
            entry,
            status=replace(
                entry.status,
                task_id=TASK,
                owner=OWNER_LOGIN,
                lease_branch=BRANCH,
                head_sha=HEAD,
            ),
            lease_timing=LeaseTiming.from_lease(lease),
        )
        if fault == "wrong-owner-in-registry":
            entry = replace(
                entry,
                status=replace(
                    entry.status,
                    owner="other",
                    lease_branch=lease_branch_name(TASK, 1, "other"),
                ),
            )
        self.registry = CoordinatorRegistry(
            REPOSITORY, (entry,), schema_version=REGISTRY_V2
        )
        self.raw = self.registry.canonical_bytes()
        self.blob, self.sub, self.tree = _registry_tree(self.raw)

        def build(*handlers):
            assert any(
                isinstance(h, urllib.request.ProxyHandler) and h.proxies == {}
                for h in handlers
            )
            assert any(
                isinstance(h, urllib.request.HTTPRedirectHandler) for h in handlers
            )
            return self

        monkeypatch.setattr(urllib.request, "build_opener", build)

    def open(self, request, timeout):
        assert timeout == 30
        assert request.get_method() == "GET" and request.data is None
        assert request.get_header("Authorization") == "Bearer " + TOKEN
        url = urllib.parse.urlsplit(request.full_url)
        assert (url.scheme, url.netloc, url.fragment) == ("https", "api.github.com", "")
        path = urllib.parse.unquote(url.path)
        query = dict(urllib.parse.parse_qsl(url.query))
        self.calls.append((path, query))
        return io.BytesIO(json.dumps(self.response(path, query)).encode())

    def response(self, path, query):
        if path == "/user":
            self.owner_reads += 1
            if self.fault == "owner" or (
                self.fault == "owner-drift" and self.owner_reads > 1
            ):
                return self.owner | {"id": OWNER_ID + 1}
            return self.owner
        assert path.startswith(PREFIX)
        suffix = path[len(PREFIX) :].lstrip("/")
        if not suffix:
            return self.repo | (
                {"id": REPOSITORY_ID + 1} if self.fault == "repo" else {}
            )
        if suffix == "git/ref/" + REGISTRY_REF.removeprefix("refs/"):
            self.registry_reads += 1
            oid = (
                "d" * 40
                if self.fault == "registry-drift" and self.registry_reads > 3
                else OID
            )
            return {"ref": REGISTRY_REF, "object": {"type": "commit", "sha": oid}}
        if suffix == "git/ref/heads/" + BRANCH:
            return {
                "ref": "refs/heads/" + BRANCH,
                "object": {"type": "commit", "sha": HEAD},
            }
        if suffix == f"git/commits/{OID}":
            return {
                "sha": OID,
                "tree": {"sha": self.tree},
                "parents": [{"sha": "e" * 40}],
            }
        if suffix == f"git/trees/{self.tree}":
            assert query == {"recursive": "1"}
            return {
                "sha": self.tree,
                "truncated": False,
                "tree": [
                    {
                        "path": "coordination",
                        "mode": "040000",
                        "type": "tree",
                        "sha": self.sub,
                    },
                    {
                        "path": REGISTRY_PATH,
                        "mode": "100644",
                        "type": "blob",
                        "sha": self.blob,
                        "size": len(self.raw),
                    },
                ],
            }
        if suffix == f"git/blobs/{self.blob}":
            return {
                "sha": self.blob,
                "size": len(self.raw),
                "encoding": "base64",
                "content": base64.b64encode(self.raw).decode(),
            }
        run = {
            "id": 123,
            "run_attempt": 2,
            "head_branch": BRANCH,
            "head_sha": HEAD,
            "status": "completed",
            "conclusion": "success",
            "updated_at": "2026-12-01T00:00:00Z",
            "repository": self.repo,
            "head_repository": self.repo,
        }
        if suffix == "actions/runs":
            assert query == {"branch": BRANCH, "per_page": "100", "page": "1"}
            return {"total_count": 1, "workflow_runs": [run]}
        if suffix == "actions/runs/123":
            return run
        if suffix == "actions/runs/123/artifacts":
            return {"total_count": 0, "artifacts": []}
        parts = suffix.split("/")
        assert parts[:4] == ["actions", "runs", "123", "attempts"]
        attempt = int(parts[4])
        if len(parts) == 5:
            return run | {"run_attempt": attempt}
        assert parts[5] == "jobs"
        return {
            "total_count": 1,
            "jobs": [
                {
                    "id": 1000 + attempt,
                    "run_id": 123,
                    "run_attempt": attempt,
                    "head_branch": BRANCH,
                    "head_sha": HEAD,
                    "name": "core",
                    "status": "completed",
                    "conclusion": "success",
                }
            ],
        }


def observe(**overrides):
    return observe_production_workflow_history(
        TOKEN,
        **(
            {
                "task_id": TASK,
                "epoch": 1,
                "expected_registry_oid": OID,
                "expected_head_sha": HEAD,
            }
            | overrides
        ),
    )


def test_owner_readback_binds_canonical_registry_and_all_attempts(monkeypatch):
    wire = Wire(monkeypatch)
    result = observe()
    assert result["registry_ref_oid"] == OID
    assert result["registry_digest"] == wire.registry.digest()
    assert result["authenticated_owner_id"] == OWNER_ID
    assert result["task_id"] == TASK and result["lease_epoch"] == 1
    assert result["run_count"] == 1 and result["attempt_count"] == 2
    assert result["job_count"] == 2 and result["artifact_count"] == 0
    assert result["owner_identity_double_read"] is True
    assert result["registry_source_double_read"] is True
    assert wire.owner_reads == 2
    for key in (
        "historical_roster_complete",
        "artifact_history_complete",
        "artifact_bytes_verified",
        "task_registry_complete",
        "cleanup_authorized",
        "lease_reassignment_authorized",
        "production_dispatch_authorized",
    ):
        assert result[key] is False


@pytest.mark.parametrize(
    "fault",
    ["owner", "owner-drift", "repo", "registry-drift", "wrong-owner-in-registry"],
)
def test_auth_or_registry_mismatch_refuses(monkeypatch, fault):
    Wire(monkeypatch, fault)
    with pytest.raises(ValueError):
        observe()


@pytest.mark.parametrize(
    "overrides",
    [
        {"epoch": True},
        {"epoch": 0},
        {"task_id": "../foreign"},
        {"expected_head_sha": "0" * 40},
        {"expected_registry_oid": "bad"},
    ],
)
def test_invalid_pins_refused_before_http(monkeypatch, overrides):
    wire = Wire(monkeypatch)
    with pytest.raises(ValueError):
        observe(**overrides)
    assert wire.calls == []


def test_wrong_valid_expected_head_or_registry_refuses(monkeypatch):
    wire = Wire(monkeypatch)
    with pytest.raises(ValueError):
        observe(expected_head_sha="a" * 40)
    assert not any(p.endswith("/actions/runs") for p, _ in wire.calls)
    with pytest.raises(ValueError):
        observe(expected_registry_oid="a" * 40)


@pytest.mark.parametrize(
    "method,suffix,query",
    [
        ("POST", "", None),
        ("GET", "https://evil.example/", None),
        ("GET", "git/ref/heads/main", None),
        ("GET", "git/ref/heads/" + BRANCH + "/../main", None),
        ("GET", "actions/runs", {"branch": "main", "per_page": "100", "page": "1"}),
        ("GET", "actions/runs/999", None),
        ("GET", "actions/runs/123/artifacts", {"per_page": "100", "page": "1"}),
        ("GET", "actions/runs", {"branch": BRANCH, "per_page": "100", "page": "11"}),
        ("GET", "actions/runs", {"branch": BRANCH, "per_page": "100", "page": "01"}),
    ],
)
def test_transport_refuses_unbound_paths_before_http(
    monkeypatch, method, suffix, query
):
    wire = Wire(monkeypatch)
    api = _ProductionHistoryReadApi(TOKEN, branch=BRANCH)
    with pytest.raises(ValueError):
        api._request_json(method, suffix, query=query)
    assert wire.calls == []


def test_listed_run_cannot_expand_attempt_scope(monkeypatch):
    wire = Wire(monkeypatch)
    api = _ProductionHistoryReadApi(TOKEN, branch=BRANCH)
    api._request_json(
        "GET", "actions/runs", query={"branch": BRANCH, "per_page": "100", "page": "1"}
    )
    before = list(wire.calls)
    with pytest.raises(ValueError, match="outside scope"):
        api._request_json("GET", "actions/runs/123/attempts/3")
    assert wire.calls == before


def test_private_read_helper_enforces_same_scope(monkeypatch):
    wire = Wire(monkeypatch)
    api = _ProductionHistoryReadApi(TOKEN, branch=BRANCH)
    with pytest.raises(ValueError, match="outside scope"):
        api._get("git/ref/heads/main")
    with pytest.raises(ValueError, match="outside scope"):
        api._get("actions/runs", owner_identity=True)
    assert wire.calls == []
