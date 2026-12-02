from __future__ import annotations

import base64
import hashlib
import io
import json
import urllib.error
import urllib.request
from unittest.mock import Mock

import pytest

from tools import github_coordination_cooperative_bootstrap as b
from tools.github_coordination_ref_cas import CASMutationUnconfirmed, CASReadbackFailed

ROOT = "1" * 40
MAIN = "2" * 40
TREE = "3" * 40
BLOB = "4" * 40
DATA = b'{"entries":[],"repository":"shuntatsu/trade_rl","schema":"coordinator_registry_v2"}'


def test_literal_empty_registry():
    assert b.empty_registry_bytes() == DATA


@pytest.fixture
def api(monkeypatch):
    api = Mock()
    api.identity.return_value = None
    api.main_oid.return_value = MAIN
    api.registry_rest_oid.return_value = b.ZERO_OID
    api.registry_graphql_oid.return_value = b.ZERO_OID
    api.candidate_bytes.return_value = DATA
    api.create_ref.return_value = None
    monkeypatch.setattr(b, "_BootstrapApi", lambda token: api)
    return api


def test_default_preview(api):
    r = b.bootstrap_registry("token", ROOT)
    assert r["bootstrap_ready"] is True
    assert r["registry_ref_created"] is False
    assert r["registry_digest"] == hashlib.sha256(DATA).hexdigest()
    for key in (
        "authoritative_registry_established",
        "task_registry_complete",
        "lease_reassignment_authorized",
        "cleanup_authorized",
        "server_enforced_writer_isolation",
    ):
        assert r[key] is False
    api.create_ref.assert_not_called()


def test_explicit_creation_and_readback(api):
    api.registry_rest_oid.side_effect = [b.ZERO_OID, b.ZERO_OID, ROOT, ROOT]
    api.registry_graphql_oid.side_effect = [b.ZERO_OID, b.ZERO_OID, ROOT, ROOT]
    r = b.bootstrap_registry("token", ROOT, apply=True)
    api.create_ref.assert_called_once_with(ROOT)
    assert r["registry_ref_created"] is True
    assert r["task_registry_complete"] is False


@pytest.mark.parametrize("field", ["registry_rest_oid", "registry_graphql_oid"])
def test_existing_or_conflicting_ref(api, field):
    getattr(api, field).return_value = ROOT
    with pytest.raises(ValueError):
        b.bootstrap_registry("token", ROOT, apply=True)
    api.create_ref.assert_not_called()


def test_ref_drift_before_dispatch(api):
    api.registry_graphql_oid.side_effect = [b.ZERO_OID, ROOT]
    with pytest.raises(ValueError):
        b.bootstrap_registry("token", ROOT, apply=True)
    api.create_ref.assert_not_called()


def test_bad_candidate(api):
    api.candidate_bytes.return_value = b"{}"
    with pytest.raises(ValueError):
        b.bootstrap_registry("token", ROOT, apply=True)
    api.create_ref.assert_not_called()


def test_uncertain_mutation(api):
    api.create_ref.side_effect = TimeoutError()
    with pytest.raises(CASMutationUnconfirmed):
        b.bootstrap_registry("token", ROOT, apply=True)
    api.create_ref.assert_called_once()


def test_failed_readback(api):
    with pytest.raises(CASReadbackFailed):
        b.bootstrap_registry("token", ROOT, apply=True)
    api.create_ref.assert_called_once()


@pytest.mark.parametrize("oid", ["0" * 40, "", 42, "Z" * 40])
def test_invalid_oid(api, oid):
    with pytest.raises(ValueError):
        b.bootstrap_registry("token", oid, apply=True)
    api.identity.assert_not_called()


def test_non_native_apply(api):
    with pytest.raises(ValueError):
        b.bootstrap_registry("token", ROOT, apply=1)
    api.identity.assert_not_called()


# HTTP-level oracle uses literal expected wire requests, independent payload
# and Git object hashes. It never contacts GitHub.
def git_hash(kind, raw):
    return hashlib.sha1(kind + b" " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


BLOB_OID = git_hash(b"blob", DATA)
SUB_OID = git_hash(b"tree", b"100644 registry.json\0" + bytes.fromhex(BLOB_OID))
ROOT_TREE_OID = git_hash(b"tree", b"40000 coordination\0" + bytes.fromhex(SUB_OID))
API = "https://api.github.com"
REPO_URL = API + "/repos/shuntatsu/trade_rl"
REF = "refs/heads/coordination/task-registry"
NODE = "R_kgDOQb6Xog"


class HttpGitHub:
    def __init__(self):
        self.user = {
            "id": 148511409,
            "node_id": "U_kgDOCNoasQ",
            "login": "shuntatsu",
            "type": "User",
        }
        self.repo = {
            "id": 1103009698,
            "node_id": NODE,
            "full_name": "shuntatsu/trade_rl",
            "default_branch": "main",
            "owner": self.user.copy(),
            "permissions": {"admin": True, "pull": True, "push": True},
        }
        self.commit = {"sha": ROOT, "parents": [], "tree": {"sha": ROOT_TREE_OID}}
        self.tree = {
            "sha": ROOT_TREE_OID,
            "truncated": False,
            "tree": [
                {
                    "path": "coordination",
                    "mode": "040000",
                    "type": "tree",
                    "sha": SUB_OID,
                },
                {
                    "path": "coordination/registry.json",
                    "mode": "100644",
                    "type": "blob",
                    "sha": BLOB_OID,
                    "size": len(DATA),
                },
            ],
        }
        self.blob = {
            "sha": BLOB_OID,
            "encoding": "base64",
            "size": len(DATA),
            "content": base64.b64encode(DATA).decode(),
        }
        self.oid = "0" * 40
        self.main = MAIN
        self.calls = []
        self.mutations = []
        self.mode = ""
        self.viewer = "shuntatsu"
        self.node = NODE

    def open(self, request, timeout):
        assert timeout == 30
        assert request.get_header("Authorization") == "Bearer token"
        url, method = request.full_url, request.get_method()
        self.calls.append((method, url))
        if url == API + "/graphql":
            assert method == "POST"
            wire = json.loads(request.data)
            if wire["query"].startswith("query CoordinationRefState"):
                assert wire["variables"] == {
                    "owner": "shuntatsu",
                    "name": "trade_rl",
                    "ref": REF,
                }
                value = {
                    "data": {
                        "viewer": {"login": self.viewer},
                        "repository": {
                            "id": self.node,
                            "ref": None
                            if self.oid == "0" * 40
                            else {"target": {"oid": self.oid}},
                        },
                    }
                }
            else:
                assert wire["query"].startswith("mutation UpdateCoordinationRef")
                change = wire["variables"]["input"]
                self.mutations.append(change)
                assert change["repositoryId"] == NODE
                assert change["refUpdates"] == [
                    {
                        "name": REF,
                        "beforeOid": "0" * 40,
                        "afterOid": ROOT,
                        "force": False,
                    }
                ]
                if self.mode == "conflict":
                    self.oid = "f" * 40
                    return io.BytesIO(b'{"errors":[{"message":"stale"}]}')
                assert self.oid == "0" * 40
                self.oid = ROOT
                if self.mode == "lost":
                    raise urllib.error.URLError("lost")
                if self.mode == "changed_main":
                    self.main = "f" * 40
                ack = (
                    "wrong" if self.mode == "wrong_ack" else change["clientMutationId"]
                )
                value = {"data": {"updateRefs": {"clientMutationId": ack}}}
        else:
            assert method == "GET"
            if url == API + "/user":
                value = self.user
            elif url == REPO_URL:
                value = self.repo
            elif url == REPO_URL + "/git/ref/heads/main":
                value = {
                    "ref": "refs/heads/main",
                    "object": {"type": "commit", "sha": self.main},
                }
            elif url == REPO_URL + "/git/ref/heads/coordination/task-registry":
                if self.oid == "0" * 40 or self.mode == "readback":
                    raise urllib.error.HTTPError(url, 404, "missing", {}, None)
                value = {"ref": REF, "object": {"type": "commit", "sha": self.oid}}
            elif url == REPO_URL + "/git/commits/" + ROOT:
                value = self.commit
            elif url == REPO_URL + "/git/trees/" + ROOT_TREE_OID + "?recursive=1":
                value = self.tree
            elif url == REPO_URL + "/git/blobs/" + BLOB_OID:
                value = self.blob
            else:
                raise AssertionError((method, url))
        return io.BytesIO(json.dumps(value).encode())


@pytest.fixture
def http(monkeypatch):
    server = HttpGitHub()
    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: server)
    return server


def test_http_preview_and_apply(http):
    assert b.bootstrap_registry("token", ROOT)["registry_ref_created"] is False
    assert not http.mutations
    assert (
        b.bootstrap_registry("token", ROOT, apply=True)["registry_ref_created"] is True
    )
    assert http.oid == ROOT
    assert len(http.mutations) == 1
    with pytest.raises(ValueError):
        b.bootstrap_registry("token", ROOT, apply=True)
    assert len(http.mutations) == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", 148511410),
        ("id", 148511409.0),
        ("node_id", "different"),
        ("login", "worker"),
        ("type", "Bot"),
    ],
)
def test_http_wrong_principal(http, field, value):
    http.user[field] = value
    with pytest.raises(ValueError):
        b.bootstrap_registry("token", ROOT, apply=True)
    assert not http.mutations


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", 1103009699),
        ("node_id", "different"),
        ("full_name", "shuntatsu/other"),
        ("default_branch", "other"),
        ("permissions", {"admin": True, "pull": True, "push": False}),
    ],
)
def test_http_wrong_repo(http, field, value):
    http.repo[field] = value
    with pytest.raises(ValueError):
        b.bootstrap_registry("token", ROOT, apply=True)
    assert not http.mutations


@pytest.mark.parametrize(
    "mode",
    [
        "parent",
        "extra",
        "truncated",
        "wrong_sha",
        "wrong_payload",
        "wrong_tree",
        "wrong_subtree",
    ],
)
def test_http_bad_candidate(http, mode):
    if mode == "parent":
        http.commit["parents"] = [{"sha": MAIN}]
    elif mode == "extra":
        http.tree["tree"].append(
            {"path": "extra", "mode": "040000", "type": "tree", "sha": SUB_OID}
        )
    elif mode == "truncated":
        http.tree["truncated"] = True
    elif mode == "wrong_sha":
        http.commit["sha"] = MAIN
    elif mode == "wrong_payload":
        http.blob["content"] = base64.b64encode(b"x" * len(DATA)).decode()
    elif mode == "wrong_tree":
        http.commit["tree"]["sha"] = MAIN
    else:
        http.tree["tree"][0]["sha"] = MAIN
    with pytest.raises(ValueError):
        b.bootstrap_registry("token", ROOT, apply=True)
    assert not http.mutations


@pytest.mark.parametrize("mode", ["viewer", "node", "existing"])
def test_http_wrong_graphql(http, mode):
    if mode == "viewer":
        http.viewer = "worker"
    elif mode == "node":
        http.node = "other"
    else:
        http.oid = "e" * 40
    with pytest.raises(ValueError):
        b.bootstrap_registry("token", ROOT, apply=True)
    assert not http.mutations


@pytest.mark.parametrize("mode", ["conflict", "lost", "wrong_ack"])
def test_http_uncertain(http, mode):
    http.mode = mode
    with pytest.raises(CASMutationUnconfirmed):
        b.bootstrap_registry("token", ROOT, apply=True)
    assert len(http.mutations) == 1


@pytest.mark.parametrize("mode", ["changed_main", "readback"])
def test_http_failed_readback(http, mode):
    http.mode = mode
    with pytest.raises(CASReadbackFailed):
        b.bootstrap_registry("token", ROOT, apply=True)
    assert len(http.mutations) == 1
    assert http.oid == ROOT


def test_http_transport_rejects_arbitrary_requests(http):
    api = b._BootstrapApi("token")
    for method, path in [
        ("POST", ""),
        ("GET", "../other"),
        ("GET", "git/ref/heads/other"),
    ]:
        with pytest.raises(ValueError):
            api._request_json(method, path)
    with pytest.raises(ValueError):
        api.execute("mutation arbitrary {}", {})
    with pytest.raises(ValueError):
        b.bootstrap_registry("bad\nsecret", ROOT, apply=True)
    assert not http.calls


@pytest.mark.parametrize(
    "observed,classification",
    [
        ("0" * 40, "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED"),
        (ROOT, "AFTER_OBSERVED_UNATTRIBUTED"),
        ("f" * 40, "CONFLICTING_OID_OBSERVED"),
    ],
)
def test_read_only_reconcile(http, observed, classification):
    http.oid = observed
    result = b.inspect_bootstrap("token", ROOT)
    assert result["classification"] == classification
    assert result["observed_oid"] == observed
    assert result["retry_authorized"] is False
    assert result["authoritative_registry_established"] is False
    assert not http.mutations


def test_reconcile_disagreement(http):
    http.oid = ROOT
    http.mode = "readback"
    with pytest.raises(ValueError):
        b.inspect_bootstrap("token", ROOT)
    assert not http.mutations


def test_literal_tree_matches_real_git(tmp_path):
    import subprocess

    def git(*args, data=None):
        return (
            subprocess.check_output(["git", "-C", str(tmp_path), *args], input=data)
            .strip()
            .decode()
        )

    git("init", "--bare", "-q")
    blob = git("hash-object", "-w", "--stdin", data=DATA)
    subtree = git("mktree", data=f"100644 blob {blob}\tregistry.json\n".encode())
    tree = git("mktree", data=f"040000 tree {subtree}\tcoordination\n".encode())
    assert (blob, subtree, tree) == (BLOB_OID, SUB_OID, ROOT_TREE_OID)
    assert b._git_oid(b"tree", b"40000 coordination\0" + bytes.fromhex(subtree)) == tree


@pytest.mark.parametrize("changed", ["oid", "main", "viewer"])
def test_bootstrap_rejects_drift_during_post_cas_object_read(
    http, monkeypatch, changed
):
    original = http.open

    def open_with_drift(request, timeout):
        response = original(request, timeout)
        if http.mutations and request.full_url == REPO_URL + "/git/blobs/" + BLOB_OID:
            setattr(http, changed, "f" * 40 if changed != "viewer" else "worker")
        return response

    monkeypatch.setattr(http, "open", open_with_drift)
    with pytest.raises(CASReadbackFailed):
        b.bootstrap_registry("token", ROOT, apply=True)
    assert len(http.mutations) == 1
