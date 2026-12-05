"""Real HTTPS request serialization, native Git CAS, and read-only recovery."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.parse
import urllib.request
from copy import deepcopy
from dataclasses import replace

import pytest

from tests.tools.test_github_coordination_rollover_transaction import (
    DISPOSABLE,
    execute,
    fixture,
    journal,
)
from tools import github_coordination_rollover_http as http
from tools import github_coordination_rollover_transaction as tx
from tools.agent_repo.coordination.github_state import render_status_comment

OWNER_NODE = "U_disposable_owner"
TOKEN = "synthetic-credential-not-a-real-token"


def adapter(git, *, enabled=True, **overrides):
    p = git.plan
    config = dict(
        repository=p.repository,
        repository_id=p.repository_id,
        repository_node_id=p.repository_node_id,
        owner_login="shuntatsu",
        owner_id=p.publisher_id,
        owner_node_id=OWNER_NODE,
        expected_root_oid=git.root,
        allow_disposable_mutation=enabled,
        source_repository=git.repo if enabled else None,
    )
    config.update(overrides)
    return http.GitHubDisposableRolloverHttpApi(TOKEN, **config)


class WireServer:
    """Independent request parser. Ref mutation uses received rows, not core helper."""

    def __init__(self, git, monkeypatch):
        self.git = git
        self.calls = []
        self.writes = []
        self.fail = None
        self.graphql_problem = None
        self.identity_problem = None
        p = git.plan
        self.prefix = f"/repos/{p.repository}"
        self.owner = dict(
            id=p.publisher_id, node_id=OWNER_NODE, login="shuntatsu", type="User"
        )
        self.repository = dict(
            id=p.repository_id,
            node_id=p.repository_node_id,
            full_name=p.repository,
            default_branch="main",
            private=True,
            fork=False,
            archived=False,
            disabled=False,
            owner=self.owner,
            permissions={"admin": True, "pull": True, "push": True},
        )
        self.closed = next(
            entry for entry in p.before_registry.entries if entry != p.before_projection
        )
        row = next(
            row
            for row in git.inputs["inventory"]["task_projections"]
            if row["issue_number"] == self.closed.issue_number
        )
        self.closed_comment = dict(
            id=row["comment_id"],
            issue_url="https://api.github.com"
            + self.prefix
            + f"/issues/{self.closed.issue_number}",
            user={"id": p.publisher_id},
            body=render_status_comment(self.closed.status),
            updated_at="2026-11-02T11:00:00Z",
        )

        def build(*handlers):
            assert any(isinstance(h, http._NoRedirect) for h in handlers)
            assert any(
                isinstance(h, urllib.request.ProxyHandler) and h.proxies == {}
                for h in handlers
            )
            return self

        monkeypatch.setattr(urllib.request, "build_opener", build)

    def open(self, request, timeout):
        assert timeout == 30
        assert request.get_header("Authorization") == "Bearer " + TOKEN
        url = urllib.parse.urlsplit(request.full_url)
        assert (url.scheme, url.netloc, url.fragment) == ("https", "api.github.com", "")
        method = request.get_method()
        query = dict(urllib.parse.parse_qsl(url.query))
        payload = None if request.data is None else json.loads(request.data)
        self.calls.append((method, url.path, query, payload))
        result = self.handle(method, url.path, query, payload)
        return io.BytesIO(json.dumps(result).encode())

    def ref(self, name):
        try:
            oid = self.git.oid("rev-parse", "--verify", name)
        except self.git.subprocess.CalledProcessError:
            return None
        return {"target": {"__typename": "Commit", "oid": oid}}

    def closed_issue(self):
        return dict(
            id=322,
            number=self.closed.issue_number,
            node_id=self.closed.issue_node_id,
            state="closed",
            repository_url="https://api.github.com" + self.prefix,
            comments=1,
            updated_at="2026-11-02T11:00:00Z",
        )

    def handle(self, method, path, query, payload):
        git = self.git
        p = git.plan
        if path == "/user":
            assert method == "GET"
            return dict(
                self.owner, **({"id": 999} if self.identity_problem == "owner" else {})
            )
        if path == self.prefix:
            assert method == "GET"
            return dict(
                self.repository,
                **({"private": False} if self.identity_problem == "public" else {}),
            )
        if path == "/graphql":
            assert method == "POST" and not query
            document, variables = payload["query"], payload["variables"]
            if document == http._READ_REFS:
                assert variables == {
                    "owner": "shuntatsu",
                    "name": p.repository.split("/")[1],
                    "registry": git.registry_ref,
                    "old": git.old_ref,
                    "new": git.new_ref,
                }
                repo = dict(
                    id=p.repository_node_id,
                    nameWithOwner=p.repository,
                    isPrivate=True,
                    registry=self.ref(git.registry_ref),
                    main=self.ref("refs/heads/main"),
                    old=self.ref(git.old_ref),
                    new=self.ref(git.new_ref),
                )
                if self.graphql_problem == "missing":
                    del repo["new"]
                if self.graphql_problem == "repo":
                    repo["id"] = "foreign"
                return {
                    "data": {
                        "viewer": {"login": "shuntatsu", "id": OWNER_NODE},
                        "repository": repo,
                    }
                }
            assert document == http._UPDATE_REF_MUTATION
            self.writes.append(("refs", deepcopy(variables)))
            req = variables["input"]
            assert req["repositoryId"] == p.repository_node_id
            assert (
                req["clientMutationId"]
                == f"coordination-rollover:{git.before}:{git.after}"
            )
            rows = req["refUpdates"]
            assert [(r["name"], r["beforeOid"], r["afterOid"]) for r in rows] == [
                ("refs/heads/main", git.main, git.main),
                (git.old_ref, git.old_head, git.old_head),
                (git.new_ref, "0" * 40, git.merge),
                (git.registry_ref, git.before, git.after),
            ]
            assert all(
                set(r) == {"name", "beforeOid", "afterOid", "force"}
                and r["force"] is False
                for r in rows
            )
            if self.fail == "ref-reject":
                return {"errors": [{"message": "atomic ref conflict"}]}
            commands = ["start"]
            for r in rows:
                name, before, after = r["name"], r["beforeOid"], r["afterOid"]
                if before == after:
                    commands.append(f"verify {name} {before}")
                elif before == "0" * 40:
                    commands.append(f"create {name} {after}")
                else:
                    commands.append(f"update {name} {after} {before}")
            git.git(
                "update-ref",
                "--stdin",
                raw=("\n".join(commands + ["prepare", "commit", ""])).encode(),
            )
            if self.fail == "ref-lost":
                raise urllib.error.URLError("simulated lost ref response")
            return {
                "data": {"updateRefs": {"clientMutationId": req["clientMutationId"]}}
            }
        assert path.startswith(self.prefix + "/")
        suffix = urllib.parse.unquote(path[len(self.prefix) + 1 :])
        if method == "PATCH":
            assert suffix == f"issues/comments/{p.old_comment_id}"
            assert payload == {"body": p.new_comment_body}
            self.writes.append(("projection", deepcopy(payload)))
            git.publish_comment()
            if self.fail == "comment-lost":
                raise urllib.error.URLError("simulated lost comment response")
            response = dict(
                git.api.comment,
                issue_url="https://api.github.com"
                + self.prefix
                + f"/issues/{p.before_projection.issue_number}",
            )
            if self.fail == "bad-comment-ack":
                response["user"] = {"id": 999}
            return response
        assert method == "GET" and payload is None
        if suffix == "branches":
            assert query == {"per_page": "100", "page": "1"}
            return [
                {
                    "name": name.removeprefix("refs/heads/"),
                    "commit": {"sha": oid},
                    "protected": False,
                }
                for oid, name in (
                    line.split() for line in git.oid("show-ref").splitlines()
                )
            ]
        if suffix == "pulls":
            return []
        if suffix == "actions/runs":
            return {"total_count": 0, "workflow_runs": []}
        if suffix == "issues":
            return [
                self.closed_issue(),
                git.api._request_json(
                    "GET", f"issues/{p.before_projection.issue_number}"
                ),
            ]
        if suffix == f"issues/{self.closed.issue_number}/comments":
            return [self.closed_comment]
        return git.api._request_json("GET", suffix, query=query or None)


@pytest.mark.parametrize(
    "failure,expected,stage",
    [
        (None, "AFTER_OBSERVED_UNATTRIBUTED", "VERIFIED"),
        ("ref-reject", "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED", "REF-DISPATCH-INTENT"),
        ("ref-lost", "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD", "REF-DISPATCH-INTENT"),
        ("comment-lost", "AFTER_OBSERVED_UNATTRIBUTED", "PROJECTION-DISPATCH-INTENT"),
        (
            "bad-comment-ack",
            "AFTER_OBSERVED_UNATTRIBUTED",
            "PROJECTION-DISPATCH-INTENT",
        ),
    ],
)
def test_wire_transaction_and_independent_recovery(
    tmp_path, monkeypatch, failure, expected, stage
):
    git, _, directory = fixture(tmp_path, monkeypatch)
    server = WireServer(git, monkeypatch)
    api = adapter(git)
    server.fail = failure
    before_refs = git.git("show-ref")
    if failure is None:
        result = execute(git, api, directory)
        assert result["registry_persisted"] is True
        assert result["projection_published"] is True
    else:
        with pytest.raises(tx.RolloverReconciliationRequired):
            execute(git, api, directory)
    original = journal(git, directory).read_bytes()
    observed = tx.recover_disposable_rollover(
        expected_before_oid=git.before,
        expected_candidate_oid=git.after,
        api=adapter(git, enabled=False),
        journal_directory=directory,
    )
    assert observed["state"] == expected
    assert observed["journal_stage"] == stage
    assert observed["retry_authorized"] is False
    assert observed["lease_reassignment_authorized"] is False
    assert journal(git, directory).read_bytes() == original
    expected_writes = (
        ["refs"] if failure in ("ref-reject", "ref-lost") else ["refs", "projection"]
    )
    assert [kind for kind, _ in server.writes] == expected_writes
    if failure == "ref-reject":
        assert git.git("show-ref") == before_refs
    else:
        assert git.oid("rev-parse", git.registry_ref) == git.after
        assert git.oid("rev-parse", git.new_ref) == git.merge
        assert git.oid("rev-parse", git.old_ref) == git.old_head
        assert git.oid("rev-parse", "refs/heads/main") == git.main
    with pytest.raises((ValueError, FileExistsError)):
        execute(git, adapter(git), directory)
    assert [kind for kind, _ in server.writes] == expected_writes


@pytest.mark.parametrize(
    "kwargs",
    [
        {"repository": "shuntatsu/trade_rl"},
        {"repository": "shuntatsu/Trade_RL"},
        {"repository": "shuntatsu/ordinary"},
        {"repository": "shuntatsu/../private-coordination-disposable"},
        {"owner_login": "different"},
        {"repository_id": True},
        {"owner_id": 1.0},
        {"expected_root_oid": "0" * 40},
        {"allow_disposable_mutation": 1},
        {"owner_node_id": ""},
    ],
)
def test_adapter_rejects_unpinned_targets(kwargs):
    config = dict(
        repository=DISPOSABLE,
        repository_id=123,
        repository_node_id="R_test",
        owner_login="shuntatsu",
        owner_id=148511409,
        owner_node_id=OWNER_NODE,
        expected_root_oid="1" * 40,
        allow_disposable_mutation=False,
    )
    config.update(kwargs)
    with pytest.raises(ValueError):
        http.GitHubDisposableRolloverHttpApi(TOKEN, **config)


@pytest.mark.parametrize(
    "method,suffix,query",
    [
        ("POST", "branches", None),
        ("GET", "../../user", None),
        ("GET", "https://example.invalid", None),
        ("GET", "git/refs/heads/main", None),
        ("GET", "git/ref/heads/agent/a/../e0001-x", None),
        ("GET", "issues/0", None),
        ("GET", "issues/1/comments", {"per_page": "100", "page": "12"}),
        ("GET", "issues", {"per_page": "100", "page": "1", "state": "all"}),
        ("GET", "branches", {"per_page": "100", "page": "102"}),
        ("GET", "git/trees/" + "a" * 40, None),
        ("GET", "git/blobs/" + "a" * 40, {"recursive": "1"}),
        ("GET", "actions/runs", {"branch": "main", "per_page": "100", "page": "1"}),
        (
            "GET",
            "actions/runs",
            {"status": "completed", "per_page": "100", "page": "1"},
        ),
    ],
)
def test_http_read_scope_refuses_before_network(monkeypatch, method, suffix, query):
    api = http.GitHubDisposableRolloverHttpApi(
        TOKEN,
        repository=DISPOSABLE,
        repository_id=123,
        repository_node_id="R_test",
        owner_login="shuntatsu",
        owner_id=148511409,
        owner_node_id=OWNER_NODE,
        expected_root_oid="1" * 40,
    )
    monkeypatch.setattr(
        api, "_request", lambda *a, **k: pytest.fail("network must not run")
    )
    with pytest.raises(ValueError, match="outside scope"):
        api._request_json(method, suffix, query=query)


@pytest.mark.parametrize("problem", ["owner", "public", "repo", "missing"])
def test_identity_or_graphql_absence_fails_closed(tmp_path, monkeypatch, problem):
    git, _, _ = fixture(tmp_path, monkeypatch)
    server = WireServer(git, monkeypatch)
    if problem in ("owner", "public"):
        server.identity_problem = problem
    else:
        server.graphql_problem = problem
    with pytest.raises(ValueError):
        adapter(git).observe_refs(git.plan)
    assert server.writes == []


def test_read_only_adapter_cannot_dispatch(tmp_path, monkeypatch):
    git, _, _ = fixture(tmp_path, monkeypatch)
    server = WireServer(git, monkeypatch)
    api = adapter(git, enabled=False)
    with pytest.raises(ValueError):
        api.dispatch_refs(git.plan, git.after)
    with pytest.raises(ValueError):
        api.dispatch_projection(git.plan)
    assert server.calls == []


def test_direct_projection_requires_ack_and_native_candidate(tmp_path, monkeypatch):
    git, _, _ = fixture(tmp_path, monkeypatch)
    server = WireServer(git, monkeypatch)
    api = adapter(git)
    with pytest.raises(ValueError):
        api.dispatch_projection(git.plan)
    with pytest.raises(ValueError):
        api.dispatch_refs(replace(git.plan, repository_id=999), git.after)
    assert server.writes == []


@pytest.mark.parametrize(
    "raw", [b"", b"\xff", b'{"a":1,"a":2}', b'{"a":NaN}', b"not JSON"]
)
def test_malformed_https_response_refuses(monkeypatch, raw):
    class Opener:
        def open(self, *args, **kwargs):
            return io.BytesIO(raw)

    api = http.GitHubDisposableRolloverHttpApi(
        TOKEN,
        repository=DISPOSABLE,
        repository_id=123,
        repository_node_id="R_test",
        owner_login="shuntatsu",
        owner_id=148511409,
        owner_node_id=OWNER_NODE,
        expected_root_oid="1" * 40,
    )
    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: Opener())
    with pytest.raises(ValueError) as exc:
        api._request_json("GET", "")
    assert TOKEN not in str(exc.value)


def test_final_source_proof_failure_never_dispatches(tmp_path, monkeypatch):
    git, _, directory = fixture(tmp_path, monkeypatch)
    server = WireServer(git, monkeypatch)
    api = adapter(git, source_repository=tmp_path / "absent")
    with pytest.raises(tx.RolloverReconciliationRequired):
        execute(git, api, directory)
    assert server.writes == []
    assert git.oid("rev-parse", git.registry_ref) == git.before


def test_expiry_during_adapter_preflight_never_dispatches(tmp_path, monkeypatch):
    from datetime import UTC, datetime, timedelta

    git, _, directory = fixture(tmp_path, monkeypatch)
    server = WireServer(git, monkeypatch)
    api = adapter(git)
    original = api._require_source

    def expire(preview):
        original(preview)
        deadline = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(
            microseconds=preview.after_projection.lease_timing.expires_us
        )
        monkeypatch.setattr(tx, "_clock", lambda: deadline)

    monkeypatch.setattr(api, "_require_source", expire)
    with pytest.raises(tx.RolloverReconciliationRequired):
        execute(git, api, directory)
    assert server.writes == []


def test_rest_graphql_ref_disagreement_never_dispatches(tmp_path, monkeypatch):
    git, _, _ = fixture(tmp_path, monkeypatch)
    server = WireServer(git, monkeypatch)
    original = server.handle

    def disagree(method, path, query, payload):
        result = original(method, path, query, payload)
        if path == "/graphql" and payload["query"] == http._READ_REFS:
            result["data"]["repository"]["old"]["target"]["oid"] = git.main
        return result

    monkeypatch.setattr(server, "handle", disagree)
    with pytest.raises(ValueError, match="REST/GraphQL"):
        adapter(git).observe_refs(git.plan)
    assert server.writes == []
