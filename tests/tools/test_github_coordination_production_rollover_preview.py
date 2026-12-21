"""Production preview uses real Git objects and simulated, GET-only HTTPS."""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import urllib.parse
import urllib.request
from datetime import UTC, datetime, timedelta

import pytest

from tools.agent_repo.coordination.enrollment import EnrollmentProjection
from tools.agent_repo.coordination.github_state import (
    TaskStatusRecord,
    render_status_comment,
)
from tools.agent_repo.coordination.leases import LeaseTiming, _utc_us, lease_branch_name
from tools.agent_repo.coordination.model import (
    ExecutionMode,
    TaskCondition,
    TaskPacket,
    TaskPhase,
    WriteScope,
)
from tools.agent_repo.coordination.registry import REGISTRY_V2, CoordinatorRegistry
from tools.github_coordination_cooperative_bootstrap import (
    OWNER_ID,
    OWNER_LOGIN,
    OWNER_NODE_ID,
    REGISTRY_REF,
    REPOSITORY,
    REPOSITORY_ID,
    REPOSITORY_NODE_ID,
)
from tools.github_coordination_lease_history import render_rollover_history_message
from tools.github_coordination_production_rollover_preview import (
    _InventoryReader,
    _ProductionRolloverReadApi,
    preview_production_expired_rollover,
)

NOW = datetime(2026, 12, 1, 12, tzinfo=UTC)
TASK = "fixture-rollover"
BRANCH = lease_branch_name(TASK, 1, OWNER_LOGIN)
TOKEN = "synthetic-test-only"
ISSUE = 42
RUN = 123


class Wire:
    """Independent REST-shaped state backed by native immutable Git objects."""

    def __init__(self, tmp_path, monkeypatch, fault=None):
        self.fault = fault
        self.calls = []
        self.owner_reads = 0
        self.run_reads = 0
        self.branch = BRANCH
        self.epoch = 1
        self.runs: dict[str, tuple[int, str]] = {}
        self.registry_reads = 0
        self.root = tmp_path / "objects.git"
        self.env = {
            **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
            "GIT_AUTHOR_NAME": "Fixture",
            "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
            "GIT_COMMITTER_NAME": "Fixture",
            "GIT_COMMITTER_EMAIL": "fixture@example.invalid",
            "GIT_AUTHOR_DATE": "2026-01-01T00:00:00+00:00",
            "GIT_COMMITTER_DATE": "2026-01-01T00:00:00+00:00",
        }
        subprocess.run(
            ["git", "init", "--bare", "-q", str(self.root)], env=self.env, check=True
        )
        base_tree = self.tree({"task.py": b"base\n"})
        old_tree = self.tree({"task.py": b"task change\n"})
        main_tree = self.tree({"task.py": b"base\n", "main.py": b"main change\n"})
        merge_tree = self.tree(
            {
                "task.py": b"task change\n",
                "main.py": b"main change\n",
            }
        )
        self.base = self.commit(base_tree, "base")
        self.old = self.commit(old_tree, "task", self.base)
        self.main = self.commit(main_tree, "main", self.base)
        if fault == "out-of-scope":
            merge_tree = self.tree(
                {
                    "task.py": b"task change\n",
                    "main.py": b"modified main\n",
                }
            )
        if fault == "wrong-parents":
            self.merge = self.commit(merge_tree, "merge", self.main, self.old)
        else:
            self.merge = self.commit(merge_tree, "merge", self.old, self.main)
        self.packet = TaskPacket(
            task_id=TASK,
            task_revision=1,
            parent_issue=ISSUE,
            title="Fixture",
            objective="Preserve the exact task delta",
            execution_mode=ExecutionMode.WRITE,
            write_scope=WriteScope(allow=("task.py",)),
            base_sha=self.base,
        )
        expiry = (
            NOW + timedelta(seconds=1)
            if fault == "active-lease"
            else NOW - timedelta(minutes=15)
        )
        timing = LeaseTiming(_utc_us(expiry - timedelta(minutes=15)), _utc_us(expiry))
        self.entry = EnrollmentProjection(
            repository=REPOSITORY,
            issue_number=ISSUE,
            issue_node_id="I_fixture",
            status=TaskStatusRecord(
                task_id=TASK,
                task_revision=1,
                task_contract_digest=self.packet.contract_digest(),
                phase=TaskPhase.EXECUTING,
                condition=TaskCondition.HEALTHY,
                base_sha=self.base,
                owner=OWNER_LOGIN,
                lease_epoch=1,
                lease_branch=BRANCH,
                head_sha=self.old,
            ),
            lease_timing=timing,
        )
        empty = CoordinatorRegistry(REPOSITORY, schema_version=REGISTRY_V2)
        self.registry = CoordinatorRegistry(
            REPOSITORY, (self.entry,), schema_version=REGISTRY_V2
        )
        self.registry_root = self.registry_commit(empty)
        self.registry_oid = self.registry_commit(self.registry, self.registry_root)
        self.refs = {
            "main": self.main,
            BRANCH: self.old,
            REGISTRY_REF.removeprefix("refs/heads/"): self.registry_oid,
        }
        for name, oid in self.refs.items():
            self.git("update-ref", "refs/heads/" + name, oid)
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
        self.issue = {
            "id": 100,
            "number": ISSUE,
            "node_id": "I_fixture",
            "state": "open",
            "repository_url": f"https://api.github.com/repos/{REPOSITORY}",
            "updated_at": "2026-12-01T11:00:00Z",
            "comments": 1,
        }
        self.comment = {
            "id": 101,
            "issue_url": f"https://api.github.com/repos/{REPOSITORY}/issues/{ISSUE}",
            "user": {"id": OWNER_ID},
            "body": render_status_comment(self.entry.status),
            "updated_at": self.issue["updated_at"],
        }
        self.runs[BRANCH] = (RUN, self.old)
        self.original_refs = self.git("for-each-ref")

        def opener(*handlers):
            assert any(
                isinstance(x, urllib.request.ProxyHandler) and x.proxies == {}
                for x in handlers
            )
            assert any(
                isinstance(x, urllib.request.HTTPRedirectHandler) for x in handlers
            )
            return self

        monkeypatch.setattr(urllib.request, "build_opener", opener)

    def git(self, *args, raw=None):
        return subprocess.check_output(
            ["git", "--git-dir=" + str(self.root), *args],
            input=raw,
            env=self.env,
            stderr=subprocess.PIPE,
        )

    def oid(self, *args, raw=None):
        return self.git(*args, raw=raw).decode().strip()

    def tree(self, files):
        rows = []
        for name, raw in sorted(files.items()):
            oid = self.oid("hash-object", "-w", "--stdin", raw=raw)
            rows.append(f"100644 blob {oid}\t{name}\n")
        return self.oid("mktree", raw="".join(rows).encode())

    def commit(self, tree, message, *parents):
        args = ["commit-tree", tree]
        for parent in parents:
            args += ["-p", parent]
        return self.oid(*args, raw=(message + "\n").encode())

    def registry_commit(self, registry, *parents, message="registry"):
        sub = self.tree({"registry.json": registry.canonical_bytes()})
        tree = self.oid("mktree", raw=f"040000 tree {sub}\tcoordination\n".encode())
        return self.commit(tree, message, *parents)

    def open(self, request, timeout):
        assert timeout == 30
        assert request.get_method() == "GET" and request.data is None
        assert request.get_header("Authorization") == "Bearer " + TOKEN
        u = urllib.parse.urlsplit(request.full_url)
        assert (u.scheme, u.netloc, u.fragment) == ("https", "api.github.com", "")
        path = urllib.parse.unquote(u.path)
        query = dict(urllib.parse.parse_qsl(u.query))
        self.calls.append((path, query))
        return io.BytesIO(json.dumps(self.response(path, query)).encode())

    def response(self, path, query):
        if path == "/user":
            self.owner_reads += 1
            return self.owner | (
                {"id": OWNER_ID + 1}
                if self.fault == "owner-drift" and self.owner_reads > 1
                else {}
            )
        prefix = f"/repos/{REPOSITORY}"
        assert path.startswith(prefix)
        s = path[len(prefix) :].lstrip("/")
        if not s:
            return self.repo
        if s.startswith("git/ref/heads/"):
            name = s.removeprefix("git/ref/heads/")
            oid = self.refs[name]
            if name == REGISTRY_REF.removeprefix("refs/heads/"):
                self.registry_reads += 1
                if self.fault == "registry-drift" and self.registry_reads > 6:
                    oid = self.registry_root
            return {
                "ref": "refs/heads/" + name,
                "object": {"type": "commit", "sha": oid},
            }
        if s.startswith("git/commits/"):
            oid = s.rsplit("/", 1)[1]
            parents = self.oid("show", "-s", "--format=%P", oid).split()
            tree = self.oid("rev-parse", oid + "^{tree}")
            if self.fault == "remote-tree" and oid == self.merge:
                tree = self.oid("rev-parse", self.base + "^{tree}")
            return {
                "sha": oid,
                "tree": {"sha": tree},
                "parents": [{"sha": p} for p in parents],
                "message": self.git("show", "-s", "--format=%B", oid)
                .decode()
                .removesuffix("\n"),
            }
        if s.startswith("git/trees/"):
            oid = s.rsplit("/", 1)[1]
            assert query == {"recursive": "1"}
            rows = []
            for row in self.git("ls-tree", "-r", "-t", "-z", oid).split(b"\0"):
                if not row:
                    continue
                h, p = row.split(b"\t", 1)
                mode, kind, child = h.decode().split()
                v = {"path": p.decode(), "mode": mode, "type": kind, "sha": child}
                if kind == "blob":
                    v["size"] = int(self.oid("cat-file", "-s", child))
                rows.append(v)
            return {"sha": oid, "truncated": False, "tree": rows}
        if s.startswith("git/blobs/"):
            oid = s.rsplit("/", 1)[1]
            raw = self.git("cat-file", "blob", oid)
            return {
                "sha": oid,
                "size": len(raw),
                "encoding": "base64",
                "content": base64.b64encode(raw).decode(),
            }
        if s == "branches":
            rows = [
                {"name": k, "commit": {"sha": v}, "protected": False}
                for k, v in sorted(self.refs.items())
            ]
            if self.fault == "new-ref":
                rows.append(
                    {
                        "name": lease_branch_name(TASK, self.epoch + 1, OWNER_LOGIN),
                        "commit": {"sha": self.merge},
                        "protected": False,
                    }
                )
            return rows
        if s == "pulls":
            if self.fault == "open-pr":
                return [
                    {
                        "number": 7,
                        "state": "open",
                        "head": {
                            "sha": self.old,
                            "ref": self.branch,
                            "repo": {"full_name": REPOSITORY},
                        },
                        "base": {
                            "sha": self.main,
                            "ref": "main",
                            "repo": {"full_name": REPOSITORY},
                        },
                    }
                ]
            return []
        if s == "issues":
            return [self.issue]
        if s == f"issues/{ISSUE}":
            return self.issue
        if s == f"issues/{ISSUE}/comments":
            return [
                self.comment
                | (
                    {"user": {"id": OWNER_ID + 1}}
                    if self.fault == "foreign-projection"
                    else {}
                )
            ]

        def run_row(name, run_id, head):
            row = {
                "id": run_id,
                "run_attempt": 1,
                "head_branch": name,
                "head_sha": head,
                "status": "completed",
                "conclusion": "success",
                "updated_at": self.issue["updated_at"],
                "repository": self.repo,
                "head_repository": self.repo,
            }
            if self.fault == "unfinished" and name == self.branch:
                row.update(status="in_progress", conclusion=None)
            if self.fault == "retained-older-head" and name != self.branch:
                row["head_sha"] = self.base
            if self.fault == "run-drift" and self.run_reads > 2:
                row["updated_at"] = "2026-12-01T11:00:01Z"
            return row

        runs = [run_row(name, rid, head) for name, (rid, head) in self.runs.items()]
        if s == "actions/runs":
            if "branch" in query:
                self.run_reads += 1
                name = query["branch"]
                rid, head = self.runs[name]
                selected = [run_row(name, rid, head)]
            elif query.get("status"):
                selected = [r for r in runs if r["status"] == query["status"]]
            else:
                selected = runs
            return {"total_count": len(selected), "workflow_runs": selected}
        for run in runs:
            rid = run["id"]
            if s in (f"actions/runs/{rid}", f"actions/runs/{rid}/attempts/1"):
                return run
            if s == f"actions/runs/{rid}/attempts/1/jobs":
                job = {
                    "id": rid + 1000 if self.fault != "cross-epoch-job" else 11,
                    "run_id": rid,
                    "run_attempt": 1,
                    "head_branch": run["head_branch"],
                    "head_sha": run["head_sha"],
                    "name": "Fast",
                    "status": "completed",
                    "conclusion": "success",
                }
                return {"total_count": 1, "jobs": [job]}
            if s == f"actions/runs/{rid}/artifacts":
                return {"total_count": 0, "artifacts": []}
        raise AssertionError((s, query))

    def preview(self, **overrides):
        args = {
            "previous_packet": self.packet,
            "expected_registry_oid": self.registry_oid,
            "expected_registry_root_oid": self.registry_root,
            "expected_main_sha": self.main,
            "expected_head_sha": self.old,
            "expected_epoch": self.epoch,
            "candidate_head_sha": self.merge,
            "source_repository": self.root,
            "resolutions": {},
        }
        args.update(overrides)
        return preview_production_expired_rollover(TOKEN, **args)


def test_real_git_source_and_authenticated_wire_preview(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "tools.github_coordination_production_rollover_preview._clock", lambda: NOW
    )
    w = Wire(tmp_path, monkeypatch)
    p = w.preview()
    assert p.preview.new_packet.base_sha == w.main
    assert p.preview.after_projection.status.lease_epoch == 2
    assert p.preview.after_projection.status.head_sha == w.merge
    assert p.source_proof.task_changed_paths == ("task.py",)
    assert p.source_proof.candidate_changed_paths == ("task.py",)
    assert p.source_proof.tracked_path_count == 2
    assert p.workflow_run_count == 1 and p.workflow_attempt_count == 1
    assert p.preview.decision == "HOLD"
    assert p.production_dispatch_authorized is False
    assert p.historical_roster_complete is False
    assert p.preview.lease_reassignment_authorized is False
    assert p.preview.cleanup_authorized is False
    assert p.workflow_history_sha256
    assert w.owner_reads >= 2
    assert w.original_refs == w.git("for-each-ref")
    assert all(
        path.startswith("/user") or path.startswith(f"/repos/{REPOSITORY}")
        for path, _ in w.calls
    )


@pytest.mark.parametrize(
    "fault",
    [
        "active-lease",
        "owner-drift",
        "registry-drift",
        "wrong-parents",
        "remote-tree",
        "out-of-scope",
        "foreign-projection",
        "new-ref",
        "open-pr",
        "unfinished",
        "run-drift",
    ],
)
def test_refuse_bad_or_changing_sources(tmp_path, monkeypatch, fault):
    monkeypatch.setattr(
        "tools.github_coordination_production_rollover_preview._clock", lambda: NOW
    )
    w = Wire(tmp_path, monkeypatch, fault)
    with pytest.raises((ValueError, RuntimeError)):
        w.preview()
    assert w.original_refs == w.git("for-each-ref")


@pytest.mark.parametrize(
    "field,value",
    [
        ("expected_epoch", True),
        ("expected_epoch", 0),
        ("expected_head_sha", "0" * 40),
        ("expected_registry_oid", "0" * 40),
        ("expected_registry_root_oid", "0" * 40),
        ("expected_main_sha", "0" * 40),
        ("candidate_head_sha", "0" * 40),
        ("resolutions", []),
    ],
)
def test_invalid_native_pins_before_transport(tmp_path, monkeypatch, field, value):
    w = Wire(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        w.preview(**{field: value})
    assert not w.calls


@pytest.mark.parametrize("fault", [None, "retained-older-head", "cross-epoch-job"])
def test_retained_epoch_is_censused_not_silently_omitted(tmp_path, monkeypatch, fault):
    monkeypatch.setattr(
        "tools.github_coordination_production_rollover_preview._clock", lambda: NOW
    )
    w = Wire(tmp_path, monkeypatch)
    first = w.preview().preview
    # Install only in the disposable native fixture, using the exact planner
    # witness. Never call a remote write interface.
    w.registry = first.after_registry
    w.registry_oid = w.registry_commit(
        w.registry, w.registry_oid, message=render_rollover_history_message(first)
    )
    w.packet = first.new_packet
    w.entry = first.after_projection
    w.epoch = 2
    w.branch = lease_branch_name(TASK, 2, OWNER_LOGIN)
    assert w.entry.status.lease_branch == w.branch
    w.base = w.main
    w.old = w.merge
    w.main = w.commit(
        w.tree(
            {
                "task.py": b"base\n",
                "main.py": b"main change\n",
                "more.py": b"next main\n",
            }
        ),
        "main advances again",
        w.base,
    )
    w.merge = w.commit(
        w.tree(
            {
                "task.py": b"task change\n",
                "main.py": b"main change\n",
                "more.py": b"next main\n",
            }
        ),
        "next exact merge",
        w.old,
        w.main,
    )
    w.refs.update(
        {
            "main": w.main,
            w.branch: w.old,
            REGISTRY_REF.removeprefix("refs/heads/"): w.registry_oid,
        }
    )
    for name, oid in w.refs.items():
        w.git("update-ref", "refs/heads/" + name, oid)
    w.comment["body"] = render_status_comment(w.entry.status)
    w.runs[w.branch] = (RUN + 1, w.old)
    w.original_refs = w.git("for-each-ref")
    w.fault = fault
    monkeypatch.setattr(
        "tools.github_coordination_production_rollover_preview._clock",
        lambda: NOW + timedelta(hours=1),
    )
    if fault is not None:
        with pytest.raises(ValueError):
            w.preview()
    else:
        result = w.preview()
        assert result.retained_branches == (BRANCH,)
        assert result.workflow_run_count == 2
        assert result.workflow_attempt_count == 2
        assert result.workflow_job_count == 2
        assert result.preview.after_projection.status.lease_epoch == 3
        assert result.source_proof.candidate_changed_paths == ("task.py",)
        assert not result.production_dispatch_authorized
    assert w.original_refs == w.git("for-each-ref")


@pytest.mark.parametrize(
    "clock_times",
    [
        (NOW, NOW - timedelta(microseconds=1)),
        (NOW, NOW, NOW + timedelta(minutes=15)),
        (NOW, NOW, NOW - timedelta(microseconds=1)),
    ],
)
def test_prospective_owner_clock_failure(tmp_path, monkeypatch, clock_times):
    w = Wire(tmp_path, monkeypatch)
    times = iter(clock_times)
    monkeypatch.setattr(
        "tools.github_coordination_production_rollover_preview._clock",
        lambda: next(times),
    )
    with pytest.raises(ValueError, match="clock|time"):
        w.preview()
    assert w.original_refs == w.git("for-each-ref")


def test_transport_rejects_mutation_and_foreign_paths_before_network(
    tmp_path, monkeypatch
):
    w = Wire(tmp_path, monkeypatch)
    api = _ProductionRolloverReadApi(TOKEN, branch=BRANCH)

    class HostileQuery(dict):
        def __contains__(self, key):
            raise AssertionError("foreign query hook must not execute")

    for method, suffix, query in (
        ("POST", "branches", None),
        ("PATCH", f"issues/{ISSUE}/comments", None),
        ("DELETE", "git/ref/heads/main", None),
        ("GET", "../user", None),
        ("GET", "actions/runs", HostileQuery()),
        ("GET", "actions/runs", []),
        (
            "GET",
            "actions/runs",
            {"branch": "agent/other/e0001-shuntatsu", "per_page": "100", "page": "1"},
        ),
        ("GET", "git/ref/heads/agent/other/e0001-other", None),
        ("GET", "actions/runs/123", None),
        ("GET", "issues", {"state": "all", "per_page": "100", "page": "102"}),
    ):
        with pytest.raises(ValueError):
            api._request_json(method, suffix, query=query)
    reader = _InventoryReader(api)
    with pytest.raises(ValueError, match="read-only"):
        reader.delete_branches_with_leases(())
    with pytest.raises(ValueError, match="write bodies"):
        reader._request_json("GET", "branches", body={})
    assert not w.calls
