"""Advanced-main reconciliation is a read-only, explicitly non-authoritative path."""

from __future__ import annotations

import base64
import hashlib
from copy import deepcopy
from datetime import timedelta
from typing import Any

import pytest

from tests.tools.test_github_lease_visible_roster import BASE, _inputs
from tools.github_lease_reconciliation import inspect_expired_lease_evidence

MID = "4" * 40
MAIN = "5" * 40
OTHER = "6" * 40


class ReadApi:
    """Independent REST-shaped GET fixture; never accepts a mutation."""

    def __init__(self, e: dict[str, Any]):
        self.snapshot = e["snapshot"]
        self.lease = e["lease"]
        self.entry = next(
            x
            for x in self.snapshot.registry.entries
            if x.status.task_id == self.lease.task_id
        )
        self.calls: list[str] = []
        self.counts: dict[str, int] = {}
        self.drift: dict[str, Any] = {}
        self.replace: dict[str, Any] = {}
        self.parents = {MAIN: [MID, OTHER], MID: [BASE], BASE: []}
        self.raw = self.snapshot.registry.canonical_bytes()
        self.blob = hashlib.sha1(
            b"blob " + str(len(self.raw)).encode() + b"\0" + self.raw
        ).hexdigest()
        self.tree = "7" * 40
        self.ref_rows = {
            "git/ref/heads/main": MAIN,
            "git/ref/heads/" + self.lease.lease_branch: self.lease.head_sha,
            "git/ref/"
            + self.snapshot.ref_name.removeprefix("refs/"): self.snapshot.ref_oid,
        }

    def _request_json(self, method: str, suffix: str, *, query=None):
        assert method == "GET"
        self.calls.append(suffix)
        self.counts[suffix] = self.counts.get(suffix, 0) + 1
        if suffix in self.replace:
            return deepcopy(self.replace[suffix])
        if suffix in self.drift and self.counts[suffix] >= 2:
            return deepcopy(self.drift[suffix])
        if suffix == "":
            return {
                "id": 123,
                "node_id": self.snapshot.repository_node_id,
                "full_name": self.snapshot.repository,
                "default_branch": "main",
            }
        if suffix == f"issues/{self.entry.issue_number}":
            return {
                "id": 321,
                "number": self.entry.issue_number,
                "node_id": self.entry.issue_node_id,
                "state": "open",
                "repository_url": "https://api.github.com/repos/"
                + self.snapshot.repository,
                "updated_at": "2026-11-02T11:00:00Z",
            }
        if suffix in self.ref_rows:
            return {
                "ref": "refs/" + suffix.removeprefix("git/ref/"),
                "object": {"type": "commit", "sha": self.ref_rows[suffix]},
            }
        if suffix == f"git/commits/{self.snapshot.ref_oid}":
            return {"sha": self.snapshot.ref_oid, "tree": {"sha": self.tree}}
        if suffix == f"git/trees/{self.tree}":
            assert query == {"recursive": "1"}
            return {
                "sha": self.tree,
                "truncated": False,
                "tree": [
                    {
                        "path": "coordination/registry.json",
                        "type": "blob",
                        "mode": "100644",
                        "sha": self.blob,
                        "size": len(self.raw),
                    }
                ],
            }
        if suffix == f"git/blobs/{self.blob}":
            return {
                "sha": self.blob,
                "encoding": "base64",
                "size": len(self.raw),
                "content": base64.b64encode(self.raw).decode(),
            }
        if suffix.startswith("git/commits/"):
            oid = suffix.rsplit("/", 1)[1]
            return {
                "sha": oid,
                "tree": {"sha": self.tree},
                "parents": [{"sha": p} for p in self.parents[oid]],
            }
        raise AssertionError(suffix)


def advanced():
    e = _inputs()
    e["expected_main_sha"] = MAIN
    e["inventory"]["main_sha"] = MAIN
    next(b for b in e["inventory"]["branches"] if b["name"] == "main")["sha"] = MAIN
    api = ReadApi(e)
    return e, api


def inspect(e, api):
    return inspect_expired_lease_evidence(**e, main_drift_api=api)


def test_advanced_main_requires_explicit_immutable_read_and_stays_hold():
    e, api = advanced()
    with pytest.raises(ValueError, match="current main differs"):
        inspect_expired_lease_evidence(**e)
    r = inspect(e, api)
    assert r["schema"] == "github_expired_lease_main_advance_hold_v1"
    assert r["contract_base_sha"] == BASE
    assert r["current_main_sha"] == MAIN
    assert r["main_first_parent_chain"] == [MAIN, MID, BASE]
    assert r["main_advance_observed"] is True
    assert r["decision"] == "HOLD"
    assert r["visible_registry_projections_match"] is True
    for key in (
        "trusted_roster_complete",
        "authoritative_registry_established",
        "lease_reassignment_authorized",
        "cleanup_authorized",
    ):
        assert r[key] is False
    assert f"git/commits/{OTHER}" not in api.calls
    assert api.counts["git/ref/heads/main"] == 2
    assert api.counts["git/ref/heads/" + api.lease.lease_branch] == 2


@pytest.mark.parametrize(
    "problem",
    [
        "side-parent",
        "cycle",
        "duplicate",
        "empty",
        "bad-parent",
        "too-many",
        "wrong-commit",
        "wrong-tree",
    ],
)
def test_rejects_incomplete_or_forged_first_parent_proof(problem):
    e, api = advanced()
    if problem == "side-parent":
        api.parents[MAIN] = [OTHER, BASE]
        api.parents[OTHER] = []
    elif problem == "cycle":
        api.parents[MID] = [MAIN]
    elif problem == "duplicate":
        api.parents[MAIN] = [MID, MID]
    elif problem == "empty":
        api.parents[MID] = []
    elif problem == "bad-parent":
        api.parents[MID] = [True]
    elif problem == "too-many":
        api.parents[MAIN] = [f"{n + 100:040x}" for n in range(65)]
    elif problem == "wrong-commit":
        api.replace[f"git/commits/{MID}"] = {
            "sha": OTHER,
            "tree": {"sha": api.tree},
            "parents": [],
        }
    else:
        api.replace[f"git/commits/{MID}"] = {
            "sha": MID,
            "tree": {"sha": 1},
            "parents": [],
        }
    with pytest.raises(ValueError):
        inspect(e, api)


@pytest.mark.parametrize(
    "ref_kind", ["main", "lease", "registry", "repository", "issue"]
)
def test_rejects_source_drift_during_proof(ref_kind):
    e, api = advanced()
    if ref_kind == "repository":
        api.drift[""] = {
            "id": 124,
            "node_id": api.snapshot.repository_node_id,
            "full_name": api.snapshot.repository,
            "default_branch": "main",
        }
    elif ref_kind == "issue":
        suffix = f"issues/{api.entry.issue_number}"
        api.drift[suffix] = {
            "id": 321,
            "number": api.entry.issue_number,
            "node_id": api.entry.issue_node_id,
            "state": "closed",
            "repository_url": "https://api.github.com/repos/" + api.snapshot.repository,
            "updated_at": "2026-11-02T11:00:01Z",
        }
    else:
        suffix = {
            "main": "git/ref/heads/main",
            "lease": "git/ref/heads/" + api.lease.lease_branch,
            "registry": "git/ref/" + api.snapshot.ref_name.removeprefix("refs/"),
        }[ref_kind]
        api.drift[suffix] = {
            "ref": "refs/" + suffix.removeprefix("git/ref/"),
            "object": {"type": "commit", "sha": OTHER},
        }
    with pytest.raises(ValueError):
        inspect(e, api)


def test_rejects_changed_registry_bytes():
    e, api = advanced()
    api.replace[f"git/blobs/{api.blob}"] = {
        "sha": api.blob,
        "encoding": "base64",
        "size": 1,
        "content": "eA==",
    }
    with pytest.raises(ValueError):
        inspect(e, api)


def test_no_remote_reads_for_invalid_or_legacy_inputs():
    e, api = advanced()
    e["inventory"]["task_scope"] = "open_issue_comments_only"
    e.pop("expected_projection_publisher_id")
    with pytest.raises(ValueError, match="all-visible"):
        inspect(e, api)
    assert api.calls == []
    e, api = advanced()
    e["now"] = e["lease"].expires_at - timedelta(microseconds=1)
    with pytest.raises(ValueError, match="not expired"):
        inspect(e, api)
    assert api.calls == []
    e, api = advanced()
    e["inventory"]["main_sha"] = BASE
    with pytest.raises(ValueError):
        inspect(e, api)
    assert api.calls == []


def test_same_main_default_report_unchanged_and_opt_in_refused():
    e = _inputs()
    api = ReadApi(e)
    assert (
        inspect_expired_lease_evidence(**e)["schema"]
        == "github_expired_lease_evidence_hold_v1"
    )
    with pytest.raises(ValueError, match="advance"):
        inspect(e, api)
    assert api.calls == []


def test_expiry_boundary_at_exact_utc_instant():
    e, api = advanced()
    e["now"] = e["lease"].expires_at
    assert inspect(e, api)["decision"] == "HOLD"


def test_first_parent_bound(monkeypatch):
    from tools import github_lease_reconciliation as target

    e, api = advanced()
    monkeypatch.setattr(target, "_MAX_MAIN_ADVANCE_COMMITS", 1)
    with pytest.raises(ValueError, match="bound"):
        inspect(e, api)


def test_native_git_merge_graph_and_registry_bytes(tmp_path):
    """Real Git object oracle, with only the GET transport simulated."""
    import os
    import subprocess
    from dataclasses import replace

    from tools.agent_repo.coordination.registry import CoordinatorRegistry

    repo = tmp_path / "objects.git"
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
        "GIT_AUTHOR_NAME": "Synthetic",
        "GIT_AUTHOR_EMAIL": "synthetic@example.invalid",
        "GIT_COMMITTER_NAME": "Synthetic",
        "GIT_COMMITTER_EMAIL": "synthetic@example.invalid",
        "GIT_AUTHOR_DATE": "2026-01-01T00:00:00+00:00",
        "GIT_COMMITTER_DATE": "2026-01-01T00:00:00+00:00",
    }
    subprocess.run(["git", "init", "--bare", "--quiet", str(repo)], env=env, check=True)

    def git(*args, raw=None):
        return subprocess.check_output(
            ["git", "--git-dir=" + str(repo), *args], input=raw, env=env
        )

    def oid(*args, raw=None):
        return git(*args, raw=raw).decode().strip()

    tree = oid("mktree", raw=b"")

    def commit(message, *parents, root=tree):
        args = ["commit-tree", root]
        for p in parents:
            args.extend(("-p", p))
        return oid(*args, raw=message.encode() + b"\n")

    base = commit("base")
    head = commit("task", base)
    main1 = commit("peer one", base)
    side = commit("peer side", base)
    main = commit("merge peer", main1, side)
    e = _inputs()
    old = e["lease"]
    lease = replace(old, base_sha=base, head_sha=head)
    old_entry = next(
        x for x in e["snapshot"].registry.entries if x.status.task_id == lease.task_id
    )
    entry = replace(
        old_entry, status=replace(old_entry.status, base_sha=base, head_sha=head)
    )
    old_registry = e["snapshot"].registry
    registry = CoordinatorRegistry(
        old_registry.repository,
        tuple(
            entry if x.status.task_id == lease.task_id else x
            for x in old_registry.entries
        ),
        schema_version=old_registry.schema_version,
    )
    raw = registry.canonical_bytes()
    blob = oid("hash-object", "-w", "--stdin", raw=raw)
    sub = oid("mktree", raw=f"100644 blob {blob}\tregistry.json\n".encode())
    root = oid("mktree", raw=f"040000 tree {sub}\tcoordination\n".encode())
    ref = commit("registry", root=root)
    snapshot = replace(
        e["snapshot"], ref_oid=ref, registry=registry, registry_digest=registry.digest()
    )
    e.update(snapshot=snapshot, lease=lease, expected_main_sha=main)
    inventory = e["inventory"]
    inventory["main_sha"] = main
    for b in inventory["branches"]:
        if b["name"] == "main":
            b["sha"] = main
        elif b["name"] == lease.lease_branch:
            b["sha"] = head
        elif b["name"] == snapshot.ref_name.removeprefix("refs/heads/"):
            b["sha"] = ref
    for row in inventory["task_projections"]:
        if row["status"]["task_id"] == lease.task_id:
            row["status"] = entry.status.canonical_payload()

    class GitReadApi(ReadApi):
        def _request_json(self, method, suffix, *, query=None):
            assert method == "GET"
            if suffix.startswith("git/commits/"):
                sha = suffix.rsplit("/", 1)[1]
                parts = git("rev-list", "--parents", "-n", "1", sha).decode().split()
                assert parts[0] == sha
                return {
                    "sha": sha,
                    "tree": {"sha": oid("rev-parse", sha + "^{tree}")},
                    "parents": [{"sha": p} for p in parts[1:]],
                }
            if suffix.startswith("git/trees/"):
                sha = suffix.rsplit("/", 1)[1]
                assert query == {"recursive": "1"}
                rows = []
                for row in git("ls-tree", "-r", "-t", "-z", sha).split(b"\0"):
                    if not row:
                        continue
                    fields, name = row.split(b"\t", 1)
                    mode, kind, child = fields.decode().split()
                    record = dict(path=name.decode(), mode=mode, type=kind, sha=child)
                    if kind == "blob":
                        record["size"] = int(oid("cat-file", "-s", child))
                    rows.append(record)
                return {"sha": sha, "truncated": False, "tree": rows}
            if suffix.startswith("git/blobs/"):
                sha = suffix.rsplit("/", 1)[1]
                value = git("cat-file", "blob", sha)
                return dict(
                    sha=sha,
                    encoding="base64",
                    size=len(value),
                    content=base64.b64encode(value).decode(),
                )
            return super()._request_json(method, suffix, query=query)

    api = GitReadApi(e)
    api.ref_rows["git/ref/heads/main"] = main
    result = inspect(e, api)
    native_chain = git("rev-list", "--first-parent", main).decode().splitlines()
    assert native_chain == [main, main1, base]
    assert result["main_first_parent_chain"] == native_chain
    assert result["lease_head_sha"] == head
    assert result["registry_ref_oid"] == ref
    assert result["decision"] == "HOLD"
    assert result["lease_reassignment_authorized"] is False

    # A real side-parent is an ancestor, but not the first-parent main base.
    assert (
        subprocess.run(
            [
                "git",
                "--git-dir=" + str(repo),
                "merge-base",
                "--is-ancestor",
                side,
                main,
            ],
            env=env,
            check=False,
        ).returncode
        == 0
    )
    assert side not in native_chain


@pytest.mark.parametrize("problem", ["registry", "native-v2", "publisher", "scope"])
def test_invalid_inputs_are_rejected_before_get(problem):
    from dataclasses import replace

    from tools.agent_repo.coordination.registry import CoordinatorRegistry

    e, api = advanced()
    if problem == "registry":
        e["snapshot"] = replace(e["snapshot"], registry_digest="0" * 64)
    elif problem == "native-v2":
        reg = CoordinatorRegistry(
            e["snapshot"].repository,
            tuple(
                replace(x, lease_timing=None) for x in e["snapshot"].registry.entries
            ),
        )
        e["snapshot"] = replace(
            e["snapshot"], registry=reg, registry_digest=reg.digest()
        )
    elif problem == "publisher":
        e["expected_projection_publisher_id"] = True
    else:
        e["inventory"]["task_projection_count"] += 1
    with pytest.raises(ValueError):
        inspect(e, api)
    assert api.calls == []


def test_advanced_main_stale_registry_is_not_followed():
    e, api = advanced()
    suffix = "git/ref/" + api.snapshot.ref_name.removeprefix("refs/")
    api.drift[suffix] = {
        "ref": api.snapshot.ref_name,
        "object": {"type": "commit", "sha": OTHER},
    }
    with pytest.raises(ValueError, match="registry ref changed"):
        inspect(e, api)
    assert f"git/commits/{OTHER}" not in api.calls
