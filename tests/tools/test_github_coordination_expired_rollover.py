"""Expired main rollover preview: exact fences, preserved history, no writer."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from typing import Any

import pytest

from tests.tools.test_github_lease_main_advance import MAIN, ReadApi, advanced
from tools.agent_repo.coordination.github_state import render_status_comment
from tools.agent_repo.coordination.leases import LeaseTiming
from tools.agent_repo.coordination.model import (
    ExecutionMode,
    TaskCondition,
    TaskPacket,
    TaskPhase,
    WriteScope,
)
from tools.agent_repo.coordination.registry import plan_registry_transition
from tools.github_coordination_expired_rollover import preview_expired_rollover

MERGE = "8" * 40


class RolloverReadApi(ReadApi):
    def __init__(self, e: dict[str, Any]):
        super().__init__(e)
        self.parents[MERGE] = [self.lease.head_sha, MAIN]
        self.comment_id = next(
            row["comment_id"]
            for row in e["inventory"]["task_projections"]
            if row["status"]["task_id"] == self.lease.task_id
        )
        self.comment = {
            "id": self.comment_id,
            "issue_url": f"https://api.github.com/repos/{self.snapshot.repository}/issues/{self.entry.issue_number}",
            "user": {"id": e["expected_projection_publisher_id"]},
            "body": render_status_comment(self.entry.status),
            "updated_at": "2026-11-02T11:00:00Z",
        }
        self.comments = [self.comment]

    def _request_json(self, method: str, suffix: str, *, query=None):
        if suffix == f"issues/{self.entry.issue_number}/comments":
            assert method == "GET"
            assert query == {"per_page": "100", "page": "1"}
            return deepcopy(self.comments)
        row = super()._request_json(method, suffix, query=query)
        if suffix == f"issues/{self.entry.issue_number}":
            row["comments"] = len(self.comments)
        return row


def inputs():
    e, _ = advanced()
    lease = e["lease"]
    packet = TaskPacket(
        task_id=lease.task_id,
        task_revision=lease.task_revision,
        parent_issue=1067,
        title="Task",
        objective="Preserve the Task",
        execution_mode=ExecutionMode.WRITE,
        write_scope=WriteScope(allow=("tools/example.py",)),
        base_sha=lease.base_sha,
    )
    lease = replace(lease, task_contract_digest=packet.contract_digest())
    e["lease"] = lease
    registry = e["snapshot"].registry
    entries = tuple(
        replace(
            x, status=replace(x.status, task_contract_digest=lease.task_contract_digest)
        )
        if x.status.task_id == lease.task_id
        else x
        for x in registry.entries
    )
    registry = replace(registry, entries=entries)
    e["snapshot"] = replace(
        e["snapshot"], registry=registry, registry_digest=registry.digest()
    )
    for row in e["inventory"]["task_projections"]:
        if row["status"]["task_id"] == lease.task_id:
            row["status"]["task_contract_digest"] = lease.task_contract_digest
    e["inventory"]["unfinished_workflow_branches"] = []
    api = RolloverReadApi(e)
    return e, packet, api


def preview(e, packet, api, **kwargs):
    return preview_expired_rollover(
        **e,
        previous_packet=packet,
        candidate_head_sha=kwargs.pop("candidate_head_sha", MERGE),
        api=api,
        **kwargs,
    )


def test_exact_rollover_is_a_plan_not_a_grant():
    e, packet, api = inputs()
    before = e["snapshot"].registry
    plan = preview(e, packet, api)
    new = plan.after_projection
    assert plan.before_oid == e["snapshot"].ref_oid
    assert plan.before_projection == api.entry
    assert plan.old_packet == packet
    assert plan.new_packet == replace(
        packet, task_revision=packet.task_revision + 1, base_sha=MAIN
    )
    assert new.status.task_contract_digest == plan.new_packet.contract_digest()
    assert new.status.lease_epoch == e["lease"].epoch + 1
    assert new.status.owner == e["lease"].owner
    assert new.status.head_sha == MERGE
    assert new.status.base_sha == MAIN
    assert new.status.phase is TaskPhase.PLANNED
    assert new.status.condition is TaskCondition.STALE
    assert new.status.pr_id is None
    assert new.status.checkpoint is None
    assert new.status.blocking_reason is None
    assert new.lease_timing == LeaseTiming(
        plan.observed_at_us, plan.observed_at_us + 900_000_000
    )
    assert plan.after_registry.entries[0] == before.entries[0]
    assert plan.after_registry.entries[1] == new
    assert plan.after_registry.digest() == plan.after_registry_digest
    assert plan.old_comment_id == api.comment_id
    assert plan.old_comment_body == api.comment["body"]
    assert plan.new_comment_body == render_status_comment(new.status)
    assert plan.decision == "HOLD"
    assert plan.lease_reassignment_authorized is False
    assert plan.cleanup_authorized is False
    assert plan.registry_persisted is False
    assert plan.projection_published is False
    assert plan.fresh_verification_required is True
    assert e["snapshot"].registry == before
    # Existing generic enrollment cannot use the planned projection to bypass HOLD.
    with pytest.raises(ValueError):
        plan_registry_transition(
            before, new, expected_before_digest=before.digest(), observed_at=e["now"]
        )


@pytest.mark.parametrize(
    "problem",
    [
        "wrong-contract",
        "active-lease",
        "old-workflow",
        "old-pr",
        "wrong-merge-order",
        "missing-old-parent",
        "missing-main-parent",
        "extra-parent",
        "wrong-merge-oid",
        "wrong-comment",
        "foreign-comment",
        "duplicate-comment",
        "new-ref-present",
        "main-drift",
        "registry-drift",
        "old-branch-drift",
        "complete",
    ],
)
def test_rollover_rejects_conflicts(problem):
    e, packet, api = inputs()
    old = e["lease"]
    if problem == "wrong-contract":
        packet = replace(packet, objective="different scope")
    elif problem == "active-lease":
        e["now"] = old.expires_at - timedelta(microseconds=1)
    elif problem == "old-workflow":
        e["inventory"]["unfinished_workflow_branches"] = [old.lease_branch]
    elif problem == "old-pr":
        e["inventory"]["open_pr_count"] = 1
        e["inventory"]["pull_requests"] = [
            {
                "number": 7,
                "head_ref": old.lease_branch,
                "head_sha": old.head_sha,
                "base": "main",
                "base_sha": MAIN,
            }
        ]
    elif problem == "wrong-merge-order":
        api.parents[MERGE] = [MAIN, old.head_sha]
    elif problem == "missing-old-parent":
        api.parents[MERGE] = [MAIN]
    elif problem == "missing-main-parent":
        api.parents[MERGE] = [old.head_sha]
    elif problem == "extra-parent":
        api.parents[MERGE].append("9" * 40)
    elif problem == "wrong-merge-oid":
        api.replace[f"git/commits/{MERGE}"] = {
            "sha": "9" * 40,
            "tree": {"sha": "7" * 40},
            "parents": [{"sha": old.head_sha}, {"sha": MAIN}],
        }
    elif problem == "wrong-comment":
        api.comment["body"] += "\nchanged"
    elif problem == "foreign-comment":
        api.comment["user"]["id"] += 1
    elif problem == "duplicate-comment":
        api.comments.append(dict(api.comment, id=api.comment_id + 1))
    elif problem == "new-ref-present":
        e["inventory"]["branches"].append(
            {"name": old.lease_branch.replace("e0001", "e0002"), "sha": MERGE}
        )
    elif problem == "main-drift":
        api.drift["git/ref/heads/main"] = {
            "ref": "refs/heads/main",
            "object": {"type": "commit", "sha": "9" * 40},
        }
    elif problem == "registry-drift":
        api.drift["git/ref/heads/coordination/task-registry"] = {
            "ref": "refs/heads/coordination/task-registry",
            "object": {"type": "commit", "sha": "9" * 40},
        }
    elif problem == "old-branch-drift":
        api.drift[f"git/ref/heads/{old.lease_branch}"] = {
            "ref": f"refs/heads/{old.lease_branch}",
            "object": {"type": "commit", "sha": "9" * 40},
        }
    elif problem == "complete":
        reg = e["snapshot"].registry
        reg = replace(
            reg,
            entries=tuple(
                replace(x, status=replace(x.status, phase=TaskPhase.COMPLETE))
                if x.status.task_id == old.task_id
                else x
                for x in reg.entries
            ),
        )
        e["snapshot"] = replace(
            e["snapshot"], registry=reg, registry_digest=reg.digest()
        )
        for row in e["inventory"]["task_projections"]:
            if row["status"]["task_id"] == old.task_id:
                row["status"]["phase"] = "complete"
        api = RolloverReadApi(e)
    with pytest.raises(ValueError):
        preview(e, packet, api)


class NativeGitRollover:
    """Real local Git objects/refs; only GitHub GET and Issue state are simulated."""

    def __init__(self, tmp_path, *, repository=None, history=False):
        import os
        import subprocess

        from tools.agent_repo.coordination.registry import CoordinatorRegistry

        self.subprocess = subprocess
        self.repo = tmp_path / "objects.git"
        self.env = {
            **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
            "GIT_AUTHOR_NAME": "Synthetic",
            "GIT_AUTHOR_EMAIL": "synthetic@example.invalid",
            "GIT_COMMITTER_NAME": "Synthetic",
            "GIT_COMMITTER_EMAIL": "synthetic@example.invalid",
            "GIT_AUTHOR_DATE": "2026-01-01T00:00:00+00:00",
            "GIT_COMMITTER_DATE": "2026-01-01T00:00:00+00:00",
        }
        subprocess.run(
            ["git", "init", "--bare", "--quiet", str(self.repo)],
            env=self.env,
            check=True,
        )
        self.empty_tree = self.oid("mktree", raw=b"")
        base = self.commit("base")
        old_head = self.commit("old work", base)
        main = self.commit("new main", base)
        merge = self.commit("preserve old work and main", old_head, main)
        e, packet, _ = inputs()
        packet = replace(packet, base_sha=base)
        lease = replace(
            e["lease"],
            base_sha=base,
            head_sha=old_head,
            task_contract_digest=packet.contract_digest(),
        )
        reg = e["snapshot"].registry
        reg = replace(
            reg,
            entries=tuple(
                replace(
                    entry,
                    status=replace(
                        entry.status,
                        base_sha=base,
                        head_sha=old_head,
                        task_contract_digest=lease.task_contract_digest,
                    ),
                )
                if entry.status.task_id == lease.task_id
                else entry
                for entry in reg.entries
            ),
        )
        if repository is not None:
            reg = replace(
                reg,
                repository=repository,
                entries=tuple(
                    replace(entry, repository=repository) for entry in reg.entries
                ),
            )
            e["snapshot"] = replace(e["snapshot"], repository=repository)
            e["inventory"]["repository"] = repository
        root = self.registry_commit(
            CoordinatorRegistry(reg.repository, schema_version=reg.schema_version)
        )
        self.root = root
        historic = next(
            entry for entry in reg.entries if entry.status.task_id != lease.task_id
        )
        parent = root
        for phase in (
            TaskPhase.EXECUTING,
            TaskPhase.REVIEW,
            TaskPhase.VERIFICATION,
            TaskPhase.COMPLETE,
        ):
            step = replace(
                reg,
                entries=(
                    replace(historic, status=replace(historic.status, phase=phase)),
                ),
            )
            parent = self.registry_commit(step, parent)
        before = self.registry_commit(reg, parent)
        snapshot = replace(
            e["snapshot"], ref_oid=before, registry=reg, registry_digest=reg.digest()
        )
        e.update(snapshot=snapshot, lease=lease, expected_main_sha=main)
        inv = e["inventory"]
        inv["main_sha"] = main
        for branch in inv["branches"]:
            if branch["name"] == "main":
                branch["sha"] = main
            elif branch["name"] == lease.lease_branch:
                branch["sha"] = old_head
            elif branch["name"] == snapshot.ref_name.removeprefix("refs/heads/"):
                branch["sha"] = before
        for row in inv["task_projections"]:
            if row["status"]["task_id"] == lease.task_id:
                row["status"] = next(
                    entry.status.canonical_payload()
                    for entry in reg.entries
                    if entry.status.task_id == lease.task_id
                )
        self.git("update-ref", "refs/heads/main", main)
        self.git("update-ref", f"refs/heads/{lease.lease_branch}", old_head)
        self.git("update-ref", snapshot.ref_name, before)
        native = self

        class GitReadApi(RolloverReadApi):
            def _request_json(self, method, suffix, *, query=None):
                import base64

                assert method == "GET"
                if suffix.startswith("git/ref/"):
                    ref = suffix.removeprefix("git/ref/")
                    sha = native.oid("rev-parse", "--verify", "refs/" + ref)
                    return {
                        "ref": "refs/" + ref,
                        "object": {"type": "commit", "sha": sha},
                    }
                if suffix.startswith("git/commits/"):
                    sha = suffix.rsplit("/", 1)[1]
                    parts = (
                        native.git("rev-list", "--parents", "-n", "1", sha)
                        .decode()
                        .split()
                    )
                    assert parts[0] == sha
                    return {
                        "sha": sha,
                        "tree": {"sha": native.oid("rev-parse", sha + "^{tree}")},
                        "parents": [{"sha": p} for p in parts[1:]],
                        "message": native.git("show", "-s", "--format=%B", sha)
                        .decode()
                        .removesuffix("\n"),
                    }
                if suffix.startswith("git/trees/"):
                    sha = suffix.rsplit("/", 1)[1]
                    assert query == {"recursive": "1"}
                    rows = []
                    for row in native.git("ls-tree", "-r", "-t", "-z", sha).split(
                        b"\0"
                    ):
                        if not row:
                            continue
                        fields, name = row.split(b"\t", 1)
                        mode, kind, child = fields.decode().split()
                        entry = dict(
                            path=name.decode(), mode=mode, type=kind, sha=child
                        )
                        if kind == "blob":
                            entry["size"] = int(native.oid("cat-file", "-s", child))
                        rows.append(entry)
                    return {"sha": sha, "truncated": False, "tree": rows}
                if suffix.startswith("git/blobs/"):
                    sha = suffix.rsplit("/", 1)[1]
                    value = native.git("cat-file", "blob", sha)
                    return dict(
                        sha=sha,
                        encoding="base64",
                        size=len(value),
                        content=base64.b64encode(value).decode(),
                    )
                return super()._request_json(method, suffix, query=query)

        self.inputs = e
        self.api = GitReadApi(e)
        self.plan = preview(
            e,
            packet,
            self.api,
            candidate_head_sha=merge,
            expected_registry_root_oid=root if history else None,
        )
        self.before = before
        from tools.github_coordination_lease_history import (
            render_rollover_history_message,
        )

        self.after = self.registry_commit(
            self.plan.after_registry,
            before,
            message=render_rollover_history_message(self.plan),
        )
        self.main = main
        self.old_head = old_head
        self.merge = merge
        self.old_ref = f"refs/heads/{lease.lease_branch}"
        self.new_ref = f"refs/heads/{self.plan.after_projection.status.lease_branch}"
        self.registry_ref = snapshot.ref_name

    def git(self, *args, raw=None):
        return self.subprocess.check_output(
            ["git", "--git-dir=" + str(self.repo), *args],
            input=raw,
            env=self.env,
            stderr=self.subprocess.PIPE,
        )

    def oid(self, *args, raw=None):
        return self.git(*args, raw=raw).decode().strip()

    def commit(self, message, *parents, root=None):
        args = ["commit-tree", root or self.empty_tree]
        for parent in parents:
            args.extend(("-p", parent))
        return self.oid(*args, raw=message.encode() + b"\n")

    def registry_commit(self, registry, *parents, message="registry"):
        raw = registry.canonical_bytes()
        blob = self.oid("hash-object", "-w", "--stdin", raw=raw)
        sub = self.oid("mktree", raw=f"100644 blob {blob}\tregistry.json\n".encode())
        root = self.oid("mktree", raw=f"040000 tree {sub}\tcoordination\n".encode())
        return self.commit(message, *parents, root=root)

    def stage_branch(self):
        self.git("update-ref", self.new_ref, self.merge, "0" * 40)

    def local_cas(self, after=None):
        self.git(
            "update-ref",
            "--stdin",
            raw=(
                f"start\nverify refs/heads/main {self.main}\n"
                f"verify {self.old_ref} {self.old_head}\n"
                f"verify {self.new_ref} {self.merge}\n"
                f"update {self.registry_ref} {after or self.after} {self.before}\n"
                "prepare\ncommit\n"
            ).encode(),
        )

    def inspect(self, candidate=None):
        from tools.github_coordination_expired_rollover import inspect_expired_rollover

        return inspect_expired_rollover(
            self.plan, candidate_oid=candidate or self.after, api=self.api
        )

    def publish_comment(self):
        self.api.comment["body"] = self.plan.new_comment_body
        self.api.comment["updated_at"] = "2026-11-02T12:01:00Z"


def test_native_git_cas_projection_and_read_only_recovery(tmp_path):
    git = NativeGitRollover(tmp_path)
    git.stage_branch()
    before = git.inspect()
    assert before["state"] == "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED"
    git.local_cas()
    partial = git.inspect()
    assert partial["state"] == "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
    git.publish_comment()
    after = git.inspect()
    assert after["state"] == "AFTER_OBSERVED_UNATTRIBUTED"
    for report in (before, partial, after):
        assert report["retry_authorized"] is False
        assert report["cleanup_authorized"] is False
        assert report["lease_reassignment_authorized"] is False
        assert report["task_registry_complete"] is False
    assert git.oid("rev-parse", git.old_ref) == git.old_head
    assert git.oid("rev-parse", git.new_ref) == git.merge
    assert git.oid("rev-parse", git.registry_ref) == git.after
    assert git.oid("rev-parse", git.after + "^") == git.before
    assert git.git("show", git.before + ":coordination/registry.json") == (
        git.plan.before_registry.canonical_bytes()
    )
    assert git.git("show", git.after + ":coordination/registry.json") == (
        git.plan.after_registry.canonical_bytes()
    )


def test_native_git_concurrent_cas_has_one_winner(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    git = NativeGitRollover(tmp_path)
    git.stage_branch()

    def compete(_):
        try:
            git.local_cas()
            return True
        except git.subprocess.CalledProcessError:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(compete, range(2)))
    assert sorted(outcomes) == [False, True]
    assert git.oid("rev-parse", git.registry_ref) == git.after
    assert git.oid("rev-parse", git.old_ref) == git.old_head
    assert git.inspect()["state"] == "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"


@pytest.mark.parametrize(
    "problem",
    [
        "wrong-parent",
        "wrong-payload",
        "old-ref-drift",
        "main-ref-drift",
        "new-ref-drift",
        "comment-author",
        "comment-other",
        "comment-premature",
        "registry-conflict",
        "altered-plan",
    ],
)
def test_native_git_readback_conflicts(tmp_path, problem):
    git = NativeGitRollover(tmp_path)
    git.stage_branch()
    candidate = git.after
    if problem == "wrong-parent":
        candidate = git.registry_commit(git.plan.after_registry, git.before + "^")
    elif problem == "wrong-payload":
        candidate = git.registry_commit(git.plan.before_registry, git.before)
    elif problem == "old-ref-drift":
        git.git("update-ref", git.old_ref, git.merge)
    elif problem == "main-ref-drift":
        git.git("update-ref", "refs/heads/main", git.merge)
    elif problem == "new-ref-drift":
        git.git("update-ref", git.new_ref, git.main)
    elif problem == "comment-author":
        git.api.comment["user"]["id"] += 1
    elif problem == "comment-other":
        git.api.comment["body"] += "\nforeign"
    elif problem == "comment-premature":
        git.publish_comment()
        assert git.inspect()["state"] == "CONFLICTING_PROJECTION_OBSERVED"
        return
    elif problem == "registry-conflict":
        third = git.registry_commit(git.plan.before_registry, git.before)
        git.git("update-ref", git.registry_ref, third)
        assert git.inspect()["state"] == "CONFLICTING_REGISTRY_OID_OBSERVED"
        return
    elif problem == "altered-plan":
        git.plan = replace(git.plan, after_registry=git.plan.before_registry)
    with pytest.raises(ValueError):
        git.inspect(candidate)


def test_native_git_preflight_then_atomic_new_ref_and_registry(tmp_path):
    from tools.github_coordination_expired_rollover import (
        verify_expired_rollover_candidate,
    )

    git = NativeGitRollover(tmp_path)
    report = verify_expired_rollover_candidate(
        git.plan, candidate_oid=git.after, api=git.api
    )
    assert report["candidate_parent_and_bytes_verified"] is True
    assert report["state"] == "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED"
    assert report["new_branch_absence_verified"] is False
    assert report["lease_reassignment_authorized"] is False
    git.git(
        "update-ref",
        "--stdin",
        raw=(
            f"start\nverify refs/heads/main {git.main}\n"
            f"verify {git.old_ref} {git.old_head}\n"
            f"create {git.new_ref} {git.merge}\n"
            f"update {git.registry_ref} {git.after} {git.before}\n"
            "prepare\ncommit\n"
        ).encode(),
    )
    assert git.inspect()["state"] == "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
    with pytest.raises(ValueError):
        verify_expired_rollover_candidate(
            git.plan, candidate_oid=git.after, api=git.api
        )


@pytest.mark.parametrize("problem", ["registry", "main", "old", "existing-new"])
def test_native_git_atomic_ref_update_rejects_conflicts_without_partial_write(
    tmp_path, problem
):
    git = NativeGitRollover(tmp_path)
    if problem == "registry":
        git.git("update-ref", git.registry_ref, git.before + "^")
    elif problem == "main":
        git.git("update-ref", "refs/heads/main", git.merge)
    elif problem == "old":
        git.git("update-ref", git.old_ref, git.merge)
    else:
        git.git("update-ref", git.new_ref, git.main)
    before = git.git("show-ref")
    with pytest.raises(git.subprocess.CalledProcessError):
        git.git(
            "update-ref",
            "--stdin",
            raw=(
                f"start\nverify refs/heads/main {git.main}\n"
                f"verify {git.old_ref} {git.old_head}\n"
                f"create {git.new_ref} {git.merge}\n"
                f"update {git.registry_ref} {git.after} {git.before}\n"
                "prepare\ncommit\n"
            ).encode(),
        )
    assert git.git("show-ref") == before


def test_native_git_readback_reproves_main_first_parent_chain(tmp_path):
    git = NativeGitRollover(tmp_path)
    git.stage_branch()
    git.plan = replace(git.plan, main_first_parent_chain=(git.main, git.old_head))
    with pytest.raises(ValueError, match="ancestry"):
        git.inspect()


@pytest.mark.parametrize(
    "field", ["before_registry", "before_projection", "new_packet"]
)
def test_native_git_readback_rejects_non_native_preview_fields(tmp_path, field):
    git = NativeGitRollover(tmp_path)
    git.stage_branch()
    git.plan = replace(git.plan, **{field: object()})
    with pytest.raises(ValueError):
        git.inspect()


@pytest.mark.parametrize("index", [0, 1, 5])
def test_native_git_readback_rejects_integer_shaped_float_issue_identity(
    tmp_path, index
):
    from tools.github_coordination_expired_rollover import (
        verify_expired_rollover_candidate,
    )

    git = NativeGitRollover(tmp_path)
    identity = list(git.plan.issue_identity)
    identity[index] = float(identity[index])
    changed = replace(git.plan, issue_identity=tuple(identity))
    assert changed == git.plan
    before = git.git("show-ref")
    with pytest.raises(ValueError, match="native"):
        verify_expired_rollover_candidate(changed, candidate_oid=git.after, api=git.api)
    assert git.git("show-ref") == before
    git.stage_branch()
    git.plan = changed
    with pytest.raises(ValueError, match="native"):
        git.inspect()


class _IntAlias(int):
    pass


class _StrAlias(str):
    pass


@pytest.mark.parametrize("index", [0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("kind", ["subclass", "wrong-type"])
def test_native_issue_identity_rejects_non_native_field_types(index, kind):
    from tools.github_coordination_expired_rollover import (
        _require_native_issue_identity,
    )

    identity = (1, 1, "I_test", "https://api.github.com/repos/test/repo", "open", 0)
    _require_native_issue_identity(identity)
    row = list(identity)
    value = identity[index]
    if kind == "subclass":
        row[index] = _IntAlias(value) if type(value) is int else _StrAlias(value)
    else:
        row[index] = bool(value) if type(value) is int else value.encode()
    with pytest.raises(ValueError, match="native"):
        _require_native_issue_identity(tuple(row))
