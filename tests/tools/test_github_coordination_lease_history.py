"""Retained epochs are derived from the pinned Registry commit chain."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from tests.tools.test_github_coordination_expired_rollover import NativeGitRollover
from tools.agent_repo.coordination.leases import LeaseRecord
from tools.github_coordination_lease_history import (
    observe_retained_lease_history,
    render_rollover_history_message,
)
from tools.github_lease_reconciliation import inspect_expired_lease_evidence


def snapshot_at(git, oid, registry):
    return replace(
        git.api.snapshot,
        ref_oid=oid,
        registry=registry,
        registry_digest=registry.digest(),
    )


def observe(git, snapshot, **kwargs):
    return observe_retained_lease_history(
        git.api, snapshot=snapshot, expected_root_oid=kwargs.pop("root", git.root)
    )


def rollover(git):
    git.stage_branch()
    git.local_cas()
    git.publish_comment()


def test_history_before_and_after_rollover_preserves_exact_fence(tmp_path):
    git = NativeGitRollover(tmp_path)
    before = observe(git, snapshot_at(git, git.before, git.plan.before_registry))
    assert before.retained == ()
    rollover(git)
    after = observe(git, snapshot_at(git, git.after, git.plan.after_registry))
    assert after.commit_oids[0] == git.root
    assert after.commit_oids[-1] == git.after
    assert len(after.retained) == 1
    retained = after.retained[0]
    assert retained.projection == git.plan.before_projection
    assert retained.before_oid == git.before
    assert retained.successor_oid == git.after
    assert retained.projection.status.head_sha == git.old_head
    assert after.lease_reassignment_authorized is False
    assert after.task_registry_complete is False
    assert after.cleanup_authorized is False


@pytest.mark.parametrize(
    "problem",
    [
        "root",
        "missing-old",
        "drift-old",
        "bad-witness",
        "missing-witness",
        "foreign-contract",
        "skip-epoch",
        "changed-other-task",
        "dropped-task",
        "unexpected-message-on-ordinary-update",
    ],
)
def test_history_fail_closed(tmp_path, problem):
    git = NativeGitRollover(tmp_path)
    rollover(git)
    snapshot = snapshot_at(git, git.after, git.plan.after_registry)
    if problem == "root":
        with pytest.raises(ValueError):
            observe(git, snapshot, root=git.before)
        return
    if problem == "missing-old":
        git.git("update-ref", "-d", git.old_ref, git.old_head)
    elif problem == "drift-old":
        git.git("update-ref", git.old_ref, git.merge)
    elif problem in (
        "bad-witness",
        "missing-witness",
        "foreign-contract",
        "skip-epoch",
        "changed-other-task",
        "dropped-task",
    ):
        from tools.agent_repo.coordination.leases import lease_branch_name

        message = render_rollover_history_message(git.plan)
        reg = git.plan.after_registry
        if problem == "bad-witness":
            message += " "
        elif problem == "missing-witness":
            message = "normal registry update"
        elif problem == "foreign-contract":
            message = message.replace("Preserve the Task", "Changed Task contract")
        elif problem == "skip-epoch":
            current = git.plan.after_projection
            status = replace(
                current.status,
                lease_epoch=3,
                lease_branch=lease_branch_name(
                    current.status.task_id, 3, current.status.owner
                ),
            )
            reg = replace(
                reg,
                entries=tuple(
                    replace(current, status=status) if entry == current else entry
                    for entry in reg.entries
                ),
            )
        elif problem == "changed-other-task":
            reg = replace(
                reg,
                entries=tuple(
                    replace(entry, status=replace(entry.status, checkpoint="different"))
                    if entry != git.plan.after_projection
                    else entry
                    for entry in reg.entries
                ),
            )
        elif problem == "dropped-task":
            reg = replace(reg, entries=(git.plan.after_projection,))
        oid = git.registry_commit(reg, git.before, message=message)
        git.git("update-ref", git.registry_ref, oid)
        snapshot = snapshot_at(git, oid, reg)
    elif problem == "unexpected-message-on-ordinary-update":
        current = git.plan.after_projection
        reg = replace(
            git.plan.after_registry,
            entries=tuple(
                replace(current, status=replace(current.status, checkpoint="updated"))
                if entry == current
                else entry
                for entry in git.plan.after_registry.entries
            ),
        )
        oid = git.registry_commit(
            reg, git.after, message=render_rollover_history_message(git.plan)
        )
        git.git("update-ref", git.registry_ref, oid)
        snapshot = snapshot_at(git, oid, reg)
    with pytest.raises((ValueError, git.subprocess.CalledProcessError)):
        observe(git, snapshot)


def next_inputs(git):
    rollover(git)
    p = git.plan
    current = p.after_projection
    status = current.status
    timing = current.lease_timing
    assert timing is not None
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    now = epoch + timedelta(microseconds=timing.expires_us)
    lease = LeaseRecord(
        task_id=status.task_id,
        task_revision=status.task_revision,
        task_contract_digest=status.task_contract_digest,
        base_sha=status.base_sha,
        owner=status.owner,
        epoch=status.lease_epoch,
        lease_branch=status.lease_branch,
        head_sha=status.head_sha,
        last_heartbeat_at=epoch + timedelta(microseconds=timing.heartbeat_us),
        expires_at=now,
        ttl_seconds=(timing.expires_us - timing.heartbeat_us) / 1_000_000,
    )
    main = git.commit("newer main", git.main)
    git.git("update-ref", "refs/heads/main", main)
    inventory = {
        "schema": "github_work_inventory_v1",
        "repository": p.repository,
        "main_sha": main,
        "unfinished_workflow_branch_names_checked": True,
        "task_scope": "all_visible_issue_comments",
        "task_projection_trusted": False,
        "task_registry_complete": False,
        "workflow_activity_checked": False,
        "cleanup_authorized": False,
        "branches": [
            {"name": "main", "sha": main},
            {"name": p.registry_ref.removeprefix("refs/heads/"), "sha": git.after},
            {"name": p.before_projection.status.lease_branch, "sha": git.old_head},
            {"name": status.lease_branch, "sha": git.merge},
        ],
        "task_projections": [
            {
                "issue_number": entry.issue_number,
                "issue_node_id": entry.issue_node_id,
                "issue_state": "open" if entry == current else "closed",
                "comment_id": p.old_comment_id if entry == current else 100,
                "publisher_user_id": p.publisher_id,
                "status": entry.status.canonical_payload(),
            }
            for entry in p.after_registry.entries
        ],
        "open_issue_count": 1,
        "closed_issue_count": 1,
        "task_projection_count": len(p.after_registry.entries),
        "unfinished_workflow_branches": [],
        "pull_requests": [],
        "open_pr_count": 0,
    }
    return dict(
        snapshot=snapshot_at(git, git.after, p.after_registry),
        lease=lease,
        inventory=inventory,
        expected_main_sha=main,
        attempts=[],
        artifacts=[],
        now=now,
        expected_projection_publisher_id=p.publisher_id,
        main_drift_api=git.api,
    )


def test_retained_branch_requires_derived_history_and_matches_inventory(tmp_path):
    git = NativeGitRollover(tmp_path)
    e = next_inputs(git)
    with pytest.raises(ValueError, match="unregistered"):
        inspect_expired_lease_evidence(**e)
    report = inspect_expired_lease_evidence(
        **e, registry_history_api=git.api, expected_registry_root_oid=git.root
    )
    assert report["decision"] == "HOLD"
    assert report["retained_lease_branch_count"] == 1
    assert report["lease_reassignment_authorized"] is False
    e["inventory"]["branches"].append(
        {"name": "agent/unknown/e0001-agent-a", "sha": git.main}
    )
    with pytest.raises(ValueError, match="unregistered"):
        inspect_expired_lease_evidence(
            **e, registry_history_api=git.api, expected_registry_root_oid=git.root
        )


@pytest.mark.parametrize("problem", ["omit", "wrong-tip", "active-workflow", "open-pr"])
def test_retained_branch_must_remain_unchanged_and_quiescent(tmp_path, problem):
    git = NativeGitRollover(tmp_path)
    e = next_inputs(git)
    name = git.old_ref.removeprefix("refs/heads/")
    inv = e["inventory"]
    if problem == "omit":
        inv["branches"] = [b for b in inv["branches"] if b["name"] != name]
    elif problem == "wrong-tip":
        next(b for b in inv["branches"] if b["name"] == name)["sha"] = git.merge
    elif problem == "active-workflow":
        inv["unfinished_workflow_branches"] = [name]
    elif problem == "open-pr":
        inv["pull_requests"] = [
            dict(
                number=1,
                head_ref=name,
                head_sha=git.old_head,
                base="main",
                base_sha=e["expected_main_sha"],
            )
        ]
        inv["open_pr_count"] = 1
    with pytest.raises(ValueError):
        inspect_expired_lease_evidence(
            **e, registry_history_api=git.api, expected_registry_root_oid=git.root
        )


def test_two_rollovers_reconstruct_all_prior_epochs(tmp_path):
    from tools.github_coordination_expired_rollover import preview_expired_rollover

    git = NativeGitRollover(tmp_path)
    e = next_inputs(git)
    head = git.commit("third epoch", git.merge, e["expected_main_sha"])
    plan = preview_expired_rollover(
        **{k: v for k, v in e.items() if k != "main_drift_api"},
        previous_packet=git.plan.new_packet,
        candidate_head_sha=head,
        api=git.api,
        expected_registry_root_oid=git.root,
    )
    new_ref = "refs/heads/" + plan.after_projection.status.lease_branch
    after = git.registry_commit(
        plan.after_registry, git.after, message=render_rollover_history_message(plan)
    )
    git.git("update-ref", new_ref, head, "0" * 40)
    git.git("update-ref", git.registry_ref, after, git.after)
    history = observe(git, snapshot_at(git, after, plan.after_registry))
    assert [x.projection.status.lease_epoch for x in history.retained] == [1, 2]
    assert [x.projection.status.head_sha for x in history.retained] == [
        git.old_head,
        git.merge,
    ]
