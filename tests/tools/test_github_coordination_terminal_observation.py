"""Exact post-merge proof over native Git and a production-shaped wire."""

from __future__ import annotations

import hashlib
from copy import deepcopy
from datetime import timedelta

import pytest

from tests.tools.test_github_coordination_cooperative_rollover import env as env
from tests.tools.test_github_coordination_production_rollover_preview import (
    NOW,
    TASK,
    TOKEN,
)
from tools import github_coordination_rollover_transaction as tx
from tools.github_coordination_cooperative_bootstrap import (
    OWNER_ID,
    OWNER_LOGIN,
    REPOSITORY,
)
from tools.github_coordination_terminal_observation import observe_terminal_task
from tools.independent_research_review import _render_receipt


@pytest.fixture
def merged_task(env, monkeypatch):
    wire, directory = env
    wire.new_ci = False
    assert wire.execute(directory)["projection_published"] is True
    return finish_task_merge(wire, directory, monkeypatch)


def finish_task_merge(wire, directory, monkeypatch):
    """Normally merge the actual current fixture epoch and preserve its history."""
    base, head = wire.main, wire.merge
    tree = wire.oid("rev-parse", head + "^{tree}")
    merged = wire.commit(tree, "ordinary task merge", base, head)
    wire.git("update-ref", "refs/heads/main", merged, base)
    wire.main = wire.refs["main"] = merged
    from datetime import UTC, datetime

    number = max([wire.impl_pr, *wire.successor_prs]) + 1
    timing = wire.plan.after_projection.lease_timing
    assert timing is not None
    heartbeat = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(
        microseconds=timing.heartbeat_us
    )
    merged_at = (heartbeat + timedelta(minutes=5)).isoformat().replace("+00:00", "Z")
    pr = dict(
        number=number,
        id=12346,
        node_id="PR_completed_task",
        state="closed",
        merged=True,
        draft=False,
        merge_commit_sha=merged,
        merged_at=merged_at,
        closed_at=merged_at,
        updated_at=merged_at,
        user={"id": OWNER_ID},
        head={"ref": wire.new_branch, "sha": head, "repo": wire.repo},
        base={"ref": "main", "sha": base, "repo": wire.repo},
    )
    review = {
        "id": 9877,
        "user": {"id": OWNER_ID},
        "commit_id": head,
        "state": "COMMENTED",
        "body": _render_receipt(
            {
                "schema": "software_source_review_v2",
                "head_sha": head,
                "publisher_user_id": OWNER_ID,
                "scope": "software-only",
                "disposition": "APPROVED",
                "reviewer_model_id": "fixture-reviewer",
                "review_result": "PASS",
                "blocking_findings": 0,
                "report": "Isolated software-only exact-head fixture review, not actual owner approval or production execution evidence.",
            }
        ),
    }
    wire.successor_prs[number] = pr, [review]
    shards = {f"Lean Core tests ({i}/8)" for i in range(8)}
    full = shards | {"Lean Core", "PPO Runtime", "Market Store PostgreSQL"}
    for rid, source, branch, event, names in (
        (400, head, wire.new_branch, "push", {"Fast Push"}),
        (
            401,
            head,
            wire.new_branch,
            "pull_request",
            full | {"PR Software Verification"},
        ),
        (
            402,
            head,
            wire.new_branch,
            "pull_request_review",
            {"Generic Independent Research Review"},
        ),
        (
            403,
            merged,
            "main",
            "push",
            full | {"Fast Push", "Main Integrated Software Verification"},
        ),
    ):
        wire.impl_runs[rid] = wire.ci_run(rid, source, branch, event), sorted(names)
    original = wire.response

    def response(path, query):
        suffix = path.removeprefix(f"/repos/{REPOSITORY}/")
        if (
            suffix == "pulls"
            and query.get("state") == "all"
            and query.get("head") == f"{OWNER_LOGIN}:{wire.new_branch}"
        ):
            return [deepcopy(pr)] if query["page"] == "1" else []
        if suffix == "actions/runs" and query.get("branch") == wire.new_branch:
            runs = [deepcopy(wire.impl_runs[n][0]) for n in (400, 401, 402)]
            return {
                "total_count": len(runs),
                "workflow_runs": runs if query["page"] == "1" else [],
            }
        for n in (400, 401, 402):
            if suffix == f"actions/runs/{n}/attempts/1":
                return deepcopy(wire.impl_runs[n][0])
            if suffix == f"actions/runs/{n}/artifacts":
                return {"total_count": 0, "artifacts": []}
        return original(path, query)

    monkeypatch.setattr(wire, "response", response)
    monkeypatch.setattr(tx, "_clock", lambda: heartbeat + timedelta(hours=2))
    journal = directory / f"rollover-{wire.registry_oid}.jsonl"
    pins = dict(
        task_id=TASK,
        epoch=wire.plan.after_projection.status.lease_epoch,
        expected_before_oid=wire.registry_oid,
        expected_registry_oid=wire.candidate,
        expected_registry_root_oid=wire.registry_root,
        expected_rollover_journal_sha256=hashlib.sha256(
            journal.read_bytes()
        ).hexdigest(),
        expected_rollover_evidence_sha256=wire.evidence_digest,
        expected_main_sha=merged,
        source_repository=wire.root,
        journal_directory=directory,
        merge_evidence=dict(
            pr_number=number,
            pr_head_sha=head,
            merge_sha=merged,
            fast_run_id=400,
            full_run_id=401,
            review_run_id=402,
            integrated_run_id=403,
        ),
    )
    return wire, pr, pins, journal


def test_postmerge_terminal_observation_uses_verified_historical_lease(merged_task):
    wire, pr, pins, journal = merged_task
    before = wire.git("for-each-ref")
    raw = journal.read_bytes()
    comment = deepcopy(wire.comment)
    observed = observe_terminal_task(TOKEN, **pins)
    assert observed["decision"] == "HOLD"
    assert observed["merge_sha"] == pins["expected_main_sha"]
    assert observed["proposed_status"]["phase"] == "complete"
    assert observed["proposed_status"]["condition"] == "healthy"
    assert observed["proposed_status"]["pr_id"] == str(pr["number"])
    old = wire.plan.after_projection.status.canonical_payload()
    for key in (
        "base_sha",
        "head_sha",
        "task_revision",
        "task_contract_digest",
        "lease_branch",
        "lease_epoch",
        "owner",
    ):
        assert observed["proposed_status"][key] == old[key]
    assert (
        observed["registry_persisted"]
        is observed["worker_execution_authorized"]
        is observed["terminal_dispatch_authorized"]
        is False
    )
    assert (
        wire.git("for-each-ref") == before
        and wire.comment == comment
        and journal.read_bytes() == raw
    )
    assert [x[0] for x in wire.writes] == ["refs", "projection"]


@pytest.mark.parametrize(
    "fault",
    [
        "expired_merge",
        "wrong_branch",
        "missing_review",
        "failed_integrated",
        "journal_digest",
        "foreign_projection",
        "open_pr",
        "wrong_main",
    ],
)
def test_terminal_observation_refuses_material_conflicts(merged_task, fault):
    wire, pr, pins, journal = merged_task
    raw = journal.read_bytes()
    before = wire.git("for-each-ref")
    if fault == "expired_merge":
        pr["merged_at"] = (NOW + timedelta(hours=1)).isoformat().replace("+00:00", "Z")
    elif fault == "wrong_branch":
        pr["head"]["ref"] = wire.branch
    elif fault == "missing_review":
        wire.block_review_pr = pr["number"]
    elif fault == "failed_integrated":
        wire.fail_ci_run = 403
    elif fault == "journal_digest":
        pins["expected_rollover_journal_sha256"] = "f" * 64
    elif fault == "foreign_projection":
        wire.fault = "foreign-projection"
    elif fault == "open_pr":
        wire.fault = "open-pr"
    elif fault == "wrong_main":
        pins["expected_main_sha"] = wire.old
    expected = {
        "expired_merge": "terminal PR branch or historical merge-time fence differs",
        "wrong_branch": "terminal PR branch or historical merge-time fence differs",
        "missing_review": "implementation exact-head review is not approved",
        "failed_integrated": "reviewed implementation exact CI is not successful",
        "journal_digest": "terminal observation requires the exact VERIFIED rollover journal",
        "foreign_projection": "visible Task projection publisher differs from pin",
        "open_pr": "rollover after has open affected PR",
        "wrong_main": "terminal current refs differ",
    }[fault]
    with pytest.raises(ValueError, match=expected):
        observe_terminal_task(TOKEN, **pins)
    assert wire.git("for-each-ref") == before and journal.read_bytes() == raw
    assert [x[0] for x in wire.writes] == ["refs", "projection"]


@pytest.mark.parametrize("kind", ["review", "integrated_jobs", "pr_list"])
def test_terminal_observation_rejects_stable_looking_evidence_drift(
    merged_task, monkeypatch, kind
):
    wire, pr, pins, journal = merged_task
    original = wire.response
    before = wire.git("for-each-ref")
    raw = journal.read_bytes()
    count = 0

    def changed(path, query):
        nonlocal count
        result = original(path, query)
        suffix = path.removeprefix(f"/repos/{REPOSITORY}/")
        if (
            kind == "review"
            and suffix == f"pulls/{pr['number']}/reviews"
            and query.get("page") == "1"
        ):
            count += 1
            if count > 1:
                result = deepcopy(result)
                result[0]["id"] += 10_000
        elif (
            kind == "integrated_jobs"
            and suffix == "actions/runs/403/attempts/1/jobs"
            and query.get("page") == "1"
        ):
            count += 1
            if count > 1:
                result = deepcopy(result)
                result["jobs"][0]["id"] += 10_000
        elif (
            kind == "pr_list"
            and suffix == "pulls"
            and query.get("state") == "all"
            and query.get("head") == f"{OWNER_LOGIN}:{wire.new_branch}"
        ):
            count += 1
            result = deepcopy(result)
            if result:
                result[0]["merged_at"] = (
                    (NOW + timedelta(minutes=6)).isoformat().replace("+00:00", "Z")
                )
        return result

    monkeypatch.setattr(wire, "response", changed)
    expected = (
        "terminal Task PR history differs"
        if kind == "pr_list"
        else "terminal integration or material observation drifted"
    )
    with pytest.raises(ValueError, match=expected):
        observe_terminal_task(TOKEN, **pins)
    assert (
        count >= 2
        and wire.git("for-each-ref") == before
        and journal.read_bytes() == raw
    )
    assert [x[0] for x in wire.writes] == ["refs", "projection"]


def test_terminal_observation_preserves_historical_merge_on_later_main(merged_task):
    wire, _, pins, journal = merged_task
    merged = pins["expected_main_sha"]
    tree = wire.oid("rev-parse", merged + "^{tree}")
    later = wire.commit(tree, "subsequent main commit", merged)
    wire.git("update-ref", "refs/heads/main", later, merged)
    wire.main = wire.refs["main"] = later
    before = wire.git("for-each-ref")
    raw = journal.read_bytes()
    result = observe_terminal_task(TOKEN, **(pins | {"expected_main_sha": later}))
    assert result["main_first_parent_chain"] == [later, merged]
    assert result["merge_sha"] == merged and result["main_sha"] == later
    assert result["terminal_dispatch_authorized"] is False
    assert wire.git("for-each-ref") == before and journal.read_bytes() == raw


def test_terminal_observation_refuses_merge_only_on_side_parent(merged_task):
    wire, _, pins, journal = merged_task
    merged = pins["expected_main_sha"]
    tree = wire.oid("rev-parse", merged + "^{tree}")
    side = wire.commit(
        tree, "non-first-parent merge", wire.plan.new_packet.base_sha, merged
    )
    wire.git("update-ref", "refs/heads/main", side, merged)
    wire.main = wire.refs["main"] = side
    before = wire.git("for-each-ref")
    raw = journal.read_bytes()
    with pytest.raises(
        ValueError, match="lease base is not on current main's first-parent history"
    ):
        observe_terminal_task(TOKEN, **(pins | {"expected_main_sha": side}))
    assert wire.git("for-each-ref") == before and journal.read_bytes() == raw
