"""All-visible registry cross-check remains an explicitly non-authoritative HOLD."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import Any

import pytest

from tests.tools.test_github_lease_reconciliation_integration import (
    BASE,
    HEAD,
    NOW,
    REPOSITORY,
    _actual_inputs,
)
from tools.agent_repo.coordination.leases import LeaseTiming, lease_branch_name
from tools.agent_repo.coordination.model import TaskPhase
from tools.agent_repo.coordination.registry import REGISTRY_V2, CoordinatorRegistry
from tools.github_lease_reconciliation import inspect_expired_lease_evidence

PUBLISHER = 148511409


def _inputs() -> dict[str, Any]:
    snapshot, lease, inventory = _actual_inputs()
    live = replace(
        snapshot.registry.entries[0], lease_timing=LeaseTiming.from_lease(lease)
    )
    historic = replace(
        live,
        issue_number=1066,
        issue_node_id="I_closed",
        status=replace(
            live.status,
            task_id="T1066-01",
            phase=TaskPhase.COMPLETE,
            lease_branch=lease_branch_name("T1066-01", 1, "agent-a"),
        ),
    )
    registry = CoordinatorRegistry(
        REPOSITORY, (live, historic), schema_version=REGISTRY_V2
    )
    snapshot = replace(snapshot, registry=registry, registry_digest=registry.digest())
    rows = [
        {
            "issue_number": entry.issue_number,
            "issue_node_id": entry.issue_node_id,
            "issue_state": "closed"
            if entry.status.phase is TaskPhase.COMPLETE
            else "open",
            "comment_id": 100 + n,
            "publisher_user_id": PUBLISHER,
            "status": entry.status.canonical_payload(),
        }
        for n, entry in enumerate(registry.entries)
    ]
    inventory.update(
        task_scope="all_visible_issue_comments",
        task_projection_count=len(rows),
        task_projections=rows,
        open_issue_count=1,
        closed_issue_count=1,
    )
    return dict(
        snapshot=snapshot,
        lease=lease,
        inventory=inventory,
        expected_main_sha=BASE,
        attempts=[],
        artifacts=[],
        now=NOW,
        expected_projection_publisher_id=PUBLISHER,
    )


def _inspect(e: dict[str, Any]) -> dict[str, Any]:
    return inspect_expired_lease_evidence(**e)


def test_complete_visible_match_still_does_not_grant_authority() -> None:
    result = _inspect(_inputs())
    assert result["decision"] == "HOLD"
    assert result["visible_registry_projections_match"] is True
    assert result["visible_registry_task_count"] == 2
    assert result["visible_closed_task_count"] == 1
    for name in (
        "trusted_roster_complete",
        "authoritative_registry_established",
        "lease_reassignment_authorized",
        "cleanup_authorized",
    ):
        assert result[name] is False


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "unknown",
        "duplicate_task",
        "duplicate_comment",
        "foreign_publisher",
        "bool_publisher",
        "float_publisher",
        "wrong_issue",
        "wrong_node",
        "closed_active",
        "bad_state",
        "wrong_digest",
        "wrong_epoch",
        "float_epoch",
        "wrong_head",
        "missing_status_field",
        "extra_status_field",
        "native_status_key",
        "invalid_roster_count",
        "float_roster_count",
        "missing_count",
        "bad_open_count",
        "bad_closed_count",
        "insufficient_issue_count",
        "non_native_rows",
        "orphan_branch",
        "completed_branch_drift",
    ],
)
def test_inconsistent_visible_roster_fails_closed(problem: str) -> None:
    e = _inputs()
    inv = e["inventory"]
    rows = inv["task_projections"]
    historic, live = rows
    status = live["status"]
    if problem == "missing":
        rows.pop(0)
        inv["task_projection_count"] = len(rows)
    elif problem == "unknown":
        new = deepcopy(live)
        new["comment_id"] = 999
        new["status"]["task_id"] = "T-unregistered"
        rows.append(new)
        inv["task_projection_count"] = len(rows)
    elif problem == "duplicate_task":
        duplicate = deepcopy(live)
        duplicate["comment_id"] = 999
        rows.append(duplicate)
        inv["task_projection_count"] = len(rows)
    elif problem == "duplicate_comment":
        live["comment_id"] = historic["comment_id"]
    elif problem == "foreign_publisher":
        live["publisher_user_id"] = 1
    elif problem == "bool_publisher":
        live["publisher_user_id"] = True
    elif problem == "float_publisher":
        live["publisher_user_id"] = float(PUBLISHER)
    elif problem == "wrong_issue":
        live["issue_number"] = 1066
    elif problem == "wrong_node":
        live["issue_node_id"] = "I_wrong"
    elif problem == "closed_active":
        live["issue_state"] = "closed"
    elif problem == "bad_state":
        live["issue_state"] = "merged"
    elif problem == "wrong_digest":
        status["task_contract_digest"] = "f" * 64
    elif problem == "wrong_epoch":
        status["lease_epoch"] = 2
    elif problem == "float_epoch":
        status["lease_epoch"] = 1.0
    elif problem == "wrong_head":
        status["head_sha"] = "f" * 40
    elif problem == "missing_status_field":
        del status["checkpoint"]
    elif problem == "extra_status_field":
        status["unknown"] = None
    elif problem == "native_status_key":

        class Alias(str):
            pass

        status[Alias("task_revision")] = status.pop("task_revision")
    elif problem == "invalid_roster_count":
        inv["task_projection_count"] = 3
    elif problem == "float_roster_count":
        inv["task_projection_count"] = 2.0
    elif problem == "missing_count":
        del inv["task_projection_count"]
    elif problem == "bad_open_count":
        inv["open_issue_count"] = True
    elif problem == "bad_closed_count":
        inv["closed_issue_count"] = -1
    elif problem == "insufficient_issue_count":
        inv["closed_issue_count"] = 0
    elif problem == "non_native_rows":
        inv["task_projections"] = tuple(rows)
    elif problem == "orphan_branch":
        inv["branches"].append(dict(name="agent/T-orphan/e0001-agent-a", sha=HEAD))
    elif problem == "completed_branch_drift":
        inv["branches"].append(
            dict(name=historic["status"]["lease_branch"], sha="f" * 40)
        )
    else:
        raise AssertionError(problem)
    with pytest.raises(ValueError):
        _inspect(e)


@pytest.mark.parametrize("expected", [None, True, 0, float(PUBLISHER), "148511409"])
def test_all_visible_requires_explicit_native_publisher_pin(expected: object) -> None:
    e = _inputs()
    e["expected_projection_publisher_id"] = expected
    with pytest.raises(ValueError):
        _inspect(e)


def test_legacy_scope_does_not_silently_accept_new_publisher_pin() -> None:
    e = _inputs()
    e["inventory"]["task_scope"] = "open_issue_comments_only"
    with pytest.raises(ValueError):
        _inspect(e)


def test_active_task_branch_other_than_expired_lease_must_exist() -> None:
    e = _inputs()
    snap = e["snapshot"]
    historic, live = snap.registry.entries
    active = replace(
        historic, status=replace(historic.status, phase=TaskPhase.EXECUTING)
    )
    registry = CoordinatorRegistry(
        REPOSITORY, (active, live), schema_version=REGISTRY_V2
    )
    e["snapshot"] = replace(snap, registry=registry, registry_digest=registry.digest())
    row = e["inventory"]["task_projections"][0]
    row["status"] = active.status.canonical_payload()
    row["issue_state"] = "open"
    e["inventory"]["open_issue_count"] = 2
    e["inventory"]["closed_issue_count"] = 0
    with pytest.raises(ValueError, match="branch"):
        _inspect(e)


def test_visible_scope_exact_expiry_boundary() -> None:
    from datetime import timedelta

    e = _inputs()
    e["now"] = e["lease"].expires_at - timedelta(microseconds=1)
    with pytest.raises(ValueError, match="not expired"):
        _inspect(e)
    e["now"] = e["lease"].expires_at
    assert _inspect(e)["decision"] == "HOLD"


def test_visible_scope_rejects_legacy_registry_and_timing_drift() -> None:
    e = _inputs()
    snap = e["snapshot"]
    legacy = CoordinatorRegistry(
        REPOSITORY, tuple(replace(x, lease_timing=None) for x in snap.registry.entries)
    )
    e["snapshot"] = replace(snap, registry=legacy, registry_digest=legacy.digest())
    with pytest.raises(ValueError, match="durable v2"):
        _inspect(e)
    e = _inputs()
    snap = e["snapshot"]
    historic, live = snap.registry.entries
    timing = live.lease_timing
    assert timing is not None
    changed = replace(
        live,
        lease_timing=replace(
            timing,
            heartbeat_us=timing.heartbeat_us - 1,
            expires_us=timing.expires_us - 1,
        ),
    )
    registry = CoordinatorRegistry(
        REPOSITORY, (historic, changed), schema_version=REGISTRY_V2
    )
    e["snapshot"] = replace(snap, registry=registry, registry_digest=registry.digest())
    with pytest.raises(ValueError, match="timing differs"):
        _inspect(e)


def test_actual_all_visible_inventory_producer_roundtrip() -> None:
    from tools.agent_repo.coordination.github_state import render_status_comment
    from tools.branch_hygiene import BranchInfo
    from tools.github_work_inventory import GitHubWorkApi, build_inventory

    e = _inputs()
    snap = e["snapshot"]
    source_inventory = e["inventory"]

    class InventoryGet:
        repository = REPOSITORY

        def repository_default_branch(self) -> str:
            return "main"

        def branches(self) -> tuple[BranchInfo, ...]:
            return tuple(
                BranchInfo(row["name"], row["sha"], False)
                for row in source_inventory["branches"]
            )

        def open_pulls(self) -> list[object]:
            return []

        def all_issues(self) -> list[object]:
            return [
                {
                    "id": 1000 + entry.issue_number,
                    "number": entry.issue_number,
                    "node_id": entry.issue_node_id,
                    "repository_url": f"https://api.github.com/repos/{REPOSITORY}",
                    "state": "closed"
                    if entry.status.phase is TaskPhase.COMPLETE
                    else "open",
                    "comments": 1,
                    "updated_at": "2026-11-02T11:50:00Z",
                }
                for entry in snap.registry.entries
            ]

        def issue_comments(self, issue_number: int) -> list[object]:
            entry = next(
                x for x in snap.registry.entries if x.issue_number == issue_number
            )
            return [
                {
                    "id": 2000 + issue_number,
                    "issue_url": f"https://api.github.com/repos/{REPOSITORY}/issues/{issue_number}",
                    "user": {"id": PUBLISHER},
                    "body": render_status_comment(entry.status),
                    "updated_at": "2026-11-02T11:50:00Z",
                }
            ]

        def unfinished_workflow_branch_names(self) -> frozenset[str]:
            return frozenset(source_inventory["unfinished_workflow_branches"])

    api: GitHubWorkApi = InventoryGet()  # type: ignore[assignment]
    e["inventory"] = build_inventory(
        api, include_workflow_refs=True, include_closed_issues=True
    )
    result = _inspect(e)
    assert result["visible_registry_projections_match"] is True
    assert result["visible_registry_task_count"] == 2
    assert result["decision"] == "HOLD"
    assert result["trusted_roster_complete"] is False
