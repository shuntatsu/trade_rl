"""Read-only cross-evidence preflight for an expired Coordinator write lease.

This compares *supplied* point-in-time observations only. Their transport and
completeness are not authenticated here, and even perfect consistency NEVER
permits a lease epoch change, Task mutation or branch deletion. In particular,
never construct a LeaseReconciliation/REASSIGN grant from this output.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from tools.agent_repo.coordination.enrollment import EnrollmentProjection
from tools.agent_repo.coordination.leases import LeaseRecord, LeaseTiming, _utc_us
from tools.agent_repo.coordination.model import TaskPhase
from tools.agent_repo.coordination.registry import REGISTRY_V2, CoordinatorRegistry
from tools.github_coordination_enrollment_audit import (
    _commit_ref,
    _read_state,
    _ReadState,
)
from tools.github_coordination_registry_reader import (
    GitHubRegistryObjectReader,
    GitObjectReadApi,
)
from tools.github_coordination_registry_snapshot import (
    RegistryRefSnapshot,
    _valid_node_id,
    validate_coordination_ref,
)
from tools.github_workflow_artifacts import validate_artifact_metadata
from tools.github_workflow_attempts import (
    validate_attempt_job_states,
    validate_workflow_state,
)
from tools.github_workflow_ref_guard import _validated_branch_names

_SHA = re.compile(r"^[0-9a-f]{40}$")
_MAX_MAIN_ADVANCE_COMMITS = 256


def _object(value: object, label: str) -> dict[str, Any]:
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ValueError(f"{label} must be a native mapping with native string keys")
    return value


def _rows(value: object, label: str) -> Sequence[object]:
    if type(value) is not list and type(value) is not tuple:
        raise ValueError(f"{label} must be a native ordered sequence (list or tuple)")
    return value


def _sha(value: object, label: str) -> str:
    if type(value) is not str or not _SHA.fullmatch(value) or value == "0" * 40:
        raise ValueError(f"{label} must be an exact Git SHA")
    return value


def _id(value: object, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive native integer")
    return value


def _same_text(value: object, expected: object) -> bool:
    return type(value) is str and type(expected) is str and value == expected


def _false(value: Mapping[str, Any], *keys: str) -> None:
    for key in keys:
        if value.get(key) is not False:
            raise ValueError(f"{key} must remain false")


def _unique_strings(value: object, label: str) -> list[str]:
    names: list[str] = []
    for name in _rows(value, label):
        if type(name) is not str or not name.strip():
            raise ValueError(f"{label} is malformed, duplicated or unordered")
        names.append(name)
    if len(set(names)) != len(names) or names != sorted(names):
        raise ValueError(f"{label} is malformed, duplicated or unordered")
    return names


def _nonnegative_count(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative native integer")
    return value


def _inspect_visible_registry(
    registry: CoordinatorRegistry,
    inventory: Mapping[str, Any],
    branch_tips: Mapping[str, str],
    *,
    publisher_id: int,
    retained_branches: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Match the supplied visible projections, not a trusted complete roster.

    Do not infer that missing comments/refs are harmless. A completed Task
    may have a retired branch, but any surviving branch must match its last
    registered tip. Old or otherwise unregistered agent refs require separate
    reconciliation; this check cannot classify them as safe to reuse/delete.
    """
    projections = inventory.get("task_projections")
    if type(projections) is not list:
        raise ValueError("all-visible Task projections must be a native list")
    if _nonnegative_count(
        inventory.get("task_projection_count"), "Task projection count"
    ) != len(projections):
        raise ValueError("Task projection count differs from visible roster")

    open_count = _nonnegative_count(
        inventory.get("open_issue_count"), "open Issue count"
    )
    closed_count = _nonnegative_count(
        inventory.get("closed_issue_count"), "closed Issue count"
    )
    entries = {entry.status.task_id: entry for entry in registry.entries}
    task_ids: set[str] = set()
    comment_ids: set[int] = set()
    issues: dict[int, tuple[str, str]] = {}
    nodes: dict[str, int] = {}
    lease_branches: set[str] = set()
    closed_tasks = 0
    fields = {
        "issue_number",
        "issue_node_id",
        "issue_state",
        "comment_id",
        "publisher_user_id",
        "status",
    }
    for raw in projections:
        row = _object(raw, "visible Task projection")
        if set(row) != fields:
            raise ValueError("visible Task projection fields differ")
        comment = _id(row["comment_id"], "projection comment id")
        if comment in comment_ids:
            raise ValueError("duplicate visible Task projection comment")
        comment_ids.add(comment)
        if _id(row["publisher_user_id"], "projection publisher id") != publisher_id:
            raise ValueError("visible Task projection publisher differs from pin")

        status = _object(row["status"], "visible Task status")
        task_id = status.get("task_id")
        if type(task_id) is not str or task_id not in entries or task_id in task_ids:
            raise ValueError("unknown or duplicate visible Task projection")
        task_ids.add(task_id)
        entry = entries[task_id]
        canonical = entry.status.canonical_payload()
        # Native scalar identity is checked before comparing values (True,
        # 1 and 1.0 are not interchangeable wire identities).
        if set(status) != set(canonical) or any(
            type(status[key]) is not type(value) or status[key] != value
            for key, value in canonical.items()
        ):
            raise ValueError("visible Task status differs from registry")
        issue = _id(row["issue_number"], "projection Issue number")
        node = row["issue_node_id"]
        state = row["issue_state"]
        if (
            issue != entry.issue_number
            or not _valid_node_id(node)
            or node != entry.issue_node_id
            or type(state) is not str
            or state not in ("open", "closed")
        ):
            raise ValueError("visible Task Issue identity/state differs from registry")
        if (
            issues.setdefault(issue, (node, state)) != (node, state)
            or nodes.setdefault(node, issue) != issue
        ):
            raise ValueError(
                "visible Issue identity/state is inconsistent across Tasks"
            )
        if state == "closed":
            if entry.status.phase is not TaskPhase.COMPLETE:
                raise ValueError("closed Issue has an incomplete registered Task")
            closed_tasks += 1
        branch = entry.status.lease_branch
        assert branch is not None  # EnrollmentProjection requires a fenced lease.
        lease_branches.add(branch)
        tip = branch_tips.get(branch)
        if tip is None:
            if entry.status.phase is not TaskPhase.COMPLETE:
                raise ValueError("active registry Task branch is absent")
        elif tip != entry.status.head_sha:
            raise ValueError("registry Task branch tip differs from inventory")

    if task_ids != set(entries):
        raise ValueError("registered Task has no visible matching projection")
    if (
        sum(state == "open" for _, state in issues.values()) > open_count
        or sum(state == "closed" for _, state in issues.values()) > closed_count
    ):
        raise ValueError(
            "visible Task Issue count exceeds supplied Issue roster counts"
        )
    if retained_branches is not None:
        for name, head in retained_branches.items():
            if name in lease_branches or branch_tips.get(name) != head:
                raise ValueError(
                    "retained lease branch absent, overlaps active fence, or changed"
                )
            lease_branches.add(name)
    if any(
        name.startswith("agent/") and name not in lease_branches for name in branch_tips
    ):
        raise ValueError("unregistered agent branch requires reconciliation")
    return {
        "visible_registry_projections_match": True,
        "visible_registry_task_count": len(task_ids),
        "visible_closed_task_count": closed_tasks,
    }


def _main_first_parent_chain(
    api: GitObjectReadApi, *, base: str, current: str
) -> list[str]:
    base = _sha(base, "lease base SHA")
    current = _sha(current, "current main SHA")
    chain: list[str] = []
    seen: set[str] = set()
    for _ in range(_MAX_MAIN_ADVANCE_COMMITS + 1):
        if current in seen:
            raise ValueError("main advance ancestry contains a cycle")
        seen.add(current)
        row = _object(
            api._request_json("GET", f"git/commits/{current}"),
            "main ancestry commit",
        )
        if _sha(row.get("sha"), "main ancestry commit SHA") != current:
            raise ValueError("main ancestry commit identity differs")
        _sha(
            _object(row.get("tree"), "main ancestry tree").get("sha"),
            "main ancestry tree SHA",
        )
        parents = row.get("parents")
        if type(parents) is not list or len(parents) > 64:
            raise ValueError("main ancestry parents must be a bounded native list")
        parent_oids = [
            _sha(
                _object(parent, "main ancestry parent").get("sha"),
                "main ancestry parent SHA",
            )
            for parent in parents
        ]
        if len(set(parent_oids)) != len(parent_oids) or seen.intersection(parent_oids):
            raise ValueError("main ancestry parents are duplicate or cyclic")
        chain.append(current)
        if current == base:
            break
        if not parent_oids:
            raise ValueError("lease base is not on current main's first-parent history")
        current = parent_oids[0]
    else:
        raise ValueError("main first-parent ancestry not proven within bound")
    return chain


def _observe_advanced_main(
    api: GitObjectReadApi,
    *,
    snapshot: RegistryRefSnapshot,
    lease: LeaseRecord,
    entry: EnrollmentProjection,
    expected_main_sha: str,
) -> dict[str, Any]:
    """Check a bounded first-parent advance, preserving the expired lease fence.

    The supplied transport is still not authentication or a multi-resource
    atomic snapshot. Read both source endpoints and the pinned registry bytes;
    do not interpret ancestry alone as reconciliation or authority.
    """
    base = _sha(lease.base_sha, "lease base SHA")
    current = _sha(expected_main_sha, "current main SHA")
    if base == current:
        raise ValueError("main advance requires a different current main")
    if entry.status.phase is TaskPhase.COMPLETE:
        raise ValueError("completed Task cannot use main advance recovery")

    def source() -> _ReadState:
        state = _read_state(
            api,
            repository=snapshot.repository,
            issue_number=entry.issue_number,
            lease_branch=lease.lease_branch,
        )
        if (
            state.repository[1] != snapshot.repository_node_id
            or state.issue[2] != entry.issue_node_id
            or state.main_sha != expected_main_sha
            or state.branch_sha != lease.head_sha
            or _commit_ref(api, snapshot.ref_name) != snapshot.ref_oid
        ):
            raise ValueError("main advance source differs from pinned observations")
        return state

    first = source()
    chain = _main_first_parent_chain(api, base=base, current=current)
    # Do not follow a concurrently replaced ref to unrelated Git objects.
    if _commit_ref(api, snapshot.ref_name) != snapshot.ref_oid:
        raise ValueError("main advance registry ref changed")
    reread = GitHubRegistryObjectReader(
        api,
        expected_repository=snapshot.repository,
        registry_path="coordination/registry.json",
    ).read_registry_bytes(snapshot.repository, snapshot.ref_oid)
    if reread != snapshot.registry.canonical_bytes():
        raise ValueError("main advance registry snapshot changed")
    if source() != first:
        raise ValueError("main advance source changed during observation")
    return {
        "main_advance_observed": True,
        "contract_base_sha": base,
        "current_main_sha": expected_main_sha,
        "main_first_parent_chain": chain,
        "fresh_integration_evidence_required": True,
    }


def inspect_expired_lease_evidence(
    snapshot: RegistryRefSnapshot,
    lease: LeaseRecord,
    inventory: Mapping[str, Any],
    *,
    expected_main_sha: str,
    attempts: Sequence[Mapping[str, Any]],
    artifacts: Sequence[Mapping[str, Any]],
    now: datetime,
    expected_projection_publisher_id: int | None = None,
    main_drift_api: GitObjectReadApi | None = None,
    registry_history_api: GitObjectReadApi | None = None,
    expected_registry_root_oid: str | None = None,
) -> dict[str, Any]:
    """Compare bounded supplied inputs, reject inconsistencies, always HOLD.

    A matching supplied roster does NOT prove that all Tasks, closed Issues,
    PRs, workflow runs/attempts or deleted/expired artifacts were enumerated.
    Caller must independently authenticate evidence and detect changes between
    source reads; no combined atomic snapshot is possible here. All-visible
    inventory additionally requires an explicit expected publisher numeric ID
    and the native durable registry; that pin is a comparison, not authentication.
    An explicit main_drift_api allows only a bounded, stable GET observation of
    first-parent main progression in this all-visible scope. The default remains
    unchanged; an observed advance does not authorize rebinding or reassignment.
    """
    observed = _object(inventory, "work inventory")
    scope = observed.get("task_scope")
    visible = _same_text(scope, "all_visible_issue_comments")
    if main_drift_api is not None and not visible:
        raise ValueError("main advance requires all-visible inventory scope")
    if (registry_history_api is None) != (expected_registry_root_oid is None) or (
        registry_history_api is not None and not visible
    ):
        raise ValueError(
            "retained history requires all-visible scope, API and root OID"
        )
    publisher_id = None
    durable_timing = None
    if visible:
        publisher_id = _id(
            expected_projection_publisher_id, "expected projection publisher id"
        )
        if type(snapshot) is not RegistryRefSnapshot or type(lease) is not LeaseRecord:
            raise ValueError(
                "all-visible scope requires native registry snapshot and lease"
            )
        if (
            type(snapshot.registry) is not CoordinatorRegistry
            or snapshot.registry.schema_version != REGISTRY_V2
        ):
            raise ValueError("all-visible scope requires a durable v2 registry")
        # Compare exact UTC microseconds; pre-heartbeat observations also refuse.
        durable_timing = LeaseTiming.from_lease(lease)
        if _utc_us(now) < durable_timing.expires_us:
            raise ValueError("write lease is not expired")
    elif expected_projection_publisher_id is not None:
        raise ValueError("publisher pin requires all-visible inventory scope")
    _sha(expected_main_sha, "expected_main_sha")
    if not visible:
        if (
            not isinstance(now, datetime)
            or now.tzinfo is None
            or now.utcoffset() is None
        ):
            raise ValueError("now must be timezone-aware")
        if now.astimezone(UTC) < lease.expires_at.astimezone(UTC):
            raise ValueError("write lease is not expired")
    if lease.head_sha is None:
        raise ValueError("lease has no exact branch tip")
    _sha(lease.head_sha, "lease head_sha")

    if (
        snapshot.ref_readback_verified is not True
        or snapshot.authoritative_registry_established is not False
        or snapshot.task_registry_complete is not False
        or snapshot.cleanup_authorized is not False
        or snapshot.registry.repository != snapshot.repository
        or snapshot.registry.digest() != snapshot.registry_digest
        or not _valid_node_id(snapshot.repository_node_id)
    ):
        raise ValueError("registry snapshot is malformed or claims authority")
    _sha(snapshot.ref_oid, "registry ref_oid")
    validate_coordination_ref(snapshot.ref_name)
    matches = [
        entry
        for entry in snapshot.registry.entries
        if entry.status.task_id == lease.task_id
    ]
    if len(matches) != 1:
        raise ValueError("Task is missing or ambiguous in registry")
    entry = matches[0]
    status = entry.status
    if (
        entry.repository != snapshot.repository
        or status.task_revision != lease.task_revision
        or status.task_contract_digest != lease.task_contract_digest
        or status.base_sha != lease.base_sha
        or status.owner != lease.owner
        or status.lease_epoch != lease.epoch
        or status.lease_branch != lease.lease_branch
        or status.head_sha != lease.head_sha
    ):
        raise ValueError("registry Task and expired lease identities conflict")
    if (
        type(snapshot.registry) is CoordinatorRegistry
        and snapshot.registry.schema_version == REGISTRY_V2
        and entry.lease_timing != (durable_timing or LeaseTiming.from_lease(lease))
    ):
        raise ValueError("registry durable lease timing differs from supplied lease")
    if main_drift_api is None:
        if lease.base_sha != expected_main_sha:
            raise ValueError("current main differs from lease base")
    elif _sha(lease.base_sha, "lease base SHA") == expected_main_sha:
        raise ValueError("main advance requires a different current main")

    if (
        not _same_text(observed.get("schema"), "github_work_inventory_v1")
        or not _same_text(observed.get("repository"), snapshot.repository)
        or _sha(observed.get("main_sha"), "inventory main_sha") != expected_main_sha
        or observed.get("unfinished_workflow_branch_names_checked") is not True
        or not (visible or _same_text(scope, "open_issue_comments_only"))
    ):
        raise ValueError("work inventory scope, main, or repository differs")
    _false(
        observed,
        "task_projection_trusted",
        "task_registry_complete",
        "workflow_activity_checked",
        "cleanup_authorized",
    )

    branches = _rows(observed.get("branches"), "branch roster")
    seen: dict[str, str] = {}
    for raw in branches:
        branch = _object(raw, "branch")
        name = branch.get("name")
        if type(name) is not str or not name.strip() or name in seen:
            raise ValueError("branch roster is malformed or duplicated")
        seen[name] = _sha(branch.get("sha"), "branch tip")
    _validated_branch_names(
        frozenset(seen), invalid_message="branch roster is malformed or conflicting"
    )
    if seen.get("main") != expected_main_sha:
        raise ValueError("main branch tip is missing or changed")
    if seen.get(lease.lease_branch) != lease.head_sha:
        raise ValueError("lease branch is missing or tip changed")
    registry_branch = snapshot.ref_name.removeprefix("refs/heads/")
    if seen.get(registry_branch) != snapshot.ref_oid:
        raise ValueError("registry ref is missing or tip differs from inventory")
    visible_evidence: dict[str, Any] = {}
    retained_branches: dict[str, str] = {}
    if registry_history_api is not None:
        from tools.github_coordination_lease_history import (
            observe_retained_lease_history,
        )

        assert expected_registry_root_oid is not None
        history = observe_retained_lease_history(
            registry_history_api,
            snapshot=snapshot,
            expected_root_oid=expected_registry_root_oid,
        )
        for epoch in history.retained:
            retained_branch = epoch.projection.status.lease_branch
            assert retained_branch is not None
            retained_branches[retained_branch] = _sha(
                epoch.projection.status.head_sha, "retained head"
            )
        visible_evidence.update(
            retained_lease_branch_count=len(retained_branches),
            registry_history_root_oid=history.root_oid,
            registry_history_commit_count=len(history.commit_oids),
        )
    if publisher_id is not None:
        visible_evidence.update(
            _inspect_visible_registry(
                snapshot.registry,
                observed,
                seen,
                publisher_id=publisher_id,
                retained_branches=retained_branches,
            )
        )
    active = _unique_strings(
        observed.get("unfinished_workflow_branches"), "unfinished workflow branches"
    )
    if set(active).intersection(retained_branches):
        raise ValueError("retained lease branch still has unfinished workflow activity")
    if not set(active).issubset(seen):
        raise ValueError("unfinished workflow refs contain unknown branches")

    open_prs: list[int] = []
    pr_numbers: set[int] = set()
    for raw in _rows(observed.get("pull_requests"), "open PR roster"):
        pr = _object(raw, "open PR")
        number = _id(pr.get("number"), "PR number")
        if number in pr_numbers:
            raise ValueError("open PR roster contains duplicate numbers")
        pr_numbers.add(number)
        # The inventory producer always distinguishes an explicit nonlocal
        # head from a missing field. Its base SHA is historical evidence,
        # not the current base tip, so validate its identity without requiring
        # equality to the current branch SHA.
        if "head_ref" not in pr:
            raise ValueError("open PR head ref is missing")
        head_ref = pr["head_ref"]
        head_sha = _sha(pr.get("head_sha"), "PR head_sha")
        if head_ref is not None:
            if type(head_ref) is not str or not head_ref.strip():
                raise ValueError("open PR head ref is malformed")
            if seen.get(head_ref) != head_sha:
                raise ValueError("open PR head is missing or its tip changed")
        base_ref = pr.get("base")
        if type(base_ref) is not str or base_ref not in seen:
            raise ValueError("open PR base ref is missing or malformed")
        _sha(pr.get("base_sha"), "PR base_sha")
        if head_ref in retained_branches or base_ref in retained_branches:
            raise ValueError("retained lease branch still has open PR activity")
        if head_ref == lease.lease_branch or base_ref == lease.lease_branch:
            open_prs.append(number)
    open_pr_count = observed.get("open_pr_count")
    if (
        type(open_pr_count) is not int
        or open_pr_count < 0
        or open_pr_count != len(pr_numbers)
    ):
        raise ValueError("open_pr_count differs from current open PR roster")

    pairs: dict[int, Mapping[str, Any]] = {}
    observed_job_ids: set[int] = set()
    for raw in _rows(attempts, "attempt observations"):
        item = _object(raw, "attempt observation")
        run = _id(item.get("run_id"), "workflow run id")
        if run in pairs:
            raise ValueError("duplicate workflow attempt run id")
        if (
            not _same_text(item.get("schema"), "github_workflow_attempt_observation_v1")
            or not _same_text(item.get("scope"), "single_run_attempt")
            or not _same_text(item.get("job_source"), "attempt_scoped_only")
            or not _same_text(item.get("head_branch"), lease.lease_branch)
            or _sha(item.get("head_sha"), "attempt head_sha") != lease.head_sha
        ):
            raise ValueError("attempt observation differs from lease")
        _id(item.get("run_attempt"), "run attempt")
        run_status, run_conclusion = validate_workflow_state(item, name="attempt")
        _false(
            item,
            "workflow_activity_checked",
            "task_registry_complete",
            "cleanup_authorized",
        )
        jobs = _rows(item.get("jobs"), "run attempt jobs")
        if (
            type(item.get("job_count")) is not int
            or item["job_count"] < 1
            or len(jobs) != item["job_count"]
        ):
            raise ValueError("run attempt jobs are absent or incomplete")
        job_records = [_object(job, "job") for job in jobs]
        job_ids = [_id(job.get("id"), "job id") for job in job_records]
        if len(job_ids) != len(set(job_ids)):
            raise ValueError("run attempt job ids are duplicated")
        if observed_job_ids.intersection(job_ids):
            raise ValueError("duplicate workflow job id across runs")
        observed_job_ids.update(job_ids)
        validate_attempt_job_states(run_status, run_conclusion, job_records)
        pairs[run] = item
    if (
        any(item["status"] != "completed" for item in pairs.values())
        and lease.lease_branch not in active
    ):
        raise ValueError("unfinished workflow branch missing from inventory")

    artifact_runs: dict[int, Mapping[str, Any]] = {}
    artifact_ids: set[int] = set()
    artifact_node_ids: set[str] = set()
    artifact_repository_id: int | None = None
    for raw in _rows(artifacts, "artifact observations"):
        item = _object(raw, "artifact observation")
        run = _id(item.get("run_id"), "artifact run id")
        if run in artifact_runs:
            raise ValueError("duplicate artifact run observation")
        attempt = pairs.get(run)
        if attempt is None:
            raise ValueError("artifact run has no matched attempt observation")
        validate_workflow_state(item, name="artifact")
        observed_attempt = _id(item.get("run_attempt_observed"), "artifact run attempt")
        if (
            not _same_text(
                item.get("schema"), "github_workflow_artifact_observation_v1"
            )
            or not _same_text(
                item.get("scope"), "single_run_all_attempts_current_artifacts"
            )
            or not _same_text(item.get("repository"), snapshot.repository)
            or not _same_text(item.get("head_branch"), attempt["head_branch"])
            or _sha(item.get("head_sha"), "artifact head_sha") != attempt["head_sha"]
            or observed_attempt != attempt["run_attempt"]
            or item.get("status") != attempt.get("status")
            or item.get("conclusion") != attempt.get("conclusion")
            or item.get("artifact_metadata_double_read") is not True
        ):
            raise ValueError("artifact observation differs from run attempt")
        repo_id = _id(item.get("repository_id"), "artifact repository id")
        if artifact_repository_id is None:
            artifact_repository_id = repo_id
        elif repo_id != artifact_repository_id:
            raise ValueError("artifact reports disagree on repository id")
        _false(
            item,
            "artifact_attempt_binding_verified",
            "artifact_bytes_verified",
            "artifact_history_complete",
            "workflow_activity_checked",
            "task_registry_complete",
            "lease_reassignment_authorized",
            "cleanup_authorized",
        )
        entries = _rows(item.get("artifacts"), "run artifacts")
        if (
            type(item.get("artifact_count")) is not int
            or len(entries) != item["artifact_count"]
        ):
            raise ValueError("artifact count differs from supplied roster")
        for art in entries:
            metadata = validate_artifact_metadata(art)
            aid = metadata["id"]
            node_id = metadata["node_id"]
            if aid in artifact_ids:
                raise ValueError("duplicate artifact id across runs")
            if node_id in artifact_node_ids:
                raise ValueError("duplicate artifact node_id across runs")
            artifact_ids.add(aid)
            artifact_node_ids.add(node_id)
        artifact_runs[run] = item
    if set(artifact_runs) != set(pairs):
        raise ValueError("attempt run has no matched artifact observation")

    main_advance: dict[str, Any] = {}
    if main_drift_api is not None:
        main_advance = _observe_advanced_main(
            main_drift_api,
            snapshot=snapshot,
            lease=lease,
            entry=entry,
            expected_main_sha=expected_main_sha,
        )

    # Deliberately NEVER instantiate LeaseReconciliation or return a grant.
    return {
        "schema": (
            "github_expired_lease_main_advance_hold_v1"
            if main_drift_api is not None
            else "github_expired_lease_evidence_hold_v1"
        ),
        **main_advance,
        **visible_evidence,
        "repository": snapshot.repository,
        "task_id": lease.task_id,
        "issue_number_unverified": entry.issue_number,
        "issue_node_id_unverified": entry.issue_node_id,
        "lease_epoch": lease.epoch,
        "lease_branch": lease.lease_branch,
        "lease_head_sha": lease.head_sha,
        "registry_ref_oid": snapshot.ref_oid,
        "observed_open_pr_numbers": sorted(open_prs),
        "unfinished_workflow_branch_observed": lease.lease_branch in active,
        "sampled_run_ids": sorted(pairs),
        "sampled_artifact_ids": sorted(artifact_ids),
        "supplied_evidence_consistent": True,
        "decision": "HOLD",
        "trusted_roster_complete": False,
        "authoritative_registry_established": False,
        "lease_reassignment_authorized": False,
        "cleanup_authorized": False,
        "unresolved_requirements": [
            "authenticated_coordinator_and_registry",
            "trusted_complete_task_and_closed_issue_roster",
            "complete_workflow_run_attempt_job_inventory",
            "complete_historical_artifact_inventory_and_bytes",
            "atomic_freshness_or_reconciliation_transaction",
            "real_disposable_github_concurrency_and_interruption_e2e",
        ],
    }


__all__ = ["inspect_expired_lease_evidence"]
