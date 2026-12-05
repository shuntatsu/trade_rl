"""GET-only Task enrollment preflight over stable GitHub observations.

Never grants writer, roster-completeness, lease reassignment or cleanup rights.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

from tools.agent_repo.coordination.enrollment import (
    EnrollmentProjection,
    prepare_enrollment_projection,
)
from tools.agent_repo.coordination.github_state import TaskStatusRecord
from tools.agent_repo.coordination.leases import LeaseRecord
from tools.agent_repo.coordination.model import TaskCondition, TaskPacket, TaskPhase
from tools.agent_repo.coordination.registry import (
    REGISTRY_V2,
    CoordinatorRegistry,
    RegistryTransitionPlan,
    plan_registry_transition,
)
from tools.github_coordination_registry_reader import (
    GitObjectReadApi,
    validate_registry_path,
)
from tools.github_coordination_registry_snapshot import (
    observe_registry_snapshot,
    validate_coordination_ref,
)

_REPOSITORY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SHA = re.compile(r"^[0-9a-f]{40}$")


def _object(value: Any, label: str) -> dict[str, Any]:
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ValueError(f"{label} must be a GitHub response object with native keys")
    return value


def _positive_id(value: Any, label: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive native integer")
    return value


def _text(value: Any, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    if any(0xD800 <= ord(character) <= 0xDFFF for character in value):
        raise ValueError(f"{label} must be UTF-8 scalar text")
    return value


def _repository_state(api: GitObjectReadApi, repository: str) -> tuple[int, str]:
    row = _object(api._request_json("GET", ""), "repository")
    name = row.get("full_name")
    if type(name) is not str or name != repository:
        raise ValueError("repository identity differs from expected repository")
    default_branch = row.get("default_branch")
    if type(default_branch) is not str or default_branch != "main":
        raise ValueError("repository default branch must remain main")
    return (
        _positive_id(row.get("id"), "repository id"),
        _text(row.get("node_id"), "repository node_id"),
    )


def _issue_state(
    api: GitObjectReadApi, repository: str, issue_number: int
) -> tuple[int, int, str, str]:
    row = _object(api._request_json("GET", f"issues/{issue_number}"), "Issue")
    number = row.get("number")
    state = row.get("state")
    repository_url = row.get("repository_url")
    if (
        type(number) is not int
        or number != issue_number
        or type(state) is not str
        or state != "open"
        or type(repository_url) is not str
        or repository_url != f"https://api.github.com/repos/{repository}"
        or "pull_request" in row
    ):
        raise ValueError("Issue identity, repository, open state or kind differs")
    return (
        _positive_id(row.get("id"), "Issue id"),
        issue_number,
        _text(row.get("node_id"), "Issue node ID"),
        _text(row.get("updated_at"), "Issue updated_at"),
    )


def _commit_ref(api: GitObjectReadApi, ref_name: str) -> str:
    if type(ref_name) is not str or not ref_name.startswith("refs/heads/"):
        raise ValueError("GitHub ref must be a branch ref")
    row = _object(
        api._request_json("GET", f"git/ref/{ref_name.removeprefix('refs/')}"),
        "GitHub branch ref",
    )
    observed_ref = row.get("ref")
    if type(observed_ref) is not str or observed_ref != ref_name:
        raise ValueError("GitHub branch ref identity differs from requested ref")
    target = _object(row.get("object"), "GitHub branch ref target")
    sha = target.get("sha")
    kind = target.get("type")
    if (
        type(kind) is not str
        or kind != "commit"
        or type(sha) is not str
        or not _SHA.fullmatch(sha)
        or sha == "0" * 40
    ):
        raise ValueError("GitHub branch ref must target an exact nonzero commit")
    return sha


@dataclass(frozen=True)
class _ReadState:
    repository: tuple[int, str]
    issue: tuple[int, int, str, str]
    main_sha: str
    branch_sha: str


def _read_state(
    api: GitObjectReadApi, *, repository: str, issue_number: int, lease_branch: str
) -> _ReadState:
    return _ReadState(
        repository=_repository_state(api, repository),
        issue=_issue_state(api, repository, issue_number),
        main_sha=_commit_ref(api, "refs/heads/main"),
        branch_sha=_commit_ref(api, f"refs/heads/{lease_branch}"),
    )


# A bounded first-parent proof is intentionally narrower than arbitrary DAG
# ancestry. A branch merge may advance along its first parent, but a path
# through another parent's history is not accepted as this lease's continuation.
_MAX_HEAD_ADVANCE_COMMITS = 128


def _head_oid(value: Any) -> str:
    if type(value) is not str or not _SHA.fullmatch(value) or value == "0" * 40:
        raise ValueError("head advance requires exact nonzero commit OIDs")
    return value


def _require_first_parent_ancestry(
    api: GitObjectReadApi, previous: str, proposed: str
) -> None:
    """Read exact immutable GitHub commits; never infer ancestry from a flag."""
    old, current = _head_oid(previous), _head_oid(proposed)
    if current == old:
        raise ValueError("head advance must change HEAD")
    seen: set[str] = set()
    for _ in range(_MAX_HEAD_ADVANCE_COMMITS):
        if current in seen:
            raise ValueError("head advance ancestry contains a cycle")
        seen.add(current)
        row = _object(
            api._request_json("GET", f"git/commits/{current}"), "ancestry commit"
        )
        if _head_oid(row.get("sha")) != current:
            raise ValueError("head advance ancestry commit identity differs")
        parents = row.get("parents")
        if type(parents) is not list or len(parents) > 64:
            raise ValueError("head advance ancestry parents differ")
        oids = [
            _head_oid(_object(parent, "ancestry parent").get("sha"))
            for parent in parents
        ]
        if len(set(oids)) != len(oids) or seen.intersection(oids):
            raise ValueError("head advance ancestry parents are duplicate or cyclic")
        if current == old:
            return
        if not oids:
            break
        current = oids[0]
    raise ValueError("head advance first-parent ancestry not proven within bound")


def _plan_head_advance(
    registry: CoordinatorRegistry,
    candidate: EnrollmentProjection,
    *,
    expected_before_digest: str,
    previous_head_sha: str,
    observed_at: datetime | None = None,
) -> RegistryTransitionPlan:
    """Construct only the exact head/heartbeat transition, without write authority.

    The generic planner still refuses head changes. Callers must independently
    observe immutable first-parent ancestry before using this narrow plan.
    """
    old_head = _head_oid(previous_head_sha)
    if (
        type(registry) is not CoordinatorRegistry
        or registry.schema_version != REGISTRY_V2
    ):
        raise ValueError("head advance requires durable v2 registry")
    if type(candidate) is not EnrollmentProjection:
        raise ValueError("head advance requires native projection")
    prior = next(
        (
            entry
            for entry in registry.entries
            if entry.status.task_id == candidate.status.task_id
        ),
        None,
    )
    if prior is None or prior.status.head_sha != old_head:
        raise ValueError("head advance previous HEAD differs from registered Task")
    if (
        prior.status.phase is not TaskPhase.EXECUTING
        or prior.status.condition is not TaskCondition.HEALTHY
    ):
        raise ValueError("head advance requires a healthy executing Task")
    new_head = _head_oid(candidate.status.head_sha)
    if new_head == old_head:
        raise ValueError("head advance must change HEAD")
    normalized = replace(candidate, status=replace(candidate.status, head_sha=old_head))
    if normalized.status != prior.status:
        raise ValueError("head advance must preserve all other Task status fields")
    timing, old_timing = candidate.lease_timing, prior.lease_timing
    if (
        timing is None
        or old_timing is None
        or timing.heartbeat_us <= old_timing.heartbeat_us
    ):
        raise ValueError("head advance requires a strictly later heartbeat")
    # Check all existing identity, clock, TTL, terminal and transition rules
    # against the unchanged HEAD. The result differs only in one Task entry.
    plan = plan_registry_transition(
        registry,
        normalized,
        expected_before_digest=expected_before_digest,
        observed_at=observed_at,
    )
    after = CoordinatorRegistry(
        registry.repository,
        tuple(
            candidate if entry.status.task_id == candidate.status.task_id else entry
            for entry in plan.after_registry.entries
        ),
        schema_version=REGISTRY_V2,
    )
    return replace(
        plan,
        operation="advance_head",
        after_digest=after.digest(),
        after_registry=after,
    )


def _plan_enrollment_transition(
    registry: CoordinatorRegistry,
    candidate: EnrollmentProjection,
    *,
    expected_before_digest: str,
    observed_at: datetime | None = None,
    previous_head_sha: str | None = None,
) -> RegistryTransitionPlan:
    if previous_head_sha is None:
        return plan_registry_transition(
            registry,
            candidate,
            expected_before_digest=expected_before_digest,
            observed_at=observed_at,
        )
    return _plan_head_advance(
        registry,
        candidate,
        expected_before_digest=expected_before_digest,
        observed_at=observed_at,
        previous_head_sha=previous_head_sha,
    )


@dataclass(frozen=True)
class EnrollmentAudit:
    """Consistent but non-atomic GET observations; no durable mutation evidence."""

    repository: str
    projection: EnrollmentProjection
    plan: RegistryTransitionPlan
    registry_oid: str
    registry_digest: str
    main_sha: str
    branch_sha: str
    stable_readback_verified: bool = field(default=True, init=False)
    enrollment_persisted: bool = field(default=False, init=False)
    authoritative_registry_established: bool = field(default=False, init=False)
    task_registry_complete: bool = field(default=False, init=False)
    lease_reassignment_authorized: bool = field(default=False, init=False)
    cleanup_authorized: bool = field(default=False, init=False)


def audit_task_enrollment(
    api: GitObjectReadApi,
    *,
    packet: TaskPacket,
    lease: LeaseRecord,
    status: TaskStatusRecord,
    repository: str,
    registry_ref: str,
    registry_path: str,
    expected_issue_node_id: str,
    now: datetime,
) -> EnrollmentAudit:
    """Propose a Task transition using stable GET evidence, never persist it.

    GitHub has no atomic multi-resource GET snapshot. A second observation
    catches ordinary race/drift, but can't prove writer identity, roster
    completeness or exclusion of an ABA update between reads.
    """
    return _audit_task_enrollment(
        api,
        packet=packet,
        lease=lease,
        status=status,
        repository=repository,
        registry_ref=registry_ref,
        registry_path=registry_path,
        expected_issue_node_id=expected_issue_node_id,
        now=now,
    )


def _audit_task_enrollment(
    api: GitObjectReadApi,
    *,
    packet: TaskPacket,
    lease: LeaseRecord,
    status: TaskStatusRecord,
    repository: str,
    registry_ref: str,
    registry_path: str,
    expected_issue_node_id: str,
    now: datetime,
    _expected_source: _ReadState | None = None,
    _expected_previous_head_sha: str | None = None,
) -> EnrollmentAudit:
    """Internal audit; the transaction may pin its own native source read."""
    if (
        type(packet) is not TaskPacket
        or type(lease) is not LeaseRecord
        or type(status) is not TaskStatusRecord
    ):
        raise ValueError("Task, lease and status must use their native contracts")
    if type(repository) is not str or not _REPOSITORY.fullmatch(repository):
        raise ValueError("repository must use owner/name form")
    if type(packet.parent_issue) is not int or packet.parent_issue < 1:
        raise ValueError("Task requires a concrete parent Issue")
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")

    expected_issue_node_id = _text(expected_issue_node_id, "expected Issue node ID")
    registry_ref = validate_coordination_ref(registry_ref)
    registry_path = validate_registry_path(registry_path)

    initial = _read_state(
        api,
        repository=repository,
        issue_number=packet.parent_issue,
        lease_branch=lease.lease_branch,
    )
    if _expected_source is not None and initial != _expected_source:
        raise ValueError("GitHub source changed before enrollment audit")
    if initial.issue[2] != expected_issue_node_id:
        raise ValueError("Issue immutable node identity differs")
    snapshot = observe_registry_snapshot(
        api,
        expected_repository=repository,
        ref_name=registry_ref,
        registry_path=registry_path,
        expected_repository_identity=initial.repository,
    )
    if initial.repository[1] != snapshot.repository_node_id:
        raise ValueError("repository changed during enrollment")

    candidate = prepare_enrollment_projection(
        packet,
        lease,
        status,
        repository=repository,
        issue_number=packet.parent_issue,
        issue_node_id=initial.issue[2],
        current_main_sha=initial.main_sha,
        observed_branch_sha=initial.branch_sha,
        issue_is_open=True,
        now=now,
        bind_lease_timing=snapshot.registry.schema_version == REGISTRY_V2,
    )
    plan = _plan_enrollment_transition(
        snapshot.registry,
        candidate,
        expected_before_digest=snapshot.registry_digest,
        observed_at=now,
        previous_head_sha=_expected_previous_head_sha,
    )
    if _expected_previous_head_sha is not None:
        _require_first_parent_ancestry(
            api, _expected_previous_head_sha, initial.branch_sha
        )
    final = _read_state(
        api,
        repository=repository,
        issue_number=packet.parent_issue,
        lease_branch=lease.lease_branch,
    )
    if final != initial:
        raise ValueError("GitHub source changed during enrollment")
    if _commit_ref(api, registry_ref) != snapshot.ref_oid:
        raise ValueError("registry ref changed during enrollment")

    return EnrollmentAudit(
        repository=repository,
        projection=candidate,
        plan=plan,
        registry_oid=snapshot.ref_oid,
        registry_digest=snapshot.registry_digest,
        main_sha=initial.main_sha,
        branch_sha=initial.branch_sha,
    )


__all__ = ["EnrollmentAudit", "audit_task_enrollment"]
