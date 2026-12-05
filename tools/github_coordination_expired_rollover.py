"""Non-authorizing preparation of an expired lease/main revision rollover.

A plan is a candidate, not an issued lease. The existing HOLD reconciliation
and enrollment CAS must not treat this value as authority. In particular, a
stable visible inventory is not proof of complete historical side effects.
No function here creates refs, dispatches CAS, or writes Issue comments.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

from tools.agent_repo.coordination.enrollment import EnrollmentProjection
from tools.agent_repo.coordination.github_state import (
    TaskStatusRecord,
    parse_status_comment,
    render_status_comment,
)
from tools.agent_repo.coordination.leases import (
    LeaseRecord,
    LeaseTiming,
    _utc_us,
    lease_branch_name,
)
from tools.agent_repo.coordination.model import (
    ExecutionMode,
    TaskCondition,
    TaskPacket,
    TaskPhase,
)
from tools.agent_repo.coordination.registry import REGISTRY_V2, CoordinatorRegistry
from tools.github_coordination_cooperative_enrollment import _require_registry_tree
from tools.github_coordination_enrollment_audit import (
    _commit_ref,
    _read_state,
    _ReadState,
)
from tools.github_coordination_issue_projection import (
    _MARKER,
    _stable_issue_comments,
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
from tools.github_lease_reconciliation import (
    _main_first_parent_chain,
    _object,
    _sha,
    inspect_expired_lease_evidence,
)


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class ExpiredRolloverPreview:
    """One proposed registry successor and exact Issue projection replacement.

    The old registry must remain the sole direct parent of the eventual
    successor; the old epoch branch is retained unchanged. The new head
    must be a two-parent merge retaining the old head and latest main.
    Timing is prospective and must be checked again before any dispatch.
    """

    repository: str
    repository_node_id: str
    repository_id: int
    registry_ref: str
    before_oid: str
    before_registry: CoordinatorRegistry
    before_registry_digest: str
    before_projection: EnrollmentProjection
    old_packet: TaskPacket
    new_packet: TaskPacket
    after_projection: EnrollmentProjection
    after_registry: CoordinatorRegistry
    after_registry_digest: str
    old_comment_id: int
    publisher_id: int
    issue_identity: tuple[object, ...]
    other_comments_sha256: str
    old_comment_body: str
    new_comment_body: str
    issue_roster_sha256: str
    candidate_head_sha: str
    main_first_parent_chain: tuple[str, ...]
    reconciliation_report_sha256: str
    observed_at_us: int
    expected_registry_root_oid: str | None = None
    decision: str = field(default="HOLD", init=False)
    fresh_verification_required: bool = field(default=True, init=False)
    authoritative_registry_established: bool = field(default=False, init=False)
    task_registry_complete: bool = field(default=False, init=False)
    lease_reassignment_authorized: bool = field(default=False, init=False)
    cleanup_authorized: bool = field(default=False, init=False)
    registry_persisted: bool = field(default=False, init=False)
    projection_published: bool = field(default=False, init=False)


def _derive_successor(
    registry: CoordinatorRegistry,
    old: EnrollmentProjection,
    packet: TaskPacket,
    *,
    main: str,
    head: str,
    observed_at_us: int,
) -> tuple[TaskPacket, EnrollmentProjection, CoordinatorRegistry]:
    """Derive exactly one successor from the immutable predecessor contract."""
    if (
        type(registry) is not CoordinatorRegistry
        or registry.schema_version != REGISTRY_V2
        or type(old) is not EnrollmentProjection
        or type(packet) is not TaskPacket
        or old not in registry.entries
        or old.lease_timing is None
        or type(observed_at_us) is not int
        or observed_at_us < old.lease_timing.expires_us
    ):
        raise ValueError("rollover requires an expired durable predecessor")
    status = old.status
    if (
        status.phase is TaskPhase.COMPLETE
        or packet.execution_mode is not ExecutionMode.WRITE
        or packet.task_id != status.task_id
        or packet.task_revision != status.task_revision
        or packet.contract_digest() != status.task_contract_digest
        or packet.base_sha != status.base_sha
        or packet.parent_issue != old.issue_number
        or main == status.base_sha
        or status.owner is None
        or status.lease_epoch is None
    ):
        raise ValueError("rollover predecessor contract differs")
    old_head = _sha(status.head_sha, "predecessor head")
    if len({_sha(head, "candidate merge"), _sha(main, "new main"), old_head}) != 3:
        raise ValueError("rollover requires a distinct merge and two distinct parents")
    new_packet = replace(packet, task_revision=packet.task_revision + 1, base_sha=main)
    new_status = TaskStatusRecord(
        task_id=packet.task_id,
        task_revision=new_packet.task_revision,
        task_contract_digest=new_packet.contract_digest(),
        phase=TaskPhase.PLANNED,
        condition=TaskCondition.STALE,
        base_sha=main,
        owner=status.owner,
        lease_epoch=status.lease_epoch + 1,
        lease_branch=lease_branch_name(
            packet.task_id, status.lease_epoch + 1, status.owner
        ),
        head_sha=head,
        stale_reason="Expired epoch and changed main require fresh verification",
    )
    timing = old.lease_timing
    after = replace(
        old,
        status=new_status,
        lease_timing=LeaseTiming(
            observed_at_us, observed_at_us + timing.expires_us - timing.heartbeat_us
        ),
    )
    after_registry = replace(
        registry,
        entries=tuple(
            after if entry.status.task_id == packet.task_id else entry
            for entry in registry.entries
        ),
    )
    return new_packet, after, after_registry


def _require_merge_commit(
    api: GitObjectReadApi, *, head: str, old_head: str, main: str
) -> None:
    merge = _object(api._request_json("GET", f"git/commits/{head}"), "merge commit")
    if _sha(merge.get("sha"), "merge OID") != head:
        raise ValueError("merge commit identity differs")
    _sha(_object(merge.get("tree"), "merge tree").get("sha"), "merge tree OID")
    parents = merge.get("parents")
    if type(parents) is not list or len(parents) != 2:
        raise ValueError("rollover merge requires exactly two parents")
    if [
        _sha(_object(parent, "merge parent").get("sha"), "merge parent OID")
        for parent in parents
    ] != [old_head, main]:
        raise ValueError("rollover merge parents differ from expired head and main")


def preview_expired_rollover(
    snapshot: RegistryRefSnapshot,
    lease: LeaseRecord,
    inventory: Mapping[str, Any],
    *,
    previous_packet: TaskPacket,
    expected_main_sha: str,
    candidate_head_sha: str,
    attempts: Sequence[Mapping[str, Any]],
    artifacts: Sequence[Mapping[str, Any]],
    now: datetime,
    expected_projection_publisher_id: int,
    api: GitObjectReadApi,
    expected_registry_root_oid: str | None = None,
) -> ExpiredRolloverPreview:
    """Prepare a strictly limited same-owner rollover after main advances.

    No caller-supplied HOLD report is trusted: recompute the bounded
    reconciliation from its inputs. Preserve every contract field except
    base/revision, retain both merge parents, reset all old progress, and
    bind the exact old Issue comment. All observations are non-atomic and
    caller-supplied API authenticity/history completeness remain unproven.
    This is intentionally not a general reassignment or a CAS writer.
    """
    if (
        type(snapshot) is not RegistryRefSnapshot
        or type(lease) is not LeaseRecord
        or type(previous_packet) is not TaskPacket
    ):
        raise ValueError("rollover requires native snapshot, lease and Task packet")
    if (
        previous_packet.execution_mode is not ExecutionMode.WRITE
        or previous_packet.task_id != lease.task_id
        or previous_packet.task_revision != lease.task_revision
        or previous_packet.base_sha != lease.base_sha
        or previous_packet.contract_digest() != lease.task_contract_digest
    ):
        raise ValueError("previous Task contract differs from the expired lease")
    head = _sha(candidate_head_sha, "candidate merge head")
    main = _sha(expected_main_sha, "new main")
    old_head = _sha(lease.head_sha, "expired lease head")
    if len({head, main, old_head}) != 3:
        raise ValueError("rollover requires a distinct merge and two distinct parents")

    report = inspect_expired_lease_evidence(
        snapshot,
        lease,
        inventory,
        expected_main_sha=main,
        attempts=attempts,
        artifacts=artifacts,
        now=now,
        expected_projection_publisher_id=expected_projection_publisher_id,
        main_drift_api=api,
        registry_history_api=api if expected_registry_root_oid is not None else None,
        expected_registry_root_oid=expected_registry_root_oid,
    )
    if (
        report["observed_open_pr_numbers"]
        or report["unfinished_workflow_branch_observed"]
    ):
        raise ValueError("expired branch still has visible PR or workflow activity")
    old = next(
        x for x in snapshot.registry.entries if x.status.task_id == lease.task_id
    )
    observed_at_us = _utc_us(now)
    new_packet, after, after_registry = _derive_successor(
        snapshot.registry,
        old,
        previous_packet,
        main=main,
        head=head,
        observed_at_us=observed_at_us,
    )
    # The HOLD combiner rejects unregistered agent branches, including the
    # prospective epoch. This preparation must precede branch publication.
    before_raw = snapshot.registry.canonical_bytes()

    def source() -> _ReadState:
        state = _read_state(
            api,
            repository=snapshot.repository,
            issue_number=old.issue_number,
            lease_branch=lease.lease_branch,
        )
        if (
            state.repository[1] != snapshot.repository_node_id
            or state.issue[2] != old.issue_node_id
            or state.main_sha != main
            or state.branch_sha != old_head
            or _commit_ref(api, snapshot.ref_name) != snapshot.ref_oid
        ):
            raise ValueError("rollover source changed")
        return state

    first = source()
    _require_merge_commit(api, head=head, old_head=old_head, main=main)

    # Cross-check the actual bounded Issue comment roster, not just the
    # supplied summary. Unknown/foreign/duplicate task markers are HOLD.
    issue, comments = _stable_issue_comments(api, old)
    expected_comments = {
        row["status"]["task_id"]: row["comment_id"]
        for row in inventory["task_projections"]
        if row["issue_number"] == old.issue_number
    }
    entries = {
        entry.status.task_id: entry
        for entry in snapshot.registry.entries
        if entry.issue_number == old.issue_number
    }
    seen: set[str] = set()
    for comment_id, author, body, _ in comments:
        if _MARKER not in body:
            continue
        status = parse_status_comment(body)
        task = status.task_id
        if (
            task in seen
            or task not in entries
            or author != expected_projection_publisher_id
            or comment_id != expected_comments.get(task)
            or body != render_status_comment(entries[task].status)
        ):
            raise ValueError("rollover Issue projection differs from visible registry")
        seen.add(task)
    if seen != set(entries):
        raise ValueError("rollover Issue projection roster is incomplete")
    if (
        issue[0] != first.issue[0]
        or issue[2] != first.issue[2]
        or issue[6] != first.issue[3]
    ):
        raise ValueError("rollover Issue changed during comment observation")

    reader = GitHubRegistryObjectReader(
        api,
        expected_repository=snapshot.repository,
        registry_path="coordination/registry.json",
    )
    if reader.read_registry_bytes(snapshot.repository, snapshot.ref_oid) != before_raw:
        raise ValueError("rollover registry bytes changed")
    if _stable_issue_comments(api, old) != (issue, comments) or source() != first:
        raise ValueError("rollover source changed during final readback")

    return ExpiredRolloverPreview(
        repository=snapshot.repository,
        repository_node_id=snapshot.repository_node_id,
        repository_id=first.repository[0],
        registry_ref=snapshot.ref_name,
        before_oid=snapshot.ref_oid,
        before_registry=snapshot.registry,
        before_registry_digest=snapshot.registry_digest,
        before_projection=old,
        old_packet=previous_packet,
        new_packet=new_packet,
        after_projection=after,
        after_registry=after_registry,
        after_registry_digest=after_registry.digest(),
        old_comment_id=expected_comments[lease.task_id],
        publisher_id=expected_projection_publisher_id,
        issue_identity=issue[:6],
        other_comments_sha256=_digest(
            [row for row in comments if row[0] != expected_comments[lease.task_id]]
        ),
        old_comment_body=render_status_comment(old.status),
        new_comment_body=render_status_comment(after.status),
        issue_roster_sha256=_digest([issue, comments]),
        candidate_head_sha=head,
        main_first_parent_chain=tuple(report["main_first_parent_chain"]),
        reconciliation_report_sha256=_digest(report),
        observed_at_us=observed_at_us,
        expected_registry_root_oid=expected_registry_root_oid,
    )


def _require_native_issue_identity(value: object) -> None:
    # The canonical Issue identity is (id, number, node_id, repository_url,
    # state, comments). Python equality alone equates int with float/bool.
    if (
        type(value) is not tuple
        or len(value) != 6
        or any(type(value[i]) is not int for i in (0, 1, 5))
        or any(type(value[i]) is not str for i in (2, 3, 4))
        or value[0] < 1
        or value[1] < 1
        or value[5] < 0
    ):
        raise ValueError("rollover Issue identity requires exact native fields")


def _inspect_rollover(
    preview: ExpiredRolloverPreview,
    *,
    candidate_oid: str,
    api: GitObjectReadApi,
    require_staged_branch: bool,
    expected_observed_main_sha: str | None = None,
) -> dict[str, object]:
    """GET-only recovery after a prospective new-epoch branch has been staged.

    Verify the canonical successor commit with the old registry as its single
    direct parent, the immutable old/new branch endpoints, and the same Issue
    comment ID. An exact AFTER is unattributed; a partial update or conflict
    is HOLD. Neither BEFORE nor AFTER permits retry, rollback or authority.
    This does not implement a production CAS, projection PATCH, trusted clock,
    or complete historical roster and deliberately cannot dispatch a mutation.
    """
    if type(preview) is not ExpiredRolloverPreview:
        raise ValueError("rollover inspection requires a native preview")
    before_oid = _sha(preview.before_oid, "before registry OID")
    after_oid = _sha(candidate_oid, "candidate registry OID")
    if before_oid == after_oid:
        raise ValueError("rollover candidate must differ from old registry")
    validate_coordination_ref(preview.registry_ref)
    if (
        type(preview.before_registry) is not CoordinatorRegistry
        or type(preview.after_registry) is not CoordinatorRegistry
        or type(preview.before_projection) is not EnrollmentProjection
        or type(preview.after_projection) is not EnrollmentProjection
        or type(preview.old_packet) is not TaskPacket
        or type(preview.new_packet) is not TaskPacket
        or type(preview.repository) is not str
        or preview.repository != preview.before_registry.repository
        or not _valid_node_id(preview.repository_node_id)
        or type(preview.repository_id) is not int
        or preview.repository_id < 1
        or type(preview.publisher_id) is not int
        or preview.publisher_id < 1
        or type(preview.old_comment_id) is not int
        or preview.old_comment_id < 1
        or preview.before_registry.digest() != preview.before_registry_digest
    ):
        raise ValueError("rollover preview identity differs")
    _require_native_issue_identity(preview.issue_identity)
    old = preview.before_projection
    old_status = old.status
    main = _sha(preview.new_packet.base_sha, "new main")
    # A separate reconciliation observation may name a later main. Never use
    # that later main to rederive the immutable proposal or mutation guards.
    if expected_observed_main_sha is not None and not require_staged_branch:
        raise ValueError("later main observation is not candidate preflight")
    observed_main = (
        main
        if expected_observed_main_sha is None
        else _sha(expected_observed_main_sha, "observed reconciliation main")
    )
    head = _sha(preview.candidate_head_sha, "candidate merge head")
    old_head = _sha(old_status.head_sha, "expired lease head")
    new_packet, after, after_registry = _derive_successor(
        preview.before_registry,
        old,
        preview.old_packet,
        main=main,
        head=head,
        observed_at_us=preview.observed_at_us,
    )
    if (
        new_packet != preview.new_packet
        or after != preview.after_projection
        or after_registry != preview.after_registry
        or after_registry.digest() != preview.after_registry_digest
        or preview.old_comment_body != render_status_comment(old_status)
        or preview.new_comment_body != render_status_comment(after.status)
    ):
        raise ValueError("rollover preview successor differs from predecessor")
    old_branch = old_status.lease_branch
    new_branch = after.status.lease_branch
    assert old_branch is not None and new_branch is not None

    def source() -> tuple[_ReadState, str]:
        state = _read_state(
            api,
            repository=preview.repository,
            issue_number=old.issue_number,
            lease_branch=old_branch,
        )
        if (
            state.repository != (preview.repository_id, preview.repository_node_id)
            or state.issue[2] != old.issue_node_id
            or state.main_sha != observed_main
            or state.branch_sha != old_head
            or (
                require_staged_branch
                and _commit_ref(api, f"refs/heads/{new_branch}") != head
            )
        ):
            raise ValueError("rollover inspection source or branch tip differs")
        return state, _commit_ref(api, preview.registry_ref)

    first = source()
    if expected_observed_main_sha is not None:
        if first[1] != after_oid:
            raise ValueError("partial rollover requires exact after registry ref")
        if observed_main != main:
            _main_first_parent_chain(api, base=main, current=observed_main)
    if (
        type(preview.main_first_parent_chain) is not tuple
        or tuple(_main_first_parent_chain(api, base=old_status.base_sha, current=main))
        != preview.main_first_parent_chain
    ):
        raise ValueError("rollover main ancestry differs from preview")
    _require_merge_commit(api, head=head, old_head=old_head, main=main)
    reader = GitHubRegistryObjectReader(
        api,
        expected_repository=preview.repository,
        registry_path="coordination/registry.json",
    )
    for oid, raw, parent in (
        (before_oid, preview.before_registry.canonical_bytes(), None),
        (after_oid, after_registry.canonical_bytes(), before_oid),
    ):
        if reader.read_registry_bytes(preview.repository, oid) != raw:
            raise ValueError("rollover immutable registry payload differs")
        _require_registry_tree(
            api, oid, raw, parent=parent, root_repository=preview.repository
        )
    from tools.github_coordination_lease_history import require_rollover_history_message

    require_rollover_history_message(api, candidate_oid=after_oid, preview=preview)

    issue, comments = _stable_issue_comments(api, old)
    if (
        issue[:6] != preview.issue_identity
        or issue[0] != first[0].issue[0]
        or issue[6] != first[0].issue[3]
        or _digest([row for row in comments if row[0] != preview.old_comment_id])
        != preview.other_comments_sha256
    ):
        raise ValueError("rollover Issue identity or other comments changed")
    target = next((row for row in comments if row[0] == preview.old_comment_id), None)
    if target is None or target[1] != preview.publisher_id:
        raise ValueError("rollover Issue comment identity differs")
    if target[2] == preview.old_comment_body:
        if _digest([issue, comments]) != preview.issue_roster_sha256:
            raise ValueError("old projection roster no longer matches preview")
        projection_state = "BEFORE"
    elif target[2] == preview.new_comment_body:
        projection_state = "AFTER"
    else:
        raise ValueError("rollover Issue comment body differs from both versions")
    if _stable_issue_comments(api, old) != (issue, comments) or source() != first:
        raise ValueError("rollover inspection source changed during final readback")

    current_oid = first[1]
    if current_oid == before_oid:
        registry_state = "BEFORE"
        state_name = (
            "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED"
            if projection_state == "BEFORE"
            else "CONFLICTING_PROJECTION_OBSERVED"
        )
    elif current_oid == after_oid:
        registry_state = "AFTER"
        state_name = (
            "AFTER_OBSERVED_UNATTRIBUTED"
            if projection_state == "AFTER"
            else "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
        )
    else:
        registry_state = "CONFLICTING"
        state_name = "CONFLICTING_REGISTRY_OID_OBSERVED"
    if not require_staged_branch and (
        registry_state != "BEFORE" or projection_state != "BEFORE"
    ):
        raise ValueError(
            "rollover candidate preflight requires unchanged registry and projection"
        )
    return {
        "schema": "expired_rollover_inspection_v1",
        "new_branch_tip_verified": require_staged_branch,
        "new_branch_absence_verified": False,
        "state": state_name,
        "registry_state": registry_state,
        "projection_state": projection_state,
        "observed_registry_oid": current_oid,
        "before_oid": before_oid,
        "candidate_oid": after_oid,
        "old_branch": old_branch,
        "old_head_sha": old_head,
        "candidate_branch": new_branch,
        "candidate_head_sha": head,
        "task_id": old_status.task_id,
        "candidate_revision": after.status.task_revision,
        "candidate_epoch": after.status.lease_epoch,
        "comment_id": preview.old_comment_id,
        "candidate_parent_and_bytes_verified": True,
        "fresh_verification_required": True,
        "retry_authorized": False,
        "rollback_authorized": False,
        "write_attribution_verified": False,
        "server_comment_cas_verified": False,
        "server_clock_fence_verified": False,
        "authoritative_registry_established": False,
        "task_registry_complete": False,
        "lease_reassignment_authorized": False,
        "cleanup_authorized": False,
    }


def verify_expired_rollover_candidate(
    preview: ExpiredRolloverPreview,
    *,
    candidate_oid: str,
    api: GitObjectReadApi,
) -> dict[str, object]:
    """Verify candidate objects before staging or publishing a ref.

    This does not assert absence of the new branch. An eventual authenticated
    transaction must condition creation on actual nonexistence at dispatch.
    """
    return _inspect_rollover(
        preview, candidate_oid=candidate_oid, api=api, require_staged_branch=False
    )


def inspect_expired_rollover(
    preview: ExpiredRolloverPreview,
    *,
    candidate_oid: str,
    api: GitObjectReadApi,
) -> dict[str, object]:
    """GET-only readback; no grant, write attribution, retry or rollback."""
    return _inspect_rollover(
        preview, candidate_oid=candidate_oid, api=api, require_staged_branch=True
    )


__all__ = [
    "ExpiredRolloverPreview",
    "preview_expired_rollover",
    "inspect_expired_rollover",
    "verify_expired_rollover_candidate",
]
