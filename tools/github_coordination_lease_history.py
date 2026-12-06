"""Reconstruct retained lease epochs from the canonical Registry Git history.

A caller's branch list or a HOLD receipt never authenticates an epoch. Each
retained fence must be the predecessor of a verified single-Task rollover in
the linear, pinned v2 Registry history. No schema change, ref mutation, or
cleanup authority is introduced. The transport and root pin still require
independent authentication; multi-resource GET is not atomic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from tools.agent_repo.coordination.enrollment import EnrollmentProjection
from tools.agent_repo.coordination.model import TaskPacket
from tools.agent_repo.coordination.registry import (
    REGISTRY_V2,
    CoordinatorRegistry,
    parse_registry_bytes,
    plan_registry_transition,
)
from tools.agent_repo.coordination.serde import task_packet_from_payload
from tools.github_coordination_cooperative_enrollment import _require_registry_tree
from tools.github_coordination_enrollment_audit import (
    _commit_ref,
    _plan_head_advance,
    _repository_state,
    _require_first_parent_ancestry,
)
from tools.github_coordination_registry_reader import (
    GitHubRegistryObjectReader,
    GitObjectReadApi,
)
from tools.github_coordination_registry_snapshot import (
    RegistryRefSnapshot,
    validate_coordination_ref,
)
from tools.github_lease_reconciliation import _main_first_parent_chain, _object, _sha

if TYPE_CHECKING:
    from tools.github_coordination_expired_rollover import ExpiredRolloverPreview

_PREFIX = "coordinator-expired-rollover-v1:"
_MAX_MESSAGE_BYTES = 256 * 1024
_MAX_REGISTRY_COMMITS = 256
_FIELDS = frozenset(
    {
        "schema",
        "before_oid",
        "before_registry_digest",
        "after_registry_digest",
        "previous_packet",
        "observed_at_us",
    }
)


def _canonical(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def _message(value: object) -> str:
    if type(value) is not str:
        raise ValueError("registry commit message must be native text")
    try:
        if len(value.encode("utf-8")) > _MAX_MESSAGE_BYTES:
            raise ValueError("registry commit message exceeds bound")
    except UnicodeEncodeError as exc:
        raise ValueError("registry commit message must be UTF-8") from exc
    # Git commit-tree appends one LF; the REST API may omit that final LF.
    return value.removesuffix("\n")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate rollover history field")
        result[key] = value
    return result


def render_rollover_history_message(preview: ExpiredRolloverPreview) -> str:
    """Canonical immutable rollover witness, not an authorization or receipt."""
    from tools.github_coordination_expired_rollover import ExpiredRolloverPreview

    if type(preview) is not ExpiredRolloverPreview:
        raise ValueError("history witness requires native rollover preview")
    packet = preview.old_packet
    if type(packet) is not TaskPacket:
        raise ValueError("history witness requires a native Task packet")
    message = _PREFIX + _canonical(
        {
            "schema": "coordinator_expired_rollover_history_v1",
            "before_oid": preview.before_oid,
            "before_registry_digest": preview.before_registry_digest,
            "after_registry_digest": preview.after_registry_digest,
            "previous_packet": {**packet.canonical_payload(), "title": packet.title},
            "observed_at_us": preview.observed_at_us,
        }
    )
    return _message(message)


def require_rollover_history_message(
    api: GitObjectReadApi, *, candidate_oid: str, preview: ExpiredRolloverPreview
) -> None:
    row = _object(
        api._request_json("GET", f"git/commits/{candidate_oid}"), "rollover commit"
    )
    if _sha(row.get("sha"), "rollover commit") != candidate_oid or _message(
        row.get("message")
    ) != render_rollover_history_message(preview):
        raise ValueError("candidate rollover history witness differs")


@dataclass(frozen=True)
class RetainedLeaseEpoch:
    projection: EnrollmentProjection
    before_oid: str
    successor_oid: str


@dataclass(frozen=True)
class RegistryLeaseHistory:
    registry_oid: str
    registry_digest: str
    root_oid: str
    commit_oids: tuple[str, ...]
    retained: tuple[RetainedLeaseEpoch, ...]
    authoritative_registry_established: bool = field(default=False, init=False)
    task_registry_complete: bool = field(default=False, init=False)
    lease_reassignment_authorized: bool = field(default=False, init=False)
    cleanup_authorized: bool = field(default=False, init=False)


@dataclass(frozen=True)
class _HistoryCommit:
    oid: str
    parent: str | None
    registry: CoordinatorRegistry
    message: str


def _read_commit(
    api: GitObjectReadApi,
    reader: GitHubRegistryObjectReader,
    *,
    repository: str,
    oid: str,
) -> _HistoryCommit:
    row = _object(
        api._request_json("GET", f"git/commits/{oid}"), "registry history commit"
    )
    if _sha(row.get("sha"), "registry history commit") != oid:
        raise ValueError("registry history commit identity differs")
    parents = row.get("parents")
    if type(parents) is not list or len(parents) > 1:
        raise ValueError("registry history must be a linear parent chain")
    parent = (
        None
        if not parents
        else _sha(
            _object(parents[0], "registry history parent").get("sha"),
            "registry history parent",
        )
    )
    raw = reader.read_registry_bytes(repository, oid)
    registry = parse_registry_bytes(raw)
    if registry.schema_version != REGISTRY_V2 or registry.repository != repository:
        raise ValueError("registry history requires one durable v2 repository")
    _require_registry_tree(api, oid, raw, parent=parent, root_repository=repository)
    final = _object(
        api._request_json("GET", f"git/commits/{oid}"), "registry history final commit"
    )
    if any(
        final.get(key) != row.get(key) for key in ("sha", "tree", "parents", "message")
    ):
        raise ValueError("immutable registry history observation changed")
    return _HistoryCommit(oid, parent, registry, _message(row.get("message")))


def _verify_rollover_edge(
    api: GitObjectReadApi,
    before: _HistoryCommit,
    after: _HistoryCommit,
    old: EnrollmentProjection,
    new: EnrollmentProjection,
) -> RetainedLeaseEpoch:
    from tools.github_coordination_expired_rollover import (
        _derive_successor,
        _require_merge_commit,
    )

    if not after.message.startswith(_PREFIX):
        raise ValueError("epoch change requires immutable rollover witness")
    try:
        witness = json.loads(
            after.message[len(_PREFIX) :], object_pairs_hook=_reject_duplicate_keys
        )
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("invalid rollover history witness") from exc
    if (
        type(witness) is not dict
        or set(witness) != _FIELDS
        or witness["schema"] != "coordinator_expired_rollover_history_v1"
        or _PREFIX + _canonical(witness) != after.message
        or witness["before_oid"] != before.oid
        or witness["before_registry_digest"] != before.registry.digest()
        or witness["after_registry_digest"] != after.registry.digest()
    ):
        raise ValueError("rollover history witness identity differs")
    packet = task_packet_from_payload(witness["previous_packet"])
    if _canonical({**packet.canonical_payload(), "title": packet.title}) != _canonical(
        witness["previous_packet"]
    ):
        raise ValueError("rollover witness Task packet is not canonical")
    head = _sha(new.status.head_sha, "historical rollover head")
    main = _sha(new.status.base_sha, "historical rollover main")
    _, derived, registry = _derive_successor(
        before.registry,
        old,
        packet,
        main=main,
        head=head,
        observed_at_us=witness["observed_at_us"],
    )
    if derived != new or registry != after.registry:
        raise ValueError(
            "rollover history successor does not match exact derived transition"
        )
    _main_first_parent_chain(api, base=old.status.base_sha, current=main)
    _require_merge_commit(
        api, head=head, old_head=_sha(old.status.head_sha, "retained head"), main=main
    )
    return RetainedLeaseEpoch(old, before.oid, after.oid)


def _verify_edge(
    api: GitObjectReadApi,
    before: _HistoryCommit,
    after: _HistoryCommit,
    *,
    expected_root_oid: str,
) -> RetainedLeaseEpoch | None:
    if after.parent != before.oid:
        raise ValueError("registry history parent edge differs")
    old = {entry.status.task_id: entry for entry in before.registry.entries}
    new = {entry.status.task_id: entry for entry in after.registry.entries}
    if not set(old).issubset(new):
        raise ValueError("registry history must not drop a Task")
    changed = [task for task, entry in new.items() if old.get(task) != entry]
    if len(changed) != 1:
        raise ValueError("registry history edge must change exactly one Task")
    task = changed[0]
    previous, candidate = old.get(task), new[task]
    from tools.github_coordination_terminal_history import (
        TERMINAL_PREFIX,
        _verify_terminal_edge,
    )

    if after.message.startswith(TERMINAL_PREFIX):
        _verify_terminal_edge(api, before, after, expected_root_oid=expected_root_oid)
        return None
    if (
        previous is not None
        and previous.status.lease_epoch != candidate.status.lease_epoch
    ):
        return _verify_rollover_edge(api, before, after, previous, candidate)
    if after.message.startswith(_PREFIX):
        raise ValueError("rollover witness on non-rollover edge")
    if previous is not None and previous.status.head_sha != candidate.status.head_sha:
        old_head = _sha(previous.status.head_sha, "previous HEAD")
        _require_first_parent_ancestry(
            api, old_head, _sha(candidate.status.head_sha, "new HEAD")
        )
        plan = _plan_head_advance(
            before.registry,
            candidate,
            expected_before_digest=before.registry.digest(),
            previous_head_sha=old_head,
        )
    else:
        plan = plan_registry_transition(
            before.registry, candidate, expected_before_digest=before.registry.digest()
        )
    if plan.after_registry != after.registry:
        raise ValueError("ordinary registry history transition differs")
    return None


def observe_retained_lease_history(
    api: GitObjectReadApi,
    *,
    snapshot: RegistryRefSnapshot,
    expected_root_oid: str,
) -> RegistryLeaseHistory:
    """GET-only history walk to a pinned empty v2 root, including old ref tips.

    Retained branches must remain present at the exact final registered HEAD.
    An ordinary enrollment or a verified same-epoch head advance remains valid,
    but arbitrary branch naming or unverified historical commits do not
    establish a retained epoch. A bounded history failure is HOLD, not absence.
    """
    root = _sha(expected_root_oid, "expected registry root")
    if (
        type(snapshot) is not RegistryRefSnapshot
        or type(snapshot.registry) is not CoordinatorRegistry
        or snapshot.registry.schema_version != REGISTRY_V2
        or snapshot.registry.repository != snapshot.repository
        or snapshot.registry.digest() != snapshot.registry_digest
        or snapshot.ref_readback_verified is not True
        or snapshot.authoritative_registry_established is not False
        or snapshot.task_registry_complete is not False
        or snapshot.cleanup_authorized is not False
    ):
        raise ValueError("history requires a native pinned v2 Registry snapshot")
    tip = _sha(snapshot.ref_oid, "registry history tip")
    ref = validate_coordination_ref(snapshot.ref_name)

    def source() -> tuple[int, str]:
        identity = _repository_state(api, snapshot.repository)
        if identity[1] != snapshot.repository_node_id or _commit_ref(api, ref) != tip:
            raise ValueError("registry history source drifted")
        return identity

    first = source()
    reader = GitHubRegistryObjectReader(
        api,
        expected_repository=snapshot.repository,
        registry_path="coordination/registry.json",
    )
    chain: list[_HistoryCommit] = []
    seen: set[str] = set()
    current = tip
    for _ in range(_MAX_REGISTRY_COMMITS):
        if current in seen:
            raise ValueError("registry history contains a cycle")
        seen.add(current)
        commit = _read_commit(api, reader, repository=snapshot.repository, oid=current)
        chain.append(commit)
        if commit.parent is None:
            if commit.oid != root or commit.registry.entries:
                raise ValueError("registry history does not end at pinned empty root")
            from tools.github_coordination_terminal_history import TERMINAL_PREFIX

            if commit.message.startswith((_PREFIX, TERMINAL_PREFIX)):
                raise ValueError(
                    "empty registry root cannot contain a transition witness"
                )
            break
        if current == root:
            raise ValueError("pinned registry root has a parent")
        current = commit.parent
    else:
        raise ValueError("registry history exceeds bounded commit count")
    if chain[0].registry != snapshot.registry:
        raise ValueError("registry history tip payload differs from snapshot")
    chain.reverse()
    retained: list[RetainedLeaseEpoch] = []
    branches: dict[str, str] = {}
    for before, after in zip(chain, chain[1:]):
        epoch = _verify_edge(api, before, after, expected_root_oid=root)
        if epoch is None:
            continue
        branch = epoch.projection.status.lease_branch
        assert branch is not None
        if branch in branches:
            raise ValueError("retained lease branch repeated in history")
        branches[branch] = _sha(
            epoch.projection.status.head_sha, "retained branch head"
        )
        retained.append(epoch)
    if any(
        entry.status.lease_branch in branches for entry in snapshot.registry.entries
    ):
        raise ValueError("retained branch overlaps current registry fence")
    for _ in range(2):
        for branch, head in branches.items():
            if _commit_ref(api, f"refs/heads/{branch}") != head:
                raise ValueError("retained lease branch tip differs from history")
        if source() != first:
            raise ValueError("registry history identity drifted")
    return RegistryLeaseHistory(
        registry_oid=tip,
        registry_digest=snapshot.registry_digest,
        root_oid=root,
        commit_oids=tuple(x.oid for x in chain),
        retained=tuple(retained),
    )


__all__ = [
    "RegistryLeaseHistory",
    "RetainedLeaseEpoch",
    "observe_retained_lease_history",
    "render_rollover_history_message",
]
