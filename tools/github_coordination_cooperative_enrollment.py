"""Authenticated production enrollment preview, without any ref mutation.

Reuse the integrated trusted-owner identity/HTTPS reader and the canonical
enrollment planner. This slice verifies a proposed direct-child registry
commit but cannot dispatch CAS, publish an Issue comment, grant authority,
or establish complete roster or server-clock guarantees.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from tools.agent_repo.coordination.github_state import TaskStatusRecord
from tools.agent_repo.coordination.leases import (
    LeaseRecord,
    LeaseTiming,
    _utc_us,
    lease_branch_name,
)
from tools.agent_repo.coordination.model import TaskPacket
from tools.agent_repo.coordination.registry import (
    REGISTRY_V2,
    CoordinatorRegistry,
    parse_registry_bytes,
)
from tools.github_coordination_cooperative_bootstrap import (
    _REPO_URL,
    REGISTRY_PATH,
    REGISTRY_REF,
    REPOSITORY,
    REPOSITORY_ID,
    REPOSITORY_NODE_ID,
    _BootstrapApi,
    _git_oid,
)
from tools.github_coordination_enrollment_audit import (
    EnrollmentAudit,
    _audit_task_enrollment,
    _plan_enrollment_transition,
    _read_state,
    _ReadState,
    _require_first_parent_ancestry,
    _text,
)
from tools.github_coordination_ref_cas import _mapping, _sha
from tools.github_coordination_registry_reader import (
    GitHubRegistryObjectReader,
    GitObjectReadApi,
)
from tools.github_workflow_ref_guard import _valid_branch_name


class _EnrollmentReadApi:
    """Production GET/GraphQL-read transport bound to one concrete Task source."""

    def __init__(self, token: str, *, issue_number: int, lease_branch: str) -> None:
        if type(issue_number) is not int or issue_number < 1:
            raise ValueError("enrollment requires one concrete Issue")
        if (
            type(lease_branch) is not str
            or not re.fullmatch(
                r"agent/[A-Za-z0-9._-]+/e[0-9]+-[A-Za-z0-9._-]+", lease_branch
            )
            or not _valid_branch_name(lease_branch)
        ):
            raise ValueError("enrollment requires a canonical fenced agent branch")
        self._source_paths = (
            f"issues/{issue_number}",
            f"git/ref/heads/{lease_branch}",
        )
        self._reader = _BootstrapApi(token)

    def _request_json(
        self, method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> dict[str, Any]:
        if type(method) is not str or method != "GET" or type(suffix) is not str:
            raise ValueError("enrollment preview allows only exact GET paths")
        if suffix in self._source_paths:
            if query is not None:
                raise ValueError("enrollment source GET has no query parameters")
            return _mapping(
                self._reader._request(f"{_REPO_URL}/{suffix}"), "enrollment source"
            )
        return self._reader._request_json(method, suffix, query=query)

    def identity(self) -> None:
        self._reader.identity()

    def require_registry_oid(self, expected: str) -> None:
        if (
            self._reader.registry_rest_oid() != expected
            or self._reader.registry_graphql_oid() != expected
        ):
            raise ValueError("production registry ref differs from expected OID")


def _registry_tree(raw: bytes) -> tuple[str, str, str]:
    blob = _git_oid(b"blob", raw)
    sub = _git_oid(b"tree", b"100644 registry.json\0" + bytes.fromhex(blob))
    root = _git_oid(b"tree", b"40000 coordination\0" + bytes.fromhex(sub))
    return blob, sub, root


def _require_registry_tree(
    api: GitObjectReadApi,
    oid: str,
    raw: bytes,
    *,
    parent: str | None = None,
    root_repository: str = REPOSITORY,
) -> None:
    """Check the exact registry-only tree; a candidate must be one direct child."""
    blob, sub, root = _registry_tree(raw)
    commit = api._request_json("GET", f"git/commits/{oid}")
    parents = commit.get("parents")
    if (
        commit.get("sha") != oid
        or _mapping(commit.get("tree"), "registry commit tree").get("sha") != root
        or type(parents) is not list
        or len(parents) > 1
    ):
        raise ValueError("registry commit must have the canonical registry-only tree")
    observed = [
        _sha(
            _mapping(row, "registry parent").get("sha"),
            "registry parent",
            allow_zero=False,
        )
        for row in parents
    ]
    if (
        not observed
        and parent is None
        and raw
        != CoordinatorRegistry(
            root_repository, schema_version=REGISTRY_V2
        ).canonical_bytes()
    ):
        raise ValueError("parentless registry must be the canonical empty bootstrap")
    if oid in observed or (parent is not None and observed != [parent]):
        raise ValueError("candidate must be a direct child of expected registry")
    tree = api._request_json("GET", f"git/trees/{root}", query={"recursive": "1"})
    rows = tree.get("tree")
    if (
        tree.get("sha") != root
        or tree.get("truncated") is not False
        or type(rows) is not list
        or len(rows) != 2
    ):
        raise ValueError("registry tree must contain exactly the registry")
    expected = {
        "coordination": ("040000", "tree", sub),
        REGISTRY_PATH: ("100644", "blob", blob),
    }
    for raw_row in rows:
        row = _mapping(raw_row, "registry tree entry")
        path = row.get("path")
        if type(path) is not str or path not in expected:
            raise ValueError("registry tree path is unexpected or duplicated")
        fields = (row.get("mode"), row.get("type"), row.get("sha"))
        if fields != expected.pop(path):
            raise ValueError("registry tree entry differs")
        if path == REGISTRY_PATH and (
            type(row.get("size")) is not int or row["size"] != len(raw)
        ):
            raise ValueError("registry blob length differs")


def _clock() -> datetime:
    """Owner-terminal UTC observation; not an atomic GitHub clock fence."""
    return datetime.now(UTC)


@dataclass(frozen=True)
class CooperativeEnrollmentPreview:
    """Read-only evidence for the future CAS path, not a persistence receipt."""

    audit: EnrollmentAudit
    candidate_oid: str | None
    candidate_tree_oid: str
    candidate_commit_verified: bool
    observed_at_us: int


@dataclass(frozen=True)
class _PreparedEnrollment:
    api: _EnrollmentReadApi
    source: _ReadState
    before: CoordinatorRegistry
    preview: CooperativeEnrollmentPreview
    previous_head_sha: str | None = None

    def require_clock(self, minimum_us: int) -> int:
        finished = _clock()
        observed_us = _utc_us(finished)
        if observed_us < minimum_us:
            raise ValueError("owner clock regressed during enrollment")
        rebuilt = _plan_enrollment_transition(
            self.before,
            self.preview.audit.projection,
            expected_before_digest=self.preview.audit.registry_digest,
            observed_at=finished,
            previous_head_sha=self.previous_head_sha,
        )
        if rebuilt != self.preview.audit.plan:
            raise ValueError("registry transition changed")
        return observed_us

    def require_source(self, expected_oid: str) -> None:
        self.api.identity()
        projection = self.preview.audit.projection
        branch = projection.status.lease_branch
        assert branch is not None
        if (
            _read_state(
                self.api,
                repository=REPOSITORY,
                issue_number=projection.issue_number,
                lease_branch=branch,
            )
            != self.source
        ):
            raise ValueError("production enrollment source changed")
        self.api.require_registry_oid(expected_oid)


def _prepare_cooperative_enrollment(
    token: str,
    *,
    packet: TaskPacket,
    lease: LeaseRecord,
    status: TaskStatusRecord,
    expected_issue_node_id: str,
    expected_oid: str,
    candidate_oid: str | None = None,
    expected_previous_head_sha: str | None = None,
) -> _PreparedEnrollment:
    """Plan or validate one production Task transition without dispatch.

    The expected registry must already exist and be durable v2. A caller may
    use the returned plan's canonical bytes to prepare immutable Git objects
    separately; supplying an existing candidate verifies its exact tree and
    direct parent. Re-read identity, source and both ref observations after
    the final object read. No read-only observation authorizes a write.
    """
    if (
        type(packet) is not TaskPacket
        or type(lease) is not LeaseRecord
        or type(status) is not TaskStatusRecord
    ):
        raise ValueError("Task, lease and status must use native contracts")
    if type(packet.parent_issue) is not int or packet.parent_issue < 1:
        raise ValueError("Task requires a concrete parent Issue")
    if lease.lease_branch != lease_branch_name(lease.task_id, lease.epoch, lease.owner):
        raise ValueError("lease branch differs from its fence")
    issue_node = _text(expected_issue_node_id, "expected Issue node ID")
    before_oid = _sha(expected_oid, "expected registry OID", allow_zero=False)
    after_oid = (
        None
        if candidate_oid is None
        else _sha(candidate_oid, "candidate OID", allow_zero=False)
    )
    previous_head = (
        None
        if expected_previous_head_sha is None
        else _sha(expected_previous_head_sha, "previous lease HEAD", allow_zero=False)
    )
    if after_oid == before_oid:
        raise ValueError("candidate must differ from expected registry")
    timing = LeaseTiming.from_lease(lease)
    started = _clock()
    if not timing.is_current(started):
        raise ValueError("candidate lease is expired or not yet current")

    api = _EnrollmentReadApi(
        token, issue_number=packet.parent_issue, lease_branch=lease.lease_branch
    )
    api.identity()
    source = _read_state(
        api,
        repository=REPOSITORY,
        issue_number=packet.parent_issue,
        lease_branch=lease.lease_branch,
    )
    if source.repository != (REPOSITORY_ID, REPOSITORY_NODE_ID):
        raise ValueError("production repository identity differs")
    api.require_registry_oid(before_oid)
    audit = _audit_task_enrollment(
        api,
        packet=packet,
        lease=lease,
        status=status,
        repository=REPOSITORY,
        registry_ref=REGISTRY_REF,
        registry_path=REGISTRY_PATH,
        expected_issue_node_id=issue_node,
        now=started,
        _expected_source=source,
        _expected_previous_head_sha=previous_head,
    )
    if (
        audit.registry_oid != before_oid
        or audit.plan.after_registry.schema_version != REGISTRY_V2
    ):
        raise ValueError(
            "production enrollment requires the expected durable v2 registry"
        )
    reader = GitHubRegistryObjectReader(
        api, expected_repository=REPOSITORY, registry_path=REGISTRY_PATH
    )
    before_raw = reader.read_registry_bytes(REPOSITORY, before_oid)
    before = parse_registry_bytes(before_raw)
    if before.schema_version != REGISTRY_V2 or before.digest() != audit.registry_digest:
        raise ValueError("before registry differs from source audit")
    _require_registry_tree(api, before_oid, before_raw)

    after_raw = audit.plan.after_registry.canonical_bytes()
    if after_oid is not None:
        if reader.read_registry_bytes(REPOSITORY, after_oid) != after_raw:
            raise ValueError("candidate registry differs from exact transition")
        _require_registry_tree(api, after_oid, after_raw, parent=before_oid)
    if previous_head is not None:
        _require_first_parent_ancestry(api, previous_head, source.branch_sha)
    api.identity()
    if (
        _read_state(
            api,
            repository=REPOSITORY,
            issue_number=packet.parent_issue,
            lease_branch=lease.lease_branch,
        )
        != source
    ):
        raise ValueError("production enrollment source changed during final readback")
    api.require_registry_oid(before_oid)
    finished = _clock()
    if _utc_us(finished) < _utc_us(started):
        raise ValueError("owner clock regressed during enrollment preview")
    rebuilt = _plan_enrollment_transition(
        before,
        audit.projection,
        expected_before_digest=audit.registry_digest,
        observed_at=finished,
        previous_head_sha=previous_head,
    )
    if rebuilt != audit.plan:
        raise ValueError("registry plan changed during final preview")
    preview = CooperativeEnrollmentPreview(
        audit=audit,
        candidate_oid=after_oid,
        candidate_tree_oid=_registry_tree(after_raw)[2],
        candidate_commit_verified=after_oid is not None,
        observed_at_us=_utc_us(finished),
    )

    return _PreparedEnrollment(api, source, before, preview, previous_head)


def preview_cooperative_enrollment(
    token: str,
    *,
    packet: TaskPacket,
    lease: LeaseRecord,
    status: TaskStatusRecord,
    expected_issue_node_id: str,
    expected_oid: str,
    candidate_oid: str | None = None,
    expected_previous_head_sha: str | None = None,
) -> CooperativeEnrollmentPreview:
    """Plan or validate one production Task transition without dispatch."""
    return _prepare_cooperative_enrollment(
        token,
        packet=packet,
        lease=lease,
        status=status,
        expected_issue_node_id=expected_issue_node_id,
        expected_oid=expected_oid,
        candidate_oid=candidate_oid,
        expected_previous_head_sha=expected_previous_head_sha,
    ).preview


__all__ = ["CooperativeEnrollmentPreview", "preview_cooperative_enrollment"]
