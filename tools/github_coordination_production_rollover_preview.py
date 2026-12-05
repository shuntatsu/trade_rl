"""Production GET-only preparation; no epoch grant, object creation or dispatch.

Combine fixed-owner HTTPS, canonical registry/history, all-visible inventory,
bounded run censuses and local Git source conservation. The result is still
HOLD: neither historical completeness nor a cross-resource atomic snapshot
can be inferred. The candidate commit must already be visible as a Git object;
this module does not upload it or change any ref.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from tools.agent_repo.coordination.leases import LeaseRecord, _utc_us, lease_branch_name
from tools.agent_repo.coordination.model import ExecutionMode, TaskPacket
from tools.agent_repo.coordination.registry import REGISTRY_V2
from tools.branch_hygiene import BranchInfo, GitHubApi
from tools.github_coordination_cooperative_bootstrap import (
    OWNER_ID,
    OWNER_LOGIN,
    REGISTRY_PATH,
    REGISTRY_REF,
    REPOSITORY,
    REPOSITORY_ID,
    REPOSITORY_NODE_ID,
)
from tools.github_coordination_cooperative_enrollment import _require_registry_tree
from tools.github_coordination_expired_rollover import (
    ExpiredRolloverPreview,
    _digest,
    preview_expired_rollover,
)
from tools.github_coordination_lease_history import observe_retained_lease_history
from tools.github_coordination_production_workflow_history import (
    _ProductionHistoryReadApi,
)
from tools.github_coordination_registry_snapshot import (
    RegistryRefSnapshot,
    _ref_state,
    observe_registry_snapshot,
)
from tools.github_coordination_rollover_http import _COMMENTS, _ISSUE, _allowed_read
from tools.github_coordination_rollover_source import (
    RolloverSourceProof,
    TreeEntry,
    _git,
    verify_rollover_source,
)
from tools.github_coordination_workflow_history import (
    _FENCE,
    observe_fenced_workflow_history,
)
from tools.github_work_inventory import (
    _MAX_BULK_COMMENT_PAGES,
    GitHubWorkApi,
    build_inventory,
)
from tools.github_workflow_attempts import _mapping, _sha

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_CENSUS_BRANCHES = 32


def _clock() -> datetime:
    return datetime.now(UTC)


class _ProductionRolloverReadApi(_ProductionHistoryReadApi):
    """Only the GET paths needed for the existing inventory/history producers."""

    def _allowed(self, suffix: str, query: dict[str, str] | None) -> bool:
        if suffix == "issues/comments":
            return (
                type(query) is dict
                and set(query) == {"sort", "direction", "per_page", "page"}
                and query["sort"] == "created"
                and query["direction"] == "asc"
                and query["per_page"] == "100"
                and query["page"]
                in {str(n) for n in range(1, _MAX_BULK_COMMENT_PAGES + 1)}
            )
        if super()._allowed(suffix, query):
            return True
        if not _allowed_read(suffix, query):
            return False
        if suffix == "actions/runs":
            # The extra permission is for global active/recent inventory, not
            # arbitrary branch censuses. Each census uses its own bound reader.
            return query is not None and "branch" not in query
        if suffix.startswith("git/ref/heads/"):
            branch = suffix.removeprefix("git/ref/heads/")
            if branch == "main":
                return query is None
            match = _FENCE.fullmatch(branch)
            if match is None:
                return False
            task, epoch, owner = match.groups()
            try:
                return (
                    owner == OWNER_LOGIN
                    and lease_branch_name(task, int(epoch), owner) == branch
                    and query is None
                )
            except ValueError:
                return False
        return (
            suffix in ("branches", "pulls", "issues")
            or _ISSUE.fullmatch(suffix) is not None
            or _COMMENTS.fullmatch(suffix) is not None
        )

    def _request_json(
        self, method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> Any:
        if (
            type(method) is not str
            or method != "GET"
            or type(suffix) is not str
            or (
                query is not None
                and (
                    type(query) is not dict
                    or any(
                        type(k) is not str or type(v) is not str
                        for k, v in query.items()
                    )
                )
            )
        ):
            raise ValueError(
                "production rollover preview permits only exact native GET"
            )
        if suffix in (
            "branches",
            "pulls",
            "issues",
            "issues/comments",
        ) or _COMMENTS.fullmatch(suffix):
            result = self._read_response(suffix, query=query)
            if type(result) is not list or len(result) > 100:
                raise ValueError("production rollover roster page malformed")
            return result
        if suffix == "actions/runs" and query is not None and "branch" not in query:
            # Global inventory responses must not populate the branch-specific
            # list of admitted run/attempt routes.
            return self._get(suffix, query=query)
        return super()._request_json(method, suffix, query=query)


class _InventoryReader(GitHubApi):
    def __init__(self, api: _ProductionRolloverReadApi) -> None:
        super().__init__(
            repository=REPOSITORY, token="", api_url="https://api.github.com"
        )
        self._api = api

    def _request_json(
        self,
        method: str,
        suffix: str,
        *,
        query: dict[str, str] | None = None,
        body: dict[str, Any] | None = None,
    ) -> Any:
        if body is not None:
            raise ValueError("production rollover inventory forbids write bodies")
        return self._api._request_json(method, suffix, query=query)

    def delete_branches_with_leases(self, branches: Sequence[BranchInfo]) -> None:
        raise ValueError("production rollover inventory is read-only")


class _Inventory(GitHubWorkApi):
    def __init__(self, api: _ProductionRolloverReadApi) -> None:
        self.repository = REPOSITORY
        self._reader = _InventoryReader(api)


@dataclass(frozen=True)
class ProductionRolloverPreview:
    preview: ExpiredRolloverPreview
    source_proof: RolloverSourceProof
    inventory_sha256: str
    workflow_history_sha256: str
    workflow_run_count: int
    workflow_attempt_count: int
    workflow_job_count: int
    workflow_artifact_count: int
    retained_branches: tuple[str, ...]
    historical_roster_complete: bool = field(default=False, init=False)
    production_dispatch_authorized: bool = field(default=False, init=False)


def _pinned_tree(
    api: _ProductionRolloverReadApi,
    repo: Path,
    oid: str,
    *,
    parents: tuple[str, ...] | None = None,
) -> str:
    """Compare exact remote metadata with independently read local Git objects."""
    row = _mapping(api._request_json("GET", f"git/commits/{oid}"), "pinned commit")
    if _sha(row.get("sha"), "commit OID") != oid:
        raise ValueError("production rollover commit identity differs")
    tree = _sha(_mapping(row.get("tree"), "commit tree").get("sha"), "tree OID")
    raw_parents = row.get("parents")
    if type(raw_parents) is not list or len(raw_parents) > 64:
        raise ValueError("production rollover commit parents malformed")
    observed = tuple(
        _sha(_mapping(p, "commit parent").get("sha"), "parent OID") for p in raw_parents
    )
    if len(set(observed)) != len(observed) or oid in observed:
        raise ValueError("production rollover duplicate or cyclic parents")
    if (
        _git(repo, "cat-file", "-t", oid).strip() != b"commit"
        or _git(repo, "rev-parse", oid + "^{tree}").decode("ascii").strip() != tree
        or tuple(_git(repo, "show", "-s", "--format=%P", oid).decode("ascii").split())
        != observed
        or (parents is not None and observed != parents)
    ):
        raise ValueError("production rollover remote/local commit pins differ")
    return tree


def _history_counts(histories: tuple[dict[str, Any], ...]) -> tuple[int, int, int, int]:
    runs: set[int] = set()
    jobs: set[int] = set()
    artifacts: set[int] = set()
    nodes: set[str] = set()
    attempts = 0
    for history in histories:
        for run in history["runs"]:
            if run["run_id"] in runs:
                raise ValueError("workflow run repeated across epoch censuses")
            runs.add(run["run_id"])
            for attempt in run["attempts"]:
                attempts += 1
                for job in attempt["jobs"]:
                    if job["id"] in jobs:
                        raise ValueError("workflow job repeated across epoch censuses")
                    jobs.add(job["id"])
            for art in run["artifacts"]:
                if art["id"] in artifacts or art["node_id"] in nodes:
                    raise ValueError("artifact repeated across epoch censuses")
                artifacts.add(art["id"])
                nodes.add(art["node_id"])
    return len(runs), attempts, len(jobs), len(artifacts)


def preview_production_expired_rollover(
    token: str,
    *,
    previous_packet: TaskPacket,
    expected_registry_oid: str,
    expected_registry_root_oid: str,
    expected_main_sha: str,
    expected_head_sha: str,
    expected_epoch: int,
    candidate_head_sha: str,
    source_repository: Path,
    resolutions: dict[str, TreeEntry | None],
) -> ProductionRolloverPreview:
    """Prepare a same-owner main-advance rollover without writing anything.

    Requires the prior Task contract, explicit immutable pins and a local Git
    object store. All visible retained epochs are censused at their final
    registered HEAD; older HEAD runs, excessive histories or missing evidence
    refuse rather than being silently omitted. Both full inventories and
    visible workflow histories are compared around the existing HOLD planner.
    Local UTC observation is prospective; no server clock fence is asserted.
    """
    if (
        type(previous_packet) is not TaskPacket
        or previous_packet.execution_mode is not ExecutionMode.WRITE
        or type(source_repository) is not type(Path())
        or type(resolutions) is not dict
        or type(expected_epoch) is not int
        or not 1 <= expected_epoch < 10**19 - 1
    ):
        raise ValueError(
            "production rollover requires native Task and exact source pins"
        )
    registry_oid = _sha(expected_registry_oid, "expected registry")
    root = _sha(expected_registry_root_oid, "expected registry root")
    main = _sha(expected_main_sha, "expected main")
    old = _sha(expected_head_sha, "expected lease HEAD")
    candidate = _sha(candidate_head_sha, "candidate HEAD")
    base = _sha(previous_packet.base_sha, "prior base")
    if len({main, old, candidate}) != 3 or base == main:
        raise ValueError(
            "production rollover requires an actual main advance and merge"
        )
    branch = lease_branch_name(previous_packet.task_id, expected_epoch, OWNER_LOGIN)
    pins = dict(resolutions)
    api = _ProductionRolloverReadApi(token, branch=branch)
    initial_time = _utc_us(_clock())

    def registry() -> RegistryRefSnapshot:
        if _ref_state(api, REGISTRY_REF) != registry_oid:
            raise ValueError("production rollover registry pin differs")
        snapshot = observe_registry_snapshot(
            api,
            expected_repository=REPOSITORY,
            ref_name=REGISTRY_REF,
            registry_path=REGISTRY_PATH,
            expected_repository_identity=(REPOSITORY_ID, REPOSITORY_NODE_ID),
        )
        if (
            snapshot.ref_oid != registry_oid
            or snapshot.registry.schema_version != REGISTRY_V2
        ):
            raise ValueError("production rollover requires pinned v2 registry")
        _require_registry_tree(api, registry_oid, snapshot.registry.canonical_bytes())
        return snapshot

    api.identity()
    snapshot = registry()
    matches = [
        e
        for e in snapshot.registry.entries
        if e.status.task_id == previous_packet.task_id
    ]
    if len(matches) != 1:
        raise ValueError("production rollover Task is missing or ambiguous")
    entry = matches[0]
    status, timing = entry.status, entry.lease_timing
    if (
        status.owner != OWNER_LOGIN
        or status.lease_epoch != expected_epoch
        or status.lease_branch != branch
        or status.head_sha != old
        or status.task_revision != previous_packet.task_revision
        or status.task_contract_digest != previous_packet.contract_digest()
        or status.base_sha != base
        or entry.issue_number != previous_packet.parent_issue
        or timing is None
        or initial_time < timing.expires_us
    ):
        raise ValueError("production rollover predecessor differs or is not expired")
    lease = LeaseRecord(
        task_id=status.task_id,
        task_revision=status.task_revision,
        task_contract_digest=status.task_contract_digest,
        base_sha=base,
        owner=OWNER_LOGIN,
        epoch=expected_epoch,
        lease_branch=branch,
        head_sha=old,
        last_heartbeat_at=_EPOCH + timedelta(microseconds=timing.heartbeat_us),
        expires_at=_EPOCH + timedelta(microseconds=timing.expires_us),
        ttl_seconds=(timing.expires_us - timing.heartbeat_us) / 1_000_000,
    )

    def source() -> RolloverSourceProof:
        _pinned_tree(api, source_repository, base)
        old_tree = _pinned_tree(api, source_repository, old)
        main_tree = _pinned_tree(api, source_repository, main)
        candidate_tree = _pinned_tree(
            api, source_repository, candidate, parents=(old, main)
        )
        for head in (old, main):
            _git(source_repository, "merge-base", "--is-ancestor", base, head)
        return verify_rollover_source(
            source_repository,
            previous_packet,
            expected_task_digest=status.task_contract_digest,
            old_tree=old_tree,
            main_tree=main_tree,
            candidate_tree=candidate_tree,
            resolutions=pins,
        )

    def ref_pins() -> None:
        if (
            _ref_state(api, REGISTRY_REF) != registry_oid
            or _ref_state(api, "refs/heads/main") != main
            or _ref_state(api, "refs/heads/" + branch) != old
        ):
            raise ValueError("production rollover source ref pins differ")

    ref_pins()
    source_proof = source()
    history = observe_retained_lease_history(
        api, snapshot=snapshot, expected_root_oid=root
    )
    retained: dict[str, str] = {}
    for epoch in history.retained:
        prior = epoch.projection.status
        if prior.owner != OWNER_LOGIN or prior.lease_branch is None:
            raise ValueError("production rollover retained owner fence differs")
        retained[prior.lease_branch] = _sha(prior.head_sha, "retained HEAD")
    if 1 + len(retained) > _MAX_CENSUS_BRANCHES:
        raise ValueError("production rollover epoch census bound exceeded")

    def inventory() -> dict[str, Any]:
        return build_inventory(
            _Inventory(api),
            include_closed_issues=True,
            include_workflow_refs=True,
            bulk_comments=True,
        )

    def census() -> tuple[dict[str, Any], ...]:
        result = []
        for name, head in ((branch, old), *sorted(retained.items())):
            reader = (
                api if name == branch else _ProductionHistoryReadApi(token, branch=name)
            )
            reader.identity()
            result.append(
                observe_fenced_workflow_history(
                    reader,
                    repository=REPOSITORY,
                    repository_id=REPOSITORY_ID,
                    repository_node_id=REPOSITORY_NODE_ID,
                    branch=name,
                    head_sha=head,
                )
            )
            reader.identity()
        return tuple(result)

    before_inventory = inventory()
    before_history = census()
    counts = _history_counts(before_history)
    now = _clock()
    if _utc_us(now) < initial_time:
        raise ValueError("production rollover owner observation clock regressed")
    preview = preview_expired_rollover(
        snapshot,
        lease,
        before_inventory,
        previous_packet=previous_packet,
        expected_main_sha=main,
        candidate_head_sha=candidate,
        attempts=before_history[0]["latest_attempts"],
        artifacts=before_history[0]["artifact_observations"],
        now=now,
        expected_projection_publisher_id=OWNER_ID,
        api=api,
        expected_registry_root_oid=root,
    )
    if census() != before_history or inventory() != before_inventory:
        raise ValueError("production rollover inventory or workflow census changed")
    if (
        observe_retained_lease_history(api, snapshot=snapshot, expected_root_oid=root)
        != history
    ):
        raise ValueError("production rollover retained history changed")
    if registry() != snapshot or source() != source_proof:
        raise ValueError("production rollover registry or local source changed")
    api.identity()
    ref_pins()
    final_time = _utc_us(_clock())
    new_timing = preview.after_projection.lease_timing
    if new_timing is None or not _utc_us(now) <= final_time < new_timing.expires_us:
        raise ValueError(
            "production rollover prospective lease time regressed or expired"
        )
    return ProductionRolloverPreview(
        preview,
        source_proof,
        _digest(before_inventory),
        _digest(before_history),
        *counts,
        tuple(sorted(retained)),
    )


__all__ = ["ProductionRolloverPreview", "preview_production_expired_rollover"]
