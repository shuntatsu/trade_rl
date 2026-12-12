"""Single-attempt expired rollover transaction, isolated/disposable only.

The existing production HOLD is not a write grant. The disposable transaction
exercises the actual mutation protocol and durable journal; it never authorizes
production leases. A separate source-authenticated production adapter and
trusted historical reconciliation must be reviewed before a production route
can be enabled. Do not retry or roll back uncertain dispatches.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from tools.agent_repo.coordination.leases import LeaseRecord, LeaseTiming, _utc_us
from tools.github_coordination_cooperative_bootstrap import REGISTRY_REF, REPOSITORY
from tools.github_coordination_cooperative_projection import (
    _open_journal_directory,
    _read_projection_journal,
)
from tools.github_coordination_cooperative_transaction import (
    _canonical_record,
    _file_identity,
    _record,
)
from tools.github_coordination_disposable_e2e import (
    _reject_duplicate_keys,
    _reject_nonfinite_json_constant,
)
from tools.github_coordination_expired_rollover import (
    ExpiredRolloverPreview,
    _require_native_issue_identity,
    inspect_expired_rollover,
    preview_expired_rollover,
    verify_expired_rollover_candidate,
)
from tools.github_coordination_lease_history import (
    observe_retained_lease_history,
    render_rollover_history_message,
)
from tools.github_coordination_registry_reader import GitObjectReadApi
from tools.github_coordination_registry_snapshot import RegistryRefSnapshot
from tools.github_lease_reconciliation import _inspect_visible_registry, _sha
from tools.github_workflow_ref_guard import (
    _validated_branch_names,
    valid_repository_full_name,
)

_ZERO = "0" * 40
_MAX_JOURNAL = 1024 * 1024
_POLICY_EVIDENCE_SCHEMA = "cooperative_rollover_policy_evidence_v3"
_ROLLOVER_POLICY = "authenticated_owner_exact_expired_rollover_v1"
_PREPARED_ARCHIVE_PREFIX = "abandoned-prepared-rollover-"
_PREPARED_ARCHIVE = re.compile(
    r"abandoned-prepared-rollover-([0-9a-f]{40})-([0-9a-f]{64})\.jsonl"
)
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_STAGES = (
    "PREPARED",
    "REF-DISPATCH-INTENT",
    "REF-ACKNOWLEDGED",
    "REF-VERIFIED",
    "PROJECTION-DISPATCH-INTENT",
    "PROJECTION-ACKNOWLEDGED",
    "VERIFIED",
)
_FLAGS = {
    "disposable_test_only": True,
    "authoritative_registry_established": False,
    "task_registry_complete": False,
    "lease_reassignment_authorized": False,
    "cleanup_authorized": False,
    "retry_authorized": False,
    "rollback_authorized": False,
    "server_clock_fence_verified": False,
    "server_comment_cas_verified": False,
}


class RolloverReconciliationRequired(RuntimeError):
    """A dispatch may have taken effect; inspect, never resend or roll back."""


@dataclass(frozen=True)
class RolloverRefs:
    registry: str | None
    main: str | None
    old: str | None
    new: str | None


class _RolloverTransport(GitObjectReadApi, Protocol):
    """Transport contract; a fakeable implementation is not authentication."""

    def require_identity(self, preview: ExpiredRolloverPreview) -> None: ...
    def observe_refs(self, preview: ExpiredRolloverPreview) -> RolloverRefs: ...
    def inventory(self) -> dict[str, Any]: ...
    def dispatch_refs(
        self, preview: ExpiredRolloverPreview, candidate_oid: str
    ) -> str: ...
    def dispatch_projection(self, preview: ExpiredRolloverPreview) -> int: ...


class DisposableRolloverTransport(_RolloverTransport, Protocol):
    def require_no_visible_runs(self, branches: tuple[str, ...]) -> None: ...


def _clock() -> datetime:
    return datetime.now(UTC)


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _require_target(preview: ExpiredRolloverPreview, candidate_oid: str) -> str:
    if type(preview) is not ExpiredRolloverPreview:
        raise ValueError("transaction requires native rollover preview")
    repository = preview.repository
    if (
        not valid_repository_full_name(repository)
        or repository.casefold() == REPOSITORY.casefold()
        or not repository.casefold().endswith("-coordination-disposable")
        or preview.registry_ref != REGISTRY_REF
    ):
        raise ValueError(
            "rollover mutation/inspection requires explicitly disposable repository"
        )
    _sha(preview.expected_registry_root_oid, "pinned registry root")
    before = _sha(preview.before_oid, "before registry OID")
    after = _sha(candidate_oid, "candidate registry OID")
    if before == after:
        raise ValueError("rollover candidate must differ from predecessor")
    return after


def rollover_ref_update_variables(
    preview: ExpiredRolloverPreview, candidate_oid: str
) -> dict[str, Any]:
    """Exact four-ref transaction: two compare-only guards and two changes.

    GitHub updateRefs defines atomic beforeOid checks. The two no-op guards
    must still be proven in real disposable E2E before production use.
    """
    _require_target(preview, candidate_oid)
    return _ref_update_variables(preview, candidate_oid)


def _ref_update_variables(
    preview: ExpiredRolloverPreview, candidate_oid: str
) -> dict[str, Any]:
    """Private payload builder; caller must establish its separate target policy."""
    if (
        type(preview) is not ExpiredRolloverPreview
        or preview.registry_ref != REGISTRY_REF
    ):
        raise ValueError("rollover requires native preview and canonical registry ref")
    after = _sha(candidate_oid, "candidate registry OID")
    before = _sha(preview.before_oid, "before registry OID")
    if before == after:
        raise ValueError("rollover candidate must differ from predecessor")
    old = preview.before_projection.status
    new = preview.after_projection.status
    old_head = _sha(old.head_sha, "old lease HEAD")
    main = _sha(new.base_sha, "new main")
    new_head = _sha(new.head_sha, "new lease HEAD")
    if (
        old.lease_branch is None
        or new.lease_branch is None
        or old.lease_branch == new.lease_branch
        or new.head_sha != preview.candidate_head_sha
    ):
        raise ValueError("rollover ref fence differs")
    old_ref = "refs/heads/" + old.lease_branch
    new_ref = "refs/heads/" + new.lease_branch
    refs = (
        ("refs/heads/main", main, main),
        (old_ref, old_head, old_head),
        (new_ref, _ZERO, new_head),
        (REGISTRY_REF, preview.before_oid, after),
    )
    if len({name for name, _, _ in refs}) != len(refs):
        raise ValueError("rollover ref names collide")
    return {
        "input": {
            "repositoryId": preview.repository_node_id,
            "clientMutationId": f"coordination-rollover:{preview.before_oid}:{after}",
            "refUpdates": [
                {"name": name, "beforeOid": before, "afterOid": end, "force": False}
                for name, before, end in refs
            ],
        }
    }


def _intent(preview: ExpiredRolloverPreview, candidate_oid: str) -> dict[str, Any]:
    _require_target(preview, candidate_oid)
    return _transaction_intent(preview, candidate_oid)


def _transaction_intent(
    preview: ExpiredRolloverPreview,
    candidate_oid: str,
    *,
    schema: str = "disposable_expired_rollover_intent_v1",
) -> dict[str, Any]:
    _require_native_issue_identity(preview.issue_identity)
    refs = _ref_update_variables(preview, candidate_oid)
    old, new = preview.before_projection, preview.after_projection
    if old.lease_timing is None or new.lease_timing is None:
        raise ValueError("rollover requires durable predecessor and successor timing")
    return {
        "schema": schema,
        "repository": preview.repository,
        "repository_id": preview.repository_id,
        "repository_node_id": preview.repository_node_id,
        "registry_ref": preview.registry_ref,
        "root_oid": preview.expected_registry_root_oid,
        "before_oid": preview.before_oid,
        "candidate_oid": candidate_oid,
        "before_digest": preview.before_registry_digest,
        "after_digest": preview.after_registry_digest,
        "old_projection": old.canonical_payload(),
        "new_projection": new.canonical_payload(),
        "previous_packet": {
            **preview.old_packet.canonical_payload(),
            "title": preview.old_packet.title,
        },
        "publisher_id": preview.publisher_id,
        "comment_id": preview.old_comment_id,
        "issue_identity": list(preview.issue_identity),
        "other_comments_sha256": preview.other_comments_sha256,
        "old_body_sha256": _hash(preview.old_comment_body),
        "new_body_sha256": _hash(preview.new_comment_body),
        "issue_roster_sha256": preview.issue_roster_sha256,
        "main_first_parent_chain": list(preview.main_first_parent_chain),
        "reconciliation_report_sha256": preview.reconciliation_report_sha256,
        "observed_at_us": preview.observed_at_us,
        "history_message_sha256": _hash(render_rollover_history_message(preview)),
        "ref_update_variables": refs,
    }


def _snapshot(
    preview: ExpiredRolloverPreview, oid: str, *, after: bool
) -> RegistryRefSnapshot:
    registry = preview.after_registry if after else preview.before_registry
    return RegistryRefSnapshot(
        repository=preview.repository,
        repository_node_id=preview.repository_node_id,
        ref_name=preview.registry_ref,
        ref_oid=oid,
        registry=registry,
        registry_digest=registry.digest(),
    )


def _expired_lease(preview: ExpiredRolloverPreview) -> LeaseRecord:
    status = preview.before_projection.status
    timing = preview.before_projection.lease_timing
    if (
        timing is None
        or status.owner is None
        or status.lease_epoch is None
        or status.lease_branch is None
    ):
        raise ValueError("rollover predecessor is incomplete")
    return LeaseRecord(
        task_id=status.task_id,
        task_revision=status.task_revision,
        task_contract_digest=status.task_contract_digest,
        base_sha=status.base_sha,
        owner=status.owner,
        epoch=status.lease_epoch,
        lease_branch=status.lease_branch,
        head_sha=status.head_sha,
        last_heartbeat_at=_EPOCH + timedelta(microseconds=timing.heartbeat_us),
        expires_at=_EPOCH + timedelta(microseconds=timing.expires_us),
        ttl_seconds=(timing.expires_us - timing.heartbeat_us) / 1_000_000,
    )


def _expected_refs(
    preview: ExpiredRolloverPreview, candidate_oid: str, *, after: bool
) -> RolloverRefs:
    return RolloverRefs(
        registry=candidate_oid if after else preview.before_oid,
        main=preview.new_packet.base_sha,
        old=preview.before_projection.status.head_sha,
        new=preview.candidate_head_sha if after else None,
    )


def _read_refs(
    api: _RolloverTransport, preview: ExpiredRolloverPreview
) -> RolloverRefs:
    value = api.observe_refs(preview)
    if type(value) is not RolloverRefs:
        raise ValueError("rollover ref observation must be native")
    for label, oid in (
        ("registry", value.registry),
        ("main", value.main),
        ("old", value.old),
        ("new", value.new),
    ):
        if oid is not None:
            _sha(oid, label)
    return value


def _check_history(
    api: DisposableRolloverTransport,
    preview: ExpiredRolloverPreview,
    oid: str,
    *,
    after: bool,
) -> None:
    root = _sha(preview.expected_registry_root_oid, "registry root")
    history = observe_retained_lease_history(
        api,
        snapshot=_snapshot(preview, oid, after=after),
        expected_root_oid=root,
    )
    branches = {epoch.projection.status.lease_branch for epoch in history.retained}
    branches.add(preview.before_projection.status.lease_branch)
    if None in branches:
        raise ValueError("retained branch fence missing")
    api.require_no_visible_runs(
        tuple(sorted(branch for branch in branches if branch is not None))
    )


def _require_before(
    api: DisposableRolloverTransport,
    preview: ExpiredRolloverPreview,
    candidate_oid: str,
) -> None:
    api.require_identity(preview)
    expected = _expected_refs(preview, candidate_oid, after=False)
    if _read_refs(api, preview) != expected:
        raise ValueError("rollover refs are not at exact before state")
    verify_expired_rollover_candidate(preview, candidate_oid=candidate_oid, api=api)
    fresh = preview_expired_rollover(
        _snapshot(preview, preview.before_oid, after=False),
        _expired_lease(preview),
        api.inventory(),
        previous_packet=preview.old_packet,
        expected_main_sha=preview.new_packet.base_sha,
        candidate_head_sha=preview.candidate_head_sha,
        attempts=[],
        artifacts=[],
        now=_EPOCH + timedelta(microseconds=preview.observed_at_us),
        expected_projection_publisher_id=preview.publisher_id,
        api=api,
        expected_registry_root_oid=preview.expected_registry_root_oid,
    )
    if fresh != preview or _canonical_record(
        _intent(fresh, candidate_oid)
    ) != _canonical_record(_intent(preview, candidate_oid)):
        raise ValueError("fresh disposable reconciliation differs from proposal")
    _check_history(api, preview, preview.before_oid, after=False)
    api.require_identity(preview)
    if _read_refs(api, preview) != expected:
        raise ValueError("rollover refs changed during preflight")


def _observe_visible_after(
    api: _RolloverTransport,
    preview: ExpiredRolloverPreview,
    candidate_oid: str,
    *,
    projection_published: bool,
    allow_new_active: bool = False,
    expected_observed_main_sha: str | None = None,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Before PATCH, observe all visible projections in the partial state."""
    observed_main = (
        preview.new_packet.base_sha
        if expected_observed_main_sha is None
        else _sha(expected_observed_main_sha, "reconciliation inventory main")
    )
    root = _sha(preview.expected_registry_root_oid, "registry root")
    history = observe_retained_lease_history(
        api,
        snapshot=_snapshot(preview, candidate_oid, after=True),
        expected_root_oid=root,
    )
    retired: dict[str, str] = {}
    for epoch in history.retained:
        branch = epoch.projection.status.lease_branch
        assert branch is not None
        retired[branch] = _sha(epoch.projection.status.head_sha, "retained HEAD")
    old_branch = preview.before_projection.status.lease_branch
    new_branch = preview.after_projection.status.lease_branch
    assert old_branch is not None and new_branch is not None
    inventory = api.inventory()
    if (
        type(inventory) is not dict
        or inventory.get("schema") != "github_work_inventory_v1"
        or inventory.get("repository") != preview.repository
        or inventory.get("task_scope") != "all_visible_issue_comments"
        or inventory.get("unfinished_workflow_branch_names_checked") is not True
        or inventory.get("main_sha") != observed_main
    ):
        raise ValueError("rollover after inventory identity differs")
    for key in (
        "task_projection_trusted",
        "task_registry_complete",
        "workflow_activity_checked",
        "cleanup_authorized",
    ):
        if inventory.get(key) is not False:
            raise ValueError("rollover after inventory must remain non-authoritative")
    rows = inventory.get("branches")
    if type(rows) is not list:
        raise ValueError("rollover after branch roster differs")
    branch_tips: dict[str, str] = {}
    for row in rows:
        if (
            type(row) is not dict
            or type(row.get("name")) is not str
            or row["name"] in branch_tips
        ):
            raise ValueError("rollover after branch row differs")
        branch_tips[row["name"]] = _sha(row.get("sha"), "after branch tip")
    _validated_branch_names(
        frozenset(branch_tips), invalid_message="rollover after branch names differ"
    )
    if (
        branch_tips.get("main") != observed_main
        or branch_tips.get(REGISTRY_REF.removeprefix("refs/heads/")) != candidate_oid
        or branch_tips.get(new_branch) != preview.candidate_head_sha
        or any(branch_tips.get(name) != oid for name, oid in retired.items())
    ):
        raise ValueError("rollover after inventory ref tips differ")
    affected = set(retired) | {new_branch}
    active = inventory.get("unfinished_workflow_branches")
    if (
        type(active) is not list
        or any(type(x) is not str for x in active)
        or (affected - ({new_branch} if allow_new_active else set())).intersection(
            active
        )
    ):
        raise ValueError("rollover after has unfinished affected workflow")
    prs = inventory.get("pull_requests")
    count = inventory.get("open_pr_count")
    if type(prs) is not list or type(count) is not int or count != len(prs):
        raise ValueError("rollover after PR roster differs")
    for pr in prs:
        if (
            type(pr) is not dict
            or "head_ref" not in pr
            or type(pr.get("base")) is not str
            or (pr["head_ref"] is not None and type(pr["head_ref"]) is not str)
        ):
            raise ValueError("rollover after PR row differs")
        if pr["head_ref"] in affected or pr["base"] in affected:
            raise ValueError("rollover after has open affected PR")
    registry = preview.after_registry
    if not projection_published:
        # The new ref is an exact staged fence, not a retained prior epoch.
        # The old projection is still expected until the one PATCH.
        registry = preview.before_registry
        retired.pop(old_branch)
        branch_tips.pop(new_branch)
    _inspect_visible_registry(
        registry,
        inventory,
        branch_tips,
        publisher_id=preview.publisher_id,
        retained_branches=retired,
    )
    return inventory, tuple(sorted(affected))


def _require_visible_after(
    api: DisposableRolloverTransport,
    preview: ExpiredRolloverPreview,
    candidate_oid: str,
    *,
    projection_published: bool,
) -> None:
    _, affected = _observe_visible_after(
        api, preview, candidate_oid, projection_published=projection_published
    )
    api.require_no_visible_runs(affected)


def _require_after(
    api: DisposableRolloverTransport,
    preview: ExpiredRolloverPreview,
    candidate_oid: str,
    *,
    projection_published: bool,
) -> None:
    api.require_identity(preview)
    expected = _expected_refs(preview, candidate_oid, after=True)
    if _read_refs(api, preview) != expected:
        raise ValueError("rollover refs differ from expected after state")
    observation = inspect_expired_rollover(
        preview, candidate_oid=candidate_oid, api=api
    )
    state = (
        "AFTER_OBSERVED_UNATTRIBUTED"
        if projection_published
        else "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
    )
    if observation["state"] != state:
        raise ValueError("rollover Issue projection differs from expected stage")
    _require_visible_after(
        api, preview, candidate_oid, projection_published=projection_published
    )
    api.require_identity(preview)
    if _read_refs(api, preview) != expected:
        raise ValueError("rollover refs changed during after readback")


def _directory_identity(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_mode, info.st_uid


def _cooperative_journal_owner_comment(auth: object) -> int | None:
    """Validate policy/legacy mode before a production journal clears a hold."""
    if type(auth) is not dict or type(auth.get("evidence_manifest")) is not dict:
        raise ValueError("production journal authorization differs")
    manifest = auth["evidence_manifest"]
    comment = auth.get("owner_comment_id")
    if manifest.get("schema") == _POLICY_EVIDENCE_SCHEMA:
        if (
            comment is not None
            or set(auth)
            != {
                "evidence_sha256",
                "owner_comment_id",
                "owner_body_sha256",
                "binding",
                "implementation",
                "archive_digests",
                "evidence_manifest",
            }
            or auth["owner_body_sha256"] is not None
            or set(manifest)
            != {
                "schema",
                "binding",
                "archive",
                "conflict_review",
                "implementation",
                "unresolved",
                "execution_policy",
            }
            or manifest["execution_policy"] != _ROLLOVER_POLICY
            or manifest["unresolved"] != []
            or hashlib.sha256(_canonical_record(manifest)).hexdigest()
            != auth["evidence_sha256"]
            or _canonical_record({"value": auth["binding"]})
            != _canonical_record({"value": manifest["binding"]})
            or _canonical_record({"value": auth["implementation"]})
            != _canonical_record({"value": manifest["implementation"]})
        ):
            raise ValueError("rollover policy journal authorization differs")
        return None
    if type(comment) is not int or comment < 1:
        raise ValueError(
            "journal owner approval comment requires positive native integer"
        )
    return comment


def _read_journal(
    directory: int,
    name: str,
    *,
    expected: dict[str, Any] | None,
    schema: str = "disposable_expired_rollover_intent_v1",
    archived_prepared: bool = False,
) -> tuple[list[dict[str, Any]], str, tuple[int, ...]]:
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    try:
        info = os.fstat(fd)
        identity = _file_identity(info)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
            or info.st_nlink != 1
            or info.st_size > _MAX_JOURNAL
        ):
            raise ValueError("rollover journal is not private regular file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(_MAX_JOURNAL + 1)
        if (
            len(raw) != info.st_size
            or len(raw) > _MAX_JOURNAL
            or not raw.endswith(b"\n")
            or _file_identity(os.fstat(fd)) != identity
            or _file_identity(os.stat(name, dir_fd=directory, follow_symlinks=False))
            != identity
        ):
            raise ValueError("rollover journal incomplete or changed")
    finally:
        os.close(fd)
    try:
        rows = [
            json.loads(
                line,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_nonfinite_json_constant,
            )
            for line in raw.split(b"\n")[:-1]
        ]
        if (
            not 1 <= len(rows) <= len(_STAGES)
            or any(
                type(row) is not dict
                or set(row) != {"stage", "intent", "observed_at_us"}
                for row in rows
            )
            or tuple(row["stage"] for row in rows) != _STAGES[: len(rows)]
            or b"".join(_canonical_record(row) + b"\n" for row in rows) != raw
        ):
            raise ValueError("rollover journal stages or canonical bytes differ")
        intent = rows[0]["intent"]
        digest = hashlib.sha256(raw).hexdigest()
        if type(intent) is not dict:
            raise ValueError("rollover journal intent differs")
        before = _sha(intent.get("before_oid"), "journal before OID")
        expected_name = f"rollover-{before}.jsonl"
        if archived_prepared:
            expected_name = f"{_PREPARED_ARCHIVE_PREFIX}{before}-{digest}.jsonl"
            if (
                schema != "cooperative_expired_rollover_intent_v1"
                or len(rows) != 1
                or intent.get("repository") != REPOSITORY
                or intent.get("registry_ref") != REGISTRY_REF
            ):
                raise ValueError(
                    "abandoned journal must be an exact production PREPARED record"
                )
            _sha(intent.get("candidate_oid"), "abandoned candidate OID")
        if (
            intent.get("schema") != schema
            or name != expected_name
            or (
                expected is not None
                and _canonical_record(intent) != _canonical_record(expected)
            )
        ):
            raise ValueError("rollover journal intent differs")
        if schema == "cooperative_expired_rollover_intent_v1":
            _cooperative_journal_owner_comment(intent.get("owner_authorization"))
        raw_timing = intent["new_projection"]["lease_timing"]
        if type(raw_timing) is not dict or set(raw_timing) != {
            "heartbeat_us",
            "expires_us",
        }:
            raise ValueError("rollover journal timing differs")
        timing = LeaseTiming(raw_timing["heartbeat_us"], raw_timing["expires_us"])
        last = timing.heartbeat_us
        for row in rows:
            observed = row["observed_at_us"]
            if (
                _canonical_record(row["intent"]) != _canonical_record(intent)
                or type(observed) is not int
                or not last <= observed < timing.expires_us
            ):
                raise ValueError("rollover journal observation time/intent differs")
            last = observed
    except (
        KeyError,
        TypeError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        RecursionError,
    ) as exc:
        raise ValueError("rollover journal JSON differs") from exc
    return rows, hashlib.sha256(raw).hexdigest(), identity


_OriginalJournal = tuple[list[dict[str, Any]], str, tuple[int, ...]]
_ProjectionJournal = tuple[list[dict[str, Any]], str]


def _read_prepared_archives(
    directory: int, *, schema: str
) -> dict[str, _OriginalJournal]:
    result = {}
    for name in sorted(os.listdir(directory)):
        if name.startswith(_PREPARED_ARCHIVE_PREFIX):
            if _PREPARED_ARCHIVE.fullmatch(name) is None:
                raise ValueError("abandoned PREPARED archive name differs")
            result[name] = _read_journal(
                directory, name, expected=None, schema=schema, archived_prepared=True
            )
    return result


@dataclass(frozen=True)
class _PriorResolution:
    original: _OriginalJournal
    resolution: _ProjectionJournal
    readback: _ProjectionJournal | None


def _readback_name(before_oid: str) -> str:
    return f"projection-readback-rollover-{_sha(before_oid, 'readback before')}.jsonl"


def _optional_projection_readback(
    directory: int, before_oid: str
) -> _ProjectionJournal | None:
    name = _readback_name(before_oid)
    try:
        os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return None
    return _read_projection_journal(directory, name, stages=("READBACK-VERIFIED",))


def _require_paired_readbacks(directory: int) -> None:
    names = set(os.listdir(directory))
    for name in names:
        if name.startswith("projection-readback-rollover-"):
            match = re.fullmatch(
                r"projection-readback-rollover-([0-9a-f]{40})\.jsonl", name
            )
            if (
                match is None
                or not {
                    f"rollover-{match.group(1)}.jsonl",
                    f"rollover-resolution-{match.group(1)}.jsonl",
                }
                <= names
            ):
                raise ValueError("projection readback lacks exact paired journals")


def _require_no_prior_intent(
    directory: int,
    name: str,
    *,
    schema: str = "disposable_expired_rollover_intent_v1",
    verify_resolved_prior: Callable[
        [int, str, tuple[list[dict[str, Any]], str, tuple[int, ...]]], bool
    ]
    | None = None,
    pending_terminal_readback: tuple[str, str] | None = None,
    pending_terminal_repair_readback: tuple[str, str, str] | None = None,
) -> dict[str, _PriorResolution]:
    # One unresolved rollover per dedicated repository journal directory.
    # A different candidate or expected OID must not bypass uncertainty.
    _read_prepared_archives(directory, schema=schema)
    filenames = set(os.listdir(directory))
    if schema == "cooperative_expired_rollover_intent_v1":
        from tools.github_coordination_terminal_transaction import (
            _require_no_unresolved_terminal,
        )

        _require_no_unresolved_terminal(
            directory,
            pending_readback=pending_terminal_readback,
            pending_repair_readback=pending_terminal_repair_readback,
        )
    elif (
        pending_terminal_readback is not None
        or pending_terminal_repair_readback is not None
    ):
        raise ValueError("terminal ACK readback requires cooperative journal scope")
    if name in filenames:
        raise FileExistsError("rollover journal exists; inspect without retry")
    resolved = {}
    if schema == "cooperative_expired_rollover_intent_v1":
        _require_paired_readbacks(directory)
        for filename in sorted(filenames):
            resolution = re.fullmatch(
                r"rollover-resolution-([0-9a-f]{40})\.jsonl", filename
            )
            if (
                resolution is not None
                and f"rollover-{resolution.group(1)}.jsonl" not in filenames
            ):
                raise ValueError("resolution journal has no original rollover journal")
    for filename in sorted(filenames):
        if re.fullmatch(r"rollover-[0-9a-f]{40}\.jsonl", filename):
            first = _read_journal(directory, filename, expected=None, schema=schema)
            resolution_name = filename.replace("rollover-", "rollover-resolution-", 1)
            if first[0][-1]["stage"] == "VERIFIED":
                if (
                    schema == "cooperative_expired_rollover_intent_v1"
                    and resolution_name in filenames
                ):
                    raise ValueError(
                        "unexpected resolution of completed original rollover"
                    )
                continue
            if (
                schema == "cooperative_expired_rollover_intent_v1"
                and verify_resolved_prior is not None
                and resolution_name in filenames
            ):
                prior = _read_projection_journal(directory, resolution_name)
                before = first[0][0]["intent"]["before_oid"]
                readback = _optional_projection_readback(directory, before)
                if verify_resolved_prior(directory, filename, first) is True:
                    if (
                        _read_projection_journal(directory, resolution_name) != prior
                        or _optional_projection_readback(directory, before) != readback
                    ):
                        raise ValueError("prior resolution changed during verification")
                    resolved[filename] = _PriorResolution(first, prior, readback)
                    continue
            raise ValueError(
                "unresolved earlier rollover journal; inspect without retry"
            )
    return resolved


def _require_resolved_prior_unchanged(
    directory: int,
    resolved: dict[str, _PriorResolution],
    *,
    schema: str,
) -> None:
    for filename, prior in resolved.items():
        original, resolution = prior.original, prior.resolution
        if (
            _read_journal(
                directory, filename, expected=original[0][0]["intent"], schema=schema
            )
            != original
            or _read_projection_journal(
                directory, filename.replace("rollover-", "rollover-resolution-", 1)
            )
            != resolution
            or _optional_projection_readback(
                directory, original[0][0]["intent"]["before_oid"]
            )
            != prior.readback
        ):
            raise ValueError("verified prior resolution or original journal changed")


def execute_disposable_rollover(
    preview: ExpiredRolloverPreview,
    *,
    candidate_oid: str,
    api: DisposableRolloverTransport,
    journal_directory: Path,
    allow_disposable_mutation: bool = False,
) -> dict[str, object]:
    """Dispatch one atomic ref transaction, then one conditional-observation PATCH.

    All mutations are disposable-only. No authority follows from the HOLD
    preview. A private durable journal serializes this cooperative directory,
    while remote beforeOid conditions serialize the ref mutation. Issue PATCH
    is not a server CAS. All post-dispatch uncertainty is a stop condition.
    """
    if allow_disposable_mutation is not True:
        raise ValueError("disposable rollover requires explicit mutation opt-in")
    candidate = _require_target(preview, candidate_oid)
    return _execute_journaled_rollover(
        preview,
        candidate,
        api=api,
        journal_directory=journal_directory,
        intent=_intent(preview, candidate),
        require_before=lambda: _require_before(api, preview, candidate),
        require_after=lambda published: _require_after(
            api, preview, candidate, projection_published=published
        ),
        schema="disposable_expired_rollover_intent_v1",
        receipt_schema="disposable_expired_rollover_observation_v1",
        flags=_FLAGS,
    )


def _execute_journaled_rollover(
    preview: ExpiredRolloverPreview,
    candidate: str,
    *,
    api: _RolloverTransport,
    journal_directory: Path,
    intent: dict[str, Any],
    require_before: Callable[[], None],
    require_after: Callable[[bool], None],
    schema: str,
    receipt_schema: str,
    flags: dict[str, Any],
    read_clock: Callable[[], int] | None = None,
    verify_resolved_prior: Callable[
        [int, str, tuple[list[dict[str, Any]], str, tuple[int, ...]]], bool
    ]
    | None = None,
) -> dict[str, object]:
    """Shared durability mechanism, not a target or authority decision."""
    if type(preview) is not ExpiredRolloverPreview:
        raise ValueError("journal requires native rollover preview")
    _sha(preview.before_oid, "journal before OID")
    _sha(candidate, "journal candidate OID")
    if (
        type(intent) is not dict
        or intent.get("schema") != schema
        or intent.get("before_oid") != preview.before_oid
        or intent.get("candidate_oid") != candidate
    ):
        raise ValueError("journal intent target differs")
    reserved = {
        "schema",
        "before_oid",
        "candidate_oid",
        "task_id",
        "registry_persisted",
        "projection_published",
        "comment_id",
    }
    if type(flags) is not dict or reserved.intersection(flags):
        raise ValueError("journal receipt flags collide with fixed fields")
    directory = _open_journal_directory(journal_directory, exclusive=True)
    name = f"rollover-{preview.before_oid}.jsonl"
    try:
        resolved_prior = _require_no_prior_intent(
            directory, name, schema=schema, verify_resolved_prior=verify_resolved_prior
        )
        abandoned = _read_prepared_archives(directory, schema=schema)
        if any(
            rows[0]["intent"]["candidate_oid"] == candidate
            for rows, _, _ in abandoned.values()
        ):
            raise ValueError("abandoned PREPARED proposal cannot be replayed")
        require_before()
        _require_resolved_prior_unchanged(directory, resolved_prior, schema=schema)
        if _read_prepared_archives(directory, schema=schema) != abandoned:
            raise ValueError("abandoned PREPARED archives changed")
        timing = preview.after_projection.lease_timing
        assert timing is not None
        if (
            sum(
                max(
                    len(
                        _canonical_record(
                            {"stage": stage, "intent": intent, "observed_at_us": time}
                        )
                    )
                    + 1
                    for time in (timing.heartbeat_us, timing.expires_us - 1)
                )
                for stage in _STAGES
            )
            > _MAX_JOURNAL
        ):
            raise ValueError("rollover intent cannot fit complete bounded journal")
        minimum = preview.observed_at_us

        def clock() -> int:
            nonlocal minimum
            observed = _utc_us(_clock()) if read_clock is None else read_clock()
            if (
                type(observed) is not int
                or not minimum <= observed < timing.expires_us
                or observed < timing.heartbeat_us
            ):
                raise ValueError(
                    "rollover owner observation clock regressed or lease expired"
                )
            minimum = observed
            return observed

        clock()
        fd = os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory,
        )
        with os.fdopen(fd, "wb") as log:
            directory_info = _directory_identity(os.fstat(directory))
            expected_rows: list[dict[str, Any]] = []

            def record(stage: str) -> None:
                observed = clock()
                _record(log, stage, intent=intent, observed_at_us=observed)
                expected_rows.append(
                    {"stage": stage, "intent": intent, "observed_at_us": observed}
                )

            def check_journal() -> None:
                if _read_prepared_archives(directory, schema=schema) != abandoned:
                    raise ValueError("abandoned PREPARED archives changed")
                _require_resolved_prior_unchanged(
                    directory, resolved_prior, schema=schema
                )
                rows, _, identity = _read_journal(
                    directory, name, expected=intent, schema=schema
                )
                if (
                    _directory_identity(journal_directory.lstat()) != directory_info
                    or _directory_identity(os.fstat(directory)) != directory_info
                    or _file_identity(os.fstat(log.fileno())) != identity
                    or _canonical_record({"rows": rows})
                    != _canonical_record({"rows": expected_rows})
                ):
                    raise ValueError("rollover durable intent changed")

            record("PREPARED")
            os.fsync(directory)
            require_before()
            check_journal()
            record("REF-DISPATCH-INTENT")
            require_before()
            check_journal()
            clock()
            try:
                ack = api.dispatch_refs(preview, candidate)
                if (
                    type(ack) is not str
                    or ack
                    != intent["ref_update_variables"]["input"]["clientMutationId"]
                ):
                    raise ValueError("rollover ref acknowledgement differs")
                check_journal()
                record("REF-ACKNOWLEDGED")
                require_after(False)
                check_journal()
                record("REF-VERIFIED")
                record("PROJECTION-DISPATCH-INTENT")
                require_after(False)
                check_journal()
                clock()
                comment_id = api.dispatch_projection(preview)
                if type(comment_id) is not int or comment_id != preview.old_comment_id:
                    raise ValueError("rollover projection acknowledgement differs")
                check_journal()
                record("PROJECTION-ACKNOWLEDGED")
                require_after(True)
                check_journal()
                record("VERIFIED")
                check_journal()
            except Exception as exc:
                raise RolloverReconciliationRequired(
                    "rollover dispatch or readback uncertain; inspect without retry"
                ) from exc
        return {
            "schema": receipt_schema,
            "before_oid": preview.before_oid,
            "candidate_oid": candidate,
            "task_id": preview.before_projection.status.task_id,
            "registry_persisted": True,
            "projection_published": True,
            "comment_id": preview.old_comment_id,
            **flags,
        }
    finally:
        os.close(directory)


def inspect_disposable_rollover(
    preview: ExpiredRolloverPreview,
    *,
    candidate_oid: str,
    api: DisposableRolloverTransport,
    journal_directory: Path,
) -> dict[str, object]:
    """Read-only independent classification; never authorize retry or rollback."""
    candidate = _require_target(preview, candidate_oid)
    intent = _intent(preview, candidate)
    name = f"rollover-{preview.before_oid}.jsonl"
    directory = _open_journal_directory(journal_directory, exclusive=False)
    try:
        first = _read_journal(directory, name, expected=intent)
        directory_info = _directory_identity(os.fstat(directory))
        api.require_identity(preview)
        refs = _read_refs(api, preview)
        if refs == _expected_refs(preview, candidate, after=False):
            observation = verify_expired_rollover_candidate(
                preview, candidate_oid=candidate, api=api
            )
            state = observation["state"]
            _check_history(api, preview, preview.before_oid, after=False)
        elif refs == _expected_refs(preview, candidate, after=True):
            observation = inspect_expired_rollover(
                preview, candidate_oid=candidate, api=api
            )
            state = observation["state"]
            _check_history(api, preview, candidate, after=True)
        else:
            state = "CONFLICTING_REFS_HOLD"
        api.require_identity(preview)
        if _read_refs(api, preview) != refs:
            raise ValueError("rollover refs changed during recovery")
        final = _read_journal(directory, name, expected=intent)
        if (
            final != first
            or _directory_identity(journal_directory.lstat()) != directory_info
        ):
            raise ValueError("rollover journal changed during recovery")
        return {
            "schema": "disposable_expired_rollover_recovery_v1",
            "state": state,
            "journal_stage": first[0][-1]["stage"],
            "journal_sha256": first[1],
            "before_oid": preview.before_oid,
            "candidate_oid": candidate,
            "observed_registry_oid": refs.registry,
            "observed_new_branch_oid": refs.new,
            "write_attribution_verified": False,
            **_FLAGS,
        }
    finally:
        os.close(directory)


def _restore_preview_from_intent(
    api: GitObjectReadApi,
    intent: dict[str, Any],
    before_oid: str,
    candidate_oid: str,
) -> ExpiredRolloverPreview:
    """Reconstruct from immutable objects; the caller must enforce target policy."""
    from tools.agent_repo.coordination.github_state import render_status_comment
    from tools.agent_repo.coordination.registry import parse_registry_bytes
    from tools.agent_repo.coordination.serde import task_packet_from_payload
    from tools.github_coordination_cooperative_enrollment import _require_registry_tree
    from tools.github_coordination_expired_rollover import _derive_successor
    from tools.github_coordination_lease_history import require_rollover_history_message
    from tools.github_coordination_registry_reader import GitHubRegistryObjectReader

    repository = intent.get("repository")
    if not valid_repository_full_name(repository):
        raise ValueError("recovery intent repository differs")
    reader = GitHubRegistryObjectReader(
        api,
        expected_repository=repository,
        registry_path="coordination/registry.json",
    )
    before_raw = reader.read_registry_bytes(repository, before_oid)
    after_raw = reader.read_registry_bytes(repository, candidate_oid)
    before = parse_registry_bytes(before_raw)
    after = parse_registry_bytes(after_raw)
    _require_registry_tree(api, before_oid, before_raw, root_repository=repository)
    _require_registry_tree(
        api, candidate_oid, after_raw, parent=before_oid, root_repository=repository
    )
    try:
        packet = task_packet_from_payload(intent["previous_packet"])
        old = next(
            entry for entry in before.entries if entry.status.task_id == packet.task_id
        )
        new = next(
            entry for entry in after.entries if entry.status.task_id == packet.task_id
        )
        main = _sha(new.status.base_sha, "recovery main")
        head = _sha(new.status.head_sha, "recovery head")
        new_packet, derived, derived_registry = _derive_successor(
            before,
            old,
            packet,
            main=main,
            head=head,
            observed_at_us=intent["observed_at_us"],
        )
        if derived != new or derived_registry != after:
            raise ValueError("recovery registry differs from derived transition")
        if (
            type(intent["issue_identity"]) is not list
            or type(intent["main_first_parent_chain"]) is not list
        ):
            raise ValueError("journal identity and ancestry require native arrays")
        _require_native_issue_identity(tuple(intent["issue_identity"]))
        preview = ExpiredRolloverPreview(
            repository=repository,
            repository_node_id=intent["repository_node_id"],
            repository_id=intent["repository_id"],
            registry_ref=REGISTRY_REF,
            before_oid=before_oid,
            before_registry=before,
            before_registry_digest=before.digest(),
            before_projection=old,
            old_packet=packet,
            new_packet=new_packet,
            after_projection=new,
            after_registry=after,
            after_registry_digest=after.digest(),
            old_comment_id=intent["comment_id"],
            publisher_id=intent["publisher_id"],
            issue_identity=tuple(intent["issue_identity"]),
            other_comments_sha256=intent["other_comments_sha256"],
            old_comment_body=render_status_comment(old.status),
            new_comment_body=render_status_comment(new.status),
            issue_roster_sha256=intent["issue_roster_sha256"],
            candidate_head_sha=head,
            main_first_parent_chain=tuple(intent["main_first_parent_chain"]),
            reconciliation_report_sha256=intent["reconciliation_report_sha256"],
            observed_at_us=intent["observed_at_us"],
            expected_registry_root_oid=intent["root_oid"],
        )
    except (KeyError, TypeError, StopIteration) as exc:
        raise ValueError("rollover journal cannot reconstruct proposal") from exc
    require_rollover_history_message(api, candidate_oid=candidate_oid, preview=preview)
    return preview


def recover_disposable_rollover(
    *,
    expected_before_oid: str,
    expected_candidate_oid: str,
    api: DisposableRolloverTransport,
    journal_directory: Path,
) -> dict[str, object]:
    """Reconstruct the proposal from the durable journal and immutable Git objects.

    No process-local preview or current live lease is required. Journal data
    alone is never trusted as authority; exact old/new Registry bytes and the
    canonical rollover witness are independently re-read.
    """
    before_oid = _sha(expected_before_oid, "recovery before OID")
    candidate_oid = _sha(expected_candidate_oid, "recovery candidate OID")
    if before_oid == candidate_oid:
        raise ValueError("recovery candidate must differ from predecessor")
    directory = _open_journal_directory(journal_directory, exclusive=False)
    name = f"rollover-{before_oid}.jsonl"
    try:
        first = _read_journal(directory, name, expected=None)
        directory_info = _directory_identity(os.fstat(directory))
        intent = first[0][0]["intent"]
        repository = intent.get("repository")
        if (
            not valid_repository_full_name(repository)
            or repository.casefold() == REPOSITORY.casefold()
            or not repository.casefold().endswith("-coordination-disposable")
            or intent.get("candidate_oid") != candidate_oid
            or intent.get("registry_ref") != REGISTRY_REF
        ):
            raise ValueError("recovery journal target differs")
        preview = _restore_preview_from_intent(api, intent, before_oid, candidate_oid)
        _require_target(preview, candidate_oid)
        api.require_identity(preview)
        if _canonical_record(intent) != _canonical_record(
            _intent(preview, candidate_oid)
        ):
            raise ValueError("reconstructed proposal differs from journal")
        result = inspect_disposable_rollover(
            preview,
            candidate_oid=candidate_oid,
            api=api,
            journal_directory=journal_directory,
        )
        if (
            _read_journal(directory, name, expected=intent) != first
            or result["journal_sha256"] != first[1]
            or _directory_identity(journal_directory.lstat()) != directory_info
        ):
            raise ValueError("rollover recovery journal changed")
        return {**result, "proposal_reconstructed_from_journal": True}
    finally:
        os.close(directory)


__all__ = [
    "DisposableRolloverTransport",
    "RolloverRefs",
    "RolloverReconciliationRequired",
    "rollover_ref_update_variables",
    "execute_disposable_rollover",
    "inspect_disposable_rollover",
    "recover_disposable_rollover",
]
