"""Owner-authorized production rollover; an observed HOLD is never a grant.

The authenticated coordinator requires fresh exact scoped reconciliation
and reviewed source, under v3 policy or a legacy owner comment. Nonessential historical archives are optional; unavailable
records are not proof of absence. Material conflicts still prevent dispatch.
Neither policy nor approval proves global historical completeness. Only the
fixed production transport can execute the public mutation entry point.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import timedelta
from pathlib import Path
from typing import Any, Protocol

from tools import github_coordination_rollover_transaction as tx
from tools.agent_repo.coordination.leases import _utc_us, lease_branch_name
from tools.github_coordination_cooperative_bootstrap import (
    OWNER_ID,
    OWNER_LOGIN,
    REGISTRY_REF,
    REPOSITORY,
    REPOSITORY_ID,
    REPOSITORY_NODE_ID,
)
from tools.github_coordination_cooperative_projection import _open_journal_directory
from tools.github_coordination_disposable_e2e import (
    _reject_duplicate_keys,
    _reject_nonfinite_json_constant,
)
from tools.github_coordination_expired_rollover import (
    ExpiredRolloverPreview,
    _inspect_rollover,
    _require_native_issue_identity,
    inspect_expired_rollover,
    preview_expired_rollover,
    verify_expired_rollover_candidate,
)
from tools.github_coordination_lease_history import observe_retained_lease_history
from tools.github_coordination_rollover_source import RolloverSourceProof, TreeEntry
from tools.github_lease_reconciliation import _sha

_SCHEMA = "cooperative_expired_rollover_intent_v1"
_LEGACY_EVIDENCE_SCHEMA = "cooperative_rollover_owner_evidence_v1"
_EVIDENCE_SCHEMA = "cooperative_rollover_owner_evidence_v2"
_POLICY_EVIDENCE_SCHEMA = tx._POLICY_EVIDENCE_SCHEMA
_ROLLOVER_POLICY = tx._ROLLOVER_POLICY
_MAX_EVIDENCE_BYTES = 64 * 1024
_MAX_ARCHIVE_BYTES = 128 * 1024 * 1024
_ARCHIVE_SCOPES = frozenset(
    (
        "task-roster",
        "issue-pr-history",
        "workflow-attempt-job-history",
        "artifact-history",
    )
)
_DIGEST = re.compile(r"[0-9a-f]{64}")
_LEGACY_OWNER_STATEMENT = (
    "I authorize exactly this same-owner expired-epoch rollover. "
    "I have reconciled the complete Task roster and historical Issue/PR/workflow/artifact evidence "
    "including missing or expired records, accepted the exact candidate source review and implementation review/CI, "
    "reviewed the exact candidate workflow effects and permissions, "
    "and quiesced other writers for the transaction. No unresolved historical or source conflict remains. "
    "This does not authorize deletion, economic execution, automatic retry or rollback."
)
_OWNER_STATEMENT = (
    "I authorize exactly this same-owner expired-epoch rollover. "
    "I have reconciled the registered Task contract and current visible "
    "Issue/PR/ref/workflow/attempt/job/artifact evidence for this transition, "
    "accepted the exact candidate source review and implementation review/CI, "
    "reviewed the exact candidate workflow effects and permissions, "
    "and quiesced other writers for the transaction. "
    "No known unresolved conflict material to this transition remains. "
    "I accept the bounded residual risk of unavailable nonessential historical records "
    "and do not claim complete historical Task or artifact rosters. "
    "Missing safety-critical evidence or active/conflicting work is not waived. "
    "This does not authorize deletion, economic execution, automatic retry or rollback."
)
_FLAGS = {
    **tx._FLAGS,
    "disposable_test_only": False,
    "worker_execution_authorized": False,
}


class _ProductionTransport(tx._RolloverTransport, Protocol):
    def require_prospective_clock(self, preview: ExpiredRolloverPreview) -> int: ...
    def source_proof(self, preview: ExpiredRolloverPreview) -> RolloverSourceProof: ...
    def workflow_histories(self, affected: dict[str, str]) -> list[dict[str, Any]]: ...
    def historical_prs(self, branches: tuple[str, ...]) -> list[dict[str, Any]]: ...
    def require_owner_acceptance(self, comment_id: int, body: str) -> None: ...
    def require_rollover_authorization(
        self, comment_id: int | None, body: str | None
    ) -> None: ...
    def require_reviewed_implementation(
        self, main: str, evidence: dict[str, Any]
    ) -> None: ...
    def require_expected_new_ci(
        self,
        preview: ExpiredRolloverPreview,
        *,
        active_observed: bool = False,
        before_creation: bool = False,
    ) -> None: ...


def _digest(value: object) -> str:
    return hashlib.sha256(tx._canonical_record({"value": value})).hexdigest()


def _digest_pin(value: object, label: str) -> str:
    if type(value) is not str or not _DIGEST.fullmatch(value) or value == "0" * 64:
        raise ValueError(f"{label} must be an exact nonzero SHA-256")
    return value


def _positive(value: object, label: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive native integer")
    return value


def _text(value: object, label: str) -> str:
    if type(value) is not str or not value.strip() or len(value) > 4096:
        raise ValueError(f"{label} requires bounded native text")
    value.encode("utf-8", errors="strict")
    return value


def _mapping(value: object, keys: set[str], label: str) -> dict[str, Any]:
    if (
        type(value) is not dict
        or any(type(k) is not str for k in value)
        or set(value) != keys
    ):
        raise ValueError(f"{label} fields differ")
    return value


def _target(preview: ExpiredRolloverPreview, candidate_oid: str) -> str:
    if (
        type(preview) is not ExpiredRolloverPreview
        or preview.repository != REPOSITORY
        or type(preview.repository_id) is not int
        or preview.repository_id != REPOSITORY_ID
        or preview.repository_node_id != REPOSITORY_NODE_ID
        or type(preview.publisher_id) is not int
        or preview.publisher_id != OWNER_ID
        or preview.registry_ref != REGISTRY_REF
    ):
        raise ValueError(
            "production rollover target must be exact trusted owner repository"
        )
    _sha(preview.expected_registry_root_oid, "registry root")
    _require_native_issue_identity(preview.issue_identity)
    old, new = preview.before_projection.status, preview.after_projection.status
    if (
        old.owner != OWNER_LOGIN
        or new.owner != OWNER_LOGIN
        or old.lease_epoch is None
        or new.lease_epoch != old.lease_epoch + 1
        or new.task_id != old.task_id
        or new.task_revision != old.task_revision + 1
        or old.lease_branch
        != lease_branch_name(old.task_id, old.lease_epoch, OWNER_LOGIN)
        or new.lease_branch
        != lease_branch_name(old.task_id, new.lease_epoch, OWNER_LOGIN)
        or preview.before_projection.repository != REPOSITORY
        or preview.after_projection.repository != REPOSITORY
    ):
        raise ValueError("production rollover same-owner epoch fence differs")
    tx._ref_update_variables(preview, candidate_oid)
    return _sha(candidate_oid, "production registry candidate")


def _base_intent(preview: ExpiredRolloverPreview, candidate_oid: str) -> dict[str, Any]:
    _target(preview, candidate_oid)
    return tx._transaction_intent(preview, candidate_oid, schema=_SCHEMA)


def render_owner_rollover_authorization(
    preview: ExpiredRolloverPreview, candidate_oid: str, evidence_sha256: str
) -> str:
    """Render the proposed exact scoped approval text, NOT an approval or publisher."""
    return _render_owner_rollover_authorization(
        preview, candidate_oid, evidence_sha256, schema=_EVIDENCE_SCHEMA
    )


def _render_owner_rollover_authorization(
    preview: ExpiredRolloverPreview,
    candidate_oid: str,
    evidence_sha256: str,
    *,
    schema: str,
) -> str:
    if schema == _EVIDENCE_SCHEMA:
        marker, statement = "v2", _OWNER_STATEMENT
    elif schema == _LEGACY_EVIDENCE_SCHEMA:
        # Reproduce immutable historical journal text; not a new dispatch grant.
        marker, statement = "v1", _LEGACY_OWNER_STATEMENT
    else:
        raise ValueError("unknown owner evidence schema")
    intent = _base_intent(preview, candidate_oid)
    data = {
        "schema": schema,
        "repository": REPOSITORY,
        "task_id": preview.old_packet.task_id,
        "before_oid": preview.before_oid,
        "candidate_oid": candidate_oid,
        "main_sha": preview.new_packet.base_sha,
        "candidate_head_sha": preview.candidate_head_sha,
        "intent_sha256": _digest(intent),
        "evidence_sha256": _digest_pin(evidence_sha256, "owner evidence digest"),
    }
    return (
        f"<!-- cooperative-rollover-owner-authorization-{marker} -->\n"
        + statement
        + "\n\n```json\n"
        + tx._canonical_record(data).decode("utf-8")
        + "\n```\n"
    )


_IMPLEMENTATION_PR_FIELDS = frozenset(
    (
        "pr_number",
        "pr_head_sha",
        "merge_sha",
        "fast_run_id",
        "full_run_id",
        "review_run_id",
    )
)
_IMPLEMENTATION_RUN_FIELDS = ("fast_run_id", "full_run_id", "review_run_id")
_MAX_REVIEWED_SUCCESSORS = 8


def _implementation_review_chain(
    value: object,
) -> tuple[tuple[dict[str, Any], ...], int]:
    """Validate exact owner-bound pins; do not infer a review from CI alone."""
    if type(value) is not dict or any(type(k) is not str for k in value):
        raise ValueError("implementation review and CI fields differ")
    fields = set(_IMPLEMENTATION_PR_FIELDS) | {"integrated_run_id"}
    if "reviewed_successors" in value:
        fields.add("reviewed_successors")
    implementation = _mapping(value, fields, "implementation review and CI")
    integrated = _positive(implementation["integrated_run_id"], "integrated_run_id")
    anchor = {k: implementation[k] for k in _IMPLEMENTATION_PR_FIELDS}
    successors = implementation.get("reviewed_successors", [])
    if type(successors) is not list or (
        "reviewed_successors" in implementation
        and not 1 <= len(successors) <= _MAX_REVIEWED_SUCCESSORS
    ):
        raise ValueError("reviewed implementation successor roster differs")
    rows = []
    pr_numbers: set[int] = set()
    commits: set[str] = set()
    runs = {integrated}
    for item in (anchor, *successors):
        row = _mapping(
            item, set(_IMPLEMENTATION_PR_FIELDS), "reviewed implementation checkpoint"
        )
        pr = _positive(row["pr_number"], "pr_number")
        head = _sha(row["pr_head_sha"], "implementation PR HEAD")
        merge = _sha(row["merge_sha"], "implementation merge")
        ids = {_positive(row[k], k) for k in _IMPLEMENTATION_RUN_FIELDS}
        if pr in pr_numbers or head == merge or {head, merge} & commits:
            raise ValueError("reviewed implementation checkpoint identity reused")
        if len(ids) != len(_IMPLEMENTATION_RUN_FIELDS) or ids & runs:
            raise ValueError("implementation CI identities must be distinct")
        pr_numbers.add(pr)
        commits.update((head, merge))
        runs.update(ids)
        rows.append(dict(row))
    return tuple(rows), integrated


def _decode_manifest(
    raw: bytes,
    *,
    preview: ExpiredRolloverPreview,
    candidate_oid: str,
    allow_legacy: bool = False,
    autonomous: bool = False,
) -> tuple[dict[str, Any], set[str]]:
    if type(raw) is not bytes or not 0 < len(raw) <= _MAX_EVIDENCE_BYTES:
        raise ValueError(
            "production rollover requires bounded canonical owner evidence"
        )
    try:
        evidence = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise ValueError("owner evidence must be strict JSON") from None
    evidence = _mapping(
        evidence,
        {
            "schema",
            "binding",
            "archive",
            "conflict_review",
            "implementation",
            "unresolved",
            "execution_policy" if autonomous else "owner_statement",
        },
        "owner evidence",
    )
    legacy = (
        not autonomous
        and allow_legacy is True
        and evidence["schema"] == _LEGACY_EVIDENCE_SCHEMA
    )
    statement = _LEGACY_OWNER_STATEMENT if legacy else _OWNER_STATEMENT
    expected_schema = (
        _POLICY_EVIDENCE_SCHEMA
        if autonomous
        else _LEGACY_EVIDENCE_SCHEMA
        if legacy
        else _EVIDENCE_SCHEMA
    )
    if (
        tx._canonical_record(evidence) != raw
        or type(evidence["schema"]) is not str
        or evidence["schema"] != expected_schema
        or (
            evidence["execution_policy"] != _ROLLOVER_POLICY
            if autonomous
            else evidence["owner_statement"] != statement
        )
    ):
        raise ValueError("owner evidence canonical bytes or statement differs")
    if type(evidence["unresolved"]) is not list or evidence["unresolved"]:
        raise ValueError("unresolved material evidence prevents rollover")
    binding = _mapping(
        evidence["binding"],
        {
            "intent_sha256",
            "source_proof_sha256",
            "inventory_sha256",
            "registry_history_sha256",
            "workflow_history_sha256",
            "historical_pr_sha256",
        },
        "evidence binding",
    )
    for k, v in binding.items():
        _digest_pin(v, k)
    if binding["intent_sha256"] != _digest(_base_intent(preview, candidate_oid)):
        raise ValueError("owner evidence is for a different exact rollover intent")
    archive = evidence["archive"]
    if type(archive) is not list or not (4 if legacy else 0) <= len(archive) <= 64:
        raise ValueError("owner historical archive roster differs")
    scopes = set()
    digests = set()
    references = set()
    for item in archive:
        row = _mapping(
            item,
            {"scope", "reference", "sha256", "resolution"},
            "historical archive record",
        )
        scope = row["scope"]
        if type(scope) is not str or scope not in _ARCHIVE_SCOPES:
            raise ValueError("unrecognized historical archive scope")
        scopes.add(scope)
        ref = _text(row["reference"], "historical evidence reference")
        digest = _digest_pin(row["sha256"], "historical evidence digest")
        _text(row["resolution"], "historical reconciliation basis")
        if (scope, ref) in references:
            raise ValueError("duplicate historical archive reference")
        references.add((scope, ref))
        digests.add(digest)
    if legacy and scopes != _ARCHIVE_SCOPES:
        raise ValueError("legacy owner archive must cover every historical scope")
    review = _mapping(
        evidence["conflict_review"],
        {
            "candidate_head_sha",
            "candidate_tree",
            "reviewer",
            "reference",
            "sha256",
            "result",
            "blocking_findings",
        },
        "conflict review",
    )
    if (
        _sha(review["candidate_head_sha"], "reviewed candidate")
        != preview.candidate_head_sha
        or review["result"] != "PASS"
        or type(review["blocking_findings"]) is not int
        or review["blocking_findings"] != 0
    ):
        raise ValueError("candidate conflict review is not exact and passing")
    _sha(review["candidate_tree"], "reviewed tree")
    _text(review["reviewer"], "conflict reviewer")
    _text(review["reference"], "conflict review reference")
    digests.add(_digest_pin(review["sha256"], "conflict review evidence digest"))
    _implementation_review_chain(evidence["implementation"])
    return evidence, digests


def _decode_evidence(
    raw: bytes,
    files: Mapping[str, bytes],
    *,
    preview: ExpiredRolloverPreview,
    candidate_oid: str,
    autonomous: bool = False,
) -> dict[str, Any]:
    evidence, digests = _decode_manifest(
        raw,
        preview=preview,
        candidate_oid=candidate_oid,
        autonomous=autonomous,
    )
    if (
        type(files) is not dict
        or any(
            type(k) is not str or type(v) is not bytes or not v
            for k, v in files.items()
        )
        or set(files) != digests
    ):
        raise ValueError("exact archive and review evidence files required")
    if sum(len(v) for v in files.values()) > _MAX_ARCHIVE_BYTES:
        raise ValueError("archive evidence exceeds bound")
    if any(hashlib.sha256(v).hexdigest() != k for k, v in files.items()):
        raise ValueError("archive or review evidence bytes differ")
    return evidence


def _affected_history(
    api: _ProductionTransport,
    preview: ExpiredRolloverPreview,
    candidate_oid: str,
    *,
    after: bool,
) -> tuple[dict[str, str], Any]:
    oid = candidate_oid if after else preview.before_oid
    history = observe_retained_lease_history(
        api,
        snapshot=tx._snapshot(preview, oid, after=after),
        expected_root_oid=_sha(preview.expected_registry_root_oid, "registry root"),
    )
    old = preview.before_projection.status
    assert old.lease_branch is not None
    affected = {old.lease_branch: _sha(old.head_sha, "old HEAD")}
    for epoch in history.retained:
        status = epoch.projection.status
        if status.owner != OWNER_LOGIN or status.lease_branch is None:
            raise ValueError("retained production owner fence differs")
        head = _sha(status.head_sha, "retained HEAD")
        if status.lease_branch in affected and affected[status.lease_branch] != head:
            raise ValueError("retained production ref collides")
        affected[status.lease_branch] = head
    return affected, history


def _validate_histories(
    histories: Any, affected: dict[str, str]
) -> list[dict[str, Any]]:
    if type(histories) is not list or len(histories) != len(affected):
        raise ValueError("all affected epoch workflow histories required")
    observed = {}
    seen_runs = set()
    seen_jobs = set()
    seen_artifacts = set()
    seen_nodes = set()
    for row in histories:
        if type(row) is not dict:
            raise ValueError("native workflow history required")
        branch = row.get("branch")
        if (
            type(branch) is not str
            or branch not in affected
            or branch in observed
            or row.get("schema") != "fenced_visible_workflow_history_v1"
            or row.get("repository") != REPOSITORY
            or row.get("repository_id") != REPOSITORY_ID
            or row.get("repository_node_id") != REPOSITORY_NODE_ID
            or row.get("head_sha") != affected[branch]
            or row.get("visible_census_double_read") is not True
        ):
            raise ValueError("production workflow history identity differs")
        for key in (
            "historical_roster_complete",
            "artifact_history_complete",
            "artifact_bytes_verified",
            "lease_reassignment_authorized",
            "cleanup_authorized",
        ):
            if row.get(key) is not False:
                raise ValueError("workflow census may not assert authority")
        runs = row.get("runs")
        if type(runs) is not list:
            raise ValueError("workflow run roster malformed")
        for run in runs:
            rid = _positive(run["run_id"], "run id")
            if rid in seen_runs:
                raise ValueError("duplicate run across epoch histories")
            seen_runs.add(rid)
            for attempt in run["attempts"]:
                for job in attempt["jobs"]:
                    jid = _positive(job["id"], "job id")
                    if jid in seen_jobs:
                        raise ValueError("duplicate job across epoch histories")
                    seen_jobs.add(jid)
            for artifact in run["artifacts"]:
                aid = _positive(artifact["id"], "artifact id")
                node = _text(artifact["node_id"], "artifact node")
                if aid in seen_artifacts or node in seen_nodes:
                    raise ValueError("duplicate artifact across epoch histories")
                seen_artifacts.add(aid)
                seen_nodes.add(node)
        observed[branch] = row
    return [observed[name] for name in sorted(affected)]


def _observe_before(
    api: _ProductionTransport,
    preview: ExpiredRolloverPreview,
    candidate_oid: str,
) -> tuple[dict[str, str], RolloverSourceProof]:
    api.require_prospective_clock(preview)
    api.require_identity(preview)
    expected = tx._expected_refs(preview, candidate_oid, after=False)
    if tx._read_refs(api, preview) != expected:
        raise ValueError("production rollover exact before refs differ")
    verify_expired_rollover_candidate(preview, candidate_oid=candidate_oid, api=api)
    proof = api.source_proof(preview)
    if (
        type(proof) is not RolloverSourceProof
        or proof.task_contract_digest != preview.old_packet.contract_digest()
    ):
        raise ValueError("production local source proof differs")
    affected, history = _affected_history(api, preview, candidate_oid, after=False)
    histories = _validate_histories(api.workflow_histories(affected), affected)
    prs = api.historical_prs(tuple(sorted(affected)))
    inventory = api.inventory()
    old_branch = preview.before_projection.status.lease_branch
    current = next(row for row in histories if row["branch"] == old_branch)
    fresh = preview_expired_rollover(
        tx._snapshot(preview, preview.before_oid, after=False),
        tx._expired_lease(preview),
        inventory,
        previous_packet=preview.old_packet,
        expected_main_sha=preview.new_packet.base_sha,
        candidate_head_sha=preview.candidate_head_sha,
        attempts=current["latest_attempts"],
        artifacts=current["artifact_observations"],
        now=tx._EPOCH + timedelta(microseconds=preview.observed_at_us),
        expected_projection_publisher_id=OWNER_ID,
        api=api,
        expected_registry_root_oid=preview.expected_registry_root_oid,
    )
    if fresh != preview or tx._canonical_record(
        _base_intent(fresh, candidate_oid)
    ) != tx._canonical_record(_base_intent(preview, candidate_oid)):
        raise ValueError("production fresh reconciliation differs from exact proposal")
    if (
        _validate_histories(api.workflow_histories(affected), affected) != histories
        or api.historical_prs(tuple(sorted(affected))) != prs
    ):
        raise ValueError("production history changed during inventory")
    new_branch = preview.after_projection.status.lease_branch
    if new_branch is None or api.historical_prs((new_branch,)):
        raise ValueError("prospective epoch has prior PR history")
    api.require_expected_new_ci(preview, before_creation=True)
    api.require_identity(preview)
    if tx._read_refs(api, preview) != expected:
        raise ValueError("production refs changed during before observation")
    api.require_prospective_clock(preview)
    binding = {
        "intent_sha256": _digest(_base_intent(preview, candidate_oid)),
        "source_proof_sha256": _digest(asdict(proof)),
        "inventory_sha256": _digest(inventory),
        "registry_history_sha256": _digest(asdict(history)),
        "workflow_history_sha256": _digest(histories),
        "historical_pr_sha256": _digest(prs),
    }
    return binding, proof


def _execute(
    preview: ExpiredRolloverPreview,
    *,
    candidate_oid: str,
    api: _ProductionTransport,
    evidence_bytes: bytes,
    evidence_files: dict[str, bytes],
    expected_evidence_sha256: str,
    owner_comment_id: int | None,
    journal_directory: Path,
    apply: bool = False,
) -> dict[str, object]:
    """Private mechanism; public entry fixes the authenticated HTTP transport."""
    if apply is not True:
        raise ValueError("production rollover requires explicit owner apply=True")
    candidate = _target(preview, candidate_oid)
    digest = _digest_pin(expected_evidence_sha256, "expected owner evidence")
    if (
        type(evidence_bytes) is not bytes
        or hashlib.sha256(evidence_bytes).hexdigest() != digest
    ):
        raise ValueError("expected owner evidence SHA-256 differs")
    autonomous = owner_comment_id is None
    evidence = _decode_evidence(
        evidence_bytes,
        evidence_files,
        preview=preview,
        candidate_oid=candidate,
        autonomous=autonomous,
    )
    comment = (
        None if autonomous else _positive(owner_comment_id, "owner approval comment")
    )
    body = (
        None
        if autonomous
        else render_owner_rollover_authorization(preview, candidate, digest)
    )
    authorization = {
        "evidence_sha256": digest,
        "owner_comment_id": comment,
        "owner_body_sha256": hashlib.sha256(body.encode()).hexdigest()
        if body is not None
        else None,
        "binding": evidence["binding"],
        "implementation": evidence["implementation"],
        "archive_digests": sorted(evidence_files),
        "evidence_manifest": evidence,
    }
    intent = {**_base_intent(preview, candidate), "owner_authorization": authorization}

    def approve() -> None:
        api.require_rollover_authorization(comment, body)
        api.require_reviewed_implementation(
            preview.new_packet.base_sha, evidence["implementation"]
        )
        api.require_rollover_authorization(comment, body)

    def before() -> None:
        api.require_prospective_clock(preview)
        approve()
        binding, proof = _observe_before(api, preview, candidate)
        if (
            binding != evidence["binding"]
            or proof.candidate_tree != evidence["conflict_review"]["candidate_tree"]
        ):
            raise ValueError(
                "fresh production observations differ from owner-approved evidence"
            )
        api.require_rollover_authorization(comment, body)
        if tx._read_refs(api, preview) != tx._expected_refs(
            preview, candidate, after=False
        ):
            raise ValueError("production ref fence changed after owner approval")
        api.require_prospective_clock(preview)

    def after(published: bool) -> None:
        api.require_identity(preview)
        expected = tx._expected_refs(preview, candidate, after=True)
        if tx._read_refs(api, preview) != expected:
            raise ValueError("production rollover after refs differ")
        observed = inspect_expired_rollover(preview, candidate_oid=candidate, api=api)
        state = (
            "AFTER_OBSERVED_UNATTRIBUTED"
            if published
            else "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
        )
        if observed["state"] != state:
            raise ValueError("production rollover projection state differs")
        inventory, names = tx._observe_visible_after(
            api,
            preview,
            candidate,
            projection_published=published,
            allow_new_active=True,
        )
        affected, _ = _affected_history(api, preview, candidate, after=True)
        # Newly created source ref may trigger the expected Fast CI. Workflow metadata alone is not permission proof.
        # This is not approval of that CI or permission to start worker tasks.
        expected_names = set(affected) | {preview.after_projection.status.lease_branch}
        if set(names) != expected_names:
            raise ValueError("production after affected history roster differs")
        histories = _validate_histories(api.workflow_histories(affected), affected)
        if (
            _digest(histories) != evidence["binding"]["workflow_history_sha256"]
            or _digest(api.historical_prs(tuple(sorted(affected))))
            != evidence["binding"]["historical_pr_sha256"]
        ):
            raise ValueError("old production epoch history changed after CAS")
        new_branch = preview.after_projection.status.lease_branch
        if new_branch is None or api.historical_prs((new_branch,)):
            raise ValueError("new epoch has unexpected PR history")
        api.require_expected_new_ci(
            preview,
            active_observed=preview.after_projection.status.lease_branch
            in inventory["unfinished_workflow_branches"],
        )
        api.require_rollover_authorization(comment, body)
        api.require_identity(preview)
        if tx._read_refs(api, preview) != expected:
            raise ValueError("production rollover after fence changed")

    from tools.github_coordination_partial_reconciliation import (
        _verify_prior_resolution,
    )

    return tx._execute_journaled_rollover(
        preview,
        candidate,
        api=api,
        verify_resolved_prior=lambda directory, filename, first: (
            _verify_prior_resolution(
                api,
                tx._snapshot(preview, preview.before_oid, after=False),
                _sha(preview.expected_registry_root_oid, "current registry root"),
                preview.new_packet.base_sha,
                directory,
                filename,
                first,
            )
        ),
        journal_directory=journal_directory,
        intent=intent,
        require_before=before,
        require_after=after,
        schema=_SCHEMA,
        receipt_schema=(
            "cooperative_expired_rollover_observation_v2"
            if autonomous
            else "cooperative_expired_rollover_observation_v1"
        ),
        read_clock=lambda: api.require_prospective_clock(preview),
        flags={
            **_FLAGS,
            "owner_authorization_observed": not autonomous,
            **({"execution_policy": _ROLLOVER_POLICY} if autonomous else {}),
            "historical_roster_machine_verified": False,
            "nonessential_historical_archive_required": False,
            "external_writers_excluded": False,
        },
    )


@dataclass(frozen=True)
class _PartialObservationPins:
    main_sha: str
    journal_sha256: str


def _reconstruct_recovery_intent(
    api: _ProductionTransport,
    intent: dict[str, Any],
    *,
    before: str,
    candidate: str,
    digest: str,
) -> tuple[ExpiredRolloverPreview, dict[str, Any]]:
    """Validate the original immutable proposal without treating it as authority."""
    if (
        intent.get("repository") != REPOSITORY
        or intent.get("candidate_oid") != candidate
    ):
        raise ValueError("production recovery target differs")
    auth = _mapping(
        intent.get("owner_authorization"),
        {
            "evidence_sha256",
            "owner_comment_id",
            "owner_body_sha256",
            "binding",
            "implementation",
            "archive_digests",
            "evidence_manifest",
        },
        "recovery owner authorization",
    )
    if auth["evidence_sha256"] != digest:
        raise ValueError("production recovery evidence pin differs")
    preview = tx._restore_preview_from_intent(api, intent, before, candidate)
    _target(preview, candidate)
    comment = tx._cooperative_journal_owner_comment(auth)
    manifest_bytes = tx._canonical_record(auth["evidence_manifest"])
    manifest, digests = _decode_manifest(
        manifest_bytes,
        preview=preview,
        candidate_oid=candidate,
        allow_legacy=True,
        autonomous=comment is None,
    )
    if (
        hashlib.sha256(manifest_bytes).hexdigest() != digest
        or tx._canonical_record(auth["binding"])
        != tx._canonical_record(manifest["binding"])
        or tx._canonical_record(auth["implementation"])
        != tx._canonical_record(manifest["implementation"])
        or auth["archive_digests"] != sorted(digests)
    ):
        raise ValueError(
            "production recovery evidence manifest differs from approved digest"
        )
    if tx._canonical_record(intent) != tx._canonical_record(
        {**_base_intent(preview, candidate), "owner_authorization": auth}
    ):
        raise ValueError("production journal intent differs from immutable candidate")
    body_digest = (
        hashlib.sha256(
            _render_owner_rollover_authorization(
                preview, candidate, digest, schema=manifest["schema"]
            ).encode()
        ).hexdigest()
        if comment is not None
        else None
    )
    if body_digest != auth["owner_body_sha256"] or auth["binding"][
        "intent_sha256"
    ] != _digest(_base_intent(preview, candidate)):
        raise ValueError("production journal approval binding differs")
    return preview, manifest


def _recover(
    *,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_evidence_sha256: str,
    api: _ProductionTransport,
    journal_directory: Path,
    partial: _PartialObservationPins | None = None,
) -> dict[str, object]:
    before = _sha(expected_before_oid, "recovery before")
    candidate = _sha(expected_candidate_oid, "recovery candidate")
    digest = _digest_pin(expected_evidence_sha256, "recovery owner evidence")
    directory = _open_journal_directory(journal_directory, exclusive=False)
    name = f"rollover-{before}.jsonl"
    try:
        first = tx._read_journal(directory, name, expected=None, schema=_SCHEMA)
        identity = tx._directory_identity(os.fstat(directory))
        if partial is not None and (
            first[1] != partial.journal_sha256
            or first[0][-1]["stage"] != "REF-ACKNOWLEDGED"
        ):
            raise ValueError("partial rollover journal digest or stage differs")
        intent = first[0][0]["intent"]
        preview, _ = _reconstruct_recovery_intent(
            api, intent, before=before, candidate=candidate, digest=digest
        )
        api.require_identity(preview)
        refs = tx._read_refs(api, preview)
        state: object
        expired_observed_us: int | None = None
        if partial is not None:
            timing = preview.after_projection.lease_timing
            expired_observed_us = _utc_us(tx._clock())
            if timing is None or expired_observed_us < timing.expires_us:
                raise ValueError("partial rollover requires an expired successor")
            expected = replace(
                tx._expected_refs(preview, candidate, after=True),
                main=partial.main_sha,
            )
            if refs != expected:
                raise ValueError("partial rollover exact ref pins differ")
            result = _inspect_rollover(
                preview,
                candidate_oid=candidate,
                api=api,
                require_staged_branch=True,
                expected_observed_main_sha=partial.main_sha,
            )
            if result["state"] != "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD":
                raise ValueError("partial rollover requires the old Issue projection")
            _affected_history(api, preview, candidate, after=True)
            state = result["state"]
        elif refs == tx._expected_refs(preview, candidate, after=False):
            if first[0][-1]["stage"] in tx._STAGES[2:]:
                # The durable journal records a successful ref ACK. A later
                # before-image cannot erase that observation; do not attribute
                # the reversal or authorize replay.
                state = "CONFLICTING_REFS_HOLD"
            else:
                result = verify_expired_rollover_candidate(
                    preview, candidate_oid=candidate, api=api
                )
                _affected_history(api, preview, candidate, after=False)
                state = result["state"]
        elif refs == tx._expected_refs(preview, candidate, after=True):
            result = inspect_expired_rollover(preview, candidate_oid=candidate, api=api)
            _affected_history(api, preview, candidate, after=True)
            state = result["state"]
        else:
            state = "CONFLICTING_REFS_HOLD"
        api.require_identity(preview)
        if (
            tx._read_refs(api, preview) != refs
            or tx._read_journal(directory, name, expected=intent, schema=_SCHEMA)
            != first
            or tx._directory_identity(journal_directory.lstat()) != identity
        ):
            raise ValueError("production recovery observation changed")
        receipt: dict[str, object] = {
            "schema": "cooperative_expired_rollover_recovery_v1",
            "state": state,
            "journal_stage": first[0][-1]["stage"],
            "journal_sha256": first[1],
            "before_oid": before,
            "candidate_oid": candidate,
            "observed_registry_oid": refs.registry,
            "observed_new_branch_oid": refs.new,
            "proposal_reconstructed_from_journal": True,
            "write_attribution_verified": False,
            **_FLAGS,
        }
        if partial is not None:
            assert expired_observed_us is not None
            if _utc_us(tx._clock()) < expired_observed_us:
                raise ValueError("partial rollover observation clock regressed")
            receipt.update(
                schema="cooperative_partial_rollover_observation_v1",
                proposal_main_sha=preview.new_packet.base_sha,
                observed_main_sha=partial.main_sha,
                proposal_main_on_observed_first_parent=True,
                expired_at_owner_clock=True,
                material_activity_reconciled=False,
            )
        return receipt
    finally:
        os.close(directory)


def observe_cooperative_rollover_binding(
    token: str,
    preview: ExpiredRolloverPreview,
    *,
    candidate_oid: str,
    source_repository: Path,
    resolutions: dict[str, TreeEntry | None],
) -> dict[str, Any]:
    """Read-only exact binding for owner review; both candidate objects must exist remotely."""
    from tools.github_coordination_cooperative_rollover_http import _WriterApi

    candidate = _target(preview, candidate_oid)
    old = preview.before_projection.status
    assert old.lease_epoch is not None
    api = _WriterApi(
        token,
        task_id=old.task_id,
        epoch=old.lease_epoch,
        preview=preview,
        candidate_oid=candidate,
        source_repository=source_repository,
        resolutions=resolutions,
    )
    binding, proof = _observe_before(api, preview, candidate)
    return {
        "schema": "cooperative_expired_rollover_binding_v1",
        "decision": "HOLD",
        "binding": binding,
        "source_proof": asdict(proof),
        **_FLAGS,
    }


def execute_cooperative_rollover(
    token: str,
    preview: ExpiredRolloverPreview,
    *,
    candidate_oid: str,
    source_repository: Path,
    resolutions: dict[str, TreeEntry | None],
    evidence_bytes: bytes,
    evidence_files: dict[str, bytes],
    expected_evidence_sha256: str,
    journal_directory: Path,
    owner_comment_id: int | None = None,
    apply: bool = False,
) -> dict[str, object]:
    """One exact reviewed rollover, never a generic writer.

    Policy v3 needs no new human comment; legacy v2 retains the exact
    approval mechanism. Both require immutable candidates, exact conflict
    review files, fresh reconciliation and reviewed runtime. Never replay
    uncertain intents or delete retained refs.
    """
    if apply is not True:
        raise ValueError("production rollover requires explicit owner apply=True")
    from tools.github_coordination_cooperative_rollover_http import _WriterApi

    candidate = _target(preview, candidate_oid)
    if type(evidence_bytes) is not bytes or hashlib.sha256(
        evidence_bytes
    ).hexdigest() != _digest_pin(expected_evidence_sha256, "expected owner evidence"):
        raise ValueError("owner evidence digest differs")
    if type(source_repository) is not type(Path()) or type(resolutions) is not dict:
        raise ValueError(
            "production source proof requires native local repository and pins"
        )
    autonomous = owner_comment_id is None
    evidence = _decode_evidence(
        evidence_bytes,
        evidence_files,
        preview=preview,
        candidate_oid=candidate,
        autonomous=autonomous,
    )
    comment = (
        None if autonomous else _positive(owner_comment_id, "owner approval comment")
    )
    body = (
        None
        if autonomous
        else render_owner_rollover_authorization(
            preview, candidate, expected_evidence_sha256
        )
    )
    old = preview.before_projection.status
    assert old.lease_epoch is not None
    api = _WriterApi(
        token,
        task_id=old.task_id,
        epoch=old.lease_epoch,
        preview=preview,
        candidate_oid=candidate,
        source_repository=source_repository,
        resolutions=resolutions,
        owner_comment_id=comment,
        implementation=evidence["implementation"],
        authorization_body=body,
        enabled=True,
        autonomous=autonomous,
    )
    return _execute(
        preview,
        candidate_oid=candidate,
        api=api,
        evidence_bytes=evidence_bytes,
        evidence_files=evidence_files,
        expected_evidence_sha256=expected_evidence_sha256,
        owner_comment_id=comment,
        journal_directory=journal_directory,
        apply=True,
    )


def recover_cooperative_rollover(
    token: str,
    *,
    task_id: str,
    epoch: int,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_evidence_sha256: str,
    journal_directory: Path,
) -> dict[str, object]:
    """Read-only independent recovery; no owner mutation opt-in, even after expiry."""
    from tools.github_coordination_cooperative_rollover_http import _WriterApi

    api = _WriterApi(
        token, task_id=task_id, epoch=epoch, candidate_oid=expected_candidate_oid
    )
    return _recover(
        expected_before_oid=expected_before_oid,
        expected_candidate_oid=expected_candidate_oid,
        expected_evidence_sha256=expected_evidence_sha256,
        api=api,
        journal_directory=journal_directory,
    )


def archive_prepared_cooperative_rollover(
    token: str,
    *,
    task_id: str,
    epoch: int,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_evidence_sha256: str,
    expected_journal_sha256: str,
    expected_current_main_sha: str,
    source_repository: Path,
    implementation: dict[str, Any],
    journal_directory: Path,
    record: bool = False,
) -> dict[str, object]:
    """Abandon a never-dispatched local intent without changing its bytes.

    The trusted owner explicitly opts in. The exact PREPARED-only durable
    prefix precedes all dispatch intents in the reviewed protocol. Observe
    current authenticated before refs and projection, including retained
    registry history, under the same exclusive local writer lock. An archive
    is not proof of external writer absence or permission to replay. A new
    proposal requires fresh evidence, approval, and a different candidate.
    """
    if record is not True:
        raise ValueError("PREPARED archival requires explicit owner record=True")
    from tools.github_coordination_cooperative_rollover_http import _WriterApi
    from tools.github_coordination_issue_projection import observe_issue_projection
    from tools.github_lease_reconciliation import _main_first_parent_chain

    before = _sha(expected_before_oid, "abandoned before")
    candidate = _sha(expected_candidate_oid, "abandoned candidate")
    evidence = _digest_pin(expected_evidence_sha256, "abandoned owner evidence")
    digest = _digest_pin(expected_journal_sha256, "abandoned journal")
    main = _sha(expected_current_main_sha, "current reviewed main")
    if type(source_repository) is not type(Path()) or type(implementation) is not dict:
        raise ValueError("PREPARED archival requires reviewed implementation pins")
    directory = _open_journal_directory(journal_directory, exclusive=True)
    name = f"rollover-{before}.jsonl"
    archive = f"{tx._PREPARED_ARCHIVE_PREFIX}{before}-{digest}.jsonl"
    try:
        first = tx._read_journal(directory, name, expected=None, schema=_SCHEMA)
        identity = tx._directory_identity(os.fstat(directory))
        if first[1] != digest or len(first[0]) != 1:
            raise ValueError("archival requires the exact PREPARED-only journal")
        filenames = set(os.listdir(directory))
        if (
            archive in filenames
            or f"rollover-resolution-{before}.jsonl" in filenames
            or tx._readback_name(before) in filenames
        ):
            raise ValueError("unexpected PREPARED archive or paired resolution")
        tx._require_paired_readbacks(directory)
        prior_archives = tx._read_prepared_archives(directory, schema=_SCHEMA)
        api = _WriterApi(
            token,
            task_id=task_id,
            epoch=epoch,
            candidate_oid=candidate,
            source_repository=source_repository,
            implementation=implementation,
        )
        intent = first[0][0]["intent"]
        preview, _ = _reconstruct_recovery_intent(
            api, intent, before=before, candidate=candidate, digest=evidence
        )
        expected = replace(
            tx._expected_refs(preview, candidate, after=False), main=main
        )

        def projection() -> None:
            observed = observe_issue_projection(
                api,
                projection=preview.before_projection,
                expected_publisher_user_id=preview.publisher_id,
            )
            if observed.comment_id != preview.old_comment_id:
                raise ValueError("PREPARED archival projection comment differs")

        api.require_identity(preview)
        if tx._read_refs(api, preview) != expected:
            raise ValueError("PREPARED archival requires exact before refs")
        _main_first_parent_chain(api, base=preview.new_packet.base_sha, current=main)
        api.require_reviewed_implementation(main, implementation)
        projection()
        _affected_history(api, preview, candidate, after=False)
        new_branch = preview.after_projection.status.lease_branch
        if new_branch is None or api.historical_prs((new_branch,)):
            raise ValueError("PREPARED archival prospective branch has PR history")
        api.require_expected_new_ci(preview, before_creation=True)
        projection()
        api.require_identity(preview)
        if (
            tx._read_refs(api, preview) != expected
            or tx._read_journal(directory, name, expected=intent, schema=_SCHEMA)
            != first
            or tx._directory_identity(os.fstat(directory)) != identity
            or tx._directory_identity(journal_directory.lstat()) != identity
            or tx._read_prepared_archives(directory, schema=_SCHEMA) != prior_archives
            or archive in os.listdir(directory)
            or f"rollover-resolution-{before}.jsonl" in os.listdir(directory)
            or tx._readback_name(before) in os.listdir(directory)
        ):
            raise ValueError("PREPARED archival observations changed")
        # Single same-directory atomic rename under the cooperative exclusive
        # lock. No journal bytes are overwritten or deleted; if interrupted,
        # either the old active blocker or the content-addressed archive exists.
        os.rename(name, archive, src_dir_fd=directory, dst_dir_fd=directory)
        os.fsync(directory)
        archived = tx._read_journal(
            directory, archive, expected=intent, schema=_SCHEMA, archived_prepared=True
        )
        if (
            archived[:2] != first[:2]
            or archived[2][:-1] != first[2][:-1]
            or name in os.listdir(directory)
            or tx._directory_identity(journal_directory.lstat()) != identity
        ):
            raise ValueError(
                "PREPARED archival readback differs; inspect without retry"
            )
        return {
            "schema": "cooperative_prepared_rollover_archive_v1",
            "local_archive_created": True,
            "archive_name": archive,
            "journal_sha256": digest,
            "journal_stage": "PREPARED",
            "protocol_dispatch_intent_recorded": False,
            "observed_registry_oid": before,
            "observed_new_branch_oid": None,
            "observed_main_sha": main,
            "remote_writes": False,
            **_FLAGS,
        }
    finally:
        os.close(directory)


def observe_partial_cooperative_rollover(
    token: str,
    *,
    task_id: str,
    epoch: int,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_evidence_sha256: str,
    expected_journal_sha256: str,
    expected_current_main_sha: str,
    journal_directory: Path,
) -> dict[str, object]:
    """Observe an expired REF-ACKNOWLEDGED partial rollover without any writes.

    Original main remains part of the immutable proposal. An explicitly pinned
    current main may be its first-parent descendant. No fresh implementation
    review, material activity reconciliation, resolution of the journal or
    authority to PATCH, retry, roll back, or issue a lease is established here.
    """
    from tools.github_coordination_cooperative_rollover_http import _WriterApi

    pins = _PartialObservationPins(
        main_sha=_sha(expected_current_main_sha, "partial rollover current main"),
        journal_sha256=_digest_pin(expected_journal_sha256, "partial rollover journal"),
    )
    api = _WriterApi(
        token, task_id=task_id, epoch=epoch, candidate_oid=expected_candidate_oid
    )
    return _recover(
        expected_before_oid=expected_before_oid,
        expected_candidate_oid=expected_candidate_oid,
        expected_evidence_sha256=expected_evidence_sha256,
        api=api,
        journal_directory=journal_directory,
        partial=pins,
    )


__all__ = [
    "observe_partial_cooperative_rollover",
    "observe_cooperative_rollover_binding",
    "render_owner_rollover_authorization",
    "execute_cooperative_rollover",
    "recover_cooperative_rollover",
    "archive_prepared_cooperative_rollover",
]
