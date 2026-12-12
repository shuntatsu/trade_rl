"""Projection-only reconciliation of an expired, acknowledged partial rollover.

The original transaction is never replayed or amended. The immutable Registry
already contains a stale, expired successor; an authenticated, separately
reviewed operation may only publish that exact non-authoritative projection.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from tools import github_coordination_cooperative_rollover as core
from tools import github_coordination_rollover_transaction as tx
from tools.agent_repo.coordination.leases import _utc_us, lease_branch_name
from tools.github_coordination_cooperative_bootstrap import (
    OWNER_ID,
    OWNER_LOGIN,
    REPOSITORY,
)
from tools.github_coordination_cooperative_projection import (
    _open_journal_directory,
    _read_projection_journal,
)
from tools.github_coordination_cooperative_rollover_http import _REPO_URL, _WriterApi
from tools.github_coordination_disposable_e2e import (
    _reject_duplicate_keys,
    _reject_nonfinite_json_constant,
)
from tools.github_coordination_expired_rollover import (
    ExpiredRolloverPreview,
    _inspect_rollover,
)
from tools.github_coordination_lease_history import observe_retained_lease_history
from tools.github_coordination_production_rollover_preview import _pinned_tree
from tools.github_coordination_registry_snapshot import RegistryRefSnapshot
from tools.github_lease_reconciliation import _main_first_parent_chain, _sha

_SCHEMA = "cooperative_partial_projection_reconciliation_evidence_v1"
_POLICY_SCHEMA = "cooperative_partial_projection_reconciliation_policy_v2"
_POLICY = "authenticated_owner_exact_partial_projection_only_v1"
_STATEMENT = (
    "I authorize only the exact projection-only reconciliation of this expired "
    "partially applied rollover. I have reviewed the current material Task, "
    "Registry, ref, Issue, PR, workflow, attempt, job and artifact evidence and "
    "the exact reviewed implementation and CI. I have quiesced other writers "
    "and accept unavailable nonessential historical records without claiming "
    "complete history. No known material conflict remains. This only publishes "
    "the already persisted planned/stale projection; it does not renew or issue "
    "a lease, authorize a worker, replay or roll back any ref operation, delete "
    "data, or authorize economic execution."
)
_PINS = {
    "task_id",
    "epoch",
    "before_oid",
    "candidate_oid",
    "original_evidence_sha256",
    "original_journal_sha256",
    "main_sha",
}
_BINDING = {
    "candidate_tree",
    "registry_history_sha256",
    "inventory_sha256",
    "workflow_history_sha256",
    "historical_pr_sha256",
    "new_ci_run_count",
    "comment_id",
    "old_body_sha256",
    "new_body_sha256",
    "expires_us",
}
_FLAGS = {
    **core._FLAGS,
    "write_attribution_verified": False,
    "historical_roster_machine_verified": False,
    "external_writers_excluded": False,
}


def _hash(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _pins(value: object) -> dict[str, Any]:
    pins = core._mapping(value, _PINS, "reconciliation pins")
    task = core._text(pins["task_id"], "reconciliation Task ID")
    epoch = core._positive(pins["epoch"], "reconciliation original epoch")
    lease_branch_name(task, epoch, OWNER_LOGIN)
    for key in ("before_oid", "candidate_oid", "main_sha"):
        _sha(pins[key], key)
    if pins["before_oid"] == pins["candidate_oid"]:
        raise ValueError("reconciliation Registry endpoints must differ")
    for key in ("original_evidence_sha256", "original_journal_sha256"):
        core._digest_pin(pins[key], key)
    return dict(pins)


def _parse_manifest(raw: bytes) -> dict[str, Any]:
    if type(raw) is not bytes or not 0 < len(raw) <= core._MAX_EVIDENCE_BYTES:
        raise ValueError("reconciliation requires bounded canonical evidence")
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise ValueError("reconciliation evidence is not strict JSON") from None
    autonomous = type(value) is dict and value.get("schema") == _POLICY_SCHEMA
    manifest = core._mapping(
        value,
        {
            "schema",
            "repository",
            "pins",
            "binding",
            "implementation",
            "execution_policy" if autonomous else "owner_statement",
            "unresolved",
        },
        "reconciliation manifest",
    )
    if (
        tx._canonical_record(manifest) != raw
        or manifest["schema"] != (_POLICY_SCHEMA if autonomous else _SCHEMA)
        or manifest["repository"] != REPOSITORY
        or (
            manifest["execution_policy"] != _POLICY
            if autonomous
            else manifest["owner_statement"] != _STATEMENT
        )
        or type(manifest["unresolved"]) is not list
        or manifest["unresolved"]
    ):
        raise ValueError("reconciliation canonical evidence or statement differs")
    _pins(manifest["pins"])
    core._implementation_review_chain(manifest["implementation"])
    binding = core._mapping(manifest["binding"], _BINDING, "material binding")
    _sha(binding["candidate_tree"], "reconciliation candidate tree")
    for key in _BINDING:
        if key.endswith("_sha256"):
            core._digest_pin(binding[key], key)
    for key in ("expires_us", "comment_id"):
        core._positive(binding[key], key)
    count = binding["new_ci_run_count"]
    if type(count) is not int or count not in (0, 1):
        raise ValueError("reconciliation unexpected new epoch CI count")
    return manifest


def render_reconciliation_authorization(evidence_bytes: bytes) -> str:
    """Render an exact proposal for the owner, not an approval or dispatch."""
    manifest = _parse_manifest(evidence_bytes)
    if manifest["schema"] != _SCHEMA:
        raise ValueError("owner authorization rendering requires legacy manifest")
    payload = {
        **manifest["pins"],
        "repository": REPOSITORY,
        "schema": _SCHEMA,
        "comment_id": manifest["binding"]["comment_id"],
        "reconciliation_evidence_sha256": _hash(evidence_bytes),
    }
    return (
        "<!-- cooperative-projection-reconciliation-owner-authorization-v1 -->\n\n"
        + _STATEMENT
        + "\n\n```json\n"
        + tx._canonical_record(payload).decode("utf-8")
        + "\n```\n"
    )


def _authorization_pins(
    manifest: dict[str, Any], owner_comment_id: object, raw: bytes
) -> tuple[int | None, str | None]:
    if manifest["schema"] == _POLICY_SCHEMA:
        if owner_comment_id is not None:
            raise ValueError("reconciliation policy cannot carry an owner comment")
        return None, None
    return (
        core._positive(owner_comment_id, "reconciliation owner approval"),
        render_reconciliation_authorization(raw),
    )


def _policy_receipt_fields(manifest: dict[str, Any]) -> dict[str, Any]:
    if manifest["schema"] != _POLICY_SCHEMA:
        return {}
    return {"execution_policy": _POLICY, "owner_authorization_observed": False}


class _ReconciliationApi(_WriterApi):
    """Fixed owner transport; the original CAS and projection APIs stay disabled."""

    def __init__(
        self,
        token: str,
        pins: dict[str, Any],
        source_repository: Path | None,
        implementation: dict[str, Any] | None,
        *,
        owner_comment_id: int | None = None,
        authorization_body: str | None = None,
        autonomous: bool = False,
    ) -> None:
        if type(autonomous) is not bool or (
            autonomous
            and (
                owner_comment_id is not None
                or authorization_body is not None
                or source_repository is None
                or type(implementation) is not dict
            )
        ):
            raise ValueError("reconciliation policy mode differs")
        super().__init__(
            token,
            task_id=pins["task_id"],
            epoch=pins["epoch"],
            candidate_oid=pins["candidate_oid"],
            source_repository=source_repository,
            implementation=implementation,
            owner_comment_id=owner_comment_id,
            authorization_body=authorization_body,
            enabled=False,
        )
        self._repair_pins = _pins(pins)
        self._repair_attempted = False
        self._repair_sent = False
        self._repair_target: ExpiredRolloverPreview | None = None
        self._repair_clock_us: int | None = None
        self._repair_autonomous = autonomous
        self._repair_policy_observed = False

    def require_reconciliation_authorization(
        self, comment: int | None, body: str | None
    ) -> None:
        if comment != self._owner_comment or body != self._authorization_body:
            raise ValueError("reconciliation authorization pins differ")
        if not self._repair_autonomous:
            assert comment is not None and body is not None
            self.require_owner_acceptance(comment, body)
            return
        self._repair_policy_observed = False
        self.identity()
        issue = self._request_json("GET", "issues/1057")
        if (
            type(issue) is not dict
            or type(issue.get("number")) is not int
            or issue["number"] != 1057
            or issue.get("state") != "open"
            or issue.get("repository_url") != _REPO_URL
        ):
            raise ValueError("reconciliation coordinator policy Issue differs")
        self.identity()
        self._repair_policy_observed = True

    def _repair_authorized(self) -> bool:
        return (
            self._repair_policy_observed
            if self._repair_autonomous
            else self._approval_observed
        )

    def require_expired(self, preview: ExpiredRolloverPreview) -> None:
        timing = preview.after_projection.lease_timing
        now = _utc_us(tx._clock())
        if (
            timing is None
            or now < timing.expires_us
            or (self._repair_clock_us is not None and now < self._repair_clock_us)
        ):
            raise ValueError(
                "reconciliation successor is not expired or clock regressed"
            )
        self._repair_clock_us = now

    def _exchange(self, method: str, url: str, body: dict[str, Any]) -> dict[str, Any]:
        if method != "PATCH":
            return super()._exchange(method, url, body)
        preview = self._repair_target
        if (
            type(method) is not str
            or type(url) is not str
            or type(body) is not dict
            or preview is None
            or not self._repair_attempted
            or self._repair_sent
            or not self._repair_authorized()
            or not self._implementation_observed
            or url != f"{_REPO_URL}/issues/comments/{preview.old_comment_id}"
            or tx._canonical_record(body)
            != tx._canonical_record({"body": preview.new_comment_body})
        ):
            raise ValueError("projection reconciliation HTTP scope differs")
        self._repair_sent = True
        return self._send_scoped(method, url, tx._canonical_record(body))

    def dispatch_reconciliation(
        self, preview: ExpiredRolloverPreview, check_journal: Callable[[], None]
    ) -> int:
        with self._lock:
            if (
                self._repair_attempted
                or not self._repair_authorized()
                or not self._implementation_observed
            ):
                raise ValueError("projection reconciliation is not owner-authorized")
            if self._repair_autonomous:
                assert self._implementation_bytes is not None
                self.require_reviewed_implementation(
                    self._repair_pins["main_sha"],
                    json.loads(self._implementation_bytes),
                )
            _check_state(self, preview, self._repair_pins, published=False)
            self.require_reconciliation_authorization(
                self._owner_comment, self._authorization_body
            )
            _check_state(self, preview, self._repair_pins, published=False)
            check_journal()
            self._repair_target = preview
            self._repair_attempted = True
            cid = preview.old_comment_id
            row = self._exchange(
                "PATCH",
                f"{_REPO_URL}/issues/comments/{cid}",
                {"body": preview.new_comment_body},
            )
            user = row.get("user")
            if (
                core._positive(row.get("id"), "reconciliation returned comment") != cid
                or type(user) is not dict
                or core._positive(user.get("id"), "reconciliation publisher")
                != OWNER_ID
                or row.get("issue_url")
                != f"{_REPO_URL}/issues/{preview.before_projection.issue_number}"
                or row.get("body") != preview.new_comment_body
            ):
                raise ValueError("reconciliation projection acknowledgement differs")
            core._text(row.get("updated_at"), "reconciliation projection updated_at")
            return cid


def _original(
    api: _ReconciliationApi, directory: int, pins: dict[str, Any]
) -> tuple[ExpiredRolloverPreview, dict[str, Any], tuple[Any, ...]]:
    first = tx._read_journal(
        directory,
        f"rollover-{pins['before_oid']}.jsonl",
        expected=None,
        schema=core._SCHEMA,
    )
    if (
        first[1] != pins["original_journal_sha256"]
        or first[0][-1]["stage"] != "REF-ACKNOWLEDGED"
    ):
        raise ValueError("reconciliation requires exact acknowledged original journal")
    preview, manifest = core._reconstruct_recovery_intent(
        api,
        first[0][0]["intent"],
        before=pins["before_oid"],
        candidate=pins["candidate_oid"],
        digest=pins["original_evidence_sha256"],
    )
    old = preview.before_projection.status
    if old.task_id != pins["task_id"] or old.lease_epoch != pins["epoch"]:
        raise ValueError("reconciliation original Task fence differs")
    return preview, manifest, first


def _require_refs(
    api: _ReconciliationApi, preview: ExpiredRolloverPreview, pins: dict[str, Any]
) -> None:
    api.require_identity(preview)
    if tx._read_refs(api, preview) != replace(
        tx._expected_refs(preview, pins["candidate_oid"], after=True),
        main=pins["main_sha"],
    ):
        raise ValueError("reconciliation exact ref fence differs")


def _check_state(
    api: _ReconciliationApi,
    preview: ExpiredRolloverPreview,
    pins: dict[str, Any],
    *,
    published: bool | None,
) -> str:
    api.require_expired(preview)
    _require_refs(api, preview, pins)
    result = _inspect_rollover(
        preview,
        candidate_oid=pins["candidate_oid"],
        api=api,
        require_staged_branch=True,
        expected_observed_main_sha=pins["main_sha"],
    )
    state = result["state"]
    before = "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
    after = "AFTER_OBSERVED_UNATTRIBUTED"
    if (
        state not in (before, after)
        or (published is False and state != before)
        or (published is True and state != after)
    ):
        raise ValueError("reconciliation exact projection state differs")
    _require_refs(api, preview, pins)
    api.require_expired(preview)
    return str(state)


def _normalize_inventory(
    inventory: dict[str, Any], preview: ExpiredRolloverPreview
) -> dict[str, Any]:
    """Erase only the expected projection's derived classification change."""
    report = deepcopy(inventory)
    old = preview.before_projection.status
    new = preview.after_projection.status
    names = {old.lease_branch, new.lease_branch}
    for row in report["task_projections"]:
        if row["comment_id"] == preview.old_comment_id:
            row["status"] = new.canonical_payload()
    for row in report["branches"]:
        if row["name"] in names and row["reason"] in (
            "unverified_task_comment",
            "unclassified",
        ):
            row["reason"] = "rollover-projection-classification"
    report["unclassified_branches"] = [
        name for name in report["unclassified_branches"] if name not in names
    ]
    return report


def _observe_material(
    api: _ReconciliationApi,
    preview: ExpiredRolloverPreview,
    original_manifest: dict[str, Any],
    pins: dict[str, Any],
    source_repository: Path,
    *,
    published: bool,
) -> dict[str, Any]:
    _check_state(api, preview, pins, published=published)
    tree = _pinned_tree(api, source_repository, preview.candidate_head_sha)
    if tree != original_manifest["conflict_review"]["candidate_tree"]:
        raise ValueError("reconciliation original reviewed candidate tree differs")
    inventory, names = tx._observe_visible_after(
        api,
        preview,
        pins["candidate_oid"],
        projection_published=published,
        expected_observed_main_sha=pins["main_sha"],
    )
    affected, history = core._affected_history(
        api, preview, pins["candidate_oid"], after=True
    )
    new_branch = preview.after_projection.status.lease_branch
    assert new_branch is not None
    affected[new_branch] = preview.candidate_head_sha
    if set(affected) != set(names):
        raise ValueError("reconciliation affected epoch roster differs")
    histories = core._validate_histories(api.workflow_histories(affected), affected)
    prs = api.historical_prs(tuple(sorted(affected)))
    if any(
        row["head_branch"] == new_branch or row["base_branch"] == new_branch
        for row in prs
    ):
        raise ValueError("reconciliation successor has unexpected PR history")
    # The new epoch may only have the expected initial push CI; every attempt
    # and artifact listing is independently checked by the full fenced census.
    api.require_expected_new_ci(preview)
    current = next(row for row in histories if row["branch"] == new_branch)
    runs = current["runs"]
    expected = {
        row["run_id"]: (
            row["run_id"],
            row["attempts"][-1]["run_attempt"],
            row["attempts"][-1]["status"],
            row["attempts"][-1]["conclusion"],
        )
        for row in runs
    }
    if expected != api._observed_new_ci:
        raise ValueError("reconciliation initial CI and full history differ")
    _check_state(api, preview, pins, published=published)
    timing = preview.after_projection.lease_timing
    assert timing is not None
    return {
        "candidate_tree": tree,
        "registry_history_sha256": core._digest(asdict(history)),
        "inventory_sha256": core._digest(_normalize_inventory(inventory, preview)),
        "workflow_history_sha256": core._digest(histories),
        "historical_pr_sha256": core._digest(prs),
        "new_ci_run_count": len(runs),
        "comment_id": preview.old_comment_id,
        "old_body_sha256": _hash(preview.old_comment_body.encode()),
        "new_body_sha256": _hash(preview.new_comment_body.encode()),
        "expires_us": timing.expires_us,
    }


def _resolution_name(pins: dict[str, Any]) -> str:
    return f"rollover-resolution-{pins['before_oid']}.jsonl"


def _require_no_resolution(directory: int, pins: dict[str, Any]) -> None:
    if _resolution_name(pins) in os.listdir(directory):
        raise FileExistsError(
            "projection reconciliation journal exists; inspect without retry"
        )


def _require_other_resolved(
    api: _ReconciliationApi,
    preview: ExpiredRolloverPreview,
    directory: int,
    pins: dict[str, Any],
) -> None:
    """Reject orphaned or unrelated unresolved journals under the shared lock."""
    from tools.github_coordination_terminal_transaction import (
        _require_no_unresolved_terminal,
    )

    _require_no_unresolved_terminal(directory)
    tx._require_paired_readbacks(directory)
    tx._read_prepared_archives(directory, schema=core._SCHEMA)
    files = set(os.listdir(directory))
    target = f"rollover-{pins['before_oid']}.jsonl"
    for name in sorted(files):
        if name.startswith("rollover-resolution-") and name.endswith(".jsonl"):
            original_name = name.replace("rollover-resolution-", "rollover-", 1)
            if original_name not in files:
                raise ValueError("resolution journal has no original rollover journal")
        elif (
            name.startswith("rollover-") and name.endswith(".jsonl") and name != target
        ):
            first = tx._read_journal(
                directory, name, expected=None, schema=core._SCHEMA
            )
            if (
                first[0][-1]["stage"] == "VERIFIED"
                and name.replace("rollover-", "rollover-resolution-", 1) in files
            ):
                raise ValueError("unexpected resolution of completed original rollover")
            if first[0][-1]["stage"] != "VERIFIED" and not _verify_prior_resolution(
                api,
                tx._snapshot(preview, pins["candidate_oid"], after=True),
                _sha(preview.expected_registry_root_oid, "reconciliation root"),
                pins["main_sha"],
                directory,
                name,
                first,
            ):
                raise ValueError("another unresolved rollover prevents reconciliation")


def _require_original(
    directory: int,
    path: Path,
    identity: tuple[int, ...],
    pins: dict[str, Any],
    first: tuple[Any, ...],
) -> None:
    if (
        tx._directory_identity(path.lstat()) != identity
        or tx._directory_identity(os.fstat(directory)) != identity
        or tx._read_journal(
            directory,
            f"rollover-{pins['before_oid']}.jsonl",
            expected=first[0][0]["intent"],
            schema=core._SCHEMA,
        )
        != first
    ):
        raise ValueError("reconciliation original journal or directory changed")


def observe_partial_reconciliation_binding(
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
    autonomous: bool = False,
) -> dict[str, Any]:
    """Prepare an exact proposal, never authorization or a resolution record."""
    if type(autonomous) is not bool:
        raise ValueError("reconciliation policy mode must be native")
    pins = _pins(
        {
            "task_id": task_id,
            "epoch": epoch,
            "before_oid": expected_before_oid,
            "candidate_oid": expected_candidate_oid,
            "original_evidence_sha256": expected_evidence_sha256,
            "original_journal_sha256": expected_journal_sha256,
            "main_sha": expected_current_main_sha,
        }
    )
    core._implementation_review_chain(implementation)
    if type(source_repository) is not type(Path()):
        raise ValueError("reconciliation requires a native source repository")
    api = _ReconciliationApi(token, pins, source_repository, implementation)
    directory = _open_journal_directory(journal_directory, exclusive=False)
    try:
        _require_no_resolution(directory, pins)
        identity = tx._directory_identity(os.fstat(directory))
        preview, original_manifest, first = _original(api, directory, pins)
        _require_other_resolved(api, preview, directory, pins)
        api.require_reviewed_implementation(pins["main_sha"], implementation)
        binding = _observe_material(
            api, preview, original_manifest, pins, source_repository, published=False
        )
        manifest = {
            "schema": _POLICY_SCHEMA if autonomous else _SCHEMA,
            "repository": REPOSITORY,
            "pins": pins,
            "binding": binding,
            "implementation": implementation,
            **(
                {"execution_policy": _POLICY}
                if autonomous
                else {"owner_statement": _STATEMENT}
            ),
            "unresolved": [],
        }
        raw = tx._canonical_record(manifest)
        manifest = _parse_manifest(raw)
        _require_original(directory, journal_directory, identity, pins, first)
        return {
            "schema": (
                "cooperative_partial_projection_reconciliation_binding_v2"
                if autonomous
                else "cooperative_partial_projection_reconciliation_binding_v1"
            ),
            "decision": "HOLD",
            "manifest": manifest,
            "manifest_sha256": _hash(raw),
            **_FLAGS,
        }
    finally:
        os.close(directory)


def _receipt(intent: dict[str, Any], verified_at_us: object) -> dict[str, Any]:
    observed = core._positive(verified_at_us, "resolution verification time")
    if observed < intent["manifest"]["binding"]["expires_us"]:
        raise ValueError("resolution verification time precedes lease expiry")
    return {
        "schema": (
            "cooperative_partial_projection_resolution_v2"
            if intent["manifest"]["schema"] == _POLICY_SCHEMA
            else "cooperative_partial_projection_resolution_v1"
        ),
        **_policy_receipt_fields(intent["manifest"]),
        "original_journal_sha256": intent["manifest"]["pins"][
            "original_journal_sha256"
        ],
        "evidence_sha256": intent["evidence_sha256"],
        "owner_comment_id": intent["owner_comment_id"],
        "comment_id": intent["manifest"]["binding"]["comment_id"],
        "registry_oid": intent["manifest"]["pins"]["candidate_oid"],
        "projection_published": True,
        "original_rollover_resolved": True,
        "issue_readback_verified": True,
        "verified_at_us": observed,
        **_FLAGS,
    }


def _validate_resolution(
    rows: list[dict[str, Any]], pins: dict[str, Any]
) -> dict[str, Any]:
    intent = {k: v for k, v in rows[0].items() if k != "stage"}
    core._mapping(
        intent,
        {"manifest", "evidence_sha256", "owner_comment_id", "owner_body_sha256"},
        "resolution intent",
    )
    raw = tx._canonical_record(intent["manifest"])
    manifest = _parse_manifest(raw)
    _, body = _authorization_pins(manifest, intent["owner_comment_id"], raw)
    if (
        tx._canonical_record(manifest["pins"]) != tx._canonical_record(pins)
        or _hash(raw) != intent["evidence_sha256"]
        or (None if body is None else _hash(body.encode()))
        != intent["owner_body_sha256"]
    ):
        raise ValueError("resolution intent digest or pins differ")
    if len(rows) >= 2 and tx._canonical_record(rows[1]) != tx._canonical_record(
        {"stage": "DISPATCH-INTENT", **intent}
    ):
        raise ValueError("resolution dispatch intent differs")
    if len(rows) >= 3 and tx._canonical_record(rows[2]) != tx._canonical_record(
        {"stage": "ACKNOWLEDGED", "comment_id": manifest["binding"]["comment_id"]}
    ):
        raise ValueError("resolution acknowledgement differs")
    if len(rows) == 4:
        receipt = rows[3].get("receipt")
        if type(receipt) is not dict or tx._canonical_record(
            rows[3]
        ) != tx._canonical_record(
            {
                "stage": "VERIFIED",
                "receipt": _receipt(intent, receipt.get("verified_at_us")),
            }
        ):
            raise ValueError("resolution receipt differs")
    return intent


def execute_partial_projection_reconciliation(
    token: str,
    *,
    source_repository: Path,
    evidence_bytes: bytes,
    expected_evidence_sha256: str,
    journal_directory: Path,
    owner_comment_id: int | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    """One exact policy/legacy PATCH, never a replay of the original transaction."""
    if apply is not True:
        raise ValueError("projection reconciliation requires explicit owner apply=True")
    manifest = _parse_manifest(evidence_bytes)
    digest = core._digest_pin(expected_evidence_sha256, "reconciliation evidence")
    if _hash(evidence_bytes) != digest or type(source_repository) is not type(Path()):
        raise ValueError("reconciliation evidence digest or source repository differs")
    pins = _pins(manifest["pins"])
    comment, body = _authorization_pins(manifest, owner_comment_id, evidence_bytes)
    api = _ReconciliationApi(
        token,
        pins,
        source_repository,
        manifest["implementation"],
        owner_comment_id=comment,
        authorization_body=body,
        autonomous=manifest["schema"] == _POLICY_SCHEMA,
    )
    directory = _open_journal_directory(journal_directory, exclusive=True)
    try:
        _require_no_resolution(directory, pins)
        identity = tx._directory_identity(os.fstat(directory))
        preview, original_manifest, first = _original(api, directory, pins)
        _require_other_resolved(api, preview, directory, pins)
        if comment is not None and comment == tx._cooperative_journal_owner_comment(
            first[0][0]["intent"]["owner_authorization"]
        ):
            raise ValueError("reconciliation requires a distinct fresh owner approval")
        api.require_reconciliation_authorization(comment, body)
        api.require_reviewed_implementation(
            pins["main_sha"], manifest["implementation"]
        )

        def observe(published: bool) -> None:
            _require_other_resolved(api, preview, directory, pins)
            api.require_reconciliation_authorization(comment, body)
            fresh = _observe_material(
                api,
                preview,
                original_manifest,
                pins,
                source_repository,
                published=published,
            )
            if tx._canonical_record(fresh) != tx._canonical_record(manifest["binding"]):
                raise ValueError("reconciliation fresh material evidence differs")
            api.require_reconciliation_authorization(comment, body)
            _check_state(api, preview, pins, published=published)
            _require_original(directory, journal_directory, identity, pins, first)

        observe(False)
        intent = {
            "manifest": manifest,
            "evidence_sha256": digest,
            "owner_comment_id": comment,
            "owner_body_sha256": None if body is None else _hash(body.encode()),
        }
        name = _resolution_name(pins)
        fd = os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory,
        )
        with os.fdopen(fd, "wb") as log:
            expected_rows: list[dict[str, Any]] = []

            def record(stage: str, **fields: Any) -> None:
                tx._record(log, stage, **fields)
                expected_rows.append({"stage": stage, **fields})

            def check() -> None:
                _require_original(directory, journal_directory, identity, pins, first)
                rows, _ = _read_projection_journal(directory, name)
                if tx._file_identity(os.fstat(log.fileno())) != tx._file_identity(
                    os.stat(name, dir_fd=directory, follow_symlinks=False)
                ) or tx._canonical_record({"rows": rows}) != tx._canonical_record(
                    {"rows": expected_rows}
                ):
                    raise ValueError("reconciliation named journal changed")
                _validate_resolution(rows, pins)

            record("PREPARED", **intent)
            os.fsync(directory)
            check()
            try:
                observe(False)
                api.require_reviewed_implementation(
                    pins["main_sha"], manifest["implementation"]
                )
                check()
                record("DISPATCH-INTENT", **intent)
                check()
                cid = api.dispatch_reconciliation(preview, check)
                if cid != preview.old_comment_id:
                    raise ValueError("reconciliation returned different comment")
                check()
                record("ACKNOWLEDGED", comment_id=cid)
                observe(True)
                check()
                api.require_expired(preview)
                assert api._repair_clock_us is not None
                receipt = _receipt(intent, api._repair_clock_us)
                record("VERIFIED", receipt=receipt)
                check()
                return receipt
            except Exception as exc:
                raise tx.RolloverReconciliationRequired(
                    "projection reconciliation uncertain; inspect without retry"
                ) from exc
    finally:
        os.close(directory)


def _require_resolution_context(
    manifest: dict[str, Any],
    preview: ExpiredRolloverPreview,
    original_manifest: dict[str, Any],
    original_rows: list[dict[str, Any]],
    owner_comment_id: int | None,
) -> None:
    """Bind a separate resolution record back to the immutable original intent."""
    binding = manifest["binding"]
    old = preview.before_projection.status
    timing = preview.after_projection.lease_timing
    if (
        timing is None
        or manifest["pins"]["task_id"] != old.task_id
        or manifest["pins"]["epoch"] != old.lease_epoch
        or binding["candidate_tree"]
        != original_manifest["conflict_review"]["candidate_tree"]
        or binding["comment_id"] != preview.old_comment_id
        or binding["old_body_sha256"] != _hash(preview.old_comment_body.encode())
        or binding["new_body_sha256"] != _hash(preview.new_comment_body.encode())
        or binding["expires_us"] != timing.expires_us
        or (
            owner_comment_id is not None
            and owner_comment_id
            == tx._cooperative_journal_owner_comment(
                original_rows[0]["intent"]["owner_authorization"]
            )
        )
    ):
        raise ValueError(
            "resolution does not bind exact original projection and separate approval"
        )


def _require_ack_material(manifest: dict[str, Any], fresh: dict[str, Any]) -> None:
    # A new main or unrelated inventory may change since the approved PATCH.
    # Do not reuse that inventory digest: _observe_material independently
    # validates the complete current visible inventory. All affected Task,
    # immutable Registry/source, PR and workflow evidence must still match.
    _parse_manifest(tx._canonical_record({**manifest, "binding": fresh}))
    expected = manifest["binding"]
    differing = sorted(
        key
        for key in _BINDING - {"inventory_sha256"}
        if tx._canonical_record({"value": fresh[key]})
        != tx._canonical_record({"value": expected[key]})
    )
    if differing:
        raise ValueError(
            "acknowledged readback material differs: " + ", ".join(differing)
        )


def _ack_readback_receipt(
    intent: dict[str, Any],
    resolution_sha256: str,
    observed_main: str,
    binding: dict[str, Any],
    implementation: dict[str, Any],
    verified_at_us: object,
) -> dict[str, Any]:
    manifest = intent["manifest"]
    _require_ack_material(manifest, binding)
    chain, _ = core._implementation_review_chain(implementation)
    main = _sha(observed_main, "acknowledged readback main")
    if len(chain) > 1 and chain[-1]["merge_sha"] != main:
        raise ValueError("acknowledged readback implementation main differs")
    observed = core._positive(verified_at_us, "acknowledged readback time")
    if observed < manifest["binding"]["expires_us"]:
        raise ValueError("acknowledged readback precedes expiry")
    return {
        **_FLAGS,
        "schema": (
            "cooperative_acknowledged_projection_readback_v2"
            if manifest["schema"] == _POLICY_SCHEMA
            else "cooperative_acknowledged_projection_readback_v1"
        ),
        **_policy_receipt_fields(manifest),
        "original_rollover_resolved": True,
        "issue_readback_verified": True,
        "remote_writes": False,
        "original_journal_sha256": manifest["pins"]["original_journal_sha256"],
        "resolution_sha256": core._digest_pin(resolution_sha256, "ACK journal digest"),
        "evidence_sha256": intent["evidence_sha256"],
        "owner_comment_id": intent["owner_comment_id"],
        "observed_main_sha": main,
        "current_material_binding": binding,
        "implementation": implementation,
        "verified_at_us": observed,
    }


def _validate_ack_readback(
    readback: tx._ProjectionJournal,
    resolution: tx._ProjectionJournal,
    intent: dict[str, Any],
) -> dict[str, Any]:
    if resolution[0][-1]["stage"] != "ACKNOWLEDGED":
        raise ValueError("separate readback requires exact ACK-only resolution")
    row = core._mapping(readback[0][0], {"stage", "receipt"}, "ACK readback row")
    receipt = row["receipt"]
    if type(receipt) is not dict:
        raise ValueError("ACK readback receipt differs")
    try:
        expected = _ack_readback_receipt(
            intent,
            resolution[1],
            receipt["observed_main_sha"],
            receipt["current_material_binding"],
            receipt["implementation"],
            receipt["verified_at_us"],
        )
    except (KeyError, TypeError) as exc:
        raise ValueError("ACK readback receipt fields differ") from exc
    if tx._canonical_record(row) != tx._canonical_record(
        {"stage": "READBACK-VERIFIED", "receipt": expected}
    ):
        raise ValueError("ACK readback receipt differs")
    return receipt


def record_acknowledged_projection_readback(
    token: str,
    *,
    expected_before_oid: str,
    expected_evidence_sha256: str,
    expected_resolution_sha256: str,
    expected_current_main_sha: str,
    source_repository: Path,
    implementation: dict[str, Any],
    journal_directory: Path,
    record: bool = False,
) -> dict[str, Any]:
    """Finalize only a durable ACK by fresh readback, never send another PATCH.

    Original rollover and repair journals remain byte-identical. The pinned
    legacy approval or authenticated policy is rechecked; no remote mutation.
    Fresh implementation/CI, immutable proposal and material activity checks
    precede the separate local durable observation record.
    """
    if record is not True or type(source_repository) is not type(Path()):
        raise ValueError(
            "ACK readback requires explicit local record and native source"
        )
    before = _sha(expected_before_oid, "ACK readback before Registry")
    digest = core._digest_pin(expected_evidence_sha256, "ACK readback evidence")
    resolution_digest = core._digest_pin(
        expected_resolution_sha256, "ACK resolution digest"
    )
    main = _sha(expected_current_main_sha, "ACK readback main")
    core._implementation_review_chain(implementation)
    directory = _open_journal_directory(journal_directory, exclusive=True)
    try:
        identity = tx._directory_identity(os.fstat(directory))
        tx._require_paired_readbacks(directory)
        name = f"rollover-resolution-{before}.jsonl"
        readback_name = tx._readback_name(before)
        if readback_name in os.listdir(directory):
            raise FileExistsError("ACK readback exists; inspect without overwrite")
        resolution = _read_projection_journal(directory, name)
        if (
            resolution[1] != resolution_digest
            or resolution[0][-1]["stage"] != "ACKNOWLEDGED"
        ):
            raise ValueError(
                "ACK readback requires exact acknowledged resolution digest"
            )
        intent = {k: v for k, v in resolution[0][0].items() if k != "stage"}
        manifest = _parse_manifest(tx._canonical_record(intent["manifest"]))
        pins = _pins(manifest["pins"])
        if pins["before_oid"] != before or intent["evidence_sha256"] != digest:
            raise ValueError("ACK readback evidence pin differs")
        _validate_resolution(resolution[0], pins)
        observed_pins = {**pins, "main_sha": main}
        comment, body = _authorization_pins(
            manifest, intent["owner_comment_id"], tx._canonical_record(manifest)
        )
        api = _ReconciliationApi(
            token,
            observed_pins,
            source_repository,
            implementation,
            owner_comment_id=comment,
            authorization_body=body,
            autonomous=manifest["schema"] == _POLICY_SCHEMA,
        )
        preview, original_manifest, original = _original(api, directory, pins)
        _require_resolution_context(
            manifest, preview, original_manifest, original[0], comment
        )
        _require_other_resolved(api, preview, directory, observed_pins)
        if pins["main_sha"] != main:
            _main_first_parent_chain(api, base=pins["main_sha"], current=main)
        api.require_reconciliation_authorization(comment, body)
        api.require_reviewed_implementation(main, implementation)
        fresh = _observe_material(
            api,
            preview,
            original_manifest,
            observed_pins,
            source_repository,
            published=True,
        )
        _require_ack_material(manifest, fresh)
        api.require_reconciliation_authorization(comment, body)
        _check_state(api, preview, observed_pins, published=True)

        def check() -> None:
            _require_original(directory, journal_directory, identity, pins, original)
            if _read_projection_journal(directory, name) != resolution:
                raise ValueError("ACK resolution journal changed")

        check()
        api.require_expired(preview)
        receipt = _ack_readback_receipt(
            intent, resolution_digest, main, fresh, implementation, api._repair_clock_us
        )
        fd = os.open(
            readback_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory,
        )
        with os.fdopen(fd, "wb") as log:
            tx._record(log, "READBACK-VERIFIED", receipt=receipt)
            os.fsync(directory)
            check()
            readback = tx._optional_projection_readback(directory, before)
            if readback is None:
                raise ValueError("ACK readback durable record missing")
            if tx._file_identity(os.fstat(log.fileno())) != tx._file_identity(
                os.stat(readback_name, dir_fd=directory, follow_symlinks=False)
            ):
                raise ValueError("ACK readback durable record identity differs")
            if tx._canonical_record(
                _validate_ack_readback(readback, resolution, intent)
            ) != tx._canonical_record(receipt):
                raise ValueError("ACK readback durable receipt differs")
        return receipt
    finally:
        os.close(directory)


def inspect_partial_projection_reconciliation(
    token: str,
    *,
    expected_before_oid: str,
    expected_evidence_sha256: str,
    expected_current_main_sha: str,
    journal_directory: Path,
) -> dict[str, Any]:
    """GET-only readback of a separate reconciliation attempt; never resume."""
    before = _sha(expected_before_oid, "resolution before Registry")
    digest = core._digest_pin(expected_evidence_sha256, "resolution evidence")
    main = _sha(expected_current_main_sha, "resolution current main")
    directory = _open_journal_directory(journal_directory, exclusive=False)
    try:
        identity = tx._directory_identity(os.fstat(directory))
        name = f"rollover-resolution-{before}.jsonl"
        resolution = _read_projection_journal(directory, name)
        intent = {k: v for k, v in resolution[0][0].items() if k != "stage"}
        manifest = _parse_manifest(tx._canonical_record(intent["manifest"]))
        pins = _pins(manifest["pins"])
        if pins["before_oid"] != before or intent["evidence_sha256"] != digest:
            raise ValueError("resolution recovery evidence pin differs")
        _validate_resolution(resolution[0], pins)
        readback = tx._optional_projection_readback(directory, before)
        observed_pins = {**pins, "main_sha": main}
        api = _ReconciliationApi(token, observed_pins, None, None)
        preview, original_manifest, original = _original(api, directory, pins)
        _require_resolution_context(
            manifest,
            preview,
            original_manifest,
            original[0],
            intent["owner_comment_id"],
        )
        if main != pins["main_sha"]:
            _main_first_parent_chain(api, base=pins["main_sha"], current=main)
        if readback is not None:
            receipt = _validate_ack_readback(readback, resolution, intent)
            readback_main = receipt["observed_main_sha"]
            if pins["main_sha"] != readback_main:
                _main_first_parent_chain(
                    api, base=pins["main_sha"], current=readback_main
                )
            if main != readback_main:
                _main_first_parent_chain(api, base=readback_main, current=main)
        state = _check_state(api, preview, observed_pins, published=None)
        _require_original(directory, journal_directory, identity, pins, original)
        if (
            _read_projection_journal(directory, name) != resolution
            or tx._optional_projection_readback(directory, before) != readback
        ):
            raise ValueError("resolution journal changed during recovery")
        stage = resolution[0][-1]["stage"]
        return {
            "schema": "cooperative_partial_projection_resolution_readback_v1",
            "state": state,
            "journal_stage": stage,
            "journal_sha256": resolution[1],
            "original_journal_sha256": original[1],
            "separate_readback_sha256": readback[1] if readback is not None else None,
            "original_rollover_resolved": (
                (stage == "VERIFIED" or readback is not None)
                and state == "AFTER_OBSERVED_UNATTRIBUTED"
            ),
            **_FLAGS,
        }
    finally:
        os.close(directory)


def _verify_prior_resolution(
    api: core._ProductionTransport,
    current: RegistryRefSnapshot,
    root_oid: str,
    main_sha: str,
    directory: int,
    filename: str,
    original: tuple[list[dict[str, Any]], str, tuple[int, ...]],
) -> bool:
    """Only a verified separate receipt can discharge an earlier ACK-only hold.

    Current production execution still performs its complete fresh before
    observation, review, approval, clock, CAS and projection checks. This local
    journal check is not a grant. No original journal is rewritten.
    """
    rows, original_sha, _ = original
    if rows[-1]["stage"] != "REF-ACKNOWLEDGED":
        return False
    old_intent = rows[0]["intent"]
    before = _sha(old_intent["before_oid"], "resolved original before")
    candidate = _sha(old_intent["candidate_oid"], "resolved original candidate")
    if filename != f"rollover-{before}.jsonl":
        raise ValueError("resolved original journal filename differs")
    name = f"rollover-resolution-{before}.jsonl"
    if name not in os.listdir(directory):
        return False
    resolution = _read_projection_journal(directory, name)
    intent = {k: v for k, v in resolution[0][0].items() if k != "stage"}
    manifest = _parse_manifest(tx._canonical_record(intent["manifest"]))
    pins = _pins(manifest["pins"])
    _validate_resolution(resolution[0], pins)
    readback = tx._optional_projection_readback(directory, before)
    readback_main = None
    if readback is not None:
        receipt = _validate_ack_readback(readback, resolution, intent)
        readback_main = receipt["observed_main_sha"]
    elif resolution[0][-1]["stage"] != "VERIFIED":
        return False
    digest = old_intent["owner_authorization"]["evidence_sha256"]
    if (
        pins["before_oid"] != before
        or pins["candidate_oid"] != candidate
        or pins["original_journal_sha256"] != original_sha
        or pins["original_evidence_sha256"] != digest
    ):
        raise ValueError("verified resolution does not bind original journal")
    preview, original_manifest = core._reconstruct_recovery_intent(
        api, old_intent, before=before, candidate=candidate, digest=digest
    )
    _require_resolution_context(
        manifest, preview, original_manifest, rows, intent["owner_comment_id"]
    )
    history = observe_retained_lease_history(
        api,
        snapshot=current,
        expected_root_oid=_sha(root_oid, "current registry root"),
    )
    if preview.expected_registry_root_oid != history.root_oid or not any(
        epoch.before_oid == before
        and epoch.successor_oid == candidate
        and epoch.projection == preview.before_projection
        for epoch in history.retained
    ):
        raise ValueError(
            "verified resolution is not in current retained Registry history"
        )
    if pins["main_sha"] != preview.new_packet.base_sha:
        _main_first_parent_chain(
            api, base=preview.new_packet.base_sha, current=pins["main_sha"]
        )
    if readback_main is not None:
        if pins["main_sha"] != readback_main:
            _main_first_parent_chain(api, base=pins["main_sha"], current=readback_main)
        if readback_main != main_sha:
            _main_first_parent_chain(api, base=readback_main, current=main_sha)
    elif pins["main_sha"] != main_sha:
        _main_first_parent_chain(api, base=pins["main_sha"], current=main_sha)
    if (
        _read_projection_journal(directory, name) != resolution
        or tx._optional_projection_readback(directory, before) != readback
    ):
        raise ValueError("verified prior resolution changed")
    if (
        tx._read_journal(directory, filename, expected=old_intent, schema=core._SCHEMA)
        != original
    ):
        raise ValueError("verified original journal changed")
    return True


__all__ = [
    "observe_partial_reconciliation_binding",
    "render_reconciliation_authorization",
    "execute_partial_projection_reconciliation",
    "inspect_partial_projection_reconciliation",
    "record_acknowledged_projection_readback",
]
