"""Journaled expired-epoch rollover trial, strictly disposable-repository only.

Atomically create successor ref and advance registry, with CAS fences on main
and retained old branch. Issue PATCH is not atomic with refs. Uncertain results
require inspection, never retry. No production or historical-roster authority.
Private driver for an isolated test transport; no live HTTP adapter is exposed.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

from tools.agent_repo.coordination.leases import lease_branch_name
from tools.github_coordination_cooperative_projection import _open_journal_directory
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
    inspect_expired_rollover,
    verify_expired_rollover_candidate,
)
from tools.github_coordination_ref_cas import (
    ZERO_OID,
    CASMutationUnconfirmed,
    CASReadbackFailed,
    _mapping,
    _sha,
    _validated_test_only_update,
)
from tools.github_coordination_rollover_source import TreeEntry, verify_rollover_source

_STAGES = (
    "PREPARED",
    "REF-DISPATCH",
    "REF-ACK",
    "PROJECTION-DISPATCH",
    "PROJECTION-ACK",
    "VERIFIED",
)
_MAX_JOURNAL = 1024 * 1024
_FLAGS = dict(
    lease_reassignment_authorized=False,
    task_registry_complete=False,
    authoritative_registry_established=False,
    cleanup_authorized=False,
    retry_authorized=False,
    rollback_authorized=False,
    server_comment_cas_verified=False,
    server_clock_fence_verified=False,
)


class _DispatchApi(Protocol):
    def _request_json(
        self, method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> Any: ...
    def identity(self) -> None: ...
    def ref_oid(self, ref: str) -> str: ...
    def cas(self, request: dict[str, Any]) -> str: ...
    def publish(self, comment_id: int, body: str) -> int: ...


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical_record({"value": value})).hexdigest()


def _request(preview: ExpiredRolloverPreview, candidate_oid: str) -> dict[str, Any]:
    if type(preview) is not ExpiredRolloverPreview:
        raise ValueError("native rollover preview required")
    old = preview.before_projection.status
    new = preview.after_projection.status
    main = _sha(new.base_sha, "main", allow_zero=False)
    old_head = _sha(old.head_sha, "old HEAD", allow_zero=False)
    new_head = _sha(preview.candidate_head_sha, "new HEAD", allow_zero=False)
    before = _sha(preview.before_oid, "registry before", allow_zero=False)
    after = _sha(candidate_oid, "registry after", allow_zero=False)
    if before == after:
        raise ValueError("registry successor must differ")
    if (
        old.owner is None
        or old.lease_epoch is None
        or old.lease_branch
        != lease_branch_name(old.task_id, old.lease_epoch, old.owner)
        or new.lease_branch
        != lease_branch_name(old.task_id, old.lease_epoch + 1, old.owner)
        or new.head_sha != new_head
        or new.owner != old.owner
        or new.task_id != old.task_id
        or new.lease_epoch != old.lease_epoch + 1
        or type(preview.old_comment_id) is not int
        or preview.old_comment_id < 1
    ):
        raise ValueError("rollover branch or successor fence differs")
    old_ref, new_ref = (
        f"refs/heads/{old.lease_branch}",
        f"refs/heads/{new.lease_branch}",
    )
    if preview.registry_ref != "refs/heads/coordination/task-registry":
        raise ValueError("rollover uses only the canonical registry ref")
    refs = [
        ("refs/heads/main", main, main),
        (old_ref, old_head, old_head),
        (preview.registry_ref, before, after),
        (new_ref, ZERO_OID, new_head),
    ]
    if len({row[0] for row in refs}) != 4:
        raise ValueError("rollover refs must be distinct")
    return {
        "input": {
            "repositoryId": preview.repository_node_id,
            "clientMutationId": f"coordination-rollover:{before}:{after}",
            "refUpdates": [
                {"name": ref, "beforeOid": prior, "afterOid": target, "force": False}
                for ref, prior, target in refs
            ],
        }
    }


def _validate_target(
    preview: ExpiredRolloverPreview,
    candidate_oid: str,
    *,
    expected_login: str,
    apply: bool,
) -> None:
    if type(preview) is not ExpiredRolloverPreview:
        raise ValueError("native rollover preview required")
    _validated_test_only_update(
        repository=preview.repository,
        ref_name=preview.registry_ref,
        expected_oid=preview.before_oid,
        after_oid=candidate_oid,
        expected_coordinator_login=expected_login,
        allow_unprotected_test_mutation=apply,
    )
    _request(preview, candidate_oid)
    if (
        type(preview.repository_id) is not int
        or preview.repository_id < 1
        or type(preview.publisher_id) is not int
        or preview.publisher_id < 1
        or type(preview.repository_node_id) is not str
        or not preview.repository_node_id
        or type(preview.before_projection.issue_number) is not int
        or preview.before_projection.issue_number < 1
        or preview.before_projection.repository != preview.repository
        or preview.after_projection.repository != preview.repository
        or preview.before_projection.issue_number
        != preview.after_projection.issue_number
    ):
        raise ValueError("invalid pinned disposable identity")


def _intent(
    preview: ExpiredRolloverPreview,
    candidate_oid: str,
    local_repository: Path,
    resolutions: dict[str, TreeEntry | None],
    api: _DispatchApi,
) -> dict[str, Any]:
    request = _request(preview, candidate_oid)

    def tree(oid: str) -> str:
        row = _mapping(api._request_json("GET", f"git/commits/{oid}"), "source commit")
        if _sha(row.get("sha"), "source commit", allow_zero=False) != oid:
            raise ValueError("source commit identity differs")
        return _sha(
            _mapping(row.get("tree"), "tree").get("sha"), "tree OID", allow_zero=False
        )

    old, main, new = (request["input"]["refUpdates"][i]["afterOid"] for i in (1, 0, 3))
    proof = verify_rollover_source(
        local_repository,
        preview.old_packet,
        expected_task_digest=preview.before_projection.status.task_contract_digest,
        old_tree=tree(old),
        main_tree=tree(main),
        candidate_tree=tree(new),
        resolutions=resolutions,
    )
    if proof.base_tree != tree(preview.old_packet.base_sha):
        raise ValueError("Task base tree differs from remote")
    return {
        "repository": preview.repository,
        "repository_id": preview.repository_id,
        "request": request,
        "task": preview.old_packet.task_id,
        "before_registry_digest": preview.before_registry_digest,
        "after_registry_digest": preview.after_registry_digest,
        "source_proof": asdict(proof),
        "issue_node_id": preview.before_projection.issue_node_id,
        "issue_number": preview.before_projection.issue_number,
        "publisher_id": preview.publisher_id,
        "comment_id": preview.old_comment_id,
        "old_body_sha256": _digest(preview.old_comment_body),
        "new_body_sha256": _digest(preview.new_comment_body),
        "issue_roster_sha256": preview.issue_roster_sha256,
        "other_comments_sha256": preview.other_comments_sha256,
        "reconciliation_report_sha256": preview.reconciliation_report_sha256,
        "observed_at_us": preview.observed_at_us,
        "lease_timing": preview.after_projection.lease_timing.canonical_payload()
        if preview.after_projection.lease_timing
        else None,
    }


def _observe(
    preview: ExpiredRolloverPreview, candidate_oid: str, api: _DispatchApi
) -> dict[str, object]:
    api.identity()
    rows = _request(preview, candidate_oid)["input"]["refUpdates"]
    before = {r["name"]: r["beforeOid"] for r in rows}
    after = {r["name"]: r["afterOid"] for r in rows}
    first = {ref: api.ref_oid(ref) for ref in before}
    if first == before:
        report = verify_expired_rollover_candidate(
            preview, candidate_oid=candidate_oid, api=api
        )
    elif first == after:
        report = inspect_expired_rollover(preview, candidate_oid=candidate_oid, api=api)
    else:
        raise ValueError("conflicting rollover ref observation; HOLD")
    if {ref: api.ref_oid(ref) for ref in before} != first:
        raise ValueError("rollover ref observation changed")
    api.identity()
    return report


def _read_journal(
    directory: int, name: str, intent: dict[str, Any]
) -> tuple[list[dict[str, Any]], str]:
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        identity = _file_identity(info)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
            or info.st_nlink != 1
            or info.st_size > _MAX_JOURNAL
        ):
            raise ValueError("untrusted rollover journal")
        raw = stream.read(_MAX_JOURNAL + 1)
        if (
            len(raw) != info.st_size
            or not raw.endswith(b"\n")
            or _file_identity(os.fstat(stream.fileno())) != identity
            or _file_identity(os.stat(name, dir_fd=directory, follow_symlinks=False))
            != identity
        ):
            raise ValueError("rollover journal changed or incomplete")
    records = [
        _mapping(
            json.loads(
                line,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_nonfinite_json_constant,
            ),
            "journal row",
        )
        for line in raw.splitlines()
    ]
    if (
        not 1 <= len(records) <= len(_STAGES)
        or tuple(row.get("stage") for row in records) != _STAGES[: len(records)]
    ):
        raise ValueError("rollover journal stage order differs")
    expected = [{"stage": stage, "intent": intent} for stage in _STAGES[: len(records)]]
    if raw != b"".join(_canonical_record(row) + b"\n" for row in expected):
        raise ValueError("rollover journal intent or bytes differ")
    return records, hashlib.sha256(raw).hexdigest()


def _execute(
    *,
    preview: ExpiredRolloverPreview,
    candidate_oid: str,
    local_repository: Path,
    resolutions: dict[str, TreeEntry | None],
    journal_directory: Path,
    api: _DispatchApi,
    clock: Callable[[], int],
) -> dict[str, object]:
    _validate_target(preview, candidate_oid, expected_login="disposable", apply=True)
    directory = _open_journal_directory(journal_directory, exclusive=True)
    name = f"rollover-{preview.before_oid}.jsonl"
    try:
        # First trial is single-use in a dedicated stable directory. No replay.
        if os.listdir(directory):
            raise FileExistsError("rollover journal directory already used; inspect")
        api.identity()
        intent = _intent(preview, candidate_oid, local_repository, resolutions, api)
        timing = preview.after_projection.lease_timing
        if timing is None:
            raise ValueError("durable successor timing required")
        last = timing.heartbeat_us

        def clock_check() -> None:
            nonlocal last
            now = clock()
            if type(now) is not int or not last <= now < timing.expires_us:
                raise ValueError("rollover lease expired or clock regressed")
            last = now

        def require(state: str) -> None:
            if _observe(preview, candidate_oid, api)["state"] != state:
                raise ValueError("rollover state differs from expected phase")
            clock_check()

        require("BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED")
        fd = os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory,
        )
        with os.fdopen(fd, "wb") as log:
            original_dir = os.fstat(directory)
            stages: list[str] = []

            def record(stage: str) -> None:
                _record(log, stage, intent=intent)
                stages.append(stage)

            def check_journal() -> None:
                current = journal_directory.lstat()
                if (
                    current.st_dev,
                    current.st_ino,
                    current.st_mode,
                    current.st_uid,
                ) != (
                    original_dir.st_dev,
                    original_dir.st_ino,
                    original_dir.st_mode,
                    original_dir.st_uid,
                ):
                    raise ValueError("rollover journal directory changed")
                rows, _ = _read_journal(directory, name, intent)
                if [r["stage"] for r in rows] != stages or _file_identity(
                    os.fstat(log.fileno())
                ) != _file_identity(
                    os.stat(name, dir_fd=directory, follow_symlinks=False)
                ):
                    raise ValueError("rollover journal changed during dispatch")

            record("PREPARED")
            os.fsync(directory)
            require("BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED")
            check_journal()
            record("REF-DISPATCH")
            require("BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED")
            check_journal()
            try:
                ack = api.cas(_request(preview, candidate_oid))
                if (
                    type(ack) is not str
                    or ack != intent["request"]["input"]["clientMutationId"]
                ):
                    raise ValueError("ref acknowledgement differs")
            except Exception as exc:
                raise CASMutationUnconfirmed(
                    "rollover ref outcome unconfirmed; inspect without retry"
                ) from exc
            try:
                check_journal()
                record("REF-ACK")
                require("REGISTRY_AFTER_PROJECTION_BEFORE_HOLD")
                check_journal()
                record("PROJECTION-DISPATCH")
                require("REGISTRY_AFTER_PROJECTION_BEFORE_HOLD")
                check_journal()
            except Exception as exc:
                raise CASReadbackFailed(
                    "rollover refs acknowledged; projection not authorized by readback"
                ) from exc
            try:
                comment = api.publish(preview.old_comment_id, preview.new_comment_body)
                if type(comment) is not int or comment != preview.old_comment_id:
                    raise ValueError("projection acknowledgement differs")
            except Exception as exc:
                raise CASMutationUnconfirmed(
                    "rollover projection outcome unconfirmed; inspect without retry"
                ) from exc
            try:
                check_journal()
                record("PROJECTION-ACK")
                require("AFTER_OBSERVED_UNATTRIBUTED")
                check_journal()
                record("VERIFIED")
                check_journal()
            except Exception as exc:
                raise CASReadbackFailed(
                    "rollover projection acknowledged; final readback failed"
                ) from exc
        rows, journal_digest = _read_journal(directory, name, intent)
        if rows[-1]["stage"] != "VERIFIED":
            raise CASReadbackFailed("verified journal missing after closure")
        return {
            "schema": "disposable_expired_rollover_observation_v1",
            "repository": preview.repository,
            "before_oid": preview.before_oid,
            "candidate_oid": candidate_oid,
            "candidate_head_sha": preview.candidate_head_sha,
            "intent_sha256": _digest(intent),
            "journal_sha256": journal_digest,
            "authenticated_github_transport_verified": False,
            "registry_readback_verified": True,
            "projection_readback_verified": True,
            "journal_verified": True,
            **_FLAGS,
        }
    finally:
        os.close(directory)


def _inspect(
    *,
    preview: ExpiredRolloverPreview,
    candidate_oid: str,
    local_repository: Path,
    resolutions: dict[str, TreeEntry | None],
    journal_directory: Path,
    api: _DispatchApi,
) -> dict[str, object]:
    _validate_target(preview, candidate_oid, expected_login="disposable", apply=True)
    directory = _open_journal_directory(journal_directory, exclusive=False)
    try:
        name = f"rollover-{preview.before_oid}.jsonl"
        original_dir = os.fstat(directory)
        api.identity()
        intent = _intent(preview, candidate_oid, local_repository, resolutions, api)
        rows, digest = _read_journal(directory, name, intent)
        result = _observe(preview, candidate_oid, api)
        current_dir = journal_directory.lstat()
        if (
            current_dir.st_dev,
            current_dir.st_ino,
            current_dir.st_mode,
            current_dir.st_uid,
        ) != (
            original_dir.st_dev,
            original_dir.st_ino,
            original_dir.st_mode,
            original_dir.st_uid,
        ) or _read_journal(directory, name, intent) != (rows, digest):
            raise ValueError("rollover journal changed during inspection")
        return {
            **result,
            "journal_stage": rows[-1]["stage"],
            "journal_sha256": digest,
            **_FLAGS,
        }
    finally:
        os.close(directory)
