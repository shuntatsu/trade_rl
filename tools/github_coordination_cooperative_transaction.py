"""Single-attempt cooperative registry CAS with durable local intent.

The existing owner is trusted; other users of the same credential can bypass
this application. CAS fences the registry ref only, not other GitHub resources
or server time. Any uncertain acknowledgement/readback requires inspection.
No API here grants full roster, epoch reassignment, deletion or global authority.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from tools.agent_repo.coordination.github_state import TaskStatusRecord
from tools.agent_repo.coordination.leases import LeaseRecord, LeaseTiming
from tools.agent_repo.coordination.model import TaskPacket
from tools.agent_repo.coordination.registry import (
    REGISTRY_V2,
    parse_registry_bytes,
)
from tools.github_coordination_cooperative_bootstrap import (
    REGISTRY_PATH,
    REGISTRY_REF,
    REPOSITORY,
    REPOSITORY_NODE_ID,
    _BootstrapApi,
)
from tools.github_coordination_cooperative_enrollment import (
    _prepare_cooperative_enrollment,
    _require_registry_tree,
)
from tools.github_coordination_disposable_e2e import (
    _reject_duplicate_keys,
    _reject_nonfinite_json_constant,
)
from tools.github_coordination_enrollment_audit import (
    _plan_enrollment_transition,
    _require_first_parent_ancestry,
)
from tools.github_coordination_ref_cas import (
    _UPDATE_REF_MUTATION,
    CASMutationUnconfirmed,
    CASReadbackFailed,
    _graphql_data,
    _mapping,
    _sha,
)
from tools.github_coordination_registry_reader import GitHubRegistryObjectReader

_FLAGS = {
    "authoritative_registry_established": False,
    "task_registry_complete": False,
    "lease_reassignment_authorized": False,
    "cleanup_authorized": False,
    "server_enforced_writer_isolation": False,
    "server_clock_fence_verified": False,
}


def _pair(expected_oid: str, candidate_oid: str) -> tuple[str, str]:
    before = _sha(expected_oid, "expected registry OID", allow_zero=False)
    after = _sha(candidate_oid, "candidate registry OID", allow_zero=False)
    if before == after:
        raise ValueError("candidate must differ from expected registry")
    return before, after


def _record(stream: BinaryIO, stage: str, **data: object) -> None:
    raw = (
        json.dumps(
            {"stage": stage, **data},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )
    if stream.write(raw) != len(raw):
        raise OSError("short transaction journal write")
    stream.flush()
    os.fsync(stream.fileno())


def execute_cooperative_enrollment(
    token: str,
    *,
    packet: TaskPacket,
    lease: LeaseRecord,
    status: TaskStatusRecord,
    expected_issue_node_id: str,
    expected_oid: str,
    candidate_oid: str,
    journal_directory: Path,
    apply: bool = False,
    expected_previous_head_sha: str | None = None,
) -> dict[str, object]:
    """Persist one already-prepared direct-child transition, at most once.

    Only a trusted POSIX owner terminal with a private persistent journal
    directory is supported. Use one stable directory for all proposals; a
    journal reserves its expected OID, including against a different candidate.
    A journal is not a distributed lock; exact beforeOid CAS is the remote
    serialization boundary. Never retry an uncertain operation using another
    candidate or journal directory, even if the old ref is observed.
    """
    if apply is not True:
        raise ValueError("enrollment mutation requires explicit apply=True")
    before, after = _pair(expected_oid, candidate_oid)
    previous_head = (
        None
        if expected_previous_head_sha is None
        else _sha(expected_previous_head_sha, "previous lease HEAD", allow_zero=False)
    )
    # Avoid accepting a foreign path-like object's filesystem hooks.
    if type(journal_directory) is not type(Path()):
        raise ValueError("journal directory must be a native Path")
    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("enrollment journal requires trusted POSIX filesystem")
    name = f"{before}.jsonl"
    directory_fd = os.open(
        journal_directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    )
    try:
        metadata = os.fstat(directory_fd)
        if metadata.st_uid != os.getuid() or metadata.st_mode & 0o077:
            raise ValueError("journal directory must be private and owned by caller")
        try:
            os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError("transaction journal already exists; inspect")
        prepared = _prepare_cooperative_enrollment(
            token,
            packet=packet,
            lease=lease,
            status=status,
            expected_issue_node_id=expected_issue_node_id,
            expected_oid=before,
            candidate_oid=after,
            expected_previous_head_sha=previous_head,
        )
        audit = prepared.preview.audit
        intent = {
            "repository": REPOSITORY,
            "ref": REGISTRY_REF,
            "before_oid": before,
            "after_oid": after,
            "before_registry_digest": audit.registry_digest,
            "after_registry_digest": audit.plan.after_digest,
            "task_id": audit.plan.task_id,
            "task_contract_digest": status.task_contract_digest,
            "issue_node_id": audit.projection.issue_node_id,
            "lease_epoch": lease.epoch,
            "lease_timing": audit.projection.lease_timing.canonical_payload()
            if audit.projection.lease_timing is not None
            else None,
            "lease_branch": lease.lease_branch,
            "lease_head_sha": audit.branch_sha,
            "main_sha": audit.main_sha,
        }
        if previous_head is not None:
            intent["previous_lease_head_sha"] = previous_head
        # O_EXCL also serializes competing same-before callers sharing this
        # directory. Never truncate, replace or remove the journal.
        fd = os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory_fd,
        )
        with os.fdopen(fd, "wb") as log:
            _record(
                log,
                "PREPARED",
                **intent,
                observed_at_us=prepared.preview.observed_at_us,
            )
            os.fsync(directory_fd)
            prepared.require_source(before)
            checked_us = prepared.require_clock(prepared.preview.observed_at_us)
            _record(log, "DISPATCH-INTENT", **intent, observed_at_us=checked_us)
            dispatch_us = prepared.require_clock(checked_us)
            mutation_id = f"coordination-enrollment:{before}:{after}"
            # Only this one literal nonzero, non-force, nondelete ref update
            # can be dispatched. Mark intent durable before invoking transport.
            try:
                data = _graphql_data(
                    prepared.api._reader._graphql(
                        _UPDATE_REF_MUTATION,
                        {
                            "input": {
                                "repositoryId": REPOSITORY_NODE_ID,
                                "clientMutationId": mutation_id,
                                "refUpdates": [
                                    {
                                        "name": REGISTRY_REF,
                                        "beforeOid": before,
                                        "afterOid": after,
                                        "force": False,
                                    }
                                ],
                            }
                        },
                    ),
                    "cooperative enrollment CAS",
                )
                ack = _mapping(data.get("updateRefs"), "enrollment acknowledgement")
                if (
                    type(ack.get("clientMutationId")) is not str
                    or ack["clientMutationId"] != mutation_id
                ):
                    raise ValueError("enrollment acknowledgement differs")
            except Exception as exc:
                raise CASMutationUnconfirmed(
                    "cooperative enrollment outcome unconfirmed; inspect without retry"
                ) from exc
            try:
                _record(log, "ACKNOWLEDGED", mutation_id=mutation_id)
                prepared.require_source(after)
                reader = GitHubRegistryObjectReader(
                    prepared.api,
                    expected_repository=REPOSITORY,
                    registry_path=REGISTRY_PATH,
                )
                raw = reader.read_registry_bytes(REPOSITORY, after)
                if raw != audit.plan.after_registry.canonical_bytes():
                    raise ValueError("enrollment readback differs from transition")
                _require_registry_tree(prepared.api, after, raw, parent=before)
                prepared.require_source(after)
                observed_us = prepared.require_clock(dispatch_us)
                receipt: dict[str, object] = {
                    "schema": (
                        "cooperative_enrollment_cas_observation_v1"
                        if previous_head is None
                        else "cooperative_enrollment_head_advance_cas_observation_v1"
                    ),
                    **intent,
                    "operation": audit.plan.operation,
                    "observed_at_us": observed_us,
                    "enrollment_persisted": True,
                    "registry_readback_verified": True,
                    "source_readback_verified": True,
                    **_FLAGS,
                }
                _record(log, "VERIFIED", receipt=receipt)
            except Exception as exc:
                raise CASReadbackFailed(
                    "cooperative enrollment acknowledged but verification failed; inspect without retry"
                ) from exc
        return receipt
    finally:
        os.close(directory_fd)


_MAX_JOURNAL_BYTES = 1024 * 1024
_JOURNAL_STAGES = ("PREPARED", "DISPATCH-INTENT", "ACKNOWLEDGED", "VERIFIED")
_INTENT_FIELDS = frozenset(
    {
        "repository",
        "ref",
        "before_oid",
        "after_oid",
        "before_registry_digest",
        "after_registry_digest",
        "task_id",
        "task_contract_digest",
        "issue_node_id",
        "lease_epoch",
        "lease_timing",
        "lease_branch",
        "lease_head_sha",
        "main_sha",
    }
)


def _canonical_record(row: dict[str, Any]) -> bytes:
    return json.dumps(
        row, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _file_identity(info: os.stat_result) -> tuple[int, ...]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_uid,
        info.st_nlink,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


@dataclass(frozen=True)
class _EnrollmentJournal:
    intent: dict[str, Any]
    operation: str | None
    observed_times: tuple[int, ...]
    stage: str
    digest: str
    identity: tuple[int, ...]


def _read_enrollment_journal(
    directory: int,
    name: str,
    *,
    before: str,
    after: str,
    previous_head_sha: str | None = None,
) -> _EnrollmentJournal:
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    try:
        info = os.fstat(fd)
        identity = _file_identity(info)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
            or info.st_nlink != 1
            or info.st_size > _MAX_JOURNAL_BYTES
        ):
            raise ValueError("enrollment journal is not a private regular file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(_MAX_JOURNAL_BYTES + 1)
        if (
            len(raw) != info.st_size
            or len(raw) > _MAX_JOURNAL_BYTES
            or not raw.endswith(b"\n")
            or _file_identity(os.fstat(fd)) != identity
            or _file_identity(os.stat(name, dir_fd=directory, follow_symlinks=False))
            != identity
        ):
            raise ValueError("enrollment journal is incomplete or changed during read")
    finally:
        os.close(fd)

    try:
        rows = [
            _mapping(
                json.loads(
                    line,
                    object_pairs_hook=_reject_duplicate_keys,
                    parse_constant=_reject_nonfinite_json_constant,
                ),
                "enrollment journal record",
            )
            for line in raw.splitlines()
        ]
        canonical = b"".join(_canonical_record(row) + b"\n" for row in rows)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, TypeError):
        raise ValueError("enrollment journal JSON is invalid") from None
    if (
        not 1 <= len(rows) <= len(_JOURNAL_STAGES)
        or tuple(row.get("stage") for row in rows) != _JOURNAL_STAGES[: len(rows)]
        or raw != canonical
    ):
        raise ValueError("enrollment journal stages or canonical bytes differ")
    first = rows[0]
    fields = _INTENT_FIELDS
    if previous_head_sha is not None:
        fields = fields | {"previous_lease_head_sha"}
    if set(first) != fields | {"stage", "observed_at_us"}:
        raise ValueError("enrollment journal intent fields differ")
    intent = {key: first[key] for key in fields}
    if previous_head_sha is not None and (
        _sha(intent["previous_lease_head_sha"], "journal prior HEAD", allow_zero=False)
        != previous_head_sha
        or intent["lease_head_sha"] == previous_head_sha
    ):
        raise ValueError("enrollment journal head advance identity differs")
    if (
        intent["repository"] != REPOSITORY
        or intent["ref"] != REGISTRY_REF
        or intent["before_oid"] != before
        or intent["after_oid"] != after
        or type(intent["lease_epoch"]) is not int
        or intent["lease_epoch"] < 1
    ):
        raise ValueError("enrollment journal intent identity differs")
    for key in (
        "before_registry_digest",
        "after_registry_digest",
        "task_contract_digest",
    ):
        if type(intent[key]) is not str or not re.fullmatch(
            r"[0-9a-f]{64}", intent[key]
        ):
            raise ValueError("enrollment journal digest differs")
    for key in ("task_id", "issue_node_id", "lease_branch"):
        value = intent[key]
        if type(value) is not str or not value.strip():
            raise ValueError("enrollment journal text identity differs")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("enrollment journal text is not UTF-8") from None
    for key in ("lease_head_sha", "main_sha"):
        _sha(intent[key], "journal source SHA", allow_zero=False)
    raw_timing = _mapping(intent["lease_timing"], "journal lease timing")
    if set(raw_timing) != {"heartbeat_us", "expires_us"}:
        raise ValueError("enrollment journal lease timing fields differ")
    timing = LeaseTiming(raw_timing["heartbeat_us"], raw_timing["expires_us"])

    times: list[int] = []

    def check_time(value: object) -> None:
        if (
            type(value) is not int
            or not timing.heartbeat_us <= value < timing.expires_us
            or (times and value < times[-1])
        ):
            raise ValueError("enrollment journal observation clock differs")
        times.append(value)

    check_time(first["observed_at_us"])
    if len(rows) >= 2:
        check_time(rows[1].get("observed_at_us"))
        expected_dispatch = {
            "stage": "DISPATCH-INTENT",
            **intent,
            "observed_at_us": times[-1],
        }
        if _canonical_record(rows[1]) != _canonical_record(expected_dispatch):
            raise ValueError("enrollment dispatch intent differs")
    if len(rows) >= 3 and rows[2] != {
        "stage": "ACKNOWLEDGED",
        "mutation_id": f"coordination-enrollment:{before}:{after}",
    }:
        raise ValueError("enrollment acknowledgement identity differs")
    operation = None
    if len(rows) == 4:
        if set(rows[3]) != {"stage", "receipt"}:
            raise ValueError("enrollment verified stage fields differ")
        receipt = _mapping(rows[3]["receipt"], "enrollment verified receipt")
        operation = receipt.get("operation")
        operations = (
            ("create", "update") if previous_head_sha is None else ("advance_head",)
        )
        if type(operation) is not str or operation not in operations:
            raise ValueError("enrollment receipt operation differs")
        check_time(receipt.get("observed_at_us"))
        expected_receipt = {
            "schema": (
                "cooperative_enrollment_cas_observation_v1"
                if previous_head_sha is None
                else "cooperative_enrollment_head_advance_cas_observation_v1"
            ),
            **intent,
            "operation": operation,
            "observed_at_us": times[-1],
            "enrollment_persisted": True,
            "registry_readback_verified": True,
            "source_readback_verified": True,
            **_FLAGS,
        }
        if _canonical_record(receipt) != _canonical_record(expected_receipt):
            raise ValueError("enrollment verified receipt differs")
    return _EnrollmentJournal(
        intent=intent,
        operation=operation,
        observed_times=tuple(times),
        stage=rows[-1]["stage"],
        digest=hashlib.sha256(raw).hexdigest(),
        identity=identity,
    )


def inspect_cooperative_enrollment(
    token: str,
    *,
    expected_oid: str,
    candidate_oid: str,
    journal_directory: Path | None = None,
    expected_previous_head_sha: str | None = None,
) -> dict[str, object]:
    """Read-only recovery even after expiry; never attribute an observed ref.

    Without a journal, inspect only the immutable transition (legacy receipt).
    With a private POSIX journal directory, bind the exact retained intent and
    stage prefix to the canonical transition and check for local read drift.
    Neither path authenticates historical clock/dispatch or authorizes retry.
    """
    before, after = _pair(expected_oid, candidate_oid)
    previous_head = (
        None
        if expected_previous_head_sha is None
        else _sha(expected_previous_head_sha, "previous lease HEAD", allow_zero=False)
    )
    if journal_directory is None:
        return _inspect_enrollment_transition(
            token,
            before=before,
            after=after,
            previous_head_sha=previous_head,
        )
    if (
        type(journal_directory) is not type(Path())
        or not hasattr(os, "O_DIRECTORY")
        or not hasattr(os, "O_NOFOLLOW")
        or not hasattr(os, "O_NONBLOCK")
    ):
        raise ValueError(
            "enrollment inspection requires a native private POSIX directory"
        )
    directory = os.open(journal_directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    name = f"{before}.jsonl"
    try:
        info = os.fstat(directory)
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("enrollment journal directory is not private")
        journal = _read_enrollment_journal(
            directory, name, before=before, after=after, previous_head_sha=previous_head
        )
        result = _inspect_enrollment_transition(
            token,
            before=before,
            after=after,
            journal=journal,
            previous_head_sha=previous_head,
        )
        final_journal = _read_enrollment_journal(
            directory, name, before=before, after=after, previous_head_sha=previous_head
        )
        current = journal_directory.lstat()
        if final_journal != journal or (
            current.st_dev,
            current.st_ino,
            current.st_mode,
            current.st_uid,
        ) != (info.st_dev, info.st_ino, info.st_mode, info.st_uid):
            raise ValueError("enrollment journal changed during inspection")
        return {
            **result,
            "schema": (
                "cooperative_enrollment_journal_reconciliation_v1"
                if previous_head is None
                else "cooperative_enrollment_head_advance_journal_reconciliation_v1"
            ),
            "journal_stage": journal.stage,
            "journal_sha256": journal.digest,
            "journal_intent_matches_candidate": True,
        }
    finally:
        os.close(directory)


def _inspect_enrollment_transition(
    token: str,
    *,
    before: str,
    after: str,
    journal: _EnrollmentJournal | None = None,
    previous_head_sha: str | None = None,
) -> dict[str, object]:
    api = _BootstrapApi(token)

    def observe() -> tuple[str, str]:
        api.identity()
        main = api.main_oid()
        ref = api.registry_rest_oid()
        if ref != api.registry_graphql_oid():
            raise ValueError("registry readers disagree during reconciliation")
        return main, ref

    first = observe()
    reader = GitHubRegistryObjectReader(
        api, expected_repository=REPOSITORY, registry_path=REGISTRY_PATH
    )
    before_raw = reader.read_registry_bytes(REPOSITORY, before)
    after_raw = reader.read_registry_bytes(REPOSITORY, after)
    prior = parse_registry_bytes(before_raw)
    proposed = parse_registry_bytes(after_raw)
    if prior.schema_version != REGISTRY_V2 or proposed.schema_version != REGISTRY_V2:
        raise ValueError("reconciliation requires durable v2 registry")
    _require_registry_tree(api, before, before_raw)
    _require_registry_tree(api, after, after_raw, parent=before)
    old = {entry.status.task_id: entry for entry in prior.entries}
    new = {entry.status.task_id: entry for entry in proposed.entries}
    changes = [entry for key, entry in new.items() if old.get(key) != entry]
    if old.keys() - new.keys() or len(changes) != 1:
        raise ValueError("reconciliation candidate is not one nondeleting transition")
    plan = _plan_enrollment_transition(
        prior,
        changes[0],
        expected_before_digest=prior.digest(),
        previous_head_sha=previous_head_sha,
    )
    head_fields: dict[str, object] = {}
    if previous_head_sha is not None:
        new_head = changes[0].status.head_sha
        assert new_head is not None
        _require_first_parent_ancestry(api, previous_head_sha, new_head)
        head_fields = {
            "previous_lease_head_sha": previous_head_sha,
            "lease_head_sha": new_head,
        }
    if plan.after_registry != proposed:
        raise ValueError("reconciliation candidate differs from canonical transition")
    if journal is not None:
        entry = changes[0]
        status = entry.status
        timing = entry.lease_timing
        assert timing is not None
        expected_intent = {
            "repository": REPOSITORY,
            "ref": REGISTRY_REF,
            "before_oid": before,
            "after_oid": after,
            "before_registry_digest": plan.before_digest,
            "after_registry_digest": plan.after_digest,
            "task_id": status.task_id,
            "task_contract_digest": status.task_contract_digest,
            "issue_node_id": entry.issue_node_id,
            "lease_epoch": status.lease_epoch,
            "lease_timing": timing.canonical_payload(),
            "lease_branch": status.lease_branch,
            "lease_head_sha": status.head_sha,
            "main_sha": status.base_sha,
        }
        if previous_head_sha is not None:
            expected_intent["previous_lease_head_sha"] = previous_head_sha
        if _canonical_record(journal.intent) != _canonical_record(expected_intent) or (
            journal.operation is not None and journal.operation != plan.operation
        ):
            raise ValueError("enrollment journal differs from canonical transition")
        previous = old.get(status.task_id)
        if previous is not None:
            prior_timing = previous.lease_timing
            assert prior_timing is not None
            if any(
                not prior_timing.heartbeat_us <= value < prior_timing.expires_us
                for value in journal.observed_times
            ):
                raise ValueError(
                    "journal observation differs from prior lease lifetime"
                )
    if observe() != first:
        raise ValueError("registry or main changed during reconciliation")
    ref = first[1]
    classification = (
        "AFTER_OBSERVED_UNATTRIBUTED"
        if ref == after
        else "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED"
        if ref == before
        else "CONFLICTING_OID_OBSERVED"
    )
    return {
        "schema": (
            "cooperative_enrollment_reconciliation_v1"
            if previous_head_sha is None
            else "cooperative_enrollment_head_advance_reconciliation_v1"
        ),
        **head_fields,
        "repository": REPOSITORY,
        "ref": REGISTRY_REF,
        "before_oid": before,
        "after_oid": after,
        "observed_oid": ref,
        "candidate_registry_digest": plan.after_digest,
        "classification": classification,
        "mutation_attempted": False,
        "retry_authorized": False,
        "rollback_authorized": False,
        "writer_attribution_verified": False,
        "transaction_outcome_proven": False,
        **_FLAGS,
    }


__all__ = ["execute_cooperative_enrollment", "inspect_cooperative_enrollment"]
