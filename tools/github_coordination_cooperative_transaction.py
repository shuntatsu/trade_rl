"""Single-attempt cooperative registry CAS with durable local intent.

The existing owner is trusted; other users of the same credential can bypass
this application. CAS fences the registry ref only, not other GitHub resources
or server time. Any uncertain acknowledgement/readback requires inspection.
No API here grants full roster, epoch reassignment, deletion or global authority.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import BinaryIO

from tools.agent_repo.coordination.github_state import TaskStatusRecord
from tools.agent_repo.coordination.leases import LeaseRecord
from tools.agent_repo.coordination.model import TaskPacket
from tools.agent_repo.coordination.registry import (
    REGISTRY_V2,
    parse_registry_bytes,
    plan_registry_transition,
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
                    "schema": "cooperative_enrollment_cas_observation_v1",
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


def inspect_cooperative_enrollment(
    token: str, *, expected_oid: str, candidate_oid: str
) -> dict[str, object]:
    """Read-only recovery even after expiry; never attribute an observed ref.

    Validate the immutable candidate transition without using a current lease
    clock. A valid historical transition does not establish timely dispatch.
    No journal is altered and no observed outcome authorizes retry/rollback.
    """
    before, after = _pair(expected_oid, candidate_oid)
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
    plan = plan_registry_transition(
        prior, changes[0], expected_before_digest=prior.digest()
    )
    if plan.after_registry != proposed:
        raise ValueError("reconciliation candidate differs from canonical transition")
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
        "schema": "cooperative_enrollment_reconciliation_v1",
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
