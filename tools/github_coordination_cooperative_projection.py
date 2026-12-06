"""Cooperative human-only Issue projection from a pinned durable registry.

No caller-provided status is authoritative. Comment writes are not CAS and
cannot atomically fence a GitHub registry ref; the trusted owner must serialize
projection publication with registry changes. Failure requires reconciliation,
never automatic retry, overwrite of a foreign comment, or deletion.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from tools import github_coordination_cooperative_enrollment as _enrollment
from tools.agent_repo.coordination.enrollment import EnrollmentProjection
from tools.agent_repo.coordination.github_state import (
    TaskStatusRecord,
    parse_status_comment,
    render_status_comment,
)
from tools.agent_repo.coordination.leases import _utc_us
from tools.agent_repo.coordination.registry import REGISTRY_V2, parse_registry_bytes
from tools.github_coordination_cooperative_bootstrap import (
    _REPO_URL,
    OWNER_ID,
    REGISTRY_PATH,
    REGISTRY_REF,
    REPOSITORY,
    REPOSITORY_ID,
    REPOSITORY_NODE_ID,
    _BootstrapApi,
)
from tools.github_coordination_cooperative_enrollment import _require_registry_tree
from tools.github_coordination_cooperative_transaction import (
    _canonical_record,
    _file_identity,
    _record,
    inspect_cooperative_enrollment,
)
from tools.github_coordination_disposable_e2e import (
    _NoRedirect,
    _reject_duplicate_keys,
    _reject_nonfinite_json_constant,
)
from tools.github_coordination_enrollment_audit import _read_state
from tools.github_coordination_issue_projection import (
    _MARKER,
    _MAX_ISSUE_COMMENTS,
    _positive_id,
    _stable_issue_comments,
    _utf8_text,
)
from tools.github_coordination_ref_cas import _mapping, _sha
from tools.github_coordination_registry_reader import GitHubRegistryObjectReader
from tools.github_coordination_registry_snapshot import observe_registry_snapshot

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_MAX_COMMENT_BYTES = 16 * 1024 * 1024
_MAX_BODY_BYTES = 65536
_MAX_JOURNAL_BYTES = 1024 * 1024


class ProjectionMutationUnconfirmed(RuntimeError):
    """One comment request may have been accepted; never resend it."""


class ProjectionReadbackFailed(RuntimeError):
    """Comment response received, but stable publication was not established."""


def _task(value: str) -> str:
    if type(value) is not str or not _TASK_ID.fullmatch(value) or len(value) > 100:
        raise ValueError("projection requires a bounded native Task ID")
    return value


def _digest(body: str) -> str:
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


class _ProjectionApi:
    """Use the pinned owner reader; bind comment requests to one Issue."""

    def __init__(self, token: str) -> None:
        self._reader = _BootstrapApi(token)
        self._token = token
        self._issue: int | None = None
        self._attempted = False

    def bind_issue(self, number: int) -> None:
        if self._issue is not None:
            raise ValueError("projection Issue cannot be rebound")
        self._issue = _positive_id(number, "projection Issue")

    def _request_json(
        self, method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> Any:
        if type(method) is not str or method != "GET" or type(suffix) is not str:
            raise ValueError("projection read surface permits only GET")
        if self._issue is not None:
            if suffix == f"issues/{self._issue}":
                if query is not None:
                    raise ValueError("Issue GET cannot accept arbitrary query")
                return _mapping(
                    self._reader._request(f"{_REPO_URL}/{suffix}"), "projection Issue"
                )
            if suffix == f"issues/{self._issue}/comments":
                if (
                    type(query) is not dict
                    or any(
                        type(k) is not str or type(v) is not str
                        for k, v in query.items()
                    )
                    or set(query) != {"per_page", "page"}
                    or query["per_page"] != "100"
                    or query["page"] not in {str(i) for i in range(1, 12)}
                ):
                    raise ValueError(
                        "projection comment page differs from bounded scope"
                    )
                return self._comment_json(
                    "GET", f"{_REPO_URL}/{suffix}?per_page=100&page={query['page']}"
                )
        return self._reader._request_json(method, suffix, query=query)

    def _comment_json(self, method: str, url: str, *, body: str | None = None) -> Any:
        data = (
            None
            if body is None
            else json.dumps({"body": body}, ensure_ascii=False).encode("utf-8")
        )
        req = urllib.request.Request(
            url,
            method=method,
            data=data,
            headers={
                "Authorization": f"Bearer {self._token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "User-Agent": "trade-rl-cooperative-issue-projection",
            },
        )
        try:
            with urllib.request.build_opener(_NoRedirect()).open(
                req, timeout=30
            ) as response:
                raw = response.read(_MAX_COMMENT_BYTES + 1)
        except (urllib.error.URLError, TimeoutError, OSError):
            raise RuntimeError("Issue projection transport failed") from None
        if not raw or len(raw) > _MAX_COMMENT_BYTES:
            raise ValueError("Issue projection response is empty or oversized")
        try:
            return json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_nonfinite_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            raise ValueError("Issue projection response is not strict JSON") from None

    def require_ref(self, expected: str) -> None:
        self._reader.identity()
        if (
            self._reader.registry_rest_oid() != expected
            or self._reader.registry_graphql_oid() != expected
        ):
            raise ValueError("projection registry ref changed")

    def publish(self, plan: CooperativeProjectionPreview) -> int:
        if (
            type(plan) is not CooperativeProjectionPreview
            or type(plan.projection) is not EnrollmentProjection
            or plan.projection.repository != REPOSITORY
            or type(plan.body) is not str
            or plan.body != render_status_comment(plan.projection.status)
            or type(plan.action) is not str
            or self._attempted
            or self._issue != plan.projection.issue_number
        ):
            raise ValueError("projection mutation already attempted or Issue differs")
        if plan.action == "create" and plan.comment_id is None:
            method, suffix = "POST", f"issues/{self._issue}/comments"
        elif plan.action == "update":
            method, suffix = (
                "PATCH",
                f"issues/comments/{_positive_id(plan.comment_id, 'projection comment ID')}",
            )
        else:
            raise ValueError("projection has no permitted mutation")
        self._attempted = True
        row = _mapping(
            self._comment_json(method, f"{_REPO_URL}/{suffix}", body=plan.body),
            "projection response",
        )
        comment_id = _positive_id(row.get("id"), "returned comment ID")
        user = _mapping(row.get("user"), "projection publisher")
        if (
            (plan.comment_id is not None and comment_id != plan.comment_id)
            or type(user.get("id")) is not int
            or user["id"] != OWNER_ID
            or row.get("issue_url") != f"{_REPO_URL}/issues/{self._issue}"
            or row.get("body") != plan.body
            or not _utf8_text(row.get("updated_at"))
            or not row["updated_at"].strip()
        ):
            raise ValueError("projection acknowledgement differs")
        return comment_id


@dataclass(frozen=True)
class CooperativeProjectionPreview:
    registry_oid: str
    registry_digest: str
    projection: EnrollmentProjection
    action: str
    body: str
    comment_id: int | None
    previous_body_sha256: str | None
    issue_roster_sha256: str
    authoritative_registry_established: bool = field(default=False, init=False)
    task_registry_complete: bool = field(default=False, init=False)
    cleanup_authorized: bool = field(default=False, init=False)
    lease_reassignment_authorized: bool = field(default=False, init=False)


_Issue = tuple[int, int, str, str, str, int, str]
_Comments = tuple[tuple[int, int, str, str], ...]


@dataclass(frozen=True)
class _PreparedProjection:
    api: _ProjectionApi
    plan: CooperativeProjectionPreview
    issue: _Issue
    comments: _Comments


def _prepare(
    token: str,
    expected_registry_oid: str,
    task_id: str,
    *,
    previous_status: TaskStatusRecord | None = None,
) -> _PreparedProjection:
    expected = _sha(expected_registry_oid, "expected registry OID", allow_zero=False)
    task = _task(task_id)
    api = _ProjectionApi(token)
    api.require_ref(expected)
    snap = observe_registry_snapshot(
        api,
        expected_repository=REPOSITORY,
        ref_name=REGISTRY_REF,
        registry_path=REGISTRY_PATH,
        expected_repository_identity=(REPOSITORY_ID, REPOSITORY_NODE_ID),
    )
    if snap.ref_oid != expected or snap.registry.schema_version != REGISTRY_V2:
        raise ValueError("projection requires expected durable registry")
    _require_registry_tree(api, expected, snap.registry.canonical_bytes())
    entries = {entry.status.task_id: entry for entry in snap.registry.entries}
    if task not in entries:
        raise ValueError("Task is not registered")
    projection = entries[task]
    api.bind_issue(projection.issue_number)
    issue, comments = _stable_issue_comments(api, projection)
    api.require_ref(expected)
    matches = []
    seen = set()
    for observed_comment_id, author, body, _ in comments:
        if _MARKER not in body:
            continue
        status = parse_status_comment(body)
        if body != render_status_comment(status):
            raise ValueError("noncanonical Task projection")
        entry = entries.get(status.task_id)
        if (
            status.task_id in seen
            or entry is None
            or entry.issue_number != projection.issue_number
            or entry.issue_node_id != projection.issue_node_id
            or author != OWNER_ID
        ):
            raise ValueError("unknown, foreign or duplicate Task projection")
        seen.add(status.task_id)
        if status.task_id == task:
            # This writer only refreshes within the already-registered fence.
            # A different revision, epoch or branch may be evidence of a
            # registry rewind or an unfinished handoff; don't erase it.
            names = (
                "task_id",
                "task_revision",
                "task_contract_digest",
                "base_sha",
                "owner",
                "lease_epoch",
                "lease_branch",
                "head_sha",
            )
            if any(
                getattr(status, name) != getattr(projection.status, name)
                for name in names
            ):
                # Only the explicit source-bound HEAD transition observation
                # may inspect the exact historical status. The ordinary
                # publisher and recovery never pass this argument.
                if (
                    previous_status is None
                    or status != previous_status
                    or replace(status, head_sha=projection.status.head_sha)
                    != projection.status
                ):
                    raise ValueError("existing projection has a different Task fence")
            matches.append((observed_comment_id, body))
    body = render_status_comment(projection.status)
    if len(body.encode("utf-8")) > _MAX_BODY_BYTES:
        raise ValueError("Task projection body exceeds comment limit")
    if not matches:
        if issue[5] >= _MAX_ISSUE_COMMENTS:
            raise ValueError("Issue projection would exceed comment roster bound")
        action, comment_id, old_digest = "create", None, None
    else:
        comment_id, old_body = matches[0]
        action = "unchanged" if old_body == body else "update"
        old_digest = _digest(old_body)
    roster = _digest(
        json.dumps([issue, comments], ensure_ascii=False, separators=(",", ":"))
    )
    plan = CooperativeProjectionPreview(
        expected,
        snap.registry_digest,
        projection,
        action,
        body,
        comment_id,
        old_digest,
        roster,
    )
    return _PreparedProjection(api, plan, issue, comments)


def preview_cooperative_projection(
    token: str, *, expected_registry_oid: str, task_id: str
) -> CooperativeProjectionPreview:
    """Classify a stable registry-bound Issue comment; never mutate or authorize."""
    return _prepare(token, expected_registry_oid, task_id).plan


@dataclass(frozen=True)
class CooperativeHeadAdvanceProjectionProof:
    """A source-bound read-only observation, never a publishable plan."""

    registry_oid: str
    registry_digest: str
    previous_registry_oid: str
    previous_registry_digest: str
    task_id: str
    issue_number: int
    issue_node_id: str
    previous_head_sha: str
    head_sha: str
    comment_id: int
    previous_body_sha256: str
    body_sha256: str
    issue_roster_sha256: str
    enrollment_journal_sha256: str
    mutation_authorized: bool = field(default=False, init=False)
    authoritative_registry_established: bool = field(default=False, init=False)
    task_registry_complete: bool = field(default=False, init=False)
    cleanup_authorized: bool = field(default=False, init=False)
    lease_reassignment_authorized: bool = field(default=False, init=False)


@dataclass(frozen=True)
class _HeadAdvanceBinding:
    previous_registry_oid: str
    previous_registry_digest: str
    previous_head_sha: str
    head_sha: str
    enrollment_journal_sha256: str
    previous_body_sha256: str

    def journal_fields(self) -> dict[str, str]:
        return {
            "previous_registry_oid": self.previous_registry_oid,
            "previous_registry_digest": self.previous_registry_digest,
            "previous_head_sha": self.previous_head_sha,
            "head_sha": self.head_sha,
            "enrollment_journal_sha256": self.enrollment_journal_sha256,
        }


def _observe_head_advance_projection(
    token: str,
    *,
    expected_registry_oid: str,
    previous_registry_oid: str,
    previous_head_sha: str,
    task_id: str,
    enrollment_journal_directory: Path,
) -> tuple[_PreparedProjection, _HeadAdvanceBinding]:
    """Observe the immutable transition independently of comment publication."""
    after = _sha(expected_registry_oid, "expected registry OID", allow_zero=False)
    before = _sha(previous_registry_oid, "previous registry OID", allow_zero=False)
    old_head = _sha(previous_head_sha, "previous lease HEAD", allow_zero=False)
    task = _task(task_id)
    if type(enrollment_journal_directory) is not type(Path()):
        raise ValueError("head advance requires a native private POSIX directory")

    def observe() -> dict[str, object]:
        evidence = inspect_cooperative_enrollment(
            token,
            expected_oid=before,
            candidate_oid=after,
            expected_previous_head_sha=old_head,
            journal_directory=enrollment_journal_directory,
        )
        if (
            evidence["classification"] != "AFTER_OBSERVED_UNATTRIBUTED"
            or evidence["observed_oid"] != after
            or evidence["journal_stage"] != "VERIFIED"
            or evidence["journal_intent_matches_candidate"] is not True
            or evidence["previous_lease_head_sha"] != old_head
        ):
            raise ValueError(
                "head advance requires the observed after ref and VERIFIED journal"
            )
        return evidence

    evidence = observe()
    api = _ProjectionApi(token)
    api.require_ref(after)
    reader = GitHubRegistryObjectReader(
        api, expected_repository=REPOSITORY, registry_path=REGISTRY_PATH
    )
    raw = reader.read_registry_bytes(REPOSITORY, before)
    prior = parse_registry_bytes(raw)
    _require_registry_tree(api, before, raw)
    previous = next(
        (entry for entry in prior.entries if entry.status.task_id == task), None
    )
    if (
        prior.schema_version != REGISTRY_V2
        or previous is None
        or previous.status.head_sha != old_head
    ):
        raise ValueError("head advance does not match prior Task")
    prepared = _prepare(token, after, task, previous_status=previous.status)
    plan = prepared.plan
    current = plan.projection
    new_head = _sha(evidence["lease_head_sha"], "advanced lease HEAD", allow_zero=False)
    journal_digest = evidence["journal_sha256"]
    old_body = _digest(render_status_comment(previous.status))
    if (
        plan.registry_digest != evidence["candidate_registry_digest"]
        or current.status.head_sha != new_head
        or new_head == old_head
        or current.repository != previous.repository
        or current.issue_number != previous.issue_number
        or current.issue_node_id != previous.issue_node_id
        or replace(previous.status, head_sha=new_head) != current.status
        or type(journal_digest) is not str
    ):
        raise ValueError("head advance differs from the exact Task transition")
    if observe() != evidence:
        raise ValueError("head advance evidence changed during projection observation")
    # Recheck Issue/roster and both ref observations after the last journal
    # observation. Like the existing preview this is a bounded read, not CAS.
    prepared.api.require_ref(after)
    if _stable_issue_comments(prepared.api, current) != (
        prepared.issue,
        prepared.comments,
    ):
        raise ValueError("Issue projection changed during head advance observation")
    prepared.api.require_ref(after)
    return prepared, _HeadAdvanceBinding(
        previous_registry_oid=before,
        previous_registry_digest=prior.digest(),
        previous_head_sha=old_head,
        head_sha=new_head,
        enrollment_journal_sha256=journal_digest,
        previous_body_sha256=old_body,
    )


def _head_advance_proof(
    prepared: _PreparedProjection, binding: _HeadAdvanceBinding
) -> CooperativeHeadAdvanceProjectionProof:
    plan = prepared.plan
    if (
        plan.action != "update"
        or plan.comment_id is None
        or plan.previous_body_sha256 != binding.previous_body_sha256
    ):
        raise ValueError("head advance requires the exact previous Task projection")
    return CooperativeHeadAdvanceProjectionProof(
        registry_oid=plan.registry_oid,
        registry_digest=plan.registry_digest,
        previous_registry_oid=binding.previous_registry_oid,
        previous_registry_digest=binding.previous_registry_digest,
        task_id=plan.projection.status.task_id,
        issue_number=plan.projection.issue_number,
        issue_node_id=plan.projection.issue_node_id,
        previous_head_sha=binding.previous_head_sha,
        head_sha=binding.head_sha,
        comment_id=plan.comment_id,
        previous_body_sha256=binding.previous_body_sha256,
        body_sha256=_digest(plan.body),
        issue_roster_sha256=plan.issue_roster_sha256,
        enrollment_journal_sha256=binding.enrollment_journal_sha256,
    )


def preview_cooperative_head_advance_projection(
    token: str,
    *,
    expected_registry_oid: str,
    previous_registry_oid: str,
    previous_head_sha: str,
    task_id: str,
    enrollment_journal_directory: Path,
) -> CooperativeHeadAdvanceProjectionProof:
    """Bind exact old comment and VERIFIED enrollment journal, without writes."""
    return _head_advance_proof(
        *_observe_head_advance_projection(
            token,
            expected_registry_oid=expected_registry_oid,
            previous_registry_oid=previous_registry_oid,
            previous_head_sha=previous_head_sha,
            task_id=task_id,
            enrollment_journal_directory=enrollment_journal_directory,
        )
    )


_JOURNAL_STAGES = ("PREPARED", "DISPATCH-INTENT", "ACKNOWLEDGED", "VERIFIED")
_INTENT_FIELDS = frozenset(
    {
        "repository",
        "ref",
        "registry_oid",
        "registry_digest",
        "task_id",
        "issue_number",
        "issue_node_id",
        "action",
        "previous_comment_id",
        "previous_body_sha256",
        "body_sha256",
        "issue_roster_sha256",
    }
)
_FALSE_RECEIPT_FLAGS = (
    "authoritative_registry_established",
    "task_registry_complete",
    "lease_reassignment_authorized",
    "cleanup_authorized",
    "retry_authorized",
    "server_comment_cas_verified",
)


def _read_projection_journal(
    directory: int, name: str, *, stages: tuple[str, ...] = _JOURNAL_STAGES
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
            or info.st_size > _MAX_JOURNAL_BYTES
        ):
            raise ValueError("projection journal is not trusted")
        raw = stream.read(_MAX_JOURNAL_BYTES + 1)
        if (
            len(raw) != info.st_size
            or len(raw) > _MAX_JOURNAL_BYTES
            or not raw.endswith(b"\n")
            or _file_identity(os.fstat(stream.fileno())) != identity
            or _file_identity(os.stat(name, dir_fd=directory, follow_symlinks=False))
            != identity
        ):
            raise ValueError("projection journal is incomplete or changed during read")
    try:
        rows = [
            _mapping(
                json.loads(
                    line,
                    object_pairs_hook=_reject_duplicate_keys,
                    parse_constant=_reject_nonfinite_json_constant,
                ),
                "journal record",
            )
            for line in raw.splitlines()
        ]
        canonical = b"".join(
            json.dumps(
                row, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
            + b"\n"
            for row in rows
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, TypeError):
        raise ValueError("projection journal is invalid") from None
    if (
        not 1 <= len(rows) <= len(stages)
        or tuple(row.get("stage") for row in rows) != stages[: len(rows)]
        or raw != canonical
    ):
        raise ValueError("projection journal stages or bytes differ")
    return rows, hashlib.sha256(raw).hexdigest()


def _validate_projection_journal(
    rows: list[dict[str, Any]], *, oid: str, task: str
) -> tuple[dict[str, Any], int | None]:
    intent = {key: value for key, value in rows[0].items() if key != "stage"}
    if (
        set(intent) not in (_INTENT_FIELDS, _INTENT_FIELDS | {"head_advance"})
        or intent["repository"] != REPOSITORY
        or intent["ref"] != REGISTRY_REF
        or intent["registry_oid"] != oid
        or intent["task_id"] != task
        or not _utf8_text(intent["issue_node_id"])
        or not intent["issue_node_id"].strip()
        or type(intent["action"]) is not str
        or intent["action"] not in ("create", "update")
    ):
        raise ValueError("projection journal intent identity differs")
    _positive_id(intent["issue_number"], "journal Issue number")
    for key in ("registry_digest", "body_sha256", "issue_roster_sha256"):
        if type(intent[key]) is not str or not re.fullmatch(
            r"[0-9a-f]{64}", intent[key]
        ):
            raise ValueError("projection journal digest differs")
    if "head_advance" in intent:
        transition = _mapping(intent["head_advance"], "head advance binding")
        if (
            set(transition)
            != {
                "previous_registry_oid",
                "previous_registry_digest",
                "previous_head_sha",
                "head_sha",
                "enrollment_journal_sha256",
            }
            or intent["action"] != "update"
            or _sha(
                transition["previous_registry_oid"],
                "previous registry OID",
                allow_zero=False,
            )
            == oid
            or _sha(transition["previous_head_sha"], "previous HEAD", allow_zero=False)
            == _sha(transition["head_sha"], "advanced HEAD", allow_zero=False)
        ):
            raise ValueError("projection head advance journal binding differs")
        for key in ("previous_registry_digest", "enrollment_journal_sha256"):
            if type(transition[key]) is not str or not re.fullmatch(
                r"[0-9a-f]{64}", transition[key]
            ):
                raise ValueError("projection head advance journal digest differs")
    previous = intent["previous_comment_id"]
    previous_digest = intent["previous_body_sha256"]
    if intent["action"] == "create":
        if previous is not None or previous_digest is not None:
            raise ValueError("create intent has previous comment")
    else:
        _positive_id(previous, "previous comment ID")
        if type(previous_digest) is not str or not re.fullmatch(
            r"[0-9a-f]{64}", previous_digest
        ):
            raise ValueError("update intent has invalid before image")
    if len(rows) >= 2:
        dispatch = {"stage": "DISPATCH-INTENT", **intent}
        if set(rows[1]) != set(dispatch) or any(
            type(rows[1][key]) is not type(value) or rows[1][key] != value
            for key, value in dispatch.items()
        ):
            raise ValueError("dispatch intent differs from prepared record")
    comment_id = None
    if len(rows) >= 3:
        ack = rows[2]
        if set(ack) != {"stage", "comment_id"}:
            raise ValueError("projection acknowledgement record differs")
        comment_id = _positive_id(ack["comment_id"], "acknowledged comment ID")
        if previous is not None and previous != comment_id:
            raise ValueError("updated comment identity differs")
    if len(rows) == 4:
        receipt = _mapping(rows[3].get("receipt"), "journal receipt")
        expected_receipt = {
            "schema": _projection_receipt_schema(intent),
            **intent,
            "comment_id": comment_id,
            "publisher_user_id": OWNER_ID,
            "projection_published": True,
            "issue_readback_verified": True,
            **{key: False for key in _FALSE_RECEIPT_FLAGS},
        }
        if (
            set(rows[3]) != {"stage", "receipt"}
            or set(receipt) != set(expected_receipt)
            or any(
                type(receipt[key]) is not type(value) or receipt[key] != value
                for key, value in expected_receipt.items()
            )
        ):
            raise ValueError("projection journal has no exact verified receipt")
    return intent, comment_id


def _open_journal_directory(journal_directory: Path, *, exclusive: bool) -> int:
    if (
        type(journal_directory) is not type(Path())
        or not hasattr(os, "O_DIRECTORY")
        or not hasattr(os, "O_NOFOLLOW")
    ):
        raise ValueError("projection requires a trusted POSIX journal directory")
    directory = os.open(journal_directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        meta = os.fstat(directory)
        if meta.st_uid != os.getuid() or meta.st_mode & 0o077:
            raise ValueError(
                "projection journal directory must be caller-owned and private"
            )
        # This serializes cooperative publishers sharing this directory only.
        # It is not a lock on the remote registry or another host.
        import fcntl

        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(directory, mode | fcntl.LOCK_NB)
    except BaseException:
        os.close(directory)
        raise
    return directory


def _require_prior_journals(directory: int, *, task: str, current: str) -> None:
    """While holding the local directory lock, refuse unresolved older intents."""
    for name in os.listdir(directory):
        match = re.fullmatch(
            r"projection-([0-9a-f]{40})-([A-Za-z0-9][A-Za-z0-9._-]*)\.jsonl", name
        )
        if match is None or match.group(2) != task:
            continue
        if name == current:
            raise FileExistsError("projection journal already exists; inspect")
        old_oid = _sha(match.group(1), "prior journal registry OID", allow_zero=False)
        rows, _ = _read_projection_journal(directory, name)
        if rows[-1]["stage"] != "VERIFIED":
            raise ValueError(
                "unresolved earlier projection intent; inspect without retry"
            )
        _validate_projection_journal(rows, oid=old_oid, task=task)


def inspect_cooperative_projection(
    token: str,
    *,
    expected_registry_oid: str,
    task_id: str,
    journal_directory: Path,
) -> dict[str, object]:
    """Reconcile a retained intent against the same live registry without writes.

    Neither a matching comment nor the exact before image attributes a write
    to this process. A moved registry, malformed roster, or incomplete evidence
    is a HOLD. This observation never releases the journal or permits retry.
    """
    oid = _sha(expected_registry_oid, "expected registry OID", allow_zero=False)
    task = _task(task_id)
    name = f"projection-{oid}-{task}.jsonl"
    directory = _open_journal_directory(journal_directory, exclusive=False)
    try:
        rows, journal_digest = _read_projection_journal(directory, name)
        intent, acknowledged_id = _validate_projection_journal(rows, oid=oid, task=task)
        if "head_advance" in intent:
            raise ValueError(
                "head advance journal requires explicit transition inspection"
            )
        prepared = _prepare(token, oid, task)
        plan = prepared.plan
        if (
            plan.registry_digest != intent["registry_digest"]
            or plan.projection.issue_number != intent["issue_number"]
            or plan.projection.issue_node_id != intent["issue_node_id"]
            or _digest(plan.body) != intent["body_sha256"]
        ):
            raise ValueError("projection journal intent differs from registry")
        required_id = (
            acknowledged_id
            if acknowledged_id is not None
            else intent["previous_comment_id"]
        )
        if plan.action == "unchanged" and (
            required_id is None or plan.comment_id == required_id
        ):
            classification = "AFTER_OBSERVED_UNATTRIBUTED"
        elif (
            plan.action == intent["action"]
            and plan.comment_id == intent["previous_comment_id"]
            and plan.previous_body_sha256 == intent["previous_body_sha256"]
            and plan.issue_roster_sha256 == intent["issue_roster_sha256"]
        ):
            classification = "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED"
        else:
            classification = "CONFLICTING_PROJECTION_OBSERVED"
        # Detect local journal tampering while the remote snapshot was read.
        if _read_projection_journal(directory, name)[1] != journal_digest:
            raise ValueError("projection journal changed during inspection")
        return {
            "schema": "cooperative_issue_projection_reconciliation_v1",
            "repository": REPOSITORY,
            "ref": REGISTRY_REF,
            "registry_oid": oid,
            "task_id": task,
            "journal_stage": rows[-1]["stage"],
            "journal_sha256": journal_digest,
            "classification": classification,
            "observed_comment_id": plan.comment_id,
            "mutation_attempted": False,
            "rollback_authorized": False,
            "writer_attribution_verified": False,
            "transaction_outcome_proven": False,
            **{key: False for key in _FALSE_RECEIPT_FLAGS},
        }
    finally:
        os.close(directory)


def publish_cooperative_projection(
    token: str,
    *,
    expected: CooperativeProjectionPreview,
    journal_directory: Path,
    apply: bool = False,
) -> dict[str, object]:
    """Publish a freshly revalidated create/update plan once, human visibility only.

    Expected captures exact old comment identity/body and complete visible Issue
    roster. No server-side comment CAS exists; owner must serialize writers.
    Retain a single private journal directory. Local nonblocking flock and
    earlier-journal checks refuse unresolved same-Task intents across registry
    versions; do not remove evidence or switch directories to bypass them.
    """
    if apply is not True or type(expected) is not CooperativeProjectionPreview:
        raise ValueError("publication requires an explicit native plan and apply=True")
    if type(expected.action) is not str or expected.action not in ("create", "update"):
        raise ValueError("matching projection requires no mutation")
    oid = _sha(expected.registry_oid, "expected registry OID", allow_zero=False)
    if (
        type(expected.projection) is not EnrollmentProjection
        or type(expected.projection.status) is not TaskStatusRecord
        or any(
            type(value) is not str
            for value in (
                expected.registry_digest,
                expected.body,
                expected.issue_roster_sha256,
            )
        )
        or (
            expected.previous_body_sha256 is not None
            and type(expected.previous_body_sha256) is not str
        )
        or (expected.comment_id is not None and type(expected.comment_id) is not int)
        or any(
            value is not False
            for value in (
                expected.authoritative_registry_established,
                expected.task_registry_complete,
                expected.cleanup_authorized,
                expected.lease_reassignment_authorized,
            )
        )
    ):
        raise ValueError("projection must use native contract")
    task = _task(expected.projection.status.task_id)
    name = f"projection-{oid}-{task}.jsonl"
    directory = _open_journal_directory(journal_directory, exclusive=True)
    try:
        _require_prior_journals(directory, task=task, current=name)
        prepared = _prepare(token, oid, task)
        if prepared.plan != expected:
            raise ValueError("projection plan changed since preview")

        def require_before() -> None:
            prepared.api.require_ref(oid)
            if _stable_issue_comments(prepared.api, prepared.plan.projection) != (
                prepared.issue,
                prepared.comments,
            ):
                raise ValueError("projection Issue changed before dispatch")
            prepared.api.require_ref(oid)

        return _dispatch_projection(
            prepared,
            directory=directory,
            journal_directory=journal_directory,
            name=name,
            intent=_projection_intent(prepared.plan),
            require_before=require_before,
            observe_after=lambda: _prepare(token, oid, task),
        )
    finally:
        os.close(directory)


def _projection_intent(plan: CooperativeProjectionPreview) -> dict[str, Any]:
    return {
        "repository": REPOSITORY,
        "ref": REGISTRY_REF,
        "registry_oid": plan.registry_oid,
        "registry_digest": plan.registry_digest,
        "task_id": plan.projection.status.task_id,
        "issue_number": plan.projection.issue_number,
        "issue_node_id": plan.projection.issue_node_id,
        "action": plan.action,
        "previous_comment_id": plan.comment_id,
        "previous_body_sha256": plan.previous_body_sha256,
        "body_sha256": _digest(plan.body),
        "issue_roster_sha256": plan.issue_roster_sha256,
    }


def _projection_receipt_schema(intent: dict[str, Any]) -> str:
    return (
        "cooperative_head_advance_projection_observation_v1"
        if "head_advance" in intent
        else "cooperative_issue_projection_observation_v1"
    )


def _dispatch_projection(
    prepared: _PreparedProjection,
    *,
    directory: int,
    journal_directory: Path,
    name: str,
    intent: dict[str, Any],
    require_before: Callable[[], None],
    observe_after: Callable[[], _PreparedProjection],
) -> dict[str, object]:
    api, plan = prepared.api, prepared.plan
    fd = os.open(
        name,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
        0o600,
        dir_fd=directory,
    )
    with os.fdopen(fd, "wb") as log:
        directory_info = os.fstat(directory)
        expected_rows: list[dict[str, Any]] = []

        def record(stage: str, **fields: object) -> None:
            _record(log, stage, **fields)
            expected_rows.append({"stage": stage, **fields})

        def require_named_journal() -> None:
            # A private directory lock serializes cooperative callers only.
            # Detect observed rename/replacement or content drift rather than
            # claiming a durable intent on an unlinked or substituted inode.
            current_directory = journal_directory.lstat()
            writer_info = _file_identity(os.fstat(log.fileno()))
            rows, _ = _read_projection_journal(directory, name)
            if (
                (
                    current_directory.st_dev,
                    current_directory.st_ino,
                    current_directory.st_mode,
                    current_directory.st_uid,
                )
                != (
                    directory_info.st_dev,
                    directory_info.st_ino,
                    directory_info.st_mode,
                    directory_info.st_uid,
                )
                or _file_identity(
                    os.stat(name, dir_fd=directory, follow_symlinks=False)
                )
                != writer_info
                or _file_identity(os.fstat(log.fileno())) != writer_info
                or _canonical_record({"rows": rows})
                != _canonical_record({"rows": expected_rows})
            ):
                raise ValueError("projection journal changed during publication")

        record("PREPARED", **intent)
        os.fsync(directory)
        require_before()
        require_named_journal()
        record("DISPATCH-INTENT", **intent)
        # Never dispatch on the strength of a pre-fsync observation.
        require_before()
        require_named_journal()
        try:
            comment_id = api.publish(plan)
        except Exception as exc:
            raise ProjectionMutationUnconfirmed(
                "projection outcome unconfirmed; inspect without retry"
            ) from exc
        try:
            require_named_journal()
            record("ACKNOWLEDGED", comment_id=comment_id)
            final = observe_after()
            if (
                final.plan.action != "unchanged"
                or final.plan.comment_id != comment_id
                or final.plan.projection != plan.projection
                or final.issue[:5] != prepared.issue[:5]
            ):
                raise ValueError("projection readback differs")
            prior_others = {
                row[0]: row for row in prepared.comments if row[0] != plan.comment_id
            }
            final_others = {
                row[0]: row for row in final.comments if row[0] != comment_id
            }
            if prior_others != final_others:
                raise ValueError("other Issue comments changed during publication")
            receipt: dict[str, object] = {
                "schema": _projection_receipt_schema(intent),
                **intent,
                "comment_id": comment_id,
                "publisher_user_id": OWNER_ID,
                "projection_published": True,
                "issue_readback_verified": True,
                **{key: False for key in _FALSE_RECEIPT_FLAGS},
            }
            require_named_journal()
            record("VERIFIED", receipt=receipt)
            require_named_journal()
        except Exception as exc:
            raise ProjectionReadbackFailed(
                "projection acknowledged but readback failed; inspect without retry"
            ) from exc
    return receipt


def _require_live_advance_source(
    token: str, prepared: _PreparedProjection, minimum_us: int | None
) -> int:
    """Bound the active lease and current source, not a server-side clock fence."""
    plan = prepared.plan
    projection = plan.projection
    status = projection.status
    branch = status.lease_branch
    timing = projection.lease_timing
    if branch is None or timing is None:
        raise ValueError("head advance requires a durable live lease")
    api = _enrollment._EnrollmentReadApi(
        token, issue_number=projection.issue_number, lease_branch=branch
    )
    api.identity()
    api.require_registry_oid(plan.registry_oid)
    source = _read_state(
        api,
        repository=REPOSITORY,
        issue_number=projection.issue_number,
        lease_branch=branch,
    )
    if (
        source.repository != (REPOSITORY_ID, REPOSITORY_NODE_ID)
        or source.main_sha != status.base_sha
        or source.branch_sha != status.head_sha
        or source.issue
        != (prepared.issue[0], prepared.issue[1], prepared.issue[2], prepared.issue[6])
    ):
        raise ValueError("head advance publication source changed")
    api.require_registry_oid(plan.registry_oid)
    observed_us = _utc_us(_enrollment._clock())
    if not timing.heartbeat_us <= observed_us < timing.expires_us or (
        minimum_us is not None and observed_us < minimum_us
    ):
        raise ValueError("head advance publication lease expired or clock regressed")
    return observed_us


def _require_native_advance_proof(
    expected: CooperativeHeadAdvanceProjectionProof,
) -> None:
    for value in (
        expected.registry_oid,
        expected.previous_registry_oid,
        expected.previous_head_sha,
        expected.head_sha,
    ):
        _sha(value, "head advance proof SHA", allow_zero=False)
    _task(expected.task_id)
    _positive_id(expected.issue_number, "head advance Issue")
    _positive_id(expected.comment_id, "head advance comment")
    if not _utf8_text(expected.issue_node_id) or not expected.issue_node_id.strip():
        raise ValueError("head advance proof Issue identity differs")
    for value in (
        expected.registry_digest,
        expected.previous_registry_digest,
        expected.previous_body_sha256,
        expected.body_sha256,
        expected.issue_roster_sha256,
        expected.enrollment_journal_sha256,
    ):
        if type(value) is not str or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("head advance proof digest differs")
    if (
        expected.registry_oid == expected.previous_registry_oid
        or expected.head_sha == expected.previous_head_sha
        or any(
            value is not False
            for value in (
                expected.mutation_authorized,
                expected.authoritative_registry_established,
                expected.task_registry_complete,
                expected.cleanup_authorized,
                expected.lease_reassignment_authorized,
            )
        )
    ):
        raise ValueError("head advance proof identity or authority differs")


def publish_cooperative_head_advance_projection(
    token: str,
    *,
    expected: CooperativeHeadAdvanceProjectionProof,
    enrollment_journal_directory: Path,
    journal_directory: Path,
    apply: bool = False,
) -> dict[str, object]:
    """Explicitly PATCH one exact old comment after a verified HEAD transition.

    Trusted owner must serialize registry/Issue writers. Proof alone grants no
    authority; this separate operation uses the same projection journal slot
    as the ordinary publisher and cannot retry an uncertain dispatch.
    """
    if apply is not True or type(expected) is not CooperativeHeadAdvanceProjectionProof:
        raise ValueError(
            "head advance publication requires an explicit native proof and apply=True"
        )
    _require_native_advance_proof(expected)
    if type(enrollment_journal_directory) is not type(Path()):
        raise ValueError("head advance requires a native private POSIX directory")
    oid, task = expected.registry_oid, expected.task_id
    name = f"projection-{oid}-{task}.jsonl"

    def observe() -> tuple[_PreparedProjection, _HeadAdvanceBinding]:
        return _observe_head_advance_projection(
            token,
            expected_registry_oid=oid,
            previous_registry_oid=expected.previous_registry_oid,
            previous_head_sha=expected.previous_head_sha,
            task_id=task,
            enrollment_journal_directory=enrollment_journal_directory,
        )

    directory = _open_journal_directory(journal_directory, exclusive=True)
    try:
        _require_prior_journals(directory, task=task, current=name)
        prepared, binding = observe()
        if _head_advance_proof(prepared, binding) != expected:
            raise ValueError("head advance proof changed since preview")
        observed_us = _require_live_advance_source(token, prepared, None)

        def require_before() -> None:
            nonlocal observed_us
            fresh, fresh_binding = observe()
            if (
                _head_advance_proof(fresh, fresh_binding) != expected
                or fresh.plan != prepared.plan
                or fresh.issue != prepared.issue
                or fresh.comments != prepared.comments
                or fresh_binding != binding
            ):
                raise ValueError("head advance projection changed before dispatch")
            observed_us = _require_live_advance_source(token, fresh, observed_us)

        def observe_after() -> _PreparedProjection:
            final, final_binding = observe()
            if final_binding != binding:
                raise ValueError(
                    "head advance journal or transition changed after dispatch"
                )
            _require_live_advance_source(token, final, observed_us)
            return final

        return _dispatch_projection(
            prepared,
            directory=directory,
            journal_directory=journal_directory,
            name=name,
            intent={
                **_projection_intent(prepared.plan),
                "head_advance": binding.journal_fields(),
            },
            require_before=require_before,
            observe_after=observe_after,
        )
    finally:
        os.close(directory)


def inspect_cooperative_head_advance_projection(
    token: str,
    *,
    expected_registry_oid: str,
    task_id: str,
    enrollment_journal_directory: Path,
    journal_directory: Path,
) -> dict[str, object]:
    """GET-only recovery, including expired leases; never retry or attribute."""
    oid = _sha(expected_registry_oid, "expected registry OID", allow_zero=False)
    task = _task(task_id)
    if type(enrollment_journal_directory) is not type(Path()):
        raise ValueError("head advance requires a native private POSIX directory")
    name = f"projection-{oid}-{task}.jsonl"
    directory = _open_journal_directory(journal_directory, exclusive=False)
    try:
        directory_info = os.fstat(directory)
        identity = _file_identity(
            os.stat(name, dir_fd=directory, follow_symlinks=False)
        )
        rows, journal_digest = _read_projection_journal(directory, name)
        intent, acknowledged_id = _validate_projection_journal(rows, oid=oid, task=task)
        if "head_advance" not in intent:
            raise ValueError("head advance inspection requires a transition journal")
        transition = intent["head_advance"]
        prepared, binding = _observe_head_advance_projection(
            token,
            expected_registry_oid=oid,
            previous_registry_oid=transition["previous_registry_oid"],
            previous_head_sha=transition["previous_head_sha"],
            task_id=task,
            enrollment_journal_directory=enrollment_journal_directory,
        )
        plan = prepared.plan
        if (
            binding.journal_fields() != transition
            or binding.previous_body_sha256 != intent["previous_body_sha256"]
            or plan.registry_digest != intent["registry_digest"]
            or plan.projection.issue_number != intent["issue_number"]
            or plan.projection.issue_node_id != intent["issue_node_id"]
            or _digest(plan.body) != intent["body_sha256"]
        ):
            raise ValueError(
                "head advance projection journal intent differs from transition"
            )
        required_id = (
            acknowledged_id
            if acknowledged_id is not None
            else intent["previous_comment_id"]
        )
        if plan.action == "unchanged" and plan.comment_id == required_id:
            classification = "AFTER_OBSERVED_UNATTRIBUTED"
        elif (
            plan.action == "update"
            and plan.comment_id == intent["previous_comment_id"]
            and plan.previous_body_sha256 == intent["previous_body_sha256"]
            and plan.issue_roster_sha256 == intent["issue_roster_sha256"]
        ):
            classification = "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED"
        else:
            classification = "CONFLICTING_PROJECTION_OBSERVED"
        current_directory = journal_directory.lstat()
        if (
            _read_projection_journal(directory, name)[1] != journal_digest
            or _file_identity(os.stat(name, dir_fd=directory, follow_symlinks=False))
            != identity
            or (
                current_directory.st_dev,
                current_directory.st_ino,
                current_directory.st_mode,
                current_directory.st_uid,
            )
            != (
                directory_info.st_dev,
                directory_info.st_ino,
                directory_info.st_mode,
                directory_info.st_uid,
            )
        ):
            raise ValueError(
                "head advance projection journal changed during inspection"
            )
        return {
            "schema": "cooperative_head_advance_projection_reconciliation_v1",
            "repository": REPOSITORY,
            "ref": REGISTRY_REF,
            "registry_oid": oid,
            "task_id": task,
            "head_advance": transition,
            "journal_stage": rows[-1]["stage"],
            "journal_sha256": journal_digest,
            "classification": classification,
            "observed_comment_id": plan.comment_id,
            "mutation_attempted": False,
            "rollback_authorized": False,
            "writer_attribution_verified": False,
            "transaction_outcome_proven": False,
            **{key: False for key in _FALSE_RECEIPT_FLAGS},
        }
    finally:
        os.close(directory)


__all__ = [
    "CooperativeHeadAdvanceProjectionProof",
    "CooperativeProjectionPreview",
    "ProjectionMutationUnconfirmed",
    "ProjectionReadbackFailed",
    "inspect_cooperative_head_advance_projection",
    "inspect_cooperative_projection",
    "preview_cooperative_head_advance_projection",
    "preview_cooperative_projection",
    "publish_cooperative_head_advance_projection",
    "publish_cooperative_projection",
]
