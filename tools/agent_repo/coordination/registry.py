"""Canonical off-tree Coordinator registry payload; no GitHub I/O or authority."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from tools.agent_repo.coordination.enrollment import (
    EnrollmentProjection,
    validate_enrollment_transition,
)
from tools.agent_repo.coordination.github_state import TaskStatusRecord
from tools.agent_repo.coordination.leases import LeaseTiming

REGISTRY_V1 = "coordinator_registry_v1"
REGISTRY_V2 = "coordinator_registry_v2"
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_PROJECTION_V1 = "coordinator_enrollment_projection_v1"
_PROJECTION_V2 = "coordinator_enrollment_projection_v2"
_REPOSITORY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_REGISTRY_FIELDS = frozenset({"schema", "repository", "entries"})
_PROJECTION_FIELDS = frozenset(
    {"schema", "repository", "issue_number", "issue_node_id", "status"}
)
_STATUS_FIELDS = frozenset(TaskStatusRecord.__dataclass_fields__)


def _reject_duplicate_json_fields(
    fields: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, value in fields:
        if name in result:
            raise ValueError(f"duplicate field in registry JSON: {name}")
        result[name] = value
    return result


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _exact_fields(value: dict[str, Any], expected: frozenset[str], name: str) -> None:
    unknown = set(value) - expected
    if unknown:
        raise ValueError(f"unknown field in {name}: {sorted(unknown)[0]}")
    missing = expected - set(value)
    if missing:
        raise ValueError(f"missing field in {name}: {sorted(missing)[0]}")


def _projection_from_payload(value: Any, schema: str) -> EnrollmentProjection:
    payload = _mapping(value, "registry entry")
    bound = schema == REGISTRY_V2
    if payload.get("schema") != (_PROJECTION_V2 if bound else _PROJECTION_V1):
        raise ValueError("registry entry schema is unsupported")
    fields = _PROJECTION_FIELDS | {"lease_timing"} if bound else _PROJECTION_FIELDS
    _exact_fields(payload, fields, "registry entry")
    timing = None
    if bound:
        timing_payload = _mapping(payload["lease_timing"], "lease timing")
        _exact_fields(
            timing_payload, frozenset({"heartbeat_us", "expires_us"}), "lease timing"
        )
        timing = LeaseTiming(**timing_payload)

    status_payload = _mapping(payload["status"], "registry entry status")
    _exact_fields(status_payload, _STATUS_FIELDS, "registry entry status")
    try:
        status = TaskStatusRecord(**status_payload)
        return EnrollmentProjection(
            repository=payload["repository"],
            issue_number=payload["issue_number"],
            issue_node_id=payload["issue_node_id"],
            status=status,
            lease_timing=timing,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"registry entry is invalid: {error}") from error


@dataclass(frozen=True)
class CoordinatorRegistry:
    """Deterministic Task registry payload intended for a future dedicated ref.

    This value is only a serialization contract. Its existence or validity does
    not authenticate a Coordinator, prove roster completeness, authorize a write,
    or permit cleanup.
    """

    repository: str
    entries: tuple[EnrollmentProjection, ...] = ()
    schema_version: str = REGISTRY_V1

    def __post_init__(self) -> None:
        if type(self.repository) is not str or not _REPOSITORY_RE.fullmatch(
            self.repository
        ):
            raise ValueError("registry repository must use owner/name form")

        if type(self.schema_version) is not str or self.schema_version not in (
            REGISTRY_V1,
            REGISTRY_V2,
        ):
            raise ValueError("registry schema is unsupported")
        # Type equality can execute a foreign metaclass; require identity.
        entry_type: type[object] = type(self.entries)
        if entry_type is not list and entry_type is not tuple:
            raise ValueError("registry entries must be an ordered list or tuple")
        entries = tuple(self.entries)
        if any(type(entry) is not EnrollmentProjection for entry in entries):
            raise ValueError("registry entries must be EnrollmentProjection values")
        if any(entry.repository != self.repository for entry in entries):
            raise ValueError("registry entry repository differs from registry")
        if any(
            (entry.lease_timing is not None) != (self.schema_version == REGISTRY_V2)
            for entry in entries
        ):
            raise ValueError("registry schema and lease timing differ")
        task_ids = [entry.status.task_id for entry in entries]
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("registry contains duplicate Task IDs")
        ordered = tuple(sorted(entries, key=lambda entry: entry.status.task_id))
        object.__setattr__(self, "entries", ordered)

    def canonical_payload(self) -> dict[str, object]:
        return {
            "schema": self.schema_version,
            "repository": self.repository,
            "entries": [entry.canonical_payload() for entry in self.entries],
        }

    def canonical_bytes(self) -> bytes:
        return json.dumps(
            self.canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


@dataclass(frozen=True)
class RegistryTransitionPlan:
    """Deterministic local before/after registry plan without write authority."""

    operation: str
    task_id: str
    before_digest: str
    after_digest: str
    after_registry: CoordinatorRegistry
    authoritative_registry_established: bool = field(default=False, init=False)
    task_registry_complete: bool = field(default=False, init=False)
    cleanup_authorized: bool = field(default=False, init=False)


def plan_registry_transition(
    registry: CoordinatorRegistry,
    candidate: EnrollmentProjection,
    *,
    expected_before_digest: str,
    observed_at: datetime | None = None,
) -> RegistryTransitionPlan:
    """Plan one canonical registry transition; never persist or authorize it.

    Immutable history can be reconstructed without a clock. Live v2 audit
    and payload-bound CAS must supply the observation time to check expiry.
    """

    if type(registry) is not CoordinatorRegistry:
        raise ValueError("registry must be a CoordinatorRegistry")
    if type(candidate) is not EnrollmentProjection:
        raise ValueError("candidate must be an EnrollmentProjection")
    if type(expected_before_digest) is not str or not _DIGEST_RE.fullmatch(
        expected_before_digest
    ):
        raise ValueError("expected registry digest must be a lowercase SHA-256")
    before_digest = registry.digest()
    if expected_before_digest != before_digest:
        raise ValueError("expected registry digest does not match current registry")
    if candidate.repository != registry.repository:
        raise ValueError("candidate repository differs from registry")

    if (candidate.lease_timing is not None) != (registry.schema_version == REGISTRY_V2):
        raise ValueError("candidate lease timing differs from registry schema")
    task_id = candidate.status.task_id
    task_ids = tuple(entry.status.task_id for entry in registry.entries)
    previous = next(
        (entry for entry in registry.entries if entry.status.task_id == task_id),
        None,
    )
    if registry.schema_version == REGISTRY_V2 and observed_at is not None:
        if previous is not None:
            assert previous.lease_timing is not None
            if not previous.lease_timing.is_current(observed_at):
                raise ValueError("stored lease is expired or not yet current")
        assert candidate.lease_timing is not None
        if not candidate.lease_timing.is_current(observed_at):
            raise ValueError("candidate lease is expired or not yet current")
    validate_enrollment_transition(
        previous,
        candidate,
        enumerated_task_ids=task_ids,
    )
    if previous == candidate:
        raise ValueError("registry transition is a no-op")

    if previous is None:
        operation = "create"
        entries = (*registry.entries, candidate)
    else:
        operation = "update"
        entries = tuple(
            candidate if entry.status.task_id == task_id else entry
            for entry in registry.entries
        )
    after_registry = CoordinatorRegistry(
        registry.repository, entries, registry.schema_version
    )
    after_digest = after_registry.digest()
    if after_digest == before_digest:
        raise ValueError("registry transition is a no-op")

    return RegistryTransitionPlan(
        operation=operation,
        task_id=task_id,
        before_digest=before_digest,
        after_digest=after_digest,
        after_registry=after_registry,
    )


def parse_registry_bytes(data: bytes) -> CoordinatorRegistry:
    """Parse only exact canonical registry bytes, rejecting ambiguous JSON."""

    if type(data) is not bytes:
        raise ValueError("registry payload must be bytes")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("registry payload must be UTF-8") from error
    try:
        decoded = json.loads(text, object_pairs_hook=_reject_duplicate_json_fields)
    except json.JSONDecodeError as error:
        raise ValueError("registry JSON is invalid") from error
    except RecursionError as error:
        raise ValueError("registry JSON nesting is too deep") from error

    payload = _mapping(decoded, "registry")
    _exact_fields(payload, _REGISTRY_FIELDS, "registry")
    schema = payload["schema"]
    if type(schema) is not str or schema not in (REGISTRY_V1, REGISTRY_V2):
        raise ValueError("registry schema is unsupported")
    entries = payload["entries"]
    if not isinstance(entries, list):
        raise ValueError("registry entries must be a list")

    registry = CoordinatorRegistry(
        repository=payload["repository"],
        entries=tuple(_projection_from_payload(entry, schema) for entry in entries),
        schema_version=schema,
    )
    if registry.canonical_bytes() != data:
        raise ValueError("registry payload bytes are not canonical")
    return registry


__all__ = [
    "CoordinatorRegistry",
    "REGISTRY_V1",
    "REGISTRY_V2",
    "RegistryTransitionPlan",
    "parse_registry_bytes",
    "plan_registry_transition",
]
