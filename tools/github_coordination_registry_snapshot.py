"""Read-only consistent registry-ref snapshot, not a Coordinator authority.

The supplied GitHub transport must already be bound to the intended repository.
Two ref and repository reads detect changes while a pinned canonical Git object
is retrieved, but do not establish protected refs or a complete Task roster.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, TypeGuard

from tools.agent_repo.coordination.registry import (
    CoordinatorRegistry,
    parse_registry_bytes,
)
from tools.github_coordination_registry_reader import (
    GitHubRegistryObjectReader,
    GitObjectReadApi,
)

_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_REF_RE = re.compile(r"^refs/heads/coordination/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*$")


@dataclass(frozen=True)
class RegistryRefSnapshot:
    """A momentary read-only observation; no Task registration authority."""

    repository: str
    repository_node_id: str
    ref_name: str
    ref_oid: str
    registry: CoordinatorRegistry
    registry_digest: str
    ref_readback_verified: bool = field(default=True, init=False)
    authoritative_registry_established: bool = field(default=False, init=False)
    task_registry_complete: bool = field(default=False, init=False)
    cleanup_authorized: bool = field(default=False, init=False)


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ValueError(f"{label} must be a GitHub response object with native keys")
    return value


def validate_coordination_ref(ref_name: str) -> str:
    """Require the restricted coordination-ref grammar before using observations."""
    if (
        type(ref_name) is not str
        or not _REF_RE.fullmatch(ref_name)
        or any(
            part.startswith(".") or part.endswith(".lock")
            for part in ref_name.split("/")
        )
        or ".." in ref_name
        or ref_name.endswith(".")
    ):
        raise ValueError("ref must be a safe coordination branch ref")
    return ref_name


def _valid_node_id(value: object) -> TypeGuard[str]:
    return (
        type(value) is str
        and bool(value.strip())
        and not any(0xD800 <= ord(character) <= 0xDFFF for character in value)
    )


def _repository_state(
    api: GitObjectReadApi, expected_repository: str
) -> tuple[int, str]:
    value = _mapping(api._request_json("GET", ""), "repository identity")
    full_name = value.get("full_name")
    if type(full_name) is not str or full_name != expected_repository:
        raise ValueError("repository identity differs from expected repository")
    number = value.get("id")
    node_id = value.get("node_id")
    if type(number) is not int or number < 1:
        raise ValueError("repository identity requires positive native id")
    if not _valid_node_id(node_id):
        raise ValueError("repository identity requires nonempty node_id")
    return number, node_id


def _ref_state(api: GitObjectReadApi, ref_name: str) -> str:
    suffix = ref_name.removeprefix("refs/")
    value = _mapping(
        api._request_json("GET", f"git/ref/{suffix}"),
        "coordination ref",
    )
    observed_ref = value.get("ref")
    if type(observed_ref) is not str or observed_ref != ref_name:
        raise ValueError("coordination ref identity differs from requested ref")
    target = _mapping(value.get("object"), "coordination ref target")
    oid = target.get("sha")
    kind = target.get("type")
    if type(kind) is not str or kind != "commit":
        raise ValueError("coordination ref target must be a commit")
    if type(oid) is not str or not _SHA_RE.fullmatch(oid) or oid == "0" * 40:
        raise ValueError("coordination ref must have a nonzero commit OID")
    return oid


def observe_registry_snapshot(
    api: GitObjectReadApi,
    *,
    expected_repository: str,
    ref_name: str,
    registry_path: str,
    expected_repository_identity: tuple[int, str] | None = None,
) -> RegistryRefSnapshot:
    """GET only; fail closed on changed or unavailable repository/ref/payload.

    A caller with an earlier observation can pin its exact numeric/node ID pair;
    both repository reads must then agree with that identity.
    """

    if type(expected_repository) is not str or not _REPO_RE.fullmatch(
        expected_repository
    ):
        raise ValueError("expected repository must be owner/name")
    if expected_repository_identity is not None and (
        type(expected_repository_identity) is not tuple
        or len(expected_repository_identity) != 2
        or type(expected_repository_identity[0]) is not int
        or expected_repository_identity[0] < 1
        or not _valid_node_id(expected_repository_identity[1])
    ):
        raise ValueError("expected repository identity must be native ID and node ID")
    ref_name = validate_coordination_ref(ref_name)
    reader = GitHubRegistryObjectReader(
        api,
        expected_repository=expected_repository,
        registry_path=registry_path,
    )

    initial_repository = _repository_state(api, expected_repository)
    if (
        expected_repository_identity is not None
        and initial_repository != expected_repository_identity
    ):
        raise ValueError("repository identity changed before snapshot")
    initial_oid = _ref_state(api, ref_name)
    raw = reader.read_registry_bytes(expected_repository, initial_oid)
    registry = parse_registry_bytes(raw)
    observed_oid = _ref_state(api, ref_name)
    if observed_oid != initial_oid:
        raise ValueError("coordination ref changed during snapshot")
    observed_repository = _repository_state(api, expected_repository)
    if observed_repository != initial_repository:
        raise ValueError("repository identity changed during snapshot")

    return RegistryRefSnapshot(
        repository=expected_repository,
        repository_node_id=initial_repository[1],
        ref_name=ref_name,
        ref_oid=initial_oid,
        registry=registry,
        registry_digest=registry.digest(),
    )


__all__ = [
    "RegistryRefSnapshot",
    "observe_registry_snapshot",
    "validate_coordination_ref",
]
