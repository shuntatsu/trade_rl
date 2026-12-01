"""Test-only GitHub GraphQL ref CAS primitive for Coordinator integration E2E.

This module deliberately does not expose a CLI and refuses mutation unless an
explicit test-only flag is supplied. It validates the exact authenticated viewer,
repository identity, expected ref OID, atomic updateRefs request and independent
readback. A successful call is NOT authoritative Task enrollment, protection
proof, repository-wide roster completeness, or cleanup authorization.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, NamedTuple, Protocol

from tools.agent_repo.coordination.registry import (
    REGISTRY_V2,
    CoordinatorRegistry,
    RegistryTransitionPlan,
    parse_registry_bytes,
    plan_registry_transition,
)
from tools.github_coordination_registry_snapshot import validate_coordination_ref

ZERO_OID = "0" * 40
_PRODUCTION_REPOSITORY = "shuntatsu/trade_rl"
_DISPOSABLE_REPOSITORY_SUFFIX = "-coordination-disposable"
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_REPOSITORY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_LOGIN_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}[A-Za-z0-9])?$")

_READ_REF_QUERY = """
query CoordinationRefState($owner: String!, $name: String!, $ref: String!) {
  viewer { login }
  repository(owner: $owner, name: $name, followRenames: false) {
    id
    ref(qualifiedName: $ref) { target { oid } }
  }
}
""".strip()

_UPDATE_REF_MUTATION = """
mutation UpdateCoordinationRef($input: UpdateRefsInput!) {
  updateRefs(input: $input) { clientMutationId }
}
""".strip()


class CASReconciliationRequired(RuntimeError):
    """A mutation was attempted; do not retry or roll back without reconciliation."""


class CASMutationUnconfirmed(CASReconciliationRequired):
    """The mutation call or its acknowledgement failed; effect is unknown."""


class CASReadbackFailed(CASReconciliationRequired):
    """A matching acknowledgement was observed, but later verification failed."""


class GraphQLApi(Protocol):
    def execute(
        self, document: str, variables: dict[str, object]
    ) -> dict[str, object]: ...


class RegistryObjectReader(Protocol):
    """Caller-supplied read of canonical registry bytes at an exact commit OID."""

    def read_registry_bytes(self, repository: str, commit_oid: str) -> bytes: ...


class _Snapshot(NamedTuple):
    viewer_login: str
    repository_id: str
    oid: str


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ValueError(f"{name} must be an object with native string keys")
    return value


def _text(value: Any, name: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    if any(0xD800 <= ord(character) <= 0xDFFF for character in value):
        raise ValueError(f"{name} must contain valid Unicode text")
    return value


def _sha(value: Any, name: str, *, allow_zero: bool = True) -> str:
    if type(value) is not str or not _SHA_RE.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase 40-hex Git OID")
    if not allow_zero and value == ZERO_OID:
        raise ValueError(f"{name} must not be the zero OID")
    return value


def _repository(value: Any) -> tuple[str, str, str]:
    if type(value) is not str or not _REPOSITORY_RE.fullmatch(value):
        raise ValueError("repository must use owner/name form")
    owner, name = value.split("/", 1)
    return value, owner, name


def _ref_name(value: Any) -> str:
    try:
        return validate_coordination_ref(value)
    except ValueError as exc:
        raise ValueError(
            "ref must be inside the coordination branch namespace: "
            "expected a safe coordination branch ref"
        ) from exc


def _login(value: Any, name: str) -> str:
    if type(value) is not str or not _LOGIN_RE.fullmatch(value):
        raise ValueError(f"{name} must be a canonical GitHub login")
    return value


def _graphql_data(payload: Any, operation: str) -> dict[str, Any]:
    response = _mapping(payload, f"{operation} response")
    errors = response.get("errors")
    if errors is not None and (type(errors) is not list or errors):
        raise RuntimeError(f"{operation} returned GraphQL errors")
    return _mapping(response.get("data"), f"{operation} data")


def _read_snapshot(
    api: GraphQLApi,
    *,
    repository: str,
    ref_name: str,
) -> _Snapshot:
    _, owner, name = _repository(repository)
    ref_name = _ref_name(ref_name)
    data = _graphql_data(
        api.execute(
            _READ_REF_QUERY,
            {"owner": owner, "name": name, "ref": ref_name},
        ),
        "coordination ref read",
    )
    viewer = _mapping(data.get("viewer"), "viewer")
    viewer_login = _login(viewer.get("login"), "authenticated viewer login")
    repo = _mapping(data.get("repository"), "repository")
    repository_id = _text(repo.get("id"), "repository node id")
    if "ref" not in repo:
        raise ValueError("repository ref is missing")
    raw_ref = repo["ref"]
    if raw_ref is None:
        oid = ZERO_OID
    else:
        ref = _mapping(raw_ref, "repository ref")
        target = _mapping(ref.get("target"), "repository ref target")
        oid = _sha(target.get("oid"), "repository ref OID", allow_zero=False)
    return _Snapshot(viewer_login, repository_id, oid)


def _validated_test_only_update(
    *,
    repository: str,
    ref_name: str,
    expected_oid: str,
    after_oid: str,
    expected_coordinator_login: str,
    allow_unprotected_test_mutation: bool,
) -> tuple[str, str, str, str, str]:
    """Keep the production and mutation-off fences identical for both APIs."""

    repository, _, repository_name = _repository(repository)
    if repository.casefold() == _PRODUCTION_REPOSITORY.casefold():
        raise ValueError("production repository is not a disposable CAS test target")
    if not repository_name.casefold().endswith(_DISPOSABLE_REPOSITORY_SUFFIX):
        raise ValueError("repository is not an explicitly disposable CAS test target")
    ref_name = _ref_name(ref_name)
    expected_oid = _sha(expected_oid, "expected OID")
    after_oid = _sha(after_oid, "after OID", allow_zero=False)
    expected_login = _login(expected_coordinator_login, "expected Coordinator login")
    if expected_oid == after_oid:
        raise ValueError("expected and after OIDs must be different")
    if after_oid == ZERO_OID:
        raise ValueError("ref deletion is not allowed by this CAS primitive")
    if allow_unprotected_test_mutation is not True:
        raise ValueError("test-only mutation is disabled without explicit opt-in")

    return repository, ref_name, expected_oid, after_oid, expected_login


def compare_and_swap_coordination_ref(
    api: GraphQLApi,
    *,
    repository: str,
    ref_name: str,
    expected_oid: str,
    after_oid: str,
    expected_coordinator_login: str,
    allow_unprotected_test_mutation: bool = False,
    expected_repository_id: str | None = None,
) -> dict[str, object]:
    """Perform one exact beforeOid/afterOid CAS for disposable integration tests.

    The default is a hard refusal. Setting ``allow_unprotected_test_mutation``
    explicitly acknowledges that external ref protection and single-writer policy
    have NOT been established. This primitive must not be used as cleanup or Task
    enrollment authority in the production repository. An optional expected
    repository node ID binds the final pre-mutation read to an earlier audit.
    Pre-dispatch exceptions are unchanged. From mutation invocation onward,
    CASReconciliationRequired distinguishes unconfirmed acknowledgement from
    acknowledged mutation with failed verification; neither proves the effect
    or authorizes retry/rollback. The original exception is chained.
    """

    (
        repository,
        ref_name,
        expected_oid,
        after_oid,
        expected_login,
    ) = _validated_test_only_update(
        repository=repository,
        ref_name=ref_name,
        expected_oid=expected_oid,
        after_oid=after_oid,
        expected_coordinator_login=expected_coordinator_login,
        allow_unprotected_test_mutation=allow_unprotected_test_mutation,
    )

    if expected_repository_id is not None:
        expected_repository_id = _text(
            expected_repository_id, "expected repository node id"
        )

    before = _read_snapshot(api, repository=repository, ref_name=ref_name)
    if (
        expected_repository_id is not None
        and before.repository_id != expected_repository_id
    ):
        raise ValueError("repository identity differs from the audited repository")
    if before.viewer_login.casefold() != expected_login.casefold():
        raise ValueError("authenticated Coordinator does not match expected login")
    if before.oid != expected_oid:
        raise ValueError("coordination ref does not match expected OID")

    mutation_id = f"coordination-cas:{expected_oid[:12]}:{after_oid[:12]}"
    # Once execute is invoked, even a transport error cannot prove no effect.
    try:
        mutation_data = _graphql_data(
            api.execute(
                _UPDATE_REF_MUTATION,
                {
                    "input": {
                        "repositoryId": before.repository_id,
                        "clientMutationId": mutation_id,
                        "refUpdates": [
                            {
                                "name": ref_name,
                                "beforeOid": expected_oid,
                                "afterOid": after_oid,
                                "force": False,
                            }
                        ],
                    }
                },
            ),
            "coordination ref update",
        )
        update = _mapping(mutation_data.get("updateRefs"), "updateRefs result")
        observed_id = update.get("clientMutationId")
        if type(observed_id) is not str or observed_id != mutation_id:
            raise ValueError("updateRefs clientMutationId readback differs")
    except Exception as exc:
        raise CASMutationUnconfirmed(
            "coordination CAS mutation outcome is unconfirmed; reconciliation required"
        ) from exc

    try:
        after = _read_snapshot(api, repository=repository, ref_name=ref_name)
        if after.viewer_login.casefold() != expected_login.casefold():
            raise ValueError("authenticated Coordinator changed during transaction")
        if after.repository_id != before.repository_id:
            raise ValueError("repository identity changed during transaction")
        if after.oid != after_oid:
            raise ValueError("coordination ref readback OID differs from requested OID")
    except Exception as exc:
        raise CASReadbackFailed(
            "coordination CAS acknowledged but ref readback failed; reconciliation required"
        ) from exc

    return {
        "schema": "coordination_ref_cas_test_observation_v1",
        "repository": repository,
        "ref_name": ref_name,
        "coordinator_login": before.viewer_login,
        "before_oid": expected_oid,
        "after_oid": after_oid,
        "readback_verified": True,
        "test_only_unprotected_mutation": True,
        "authoritative_registry_established": False,
        "task_registry_complete": False,
        "cleanup_authorized": False,
    }


def _require_plan_payload(
    plan: RegistryTransitionPlan,
    objects: RegistryObjectReader,
    *,
    repository: str,
    expected_oid: str,
    after_oid: str,
    observed_at: datetime | None,
) -> None:
    """Bind a proposed CAS to canonical before/after content, not just OIDs."""

    if type(plan) is not RegistryTransitionPlan:
        raise ValueError("plan must be a RegistryTransitionPlan")
    if type(plan.after_registry) is not CoordinatorRegistry or any(
        type(value) is not str
        for value in (
            plan.operation,
            plan.task_id,
            plan.before_digest,
            plan.after_digest,
        )
    ):
        raise ValueError("registry transition plan fields must be native")
    if plan.after_registry.repository != repository:
        raise ValueError("plan repository differs from CAS repository")
    if plan.after_registry.schema_version == REGISTRY_V2 and observed_at is None:
        raise ValueError("v2 registry CAS requires explicit observation time")

    if expected_oid == ZERO_OID:
        before = CoordinatorRegistry(
            repository, schema_version=plan.after_registry.schema_version
        )
    else:
        before = parse_registry_bytes(
            objects.read_registry_bytes(repository, expected_oid)
        )
    if before.repository != repository or before.digest() != plan.before_digest:
        raise ValueError("before registry differs from transition plan")

    candidate = next(
        (
            entry
            for entry in plan.after_registry.entries
            if entry.status.task_id == plan.task_id
        ),
        None,
    )
    if candidate is None:
        raise ValueError("transition plan target Task is absent")
    rebuilt = plan_registry_transition(
        before,
        candidate,
        expected_before_digest=plan.before_digest,
        observed_at=observed_at,
    )
    if rebuilt != plan:
        raise ValueError("transition plan does not match canonical before registry")

    _require_after_payload(plan, objects, repository=repository, after_oid=after_oid)


def _require_after_payload(
    plan: RegistryTransitionPlan,
    objects: RegistryObjectReader,
    *,
    repository: str,
    after_oid: str,
) -> None:
    observed = parse_registry_bytes(objects.read_registry_bytes(repository, after_oid))
    if observed != plan.after_registry or observed.digest() != plan.after_digest:
        raise ValueError("after registry differs from transition plan")


def compare_and_swap_registry_plan(
    api: GraphQLApi,
    objects: RegistryObjectReader,
    *,
    plan: RegistryTransitionPlan,
    repository: str,
    ref_name: str,
    expected_oid: str,
    after_oid: str,
    expected_coordinator_login: str,
    allow_unprotected_test_mutation: bool = False,
    expected_repository_id: str | None = None,
    observed_at: datetime | None = None,
) -> dict[str, object]:
    """Test-only CAS with canonical commit-payload checks before and after.

    V2 requires a caller-supplied observation time for both stored and
    candidate lease clocks. This is not an authenticated server clock or
    an atomic expiry check at the instant GitHub applies the mutation.

    The supplied object reader is not independently authenticated here.
    An expected repository node ID, when supplied, is retained through the
    final CAS preflight. If the final payload check fails, the remote update may
    already have happened: fail closed, do not report success or assume rollback.
    """

    (
        repository,
        ref_name,
        expected_oid,
        after_oid,
        _,
    ) = _validated_test_only_update(
        repository=repository,
        ref_name=ref_name,
        expected_oid=expected_oid,
        after_oid=after_oid,
        expected_coordinator_login=expected_coordinator_login,
        allow_unprotected_test_mutation=allow_unprotected_test_mutation,
    )
    if expected_repository_id is not None:
        expected_repository_id = _text(
            expected_repository_id, "expected repository node id"
        )
    _require_plan_payload(
        plan,
        objects,
        repository=repository,
        expected_oid=expected_oid,
        after_oid=after_oid,
        observed_at=observed_at,
    )
    receipt = compare_and_swap_coordination_ref(
        api,
        repository=repository,
        ref_name=ref_name,
        expected_oid=expected_oid,
        after_oid=after_oid,
        expected_coordinator_login=expected_coordinator_login,
        allow_unprotected_test_mutation=allow_unprotected_test_mutation,
        expected_repository_id=expected_repository_id,
    )
    try:
        _require_after_payload(
            plan, objects, repository=repository, after_oid=after_oid
        )
    except Exception as exc:
        raise CASReadbackFailed(
            "coordination CAS acknowledged but payload readback failed; reconciliation required"
        ) from exc

    return {
        **receipt,
        "before_registry_digest": plan.before_digest,
        "after_registry_digest": plan.after_digest,
        "payload_readback_verified": True,
    }


__all__ = [
    "ZERO_OID",
    "CASReconciliationRequired",
    "CASMutationUnconfirmed",
    "CASReadbackFailed",
    "compare_and_swap_coordination_ref",
    "compare_and_swap_registry_plan",
]
