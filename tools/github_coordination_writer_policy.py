"""Exact-ref Coordinator writer policy planning and read-only verification.

The update bypass must never bypass deletion or non-fast-forward rules.
A matching policy is necessary, not sufficient, for authority. Deployment,
credential isolation, real rejection probes, CAS and reconciliation remain
separate requirements. This module never modifies GitHub.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from tools.github_coordination_disposable_e2e import (
    _NoRedirect,
    _reject_duplicate_keys,
    _reject_nonfinite_json_constant,
)
from tools.github_workflow_ref_guard import valid_repository_full_name

REGISTRY_REF = "refs/heads/coordination/task-registry"
_WRITER_NAME = "coordination-registry-single-writer"
_RETENTION_NAME = "coordination-registry-no-delete-or-rewrite"
_RULE_PATH = "rules/branches/coordination%2Ftask-registry"
_LOGIN = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}[A-Za-z0-9])?$")
_MAX_RESPONSE_BYTES = 1024 * 1024


def _object(value: object, label: str) -> dict[str, Any]:
    if type(value) is not dict or any(type(k) is not str for k in value):
        raise ValueError(f"{label} must be a native JSON object")
    return value


def _positive_id(value: object, label: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _text(value: object, label: str) -> str:
    if (
        type(value) is not str
        or not value.strip()
        or any(0xD800 <= ord(c) <= 0xDFFF for c in value)
    ):
        raise ValueError(f"{label} must be nonempty Unicode scalar text")
    return value


def _native_json(value: object) -> None:
    if value is None or type(value) is bool or type(value) is int:
        return
    if type(value) is str:
        if any(0xD800 <= ord(c) <= 0xDFFF for c in value):
            raise ValueError("policy JSON contains invalid Unicode")
        return
    if type(value) is list:
        for item in value:
            _native_json(item)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError("policy JSON keys must be native strings")
            _native_json(key)
            _native_json(item)
        return
    raise ValueError("policy evidence must be native JSON")


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


@dataclass(frozen=True)
class WriterPolicy:
    """Pinned repository, non-owner machine user and distinct ruleset IDs."""

    repository: str
    repository_id: int
    repository_node_id: str
    owner_user_id: int
    coordinator_user_id: int
    coordinator_login: str
    coordinator_node_id: str
    writer_ruleset_id: int
    retention_ruleset_id: int

    def __post_init__(self) -> None:
        if not valid_repository_full_name(self.repository):
            raise ValueError("policy repository must be owner/name")
        for name in (
            "repository_id",
            "owner_user_id",
            "coordinator_user_id",
            "writer_ruleset_id",
            "retention_ruleset_id",
        ):
            _positive_id(getattr(self, name), name)
        if self.owner_user_id == self.coordinator_user_id:
            raise ValueError("Coordinator must not be the repository owner")
        if self.writer_ruleset_id == self.retention_ruleset_id:
            raise ValueError("writer and retention rulesets must be distinct")
        _text(self.repository_node_id, "repository node ID")
        _text(self.coordinator_node_id, "Coordinator node ID")
        if type(self.coordinator_login) is not str or not _LOGIN.fullmatch(
            self.coordinator_login
        ):
            raise ValueError("Coordinator must have a canonical GitHub user login")


class PolicyReadApi(Protocol):
    def get(self, path: str, *, query: dict[str, str] | None = None) -> Any: ...


@dataclass(frozen=True)
class WriterPolicyObservation:
    """Consistent policy observation, never a trusted deployment receipt."""

    policy: WriterPolicy
    digest: str
    policy_readback_verified: bool = field(default=True, init=False)
    authoritative_registry_established: bool = field(default=False, init=False)
    task_registry_complete: bool = field(default=False, init=False)
    lease_reassignment_authorized: bool = field(default=False, init=False)
    cleanup_authorized: bool = field(default=False, init=False)


def render_rulesets(coordinator_user_id: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return exact-ref proposals; never POST or PUT them."""
    _positive_id(coordinator_user_id, "Coordinator user ID")

    def common(name: str) -> dict[str, Any]:
        return {
            "name": name,
            "target": "branch",
            "enforcement": "active",
            "conditions": {"ref_name": {"include": [REGISTRY_REF], "exclude": []}},
        }

    return (
        {
            **common(_WRITER_NAME),
            "bypass_actors": [
                {
                    "actor_type": "User",
                    "actor_id": coordinator_user_id,
                    "bypass_mode": "always",
                }
            ],
            "rules": [
                {"type": "creation"},
                {
                    "type": "update",
                    "parameters": {"update_allows_fetch_and_merge": False},
                },
            ],
        },
        {
            **common(_RETENTION_NAME),
            "bypass_actors": [],
            "rules": [{"type": "deletion"}, {"type": "non_fast_forward"}],
        },
    )


def _user(raw: object, *, expected_id: int) -> tuple[int, str, str]:
    value = _object(raw, "authenticated user")
    user_id = _positive_id(value.get("id"), "authenticated user ID")
    login = _text(value.get("login"), "authenticated user login")
    node_id = _text(value.get("node_id"), "authenticated user node ID")
    if (
        user_id != expected_id
        or type(value.get("type")) is not str
        or value["type"] != "User"
        or not _LOGIN.fullmatch(login)
    ):
        raise ValueError("authenticated user identity differs from policy")
    return user_id, login, node_id


def _repo(raw: object, policy: WriterPolicy, *, admin: bool) -> None:
    value = _object(raw, "repository")
    owner = _object(value.get("owner"), "repository owner")
    if (
        _positive_id(value.get("id"), "repository ID") != policy.repository_id
        or _text(value.get("node_id"), "repository node ID")
        != policy.repository_node_id
        or _text(value.get("full_name"), "repository full name") != policy.repository
        or _text(value.get("default_branch"), "default branch") != "main"
        or _positive_id(owner.get("id"), "repository owner ID") != policy.owner_user_id
        or _text(owner.get("type"), "repository owner type") != "User"
    ):
        raise ValueError("repository identity differs from policy")
    permissions = _object(value.get("permissions"), "repository permissions")
    if permissions.get("admin") is not admin or permissions.get("pull") is not True:
        raise ValueError("repository permission does not match observer/writer role")
    if not admin and (
        permissions.get("maintain") is not False or permissions.get("push") is not True
    ):
        raise ValueError("Coordinator requires non-admin, non-maintain write role")


def _rule_details(
    raw: object, policy: WriterPolicy, *, ruleset_id: int, expected: dict[str, Any]
) -> dict[str, Any]:
    value = _object(raw, "ruleset")
    if (
        _positive_id(value.get("id"), "ruleset ID") != ruleset_id
        or _text(value.get("source_type"), "ruleset source type") != "Repository"
        or _text(value.get("source"), "ruleset source") != policy.repository
    ):
        raise ValueError("ruleset identity differs from policy")
    fields = {}
    for key in expected:
        if key not in value:
            raise ValueError("ruleset evidence is incomplete (including bypass actors)")
        fields[key] = value[key]
    _native_json(fields)
    # Compare canonical bytes, distinguishing boolean from integer. Rule order
    # is not semantically meaningful, but duplicates are not accepted.
    if type(fields["rules"]) is not list:
        raise ValueError("ruleset rules must be a native list")
    wanted = dict(expected)
    fields["rules"] = sorted(fields["rules"], key=_canonical)
    wanted["rules"] = sorted(wanted["rules"], key=_canonical)
    if _canonical(fields) != _canonical(wanted):
        raise ValueError("ruleset contents differ from exact writer/retention policy")
    return {
        "id": ruleset_id,
        "node_id": _text(value.get("node_id"), "ruleset node ID"),
        "updated_at": _text(value.get("updated_at"), "ruleset update time"),
        **fields,
    }


def _effective_rules(
    raw: object, policy: WriterPolicy, proposals: tuple[dict[str, Any], dict[str, Any]]
) -> list[dict[str, Any]]:
    if type(raw) is not list:
        raise ValueError("effective rules must be a complete native list")
    _native_json(raw)
    expected = [
        {
            **rule,
            "ruleset_id": identifier,
            "ruleset_source_type": "Repository",
            "ruleset_source": policy.repository,
        }
        for identifier, proposal in zip(
            (policy.writer_ruleset_id, policy.retention_ruleset_id),
            proposals,
            strict=True,
        )
        for rule in proposal["rules"]
    ]
    ordered = sorted(raw, key=_canonical)
    if _canonical(ordered) != _canonical(sorted(expected, key=_canonical)):
        raise ValueError("effective branch rules differ from exact expected roster")
    return ordered


def _observe(
    admin: PolicyReadApi, writer: PolicyReadApi, policy: WriterPolicy
) -> bytes:
    path = f"repos/{policy.repository}"
    owner = _user(admin.get("user"), expected_id=policy.owner_user_id)
    if owner[1].casefold() != policy.repository.split("/", 1)[0].casefold():
        raise ValueError("authenticated observer is not the pinned repository owner")
    _repo(admin.get(path), policy, admin=True)
    coordinator = _user(writer.get("user"), expected_id=policy.coordinator_user_id)
    if coordinator[1:] != (policy.coordinator_login, policy.coordinator_node_id):
        raise ValueError("Coordinator immutable identity differs from policy")
    if owner[2] == coordinator[2] or owner[1].casefold() == coordinator[1].casefold():
        raise ValueError("observer and Coordinator must be distinct principals")
    _repo(writer.get(path), policy, admin=False)
    proposals = render_rulesets(policy.coordinator_user_id)
    rulesets = [
        _rule_details(
            admin.get(f"{path}/rulesets/{identifier}"),
            policy,
            ruleset_id=identifier,
            expected=proposal,
        )
        for identifier, proposal in zip(
            (policy.writer_ruleset_id, policy.retention_ruleset_id),
            proposals,
            strict=True,
        )
    ]
    if rulesets[0]["node_id"] == rulesets[1]["node_id"]:
        raise ValueError("writer and retention rulesets have the same node ID")
    rules = _effective_rules(
        writer.get(f"{path}/{_RULE_PATH}", query={"per_page": "100", "page": "1"}),
        policy,
        proposals,
    )
    return _canonical(
        {
            "policy": asdict(policy),
            "observer": owner,
            "coordinator": coordinator,
            "rulesets": rulesets,
            "effective_rules": rules,
        }
    )


def observe_writer_policy(
    admin: PolicyReadApi, writer: PolicyReadApi, *, policy: WriterPolicy
) -> WriterPolicyObservation:
    """Double-read configured policy; successful readback grants no authority."""
    if type(policy) is not WriterPolicy:
        raise ValueError("writer policy must be a native WriterPolicy")
    before = _observe(admin, writer, policy)
    after = _observe(admin, writer, policy)
    if before != after:
        raise ValueError("Coordinator policy changed during observation")
    return WriterPolicyObservation(policy, hashlib.sha256(before).hexdigest())


class GitHubPolicyReadHttpApi:
    """Fixed GitHub HTTPS GET transport, with a distinct token per principal."""

    def __init__(self, token: str, *, policy: WriterPolicy, admin: bool) -> None:
        if type(policy) is not WriterPolicy or type(admin) is not bool:
            raise ValueError("native policy and explicit observer role required")
        if (
            type(token) is not str
            or not token
            or any(not 33 <= ord(c) <= 126 for c in token)
        ):
            raise ValueError("a nonempty single-line local GitHub token is required")
        self._token = token
        path = f"repos/{policy.repository}"
        self._allowed: dict[str, dict[str, str] | None] = {"user": None, path: None}
        if admin:
            self._allowed[f"{path}/rulesets/{policy.writer_ruleset_id}"] = None
            self._allowed[f"{path}/rulesets/{policy.retention_ruleset_id}"] = None
        else:
            self._allowed[f"{path}/{_RULE_PATH}"] = {"per_page": "100", "page": "1"}

    def get(self, path: str, *, query: dict[str, str] | None = None) -> Any:
        if (
            type(path) is not str
            or path not in self._allowed
            or (
                query is not None
                and (
                    type(query) is not dict
                    or any(
                        type(key) is not str or type(value) is not str
                        for key, value in query.items()
                    )
                )
            )
            or query != self._allowed[path]
        ):
            raise ValueError(
                "GitHub policy GET is outside the exact allowed read scope"
            )
        url = "https://api.github.com/" + path
        bound_query = self._allowed[path]
        if bound_query:
            url += "?" + urllib.parse.urlencode(bound_query)
        request = urllib.request.Request(
            url,
            method="GET",
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self._token}",
                "User-Agent": "trade-rl-coordination-policy-read",
            },
        )
        try:
            with urllib.request.build_opener(_NoRedirect()).open(
                request, timeout=30
            ) as response:
                # Only four effective rules are supported. Additional pages
                # must not be silently treated as absent.
                if response.headers.get("Link"):
                    raise ValueError("policy GET response has additional pagination")
                raw = response.read(_MAX_RESPONSE_BYTES + 1)
        except (urllib.error.URLError, TimeoutError, OSError):
            raise RuntimeError(
                "GitHub policy GET failed; authority is unverified"
            ) from None
        if not raw or len(raw) > _MAX_RESPONSE_BYTES:
            raise ValueError("GitHub policy response is empty or oversized")
        try:
            value = json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_nonfinite_json_constant,
            )
            _native_json(value)
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            raise ValueError(
                "GitHub policy response is not bounded strict JSON"
            ) from None
        return value


def check_policy_interactive(policy: WriterPolicy) -> WriterPolicyObservation:
    # Only explicitly supplied credentials in a trusted local terminal. No
    # fallback to an existing owner token, shared config, or visible input.
    if not sys.stdin.isatty() or not sys.stderr.isatty():
        raise ValueError("policy check requires a trusted local terminal")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        admin = GitHubPolicyReadHttpApi(
            getpass.getpass("Policy observer token: "), policy=policy, admin=True
        )
        writer = GitHubPolicyReadHttpApi(
            getpass.getpass("Dedicated Coordinator token: "), policy=policy, admin=False
        )
    return observe_writer_policy(admin, writer, policy=policy)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--render-rulesets", type=int, metavar="COORDINATOR_USER_ID")
    modes.add_argument("--check-policy", metavar="POLICY_JSON")
    args = parser.parse_args(argv)
    if args.render_rulesets is not None:
        try:
            print(json.dumps(render_rulesets(args.render_rulesets), indent=2))
        except ValueError:
            parser.exit(1, "Coordinator user ID must be positive\n")
        return 0

    try:
        with Path(args.check_policy).open("rb") as stream:
            data = stream.read(65537)
        if len(data) > 65536:
            raise ValueError("policy configuration is oversized")
        raw = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_json_constant,
        )
        _native_json(raw)
        policy = WriterPolicy(**_object(raw, "policy configuration"))
        result = check_policy_interactive(policy)
    except (
        ValueError,
        TypeError,
        RuntimeError,
        OSError,
        RecursionError,
        getpass.GetPassWarning,
        EOFError,
    ):
        parser.exit(
            1,
            "Coordinator policy HOLD: configuration, authorization or readback failed\n",
        )
    print(json.dumps(asdict(result), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
