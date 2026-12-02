"""First-ref-only v2 registry bootstrap under the trusted owner model.

This is not the disposable CAS entry point. It cannot enroll Tasks, update an
existing ref, infer roster completeness or grant lease/cleanup authority.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import re
import sys
import urllib.error
import urllib.request
import warnings
from typing import Any

from tools.agent_repo.coordination.registry import REGISTRY_V2, CoordinatorRegistry
from tools.github_coordination_disposable_e2e import (
    _NoRedirect,
    _reject_duplicate_keys,
    _reject_nonfinite_json_constant,
)
from tools.github_coordination_enrollment_audit import _commit_ref
from tools.github_coordination_ref_cas import (
    _READ_REF_QUERY,
    _UPDATE_REF_MUTATION,
    ZERO_OID,
    CASMutationUnconfirmed,
    CASReadbackFailed,
    _graphql_data,
    _mapping,
    _read_snapshot,
    _sha,
)
from tools.github_coordination_registry_reader import GitHubRegistryObjectReader

REPOSITORY = "shuntatsu/trade_rl"
REPOSITORY_ID = 1103009698
REPOSITORY_NODE_ID = "R_kgDOQb6Xog"
OWNER_LOGIN = "shuntatsu"
OWNER_ID = 148511409
OWNER_NODE_ID = "U_kgDOCNoasQ"
REGISTRY_REF = "refs/heads/coordination/task-registry"
REGISTRY_PATH = "coordination/registry.json"
_API = "https://api.github.com"
_REPO_URL = f"{_API}/repos/{REPOSITORY}"
_REF_SUFFIX = "git/ref/heads/coordination/task-registry"
_OBJECT_SUFFIX = re.compile(r"git/(commits|trees|blobs)/[0-9a-f]{40}")
_MAX_BYTES = 1024 * 1024


def empty_registry_bytes() -> bytes:
    return CoordinatorRegistry(REPOSITORY, schema_version=REGISTRY_V2).canonical_bytes()


def _git_oid(kind: bytes, body: bytes) -> str:
    return hashlib.sha1(
        kind + b" " + str(len(body)).encode("ascii") + b"\0" + body
    ).hexdigest()


class _BootstrapApi:
    """Same-credential, fixed HTTPS transport; only a zero-before creation."""

    def __init__(self, token: str) -> None:
        if (
            type(token) is not str
            or not token
            or any(not 33 <= ord(c) <= 126 for c in token)
        ):
            raise ValueError("a nonempty single-line token is required")
        self._token = token
        self._attempted = False

    def _request(
        self, url: str, *, data: bytes | None = None, missing_ref: bool = False
    ) -> dict[str, Any] | None:
        request = urllib.request.Request(
            url,
            data=data,
            method="GET" if data is None else "POST",
            headers={
                "Authorization": f"Bearer {self._token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "User-Agent": "trade-rl-cooperative-registry-bootstrap",
            },
        )
        try:
            with urllib.request.build_opener(_NoRedirect()).open(
                request, timeout=30
            ) as response:
                raw = response.read(_MAX_BYTES + 1)
        except urllib.error.HTTPError as exc:
            if missing_ref and exc.code == 404 and url == f"{_REPO_URL}/{_REF_SUFFIX}":
                return None
            raise RuntimeError("GitHub bootstrap HTTP request failed") from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise RuntimeError("GitHub bootstrap transport failed") from None
        if not raw or len(raw) > _MAX_BYTES:
            raise ValueError("GitHub bootstrap response is empty or oversized")
        try:
            obj = json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_nonfinite_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            raise ValueError(
                "GitHub bootstrap response is not bounded strict JSON"
            ) from None
        return _mapping(obj, "GitHub bootstrap response")

    def _request_json(
        self, method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> dict[str, Any]:
        if type(method) is not str or method != "GET" or type(suffix) is not str:
            raise ValueError("bootstrap REST permits only exact GET paths")
        if suffix not in (
            "",
            "git/ref/heads/main",
            _REF_SUFFIX,
        ) and not _OBJECT_SUFFIX.fullmatch(suffix):
            raise ValueError("bootstrap REST path is outside scope")
        tree = suffix.startswith("git/trees/")
        if tree:
            if (
                type(query) is not dict
                or any(
                    type(k) is not str or type(v) is not str for k, v in query.items()
                )
                or query != {"recursive": "1"}
            ):
                raise ValueError("bootstrap requires exact recursive tree query")
        elif query is not None:
            raise ValueError("bootstrap GET does not allow arbitrary queries")
        url = (
            _REPO_URL
            + ("/" + suffix if suffix else "")
            + ("?recursive=1" if tree else "")
        )
        return _mapping(self._request(url), "bootstrap REST response")

    def identity(self) -> None:
        user = _mapping(self._request(f"{_API}/user"), "authenticated owner")
        repo = self._request_json("GET", "")
        owner = _mapping(repo.get("owner"), "repository owner")
        permissions = _mapping(repo.get("permissions"), "repository permissions")
        for value in (user, owner):
            if (
                type(value.get("id")) is not int
                or value["id"] != OWNER_ID
                or type(value.get("node_id")) is not str
                or value["node_id"] != OWNER_NODE_ID
                or type(value.get("login")) is not str
                or value["login"] != OWNER_LOGIN
                or type(value.get("type")) is not str
                or value["type"] != "User"
            ):
                raise ValueError("authenticated principal or repository owner differs")
        if (
            type(repo.get("id")) is not int
            or repo["id"] != REPOSITORY_ID
            or repo.get("node_id") != REPOSITORY_NODE_ID
            or repo.get("full_name") != REPOSITORY
            or repo.get("default_branch") != "main"
            or any(permissions.get(k) is not True for k in ("admin", "pull", "push"))
        ):
            raise ValueError("repository identity or owner permission differs")

    def main_oid(self) -> str:
        return _commit_ref(self, "refs/heads/main")

    def registry_rest_oid(self) -> str:
        row = self._request(f"{_REPO_URL}/{_REF_SUFFIX}", missing_ref=True)
        if row is None:
            return ZERO_OID
        target = _mapping(row.get("object"), "registry ref target")
        if row.get("ref") != REGISTRY_REF or target.get("type") != "commit":
            raise ValueError("registry REST ref identity differs")
        return _sha(target.get("sha"), "registry REST OID", allow_zero=False)

    def execute(self, document: str, variables: dict[str, object]) -> dict[str, object]:
        # This public protocol method is GET-equivalent GraphQL read only.
        if (
            type(document) is not str
            or document != _READ_REF_QUERY
            or type(variables) is not dict
            or any(
                type(k) is not str or type(v) is not str for k, v in variables.items()
            )
            or variables
            != {"owner": OWNER_LOGIN, "name": "trade_rl", "ref": REGISTRY_REF}
        ):
            raise ValueError("bootstrap GraphQL operation outside read scope")
        return self._graphql(
            _READ_REF_QUERY,
            {"owner": OWNER_LOGIN, "name": "trade_rl", "ref": REGISTRY_REF},
        )

    def _graphql(self, document: str, variables: dict[str, object]) -> dict[str, Any]:
        data = json.dumps(
            {"query": document, "variables": variables},
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return _mapping(
            self._request(f"{_API}/graphql", data=data), "bootstrap GraphQL response"
        )

    def registry_graphql_oid(self) -> str:
        snapshot = _read_snapshot(self, repository=REPOSITORY, ref_name=REGISTRY_REF)
        if (
            snapshot.viewer_login != OWNER_LOGIN
            or snapshot.repository_id != REPOSITORY_NODE_ID
        ):
            raise ValueError("bootstrap GraphQL actor/repository identity differs")
        return snapshot.oid

    def candidate_bytes(self, candidate_oid: str) -> bytes:
        # The bootstrap tree contains exactly one ordinary file. Derive both
        # tree OIDs independently from the canonical empty registry bytes.
        oid = _sha(candidate_oid, "bootstrap commit", allow_zero=False)
        expected = empty_registry_bytes()
        blob = _git_oid(b"blob", expected)
        sub = _git_oid(b"tree", b"100644 registry.json\0" + bytes.fromhex(blob))
        root = _git_oid(b"tree", b"40000 coordination\0" + bytes.fromhex(sub))
        commit = self._request_json("GET", f"git/commits/{oid}")
        parents = commit.get("parents")
        if (
            commit.get("sha") != oid
            or type(parents) is not list
            or parents
            or _mapping(commit.get("tree"), "bootstrap commit tree").get("sha") != root
        ):
            raise ValueError("bootstrap requires exact parentless registry-only commit")
        tree = self._request_json("GET", f"git/trees/{root}", query={"recursive": "1"})
        entries = tree.get("tree")
        if (
            tree.get("sha") != root
            or tree.get("truncated") is not False
            or type(entries) is not list
            or len(entries) != 2
        ):
            raise ValueError("bootstrap tree does not contain exactly the registry")
        wanted = {
            "coordination": ("040000", "tree", sub),
            REGISTRY_PATH: ("100644", "blob", blob),
        }
        for raw in entries:
            row = _mapping(raw, "bootstrap tree entry")
            path = row.get("path")
            if type(path) is not str or path not in wanted:
                raise ValueError(
                    "bootstrap tree contains an unexpected or duplicate path"
                )
            if (row.get("mode"), row.get("type"), row.get("sha")) != wanted.pop(path):
                raise ValueError("bootstrap tree entry identity differs")
        observed = GitHubRegistryObjectReader(
            self, expected_repository=REPOSITORY, registry_path=REGISTRY_PATH
        ).read_registry_bytes(REPOSITORY, oid)
        if observed != expected:
            raise ValueError(
                "bootstrap candidate is not the canonical empty v2 registry"
            )
        return observed

    def create_ref(self, candidate_oid: str) -> None:
        oid = _sha(candidate_oid, "bootstrap commit", allow_zero=False)
        if self._attempted:
            raise ValueError("bootstrap mutation must not be retried")
        self._attempted = True
        mutation_id = f"coordination-bootstrap:{oid}"
        result = _graphql_data(
            self._graphql(
                _UPDATE_REF_MUTATION,
                {
                    "input": {
                        "repositoryId": REPOSITORY_NODE_ID,
                        "clientMutationId": mutation_id,
                        "refUpdates": [
                            {
                                "name": REGISTRY_REF,
                                "beforeOid": ZERO_OID,
                                "afterOid": oid,
                                "force": False,
                            }
                        ],
                    }
                },
            ),
            "registry bootstrap",
        )
        ack = _mapping(result.get("updateRefs"), "bootstrap acknowledgement")
        if ack.get("clientMutationId") != mutation_id:
            raise ValueError("bootstrap acknowledgement differs")


def _observe(api: _BootstrapApi, expected_oid: str) -> str:
    api.identity()
    main_oid = api.main_oid()
    if (
        api.registry_rest_oid() != expected_oid
        or api.registry_graphql_oid() != expected_oid
    ):
        raise ValueError("registry ref differs from expected bootstrap state")
    return main_oid


def bootstrap_registry(
    token: str, candidate_oid: str, *, apply: bool = False
) -> dict[str, object]:
    """Verify a pinned empty registry; optionally create its absent ref once.

    REST/GQL observations are not an atomic repository snapshot. Only the
    zero-before updateRefs creation is atomic. A failed acknowledgement or
    readback requires separate read-only reconciliation, not another attempt.
    """
    if type(apply) is not bool:
        raise ValueError("bootstrap apply must be an explicit boolean")
    oid = _sha(candidate_oid, "bootstrap commit", allow_zero=False)
    api = _BootstrapApi(token)
    main_oid = _observe(api, ZERO_OID)
    canonical = empty_registry_bytes()
    if api.candidate_bytes(oid) != canonical:
        raise ValueError("bootstrap candidate payload differs")
    if _observe(api, ZERO_OID) != main_oid:
        raise ValueError("main changed during bootstrap preview")
    if apply:
        try:
            api.create_ref(oid)
        except Exception as exc:
            raise CASMutationUnconfirmed(
                "registry bootstrap outcome unconfirmed; reconcile without retry"
            ) from exc
        try:
            if (
                _observe(api, oid) != main_oid
                or api.candidate_bytes(oid) != canonical
                or _observe(api, oid) != main_oid
            ):
                raise ValueError("bootstrap source or candidate changed")
        except Exception as exc:
            raise CASReadbackFailed(
                "registry bootstrap acknowledged but readback failed; reconcile without retry"
            ) from exc
    return {
        "schema": "cooperative_registry_bootstrap_observation_v1",
        "repository": REPOSITORY,
        "ref": REGISTRY_REF,
        "candidate_oid": oid,
        "registry_digest": hashlib.sha256(canonical).hexdigest(),
        "observed_main_oid": main_oid,
        "bootstrap_ready": True,
        "registry_ref_created": apply,
        "server_enforced_writer_isolation": False,
        "authoritative_registry_established": False,
        "task_registry_complete": False,
        "lease_reassignment_authorized": False,
        "cleanup_authorized": False,
    }


def inspect_bootstrap(token: str, candidate_oid: str) -> dict[str, object]:
    """Classify an interrupted bootstrap without dispatch, retry or attribution."""
    oid = _sha(candidate_oid, "bootstrap commit", allow_zero=False)
    api = _BootstrapApi(token)

    def observe() -> tuple[str, str]:
        api.identity()
        main = api.main_oid()
        rest = api.registry_rest_oid()
        if rest != api.registry_graphql_oid():
            raise ValueError("REST/GraphQL registry observations disagree")
        return main, rest

    first = observe()
    if api.candidate_bytes(oid) != empty_registry_bytes() or observe() != first:
        raise ValueError("bootstrap candidate or source changed during reconciliation")
    observed = first[1]
    classification = (
        "AFTER_OBSERVED_UNATTRIBUTED"
        if observed == oid
        else "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED"
        if observed == ZERO_OID
        else "CONFLICTING_OID_OBSERVED"
    )
    return {
        "schema": "cooperative_registry_bootstrap_reconciliation_v1",
        "repository": REPOSITORY,
        "ref": REGISTRY_REF,
        "candidate_oid": oid,
        "observed_oid": observed,
        "classification": classification,
        "retry_authorized": False,
        "authoritative_registry_established": False,
        "task_registry_complete": False,
        "lease_reassignment_authorized": False,
        "cleanup_authorized": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument("--render-empty-registry", action="store_true")
    commands.add_argument("--check-commit", metavar="OID")
    commands.add_argument("--initialize", metavar="OID")
    commands.add_argument("--inspect-commit", metavar="OID")
    args = parser.parse_args(argv)
    if args.render_empty_registry:
        sys.stdout.buffer.write(empty_registry_bytes())
        return 0
    try:
        oid = _sha(
            args.initialize or args.check_commit or args.inspect_commit,
            "bootstrap commit",
            allow_zero=False,
        )
        if not sys.stdin.isatty() or not sys.stderr.isatty():
            raise ValueError("bootstrap requires a trusted interactive terminal")
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            token = getpass.getpass("Trusted owner token: ")
        if args.inspect_commit is not None:
            receipt = inspect_bootstrap(token, oid)
        else:
            receipt = bootstrap_registry(token, oid, apply=args.initialize is not None)
    except (CASMutationUnconfirmed, CASReadbackFailed):
        parser.exit(
            2, "Registry bootstrap reconciliation required; do not retry or roll back\n"
        )
    except (ValueError, RuntimeError, OSError, EOFError, getpass.GetPassWarning):
        parser.exit(1, "Registry bootstrap HOLD: validation or observation failed\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
