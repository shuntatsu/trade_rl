"""Owner-pinned HTTPS transport for disposable expired-lease rollover tests.

Only the transaction core should call mutation methods. Production is rejected.
All failures after a mutation attempt require read-only reconciliation.
"""

from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from tools import github_coordination_rollover_transaction as tx
from tools.agent_repo.coordination.leases import LeaseTiming, _utc_us
from tools.branch_hygiene import GitHubApi
from tools.github_coordination_cooperative_bootstrap import REGISTRY_REF, REPOSITORY
from tools.github_coordination_disposable_e2e import (
    _SOURCE_LEASE_SUFFIX,
    _NoRedirect,
    _reject_duplicate_keys,
    _reject_nonfinite_json_constant,
)
from tools.github_coordination_enrollment_audit import _commit_ref
from tools.github_coordination_expired_rollover import (
    ExpiredRolloverPreview,
    inspect_expired_rollover,
    verify_expired_rollover_candidate,
)
from tools.github_coordination_ref_cas import (
    _UPDATE_REF_MUTATION,
    _graphql_data,
    _login,
    _mapping,
    _text,
)
from tools.github_coordination_rollover_source import TreeEntry, verify_rollover_source
from tools.github_coordination_rollover_transaction import (
    RolloverRefs,
    _expected_refs,
    rollover_ref_update_variables,
)
from tools.github_lease_reconciliation import _sha
from tools.github_work_inventory import GitHubWorkApi, build_inventory
from tools.github_workflow_ref_guard import valid_repository_full_name

_API = "https://api.github.com"
_MAX_BYTES = 16 * 1024 * 1024
_OBJECT = re.compile(r"git/(?:commits|trees|blobs)/[0-9a-f]{40}")
_ISSUE = re.compile(r"issues/[1-9][0-9]{0,8}")
_COMMENTS = re.compile(r"issues/[1-9][0-9]{0,8}/comments")
_STATUSES = {"requested", "waiting", "pending", "queued", "in_progress"}
_READ_REFS = """
query RolloverRefState($owner:String!, $name:String!, $registry:String!, $old:String!, $new:String!) {
 viewer { login id }
 repository(owner:$owner,name:$name,followRenames:false) {
  id nameWithOwner isPrivate
  main: ref(qualifiedName:"refs/heads/main") { target { __typename oid } }
  registry: ref(qualifiedName:$registry) { target { __typename oid } }
  old: ref(qualifiedName:$old) { target { __typename oid } }
  new: ref(qualifiedName:$new) { target { __typename oid } }
 }
}
""".strip()


def _positive(value: object, label: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive native integer")
    return value


def _agent_branch(name: object) -> bool:
    return (
        type(name) is str
        and ".." not in name
        and _SOURCE_LEASE_SUFFIX.fullmatch("git/ref/heads/" + name) is not None
    )


def _allowed_read(suffix: str, query: dict[str, str] | None) -> bool:
    if type(suffix) is not str or (
        query is not None
        and (
            type(query) is not dict
            or any(type(k) is not str or type(v) is not str for k, v in query.items())
        )
    ):
        return False
    if _OBJECT.fullmatch(suffix):
        return (
            query == {"recursive": "1"}
            if suffix.startswith("git/trees/")
            else query is None
        )
    if (
        suffix in ("", "git/ref/heads/main", "git/ref/heads/coordination/task-registry")
        or _ISSUE.fullmatch(suffix)
        or (
            suffix.startswith("git/ref/heads/")
            and _agent_branch(suffix.removeprefix("git/ref/heads/"))
        )
    ):
        return query is None
    if query is None or query.get("per_page") != "100":
        return False
    page = query.get("page")
    if page not in {str(i) for i in range(1, 102)}:
        return False
    assert page is not None
    base = {"per_page", "page"}
    keys = set(query)
    if _COMMENTS.fullmatch(suffix):
        return keys == base and int(page) <= 11
    if suffix == "branches":
        return keys == base
    if suffix == "pulls":
        return keys == base | {"state"} and query["state"] == "open"
    if suffix == "issues":
        return (keys == base | {"state"} and query["state"] == "open") or (
            keys == base | {"state", "sort", "direction"}
            and query["state"] == "all"
            and query["sort"] == "created"
            and query["direction"] == "asc"
        )
    if suffix == "actions/runs":
        return (
            keys == base
            and page == "1"
            or keys == base | {"status"}
            and query["status"] in _STATUSES
            and int(page) <= 11
            or keys == base | {"branch"}
            and _agent_branch(query["branch"])
            and page == "1"
        )
    return False


class _InventoryReader(GitHubApi):
    def __init__(self, api: GitHubDisposableRolloverHttpApi) -> None:
        super().__init__(repository=api.repository, token="", api_url=_API)
        self._api = api

    def _request_json(
        self,
        method: str,
        suffix: str,
        *,
        query: dict[str, str] | None = None,
        body: dict[str, Any] | None = None,
    ) -> Any:
        if body is not None:
            raise ValueError("inventory forbids write bodies")
        return self._api._request_json(method, suffix, query=query)


class _Inventory(GitHubWorkApi):
    def __init__(self, api: GitHubDisposableRolloverHttpApi) -> None:
        self.repository = api.repository
        self._reader = _InventoryReader(api)


class GitHubDisposableRolloverHttpApi:
    """A fixed owner/repository/root identity and one mutation per stage."""

    def __init__(
        self,
        token: str,
        *,
        repository: str,
        repository_id: int,
        repository_node_id: str,
        owner_login: str,
        owner_id: int,
        owner_node_id: str,
        expected_root_oid: str,
        allow_disposable_mutation: bool = False,
        source_repository: Path | None = None,
        resolutions: dict[str, TreeEntry | None] | None = None,
    ) -> None:
        if (
            not valid_repository_full_name(repository)
            or repository.casefold() == REPOSITORY.casefold()
            or not repository.casefold().endswith("-coordination-disposable")
            or type(allow_disposable_mutation) is not bool
        ):
            raise ValueError("HTTPS rollover requires explicit disposable repository")
        if (
            type(token) is not str
            or not token
            or any(not 33 <= ord(c) <= 126 for c in token)
        ):
            raise ValueError("token must be native nonempty single-line secret")
        login = _login(owner_login, "expected owner login")
        owner, name = repository.split("/", 1)
        if owner != login:
            raise ValueError("disposable repository must belong to pinned owner")
        self.repository = repository
        self._owner, self._name = owner, name
        self._repository_id = _positive(repository_id, "repository id")
        self._repository_node_id = _text(repository_node_id, "repository node id")
        self._owner_login = login
        self._owner_id = _positive(owner_id, "owner id")
        self._owner_node_id = _text(owner_node_id, "owner node id")
        self._root_oid = _sha(expected_root_oid, "registry root")
        self._token = token
        if (
            source_repository is not None
            and type(source_repository) is not type(Path())
        ) or (allow_disposable_mutation and source_repository is None):
            raise ValueError("mutation requires a native local Git source repository")
        if resolutions is not None and type(resolutions) is not dict:
            raise ValueError("source resolution pins must be a native dictionary")
        self._source_repository = source_repository
        self._resolutions = {} if resolutions is None else dict(resolutions)
        self._last_clock: int | None = None
        self._enabled = allow_disposable_mutation
        self._url = f"{_API}/repos/{owner}/{name}"
        self._ref_attempted = False
        self._projection_attempted = False
        self._acknowledged: tuple[ExpiredRolloverPreview, str] | None = None
        self._lock = threading.Lock()

    def _request(
        self, method: str, url: str, *, body: dict[str, Any] | None = None
    ) -> Any:
        raw = (
            None
            if body is None
            else json.dumps(
                body, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
        )
        if raw is not None and len(raw) > 1024 * 1024:
            raise ValueError("disposable request exceeds bound")
        request = urllib.request.Request(
            url,
            method=method,
            data=raw,
            headers={
                "Authorization": f"Bearer {self._token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "User-Agent": "trade-rl-disposable-rollover",
            },
        )
        try:
            # Never follow a redirect or consult an environment proxy.
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({}), _NoRedirect()
            )
            with opener.open(request, timeout=30) as response:
                data = response.read(_MAX_BYTES + 1)
        except (urllib.error.URLError, TimeoutError, OSError):
            raise RuntimeError(
                "disposable HTTPS request failed; inspect after dispatch"
            ) from None
        if not data or len(data) > _MAX_BYTES:
            raise ValueError("disposable response empty or oversized")
        try:
            return json.loads(
                data.decode("utf-8"),
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_nonfinite_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            raise ValueError("disposable response must be strict UTF-8 JSON") from None

    def _request_json(
        self, method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> Any:
        if (
            type(method) is not str
            or method != "GET"
            or not _allowed_read(suffix, query)
        ):
            raise ValueError("disposable GET path/query is outside scope")
        url = self._url + ("/" + urllib.parse.quote(suffix, safe="/") if suffix else "")
        if query is not None:
            url += "?" + urllib.parse.urlencode(query)
        result = self._request("GET", url)
        if suffix in ("branches", "pulls", "issues") or _COMMENTS.fullmatch(suffix):
            if type(result) is not list or len(result) > 100:
                raise ValueError("disposable roster page malformed or oversized")
        else:
            _mapping(result, "disposable read response")
        return result

    def _identity(self) -> None:
        user = _mapping(self._request("GET", f"{_API}/user"), "authenticated owner")
        repo = _mapping(self._request_json("GET", ""), "disposable repository")
        owner = _mapping(repo.get("owner"), "repository owner")
        permissions = _mapping(repo.get("permissions"), "repository permissions")
        for value in (user, owner):
            if (
                _positive(value.get("id"), "owner id") != self._owner_id
                or value.get("node_id") != self._owner_node_id
                or value.get("login") != self._owner_login
                or value.get("type") != "User"
            ):
                raise ValueError("disposable owner identity differs")
        if (
            _positive(repo.get("id"), "repository id") != self._repository_id
            or repo.get("node_id") != self._repository_node_id
            or repo.get("full_name") != self.repository
            or repo.get("private") is not True
            or repo.get("fork") is not False
            or repo.get("archived") is not False
            or repo.get("disabled") is not False
            or repo.get("default_branch") != "main"
            or any(
                permissions.get(key) is not True for key in ("admin", "pull", "push")
            )
        ):
            raise ValueError(
                "disposable private repository identity/permissions differ"
            )

    def require_identity(self, preview: ExpiredRolloverPreview) -> None:
        if (
            type(preview) is not ExpiredRolloverPreview
            or preview.repository != self.repository
            or preview.repository_id != self._repository_id
            or preview.repository_node_id != self._repository_node_id
            or preview.publisher_id != self._owner_id
            or preview.registry_ref != REGISTRY_REF
            or preview.expected_registry_root_oid != self._root_oid
        ):
            raise ValueError("disposable preview differs from pinned transport")
        self._identity()

    def _graphql(self, document: str, variables: dict[str, Any]) -> dict[str, Any]:
        return _graphql_data(
            self._request(
                "POST",
                f"{_API}/graphql",
                body={"query": document, "variables": variables},
            ),
            "disposable rollover GraphQL",
        )

    def observe_refs(self, preview: ExpiredRolloverPreview) -> RolloverRefs:
        self.require_identity(preview)
        old = preview.before_projection.status.lease_branch
        new = preview.after_projection.status.lease_branch
        if not _agent_branch(old) or not _agent_branch(new) or old == new:
            raise ValueError("disposable branch fence differs")
        data = self._graphql(
            _READ_REFS,
            {
                "owner": self._owner,
                "name": self._name,
                "registry": REGISTRY_REF,
                "old": f"refs/heads/{old}",
                "new": f"refs/heads/{new}",
            },
        )
        viewer = _mapping(data.get("viewer"), "GraphQL viewer")
        repo = _mapping(data.get("repository"), "GraphQL repository")
        if (
            viewer.get("login") != self._owner_login
            or viewer.get("id") != self._owner_node_id
            or repo.get("id") != self._repository_node_id
            or repo.get("nameWithOwner") != self.repository
            or repo.get("isPrivate") is not True
        ):
            raise ValueError("disposable GraphQL identity differs")

        def ref(key: str) -> str | None:
            if key not in repo:
                raise ValueError("disposable GraphQL ref missing")
            raw = repo[key]
            if raw is None:
                return None
            target = _mapping(_mapping(raw, "ref").get("target"), "ref target")
            if target.get("__typename") != "Commit":
                raise ValueError("disposable ref must target a commit")
            return _sha(target.get("oid"), "GraphQL ref OID")

        refs = RolloverRefs(
            registry=ref("registry"), main=ref("main"), old=ref("old"), new=ref("new")
        )
        for name, oid in (
            (REGISTRY_REF, refs.registry),
            ("refs/heads/main", refs.main),
            (f"refs/heads/{old}", refs.old),
            (f"refs/heads/{new}", refs.new),
        ):
            if oid is not None and _commit_ref(self, name) != oid:
                raise ValueError("disposable REST/GraphQL ref observations differ")
        return refs

    def inventory(self) -> dict[str, Any]:
        self._identity()
        result = build_inventory(
            _Inventory(self), include_closed_issues=True, include_workflow_refs=True
        )
        self._identity()
        return result

    def require_no_visible_runs(self, branches: tuple[str, ...]) -> None:
        if (
            type(branches) is not tuple
            or any(not _agent_branch(branch) for branch in branches)
            or len(set(branches)) != len(branches)
        ):
            raise ValueError("disposable workflow scope differs")
        self._identity()
        for _ in range(2):
            for branch in branches:
                value = _mapping(
                    self._request_json(
                        "GET",
                        "actions/runs",
                        query={
                            "branch": branch,
                            "per_page": "100",
                            "page": "1",
                        },
                    ),
                    "branch workflow runs",
                )
                if (
                    type(value.get("total_count")) is not int
                    or value["total_count"] != 0
                    or type(value.get("workflow_runs")) is not list
                    or value["workflow_runs"]
                ):
                    raise ValueError(
                        "disposable rollover requires zero currently visible runs on affected epochs"
                    )
        self._identity()

    def _require_dispatch_clock(self, preview: ExpiredRolloverPreview) -> None:
        timing = preview.after_projection.lease_timing
        now = _utc_us(tx._clock())
        if (
            type(timing) is not LeaseTiming
            or not timing.heartbeat_us <= now < timing.expires_us
            or now < preview.observed_at_us
            or (self._last_clock is not None and now < self._last_clock)
        ):
            raise ValueError(
                "disposable lease clock regressed or expired before dispatch"
            )
        self._last_clock = now

    def _require_source(self, preview: ExpiredRolloverPreview) -> None:
        repo = self._source_repository
        if repo is None:
            raise ValueError("disposable source proof repository is required")

        def tree(oid: str) -> str:
            oid = _sha(oid, "source commit")
            row = _mapping(
                self._request_json("GET", f"git/commits/{oid}"), "source commit"
            )
            if row.get("sha") != oid:
                raise ValueError("source commit identity differs")
            return _sha(
                _mapping(row.get("tree"), "source tree").get("sha"), "source tree"
            )

        old = _sha(preview.before_projection.status.head_sha, "old source commit")
        proof = verify_rollover_source(
            repo,
            preview.old_packet,
            expected_task_digest=preview.before_projection.status.task_contract_digest,
            old_tree=tree(old),
            main_tree=tree(preview.new_packet.base_sha),
            candidate_tree=tree(preview.candidate_head_sha),
            resolutions=self._resolutions,
        )
        if proof.base_tree != tree(preview.old_packet.base_sha):
            raise ValueError("disposable base tree differs from pinned remote commit")

    def dispatch_refs(self, preview: ExpiredRolloverPreview, candidate_oid: str) -> str:
        with self._lock:
            if self._enabled is not True or self._ref_attempted:
                raise ValueError(
                    "disposable ref dispatch disabled or already attempted"
                )
            self.require_identity(preview)
            variables = rollover_ref_update_variables(preview, candidate_oid)
            verify_expired_rollover_candidate(
                preview, candidate_oid=candidate_oid, api=self
            )
            if self.observe_refs(preview) != _expected_refs(
                preview, candidate_oid, after=False
            ):
                raise ValueError("disposable ref dispatch before state differs")
            self._require_source(preview)
            self._require_dispatch_clock(preview)
            self._ref_attempted = True
            result = self._graphql(_UPDATE_REF_MUTATION, variables)
            ack = _mapping(result.get("updateRefs"), "ref mutation acknowledgement")
            expected = variables["input"]["clientMutationId"]
            if (
                type(ack.get("clientMutationId")) is not str
                or ack["clientMutationId"] != expected
            ):
                raise ValueError("disposable ref acknowledgement differs")
            self._acknowledged = (preview, candidate_oid)
            return str(expected)

    def dispatch_projection(self, preview: ExpiredRolloverPreview) -> int:
        with self._lock:
            if (
                self._enabled is not True
                or self._projection_attempted
                or self._acknowledged is None
            ):
                raise ValueError(
                    "disposable projection disabled or prior ref ACK absent"
                )
            pinned, candidate = self._acknowledged
            if preview != pinned:
                raise ValueError("disposable projection differs from ref proposal")
            self.require_identity(preview)
            observed = inspect_expired_rollover(
                preview, candidate_oid=candidate, api=self
            )
            if observed[
                "state"
            ] != "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD" or self.observe_refs(
                preview
            ) != _expected_refs(preview, candidate, after=True):
                raise ValueError("disposable projection requires exact partial state")
            cid = _positive(preview.old_comment_id, "projection comment ID")
            self._require_dispatch_clock(preview)
            self._projection_attempted = True
            row = _mapping(
                self._request(
                    "PATCH",
                    f"{self._url}/issues/comments/{cid}",
                    body={
                        "body": preview.new_comment_body,
                    },
                ),
                "projection acknowledgement",
            )
            user = _mapping(row.get("user"), "projection publisher")
            if (
                _positive(row.get("id"), "returned comment ID") != cid
                or _positive(user.get("id"), "returned publisher ID") != self._owner_id
                or row.get("issue_url")
                != f"{self._url}/issues/{preview.before_projection.issue_number}"
                or row.get("body") != preview.new_comment_body
            ):
                raise ValueError("disposable projection acknowledgement differs")
            _text(row.get("updated_at"), "projection updated_at")
            return cid


__all__ = ["GitHubDisposableRolloverHttpApi"]
