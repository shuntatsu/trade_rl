"""Fixed production HTTPS transport for the separate cooperative rollover path.

No public generic mutation API. Read routes are inherited from the owner-bound
production preview reader. Mutation bodies are constructed and checked again
against the exact accepted intent; the disposable transports remain unchanged.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

from tools import github_coordination_rollover_transaction as tx
from tools.agent_repo.coordination.leases import _utc_us, lease_branch_name
from tools.github_coordination_cooperative_bootstrap import (
    OWNER_ID,
    OWNER_LOGIN,
    OWNER_NODE_ID,
    REGISTRY_REF,
    REPOSITORY,
    REPOSITORY_ID,
    REPOSITORY_NODE_ID,
)
from tools.github_coordination_cooperative_rollover import (
    _IMPLEMENTATION_RUN_FIELDS,
    _implementation_review_chain,
    _target,
)
from tools.github_coordination_disposable_e2e import (
    _NoRedirect,
    _reject_duplicate_keys,
    _reject_nonfinite_json_constant,
)
from tools.github_coordination_enrollment_audit import _commit_ref
from tools.github_coordination_expired_rollover import (
    ExpiredRolloverPreview,
    inspect_expired_rollover,
)
from tools.github_coordination_production_rollover_preview import (
    _Inventory,
    _pinned_tree,
    _ProductionRolloverReadApi,
)
from tools.github_coordination_production_workflow_history import (
    _ProductionHistoryReadApi,
)
from tools.github_coordination_ref_cas import (
    _UPDATE_REF_MUTATION,
    _graphql_data,
    _mapping,
    _text,
)
from tools.github_coordination_registry_reader import GitObjectReadApi
from tools.github_coordination_rollover_http import _READ_REFS, _agent_branch
from tools.github_coordination_rollover_source import (
    RolloverSourceProof,
    TreeEntry,
    _git,
    verify_rollover_source,
)
from tools.github_coordination_workflow_history import observe_fenced_workflow_history
from tools.github_lease_reconciliation import _sha
from tools.github_work_inventory import _pull_identity, build_inventory
from tools.github_workflow_attempts import (
    _job_identity,
    validate_attempt_job_states,
    validate_workflow_state,
)
from tools.independent_research_review import ReviewOutcome, resolve_review_outcome

_API = "https://api.github.com"
_REPO_URL = f"{_API}/repos/{REPOSITORY}"
_CI_ID = 307622378
_CI_PATH = ".github/workflows/ci.yml"
_MAX_RESPONSE = 16 * 1024 * 1024
_MAX_REQUESTS = 4500
_READ_REVIEW_THREADS = """
query RolloverImplementationReview($number:Int!) {
 repository(owner:"shuntatsu",name:"trade_rl",followRenames:false) {
  id
  pullRequest(number:$number) {
   number
   reviewThreads(first:100) { nodes { isResolved } pageInfo { hasNextPage } }
  }
 }
}
""".strip()
_RUNTIME_WRITER_PATHS = (
    "tools/github_coordination_cooperative_rollover.py",
    "tools/github_coordination_cooperative_rollover_http.py",
    "tools/github_coordination_rollover_transaction.py",
)


def _require_runtime_sources(repo: Path, main: str, runtime: Path) -> None:
    """Compare the complete tracked tools Python source set to the pinned tree."""
    listing = _git(repo, "ls-tree", "-r", "-z", main, "--", "tools")
    expected: set[str] = set()
    for row in listing.split(b"\0"):
        if not row:
            continue
        header, raw_path = row.split(b"\t", 1)
        mode, kind, oid = header.decode("ascii").split()
        name = raw_path.decode("utf-8", errors="strict")
        if not name.endswith(".py"):
            continue
        path = runtime / name
        if (
            mode not in ("100644", "100755")
            or kind != "blob"
            or not path.is_file()
            or path.resolve() != path
        ):
            raise ValueError("production runtime source is not a regular pinned file")
        raw = path.read_bytes()
        if (
            hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            != oid
        ):
            raise ValueError(
                f"executed rollover source differs from current main: {name}"
            )
        expected.add(name)
    actual = {
        p.relative_to(runtime).as_posix() for p in (runtime / "tools").rglob("*.py")
    }
    if actual != expected or not set(_RUNTIME_WRITER_PATHS) <= expected:
        raise ValueError("production runtime tools Python source roster differs")


def _require_reviewed_runtime_sources(
    repo: Path, main: str, reviewed_merge: str, runtime: Path
) -> None:
    # No review of later tool edits is inferred from integrated CI alone.
    # Conservatively pin the whole tools tree and the exact CI workflow.
    if _git(
        repo, "diff", "--name-only", "-z", reviewed_merge, main, "--", "tools", _CI_PATH
    ):
        raise ValueError("runtime tools or CI differ from the exact reviewed merge")
    _require_runtime_sources(repo, main, runtime)


def _positive(value: object, label: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} requires positive native integer")
    return value


def _page(query: dict[str, str] | None, keys: set[str], limit: int = 101) -> bool:
    return (
        type(query) is dict
        and set(query) == keys | {"per_page", "page"}
        and query.get("per_page") == "100"
        and query.get("page") in {str(i) for i in range(1, limit + 1)}
    )


def _repo_pin(value: Any) -> None:
    row = _mapping(value, "repository pin")
    if (
        _positive(row.get("id"), "repository id") != REPOSITORY_ID
        or row.get("node_id") != REPOSITORY_NODE_ID
        or row.get("full_name") != REPOSITORY
    ):
        raise ValueError("production repository pin differs")


def _ci_identity(
    row: Any,
    *,
    head: str,
    branch: str,
    event: str,
    run_id: int | None = None,
    completed: bool,
) -> tuple[int, int, str, str | None]:
    row = _mapping(row, "CI run")
    rid = _positive(row.get("id"), "CI run ID")
    attempt = _positive(row.get("run_attempt"), "CI attempt")
    if (run_id is not None and rid != run_id) or not 1 <= attempt <= 64:
        raise ValueError("CI run or attempt differs")
    if (
        row.get("workflow_id") != _CI_ID
        or row.get("name") != "CI"
        or row.get("path") != _CI_PATH
        or row.get("event") != event
        or row.get("head_branch") != branch
        or _sha(row.get("head_sha"), "CI head") != head
    ):
        raise ValueError("CI source or workflow identity differs")
    for key in ("repository", "head_repository"):
        _repo_pin(row.get(key))
    status, conclusion = validate_workflow_state(row, name="CI run")
    if completed and (status, conclusion) != ("completed", "success"):
        raise ValueError("reviewed implementation exact CI is not successful")
    return rid, attempt, status, conclusion


class _WriterApi(_ProductionRolloverReadApi):
    """Internal fixed-target reader plus one exact CAS and one exact PATCH."""

    def __init__(
        self,
        token: str,
        *,
        task_id: str,
        epoch: int,
        preview: ExpiredRolloverPreview | None = None,
        candidate_oid: str | None = None,
        source_repository: Path | None = None,
        resolutions: dict[str, TreeEntry | None] | None = None,
        owner_comment_id: int | None = None,
        implementation: dict[str, Any] | None = None,
        authorization_body: str | None = None,
        enabled: bool = False,
        autonomous: bool = False,
    ) -> None:
        if type(enabled) is not bool or type(autonomous) is not bool:
            raise ValueError("production mutation mode must be native")
        if autonomous and (
            not enabled
            or owner_comment_id is not None
            or authorization_body is not None
        ):
            raise ValueError("production policy mode differs")
        if enabled and (
            preview is None
            or candidate_oid is None
            or source_repository is None
            or type(resolutions) is not dict
            or type(implementation) is not dict
            or (
                not autonomous
                and (owner_comment_id is None or type(authorization_body) is not str)
            )
        ):
            raise ValueError("production transport needs exact approved proposal")
        branch = lease_branch_name(task_id, epoch, OWNER_LOGIN)
        super().__init__(token, branch=branch)
        self._new_branch = lease_branch_name(task_id, epoch + 1, OWNER_LOGIN)
        self._preview = preview
        self._candidate = candidate_oid
        self._source_repository = source_repository
        self._resolutions = {} if resolutions is None else dict(resolutions)
        self._owner_comment = (
            None
            if owner_comment_id is None
            else _positive(owner_comment_id, "owner approval comment")
        )
        if implementation is None:
            self._implementation_bytes = None
            self._implementation_prs: frozenset[int] = frozenset()
            self._implementation_runs: frozenset[int] = frozenset()
        else:
            chain, integrated = _implementation_review_chain(implementation)
            self._implementation_bytes = tx._canonical_record(implementation)
            self._implementation_prs = frozenset(row["pr_number"] for row in chain)
            self._implementation_runs = frozenset(
                [integrated]
                + [row[k] for row in chain for k in _IMPLEMENTATION_RUN_FIELDS]
            )
        self._authorization_body = authorization_body
        self._enabled = enabled
        self._count = 0
        self._approval_observed = False
        self._autonomous = autonomous
        self._policy_observed = False
        self._implementation_observed = False
        self._ref_attempted = False
        self._ref_sent = False
        self._ref_ack = False
        self._projection_attempted = False
        self._projection_sent = False
        self._clock_us: int | None = None
        self._observed_new_ci: dict[int, tuple[int, int, str, str | None]] = {}
        self._lock = threading.Lock()
        if preview is not None:
            assert candidate_oid is not None
            _target(preview, candidate_oid)
            if (
                preview.before_projection.status.lease_branch != branch
                or preview.after_projection.status.lease_branch != self._new_branch
            ):
                raise ValueError("production transport task branch differs")

    def _allowed(self, suffix: str, query: dict[str, str] | None) -> bool:
        if super()._allowed(suffix, query):
            return True
        if (
            self._owner_comment is not None
            and suffix == f"issues/comments/{self._owner_comment}"
        ):
            return query is None
        if suffix == "pulls" and query is not None and query.get("state") == "all":
            if _page(query, {"state", "head"}):
                head = query["head"]
                return head.startswith(OWNER_LOGIN + ":") and _agent_branch(
                    head.removeprefix(OWNER_LOGIN + ":")
                )
            return _page(query, {"state", "base"}) and _agent_branch(query["base"])
        if suffix == "actions/runs" and _page(query, {"branch"}, 1):
            assert query is not None
            return query["branch"] == self._new_branch
        if any(suffix == f"pulls/{pr}" for pr in self._implementation_prs):
            return query is None
        if any(suffix == f"pulls/{pr}/reviews" for pr in self._implementation_prs):
            return _page(query, set(), 11)
        match = re.fullmatch(
            r"actions/runs/([1-9][0-9]*)(?:/attempts/([1-9][0-9]*)/jobs)?", suffix
        )
        if match is not None:
            rid, attempt = match.groups()
            if int(rid) in self._implementation_runs:
                return (
                    query is None
                    if attempt is None
                    else int(attempt) <= 64 and _page(query, set(), 2)
                )
        return False

    def _budget(self) -> None:
        self._count += 1
        if self._count > _MAX_REQUESTS:
            raise RuntimeError("production writer observation request bound exceeded")

    def _retry_get_budget(self) -> bool:
        if not super()._retry_get_budget():
            return False
        self._budget()
        return True

    def _read_response(
        self,
        suffix: str,
        *,
        query: dict[str, str] | None = None,
        owner_identity: bool = False,
    ) -> Any:
        self._budget()
        return super()._read_response(
            suffix, query=query, owner_identity=owner_identity
        )

    def _request_json(
        self, method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> Any:
        if type(method) is not str or method != "GET" or type(suffix) is not str:
            raise ValueError("production writer read API is GET-only")
        if any(suffix == f"pulls/{pr}/reviews" for pr in self._implementation_prs):
            rows = self._read_response(suffix, query=query)
            if type(rows) is not list or len(rows) > 100:
                raise ValueError("implementation review page malformed")
            return rows
        if (
            suffix == "actions/runs"
            and query is not None
            and query.get("branch") == self._new_branch
        ):
            return self._get(suffix, query=query)
        return super()._request_json(method, suffix, query=query)

    def _ref_query(self) -> dict[str, str]:
        return {
            "owner": OWNER_LOGIN,
            "name": "trade_rl",
            "registry": REGISTRY_REF,
            "old": "refs/heads/" + self._branch,
            "new": "refs/heads/" + self._new_branch,
        }

    def _exchange(self, method: str, url: str, body: dict[str, Any]) -> dict[str, Any]:
        if type(method) is not str or type(url) is not str or type(body) is not dict:
            raise ValueError("production HTTP scope requires native values")
        raw = tx._canonical_record(body)
        if len(raw) > 1024 * 1024:
            raise ValueError("production request exceeds bound")

        # Compare the actual serialized bytes, not Python equality (False == 0).
        def exact(expected: dict[str, Any]) -> bool:
            return raw == tx._canonical_record(expected)

        if method == "POST" and url == f"{_API}/graphql":
            if exact({"query": _READ_REFS, "variables": self._ref_query()}):
                pass
            elif any(
                exact({"query": _READ_REVIEW_THREADS, "variables": {"number": pr}})
                for pr in self._implementation_prs
            ):
                pass
            elif (
                self._enabled
                and self._ref_attempted
                and not self._ref_sent
                and self._rollover_authorized()
                and self._implementation_observed
                and self._preview is not None
                and self._candidate is not None
                and exact(
                    {
                        "query": _UPDATE_REF_MUTATION,
                        "variables": tx._ref_update_variables(
                            self._preview, self._candidate
                        ),
                    }
                )
            ):
                self._ref_sent = True
            else:
                raise ValueError(
                    "production GraphQL document or mutation scope differs"
                )
        elif (
            method == "PATCH"
            and self._enabled
            and self._projection_attempted
            and not self._projection_sent
            and self._ref_ack
            and self._rollover_authorized()
            and self._preview is not None
            and url == f"{_REPO_URL}/issues/comments/{self._preview.old_comment_id}"
            and exact({"body": self._preview.new_comment_body})
        ):
            self._projection_sent = True
        else:
            raise ValueError("production HTTP write scope differs")
        return self._send_scoped(method, url, raw)

    def _send_scoped(self, method: str, url: str, raw: bytes) -> dict[str, Any]:
        """Send a body already restricted by the calling exact protocol."""
        self._budget()
        request = urllib.request.Request(
            url,
            data=raw,
            method=method,
            headers={
                "Authorization": f"Bearer {self._token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "trade-rl-cooperative-rollover",
            },
        )
        try:
            with urllib.request.build_opener(
                urllib.request.ProxyHandler({}), _NoRedirect()
            ).open(request, timeout=30) as response:
                payload = response.read(_MAX_RESPONSE + 1)
        except (urllib.error.URLError, TimeoutError, OSError):
            raise RuntimeError(
                "production rollover HTTPS exchange failed; reconcile after dispatch"
            ) from None
        if not payload or len(payload) > _MAX_RESPONSE:
            raise ValueError("production response empty or oversized")
        try:
            value = json.loads(
                payload.decode("utf-8"),
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_nonfinite_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            raise ValueError("production response must be strict JSON") from None
        return _mapping(value, "production HTTPS response")

    def _graphql(self, document: str, variables: dict[str, Any]) -> dict[str, Any]:
        return _graphql_data(
            self._exchange(
                "POST", f"{_API}/graphql", {"query": document, "variables": variables}
            ),
            "production rollover GraphQL",
        )

    def require_identity(self, preview: ExpiredRolloverPreview) -> None:
        if self._candidate is None:
            raise ValueError("production registry candidate pin required")
        _target(preview, self._candidate)
        if (
            preview.before_projection.status.lease_branch != self._branch
            or preview.after_projection.status.lease_branch != self._new_branch
            or (self._preview is not None and preview != self._preview)
        ):
            raise ValueError("production transport preview identity differs")
        self.identity()

    def observe_refs(self, preview: ExpiredRolloverPreview) -> tx.RolloverRefs:
        self.require_identity(preview)
        data = self._graphql(_READ_REFS, self._ref_query())
        viewer = _mapping(data.get("viewer"), "GraphQL owner")
        repo = _mapping(data.get("repository"), "GraphQL repository")
        if (
            viewer.get("login") != OWNER_LOGIN
            or viewer.get("id") != OWNER_NODE_ID
            or repo.get("id") != REPOSITORY_NODE_ID
            or repo.get("nameWithOwner") != REPOSITORY
            or type(repo.get("isPrivate")) is not bool
        ):
            raise ValueError("production GraphQL owner/repository differs")

        def read(key: str, ref: str) -> str | None:
            if key not in repo:
                raise ValueError("GraphQL ref field missing")
            raw = repo[key]
            if raw is None:
                return None
            target = _mapping(_mapping(raw, "ref").get("target"), "ref target")
            if target.get("__typename") != "Commit":
                raise ValueError("GraphQL ref must target commit")
            oid = _sha(target.get("oid"), "GraphQL OID")
            rest = _commit_ref(self, ref)
            if rest != oid:
                raise ValueError(
                    f"production {key} REST/GraphQL OIDs differ: {rest} != {oid}"
                )
            return oid

        result = tx.RolloverRefs(
            registry=read("registry", REGISTRY_REF),
            main=read("main", "refs/heads/main"),
            old=read("old", "refs/heads/" + self._branch),
            new=read("new", "refs/heads/" + self._new_branch),
        )
        self.identity()
        return result

    def inventory(self) -> dict[str, Any]:
        self.identity()
        result = build_inventory(
            _Inventory(self),
            include_closed_issues=True,
            include_workflow_refs=True,
            bulk_comments=True,
        )
        self.identity()
        return result

    def source_proof(self, preview: ExpiredRolloverPreview) -> RolloverSourceProof:
        repo = self._source_repository
        if type(repo) is not type(Path()):
            raise ValueError("production local Git source required")
        old = _sha(preview.before_projection.status.head_sha, "old source")
        main = preview.new_packet.base_sha
        head = preview.candidate_head_sha
        # Git object identities are checked locally and against authenticated REST.
        for oid in (preview.old_packet.base_sha, old, main, head):
            raw = _git(repo, "cat-file", "commit", oid)
            if (
                hashlib.sha1(
                    b"commit " + str(len(raw)).encode() + b"\0" + raw
                ).hexdigest()
                != oid
            ):
                raise ValueError("local source commit bytes differ")
        base_tree = _pinned_tree(self, repo, preview.old_packet.base_sha)
        proof = verify_rollover_source(
            repo,
            preview.old_packet,
            expected_task_digest=preview.old_packet.contract_digest(),
            old_tree=_pinned_tree(self, repo, old),
            main_tree=_pinned_tree(self, repo, main),
            candidate_tree=_pinned_tree(self, repo, head, parents=(old, main)),
            resolutions=self._resolutions,
        )
        if proof.base_tree != base_tree:
            raise ValueError("production source base tree differs")
        workflows = _git(
            repo, "diff", "--name-only", "-z", main, head, "--", ".github/workflows"
        )
        changed_workflows = set(
            workflows.decode("utf-8", errors="strict").split("\0")
        ) - {""}
        if changed_workflows - {_CI_PATH}:
            raise ValueError(
                "new epoch has an unsupported additional workflow path change"
            )
        return proof

    def workflow_histories(self, affected: dict[str, str]) -> list[dict[str, Any]]:
        if len(affected) > 32:
            raise ValueError("production epoch census bound exceeded")
        results = []
        budget = self._budget

        class _CountedHistoryReader(_ProductionHistoryReadApi):
            def _retry_get_budget(self) -> bool:
                if not super()._retry_get_budget():
                    return False
                budget()
                return True

            def _read_response(
                self,
                suffix: str,
                *,
                query: dict[str, str] | None = None,
                owner_identity: bool = False,
            ) -> Any:
                budget()
                return super()._read_response(
                    suffix, query=query, owner_identity=owner_identity
                )

        for name, head in sorted(affected.items()):
            reader = _CountedHistoryReader(self._token, branch=name)
            reader.identity()
            results.append(
                observe_fenced_workflow_history(
                    reader,
                    repository=REPOSITORY,
                    repository_id=REPOSITORY_ID,
                    repository_node_id=REPOSITORY_NODE_ID,
                    branch=name,
                    head_sha=head,
                )
            )
            reader.identity()
        return results

    def historical_prs(self, branches: tuple[str, ...]) -> list[dict[str, Any]]:
        return _visible_pr_history(self, branches)

    def require_owner_acceptance(self, comment_id: int, body: str) -> None:
        self._approval_observed = False
        if comment_id != self._owner_comment or body != self._authorization_body:
            raise ValueError("production approval pins differ")
        self.identity()

        def read() -> tuple[Any, ...]:
            issue = _mapping(
                self._request_json("GET", "issues/1057"), "owner authorization Issue"
            )
            if (
                issue.get("number") != 1057
                or issue.get("state") != "open"
                or issue.get("repository_url") != _REPO_URL
            ):
                raise ValueError("owner authorization Issue identity or state differs")
            row = _mapping(
                self._request_json("GET", f"issues/comments/{comment_id}"),
                "owner acceptance",
            )
            user = _mapping(row.get("user"), "owner acceptance author")
            if (
                _positive(row.get("id"), "approval comment id") != comment_id
                or _positive(user.get("id"), "approval owner id") != OWNER_ID
                or user.get("login") != OWNER_LOGIN
                or user.get("node_id") != OWNER_NODE_ID
                or row.get("issue_url") != f"{_REPO_URL}/issues/1057"
                or row.get("body") != body
            ):
                raise ValueError(
                    "owner acceptance is not exact authenticated parent Issue comment"
                )
            return (
                row["id"],
                row["body"],
                _text(row.get("updated_at"), "approval update time"),
                _text(row.get("created_at"), "approval creation time"),
            )

        first = read()
        if read() != first:
            raise ValueError("owner acceptance changed during observation")
        self.identity()
        self._approval_observed = True

    def _rollover_authorized(self) -> bool:
        return self._policy_observed if self._autonomous else self._approval_observed

    def require_rollover_authorization(
        self, comment_id: int | None, body: str | None
    ) -> None:
        if comment_id != self._owner_comment or body != self._authorization_body:
            raise ValueError("rollover authorization pins differ")
        if not self._autonomous:
            assert (
                self._owner_comment is not None and self._authorization_body is not None
            )
            self.require_owner_acceptance(self._owner_comment, self._authorization_body)
            return
        self._policy_observed = False
        self.identity()
        issue = _mapping(
            self._request_json("GET", "issues/1057"), "coordinator policy Issue"
        )
        if (
            issue.get("number") != 1057
            or issue.get("state") != "open"
            or issue.get("repository_url") != _REPO_URL
        ):
            raise ValueError("coordinator policy Issue identity or state differs")
        self.identity()
        self._policy_observed = True

    def _require_policy_dispatch_review(self, preview: ExpiredRolloverPreview) -> None:
        if self._autonomous:
            assert self._implementation_bytes is not None
            self.require_reviewed_implementation(
                preview.new_packet.base_sha, json.loads(self._implementation_bytes)
            )

    def _ci_run(
        self, run_id: int, *, head: str, branch: str, event: str, required: set[str]
    ) -> None:
        endpoint = f"actions/runs/{run_id}"

        def read() -> tuple[int, int, str, str | None]:
            return _ci_identity(
                self._request_json("GET", endpoint),
                head=head,
                branch=branch,
                event=event,
                run_id=run_id,
                completed=True,
            )

        first = read()
        attempt = first[1]
        suffix = f"{endpoint}/attempts/{attempt}/jobs"
        value = _mapping(
            self._request_json("GET", suffix, query={"per_page": "100", "page": "1"}),
            "CI attempt jobs",
        )
        empty = _mapping(
            self._request_json("GET", suffix, query={"per_page": "100", "page": "2"}),
            "CI jobs end",
        )
        rows = value.get("jobs")
        count = value.get("total_count")
        if (
            type(rows) is not list
            or type(count) is not int
            or not 0 < count < 100
            or len(rows) != count
            or type(empty.get("total_count")) is not int
            or empty["total_count"] != count
            or empty.get("jobs") != []
        ):
            raise ValueError("implementation exact CI job roster incomplete")
        jobs = [
            _job_identity(row, run_id=run_id, attempt=attempt, branch=branch, head=head)
            for row in rows
        ]
        validate_attempt_job_states("completed", "success", jobs)
        names = {row["name"]: row for row in jobs}
        if (
            len(names) != len(jobs)
            or len({row["id"] for row in jobs}) != len(jobs)
            or not required <= names.keys()
        ):
            raise ValueError("implementation CI required jobs absent or duplicate")
        if any(
            names[name]["status"] != "completed"
            or names[name]["conclusion"] != "success"
            for name in required
        ):
            raise ValueError("implementation required CI job did not pass")
        if read() != first:
            raise ValueError("implementation CI run changed")

    def _require_anchor_coverage(self, changed: set[str]) -> None:
        if not set(_RUNTIME_WRITER_PATHS) <= changed:
            raise ValueError(
                "implementation review did not cover the production writer"
            )

    def _require_reviewed_merge(
        self, evidence: dict[str, Any], *, previous: str | None
    ) -> str:
        """Verify one exact reviewed normal merge; anchor or direct successor."""
        repo = self._source_repository
        assert repo is not None
        pr_num = evidence["pr_number"]
        pr_head = evidence["pr_head_sha"]
        merge = evidence["merge_sha"]
        self.identity()

        def pull() -> tuple[dict[str, Any], tuple[object, ...]]:
            pr = _mapping(
                self._request_json("GET", f"pulls/{pr_num}"), "implementation PR"
            )
            identity = _pull_identity(pr, REPOSITORY)
            num, head, base, _, head_repo, _ = identity
            if (
                num != pr_num
                or head != pr_head
                or base != "main"
                or head_repo != REPOSITORY.casefold()
                or pr.get("state") != "closed"
                or pr.get("merged") is not True
                or pr.get("merge_commit_sha") != merge
                or pr.get("draft") is not False
            ):
                raise ValueError("implementation PR exact normal merge differs")
            for side in ("base", "head"):
                _repo_pin(_mapping(pr.get(side), "PR side").get("repo"))
            # Both repository identities are pinned above on every read. Only
            # compare validated identity and reviewed source facts, not the
            # nested repo/user payloads (e.g. pushed_at, size, counters) that
            # unrelated GitHub activity can update during this read-only gate.
            # Snapshot the author too: exact-head review resolution consumes it.
            author = _mapping(pr.get("user"), "implementation PR author")
            material = (
                _positive(pr.get("id"), "implementation PR ID"),
                _text(pr.get("node_id"), "implementation PR node ID"),
                _positive(author.get("id"), "implementation PR author ID"),
                *identity,
                pr["merged"],
                pr["state"],
                pr["merge_commit_sha"],
                pr["draft"],
            )
            return pr, material

        first, first_material = pull()
        branch = first["head"]["ref"]
        pr_tree = _pinned_tree(self, repo, pr_head)
        merge_tree = _pinned_tree(self, repo, merge)
        parents = _git(repo, "show", "-s", "--format=%P", merge).decode("ascii").split()
        if len(parents) != 2 or parents[1] != pr_head or merge_tree != pr_tree:
            raise ValueError("implementation PR reviewed tree was not normally merged")
        # A review of the second parent must contain the actual first parent;
        # otherwise a merge could introduce unreviewed conflict resolution.
        _git(repo, "merge-base", "--is-ancestor", parents[0], pr_head)
        if previous is None:
            # A generic green PR alone cannot become the initial writer proof.
            changed = set(
                _git(repo, "diff", "--name-only", "-z", parents[0], merge)
                .decode("utf-8", errors="strict")
                .split("\0")
            ) - {""}
            self._require_anchor_coverage(changed)
        elif parents[0] != previous:
            raise ValueError("reviewed implementation successor is not contiguous")
        reviews = []
        for page in range(1, 12):
            rows = self._request_json(
                "GET",
                f"pulls/{pr_num}/reviews",
                query={"per_page": "100", "page": str(page)},
            )
            if page == 11 and rows:
                raise ValueError("implementation review roster bound exceeded")
            reviews.extend(rows)
            if len(rows) < 100:
                break
        if (
            resolve_review_outcome(first, reviews, expected_head_sha=pr_head)
            is not ReviewOutcome.APPROVED
        ):
            raise ValueError("implementation exact-head review is not approved")
        threads = self._graphql(_READ_REVIEW_THREADS, {"number": pr_num})
        repository = _mapping(threads.get("repository"), "review thread repository")
        pr = _mapping(repository.get("pullRequest"), "review thread PR")
        connection = _mapping(pr.get("reviewThreads"), "review thread connection")
        nodes = connection.get("nodes")
        if (
            repository.get("id") != REPOSITORY_NODE_ID
            or pr.get("number") != pr_num
            or _mapping(connection.get("pageInfo"), "review threads page").get(
                "hasNextPage"
            )
            is not False
            or type(nodes) is not list
            or len(nodes) > 100
            or any(
                _mapping(row, "review thread").get("isResolved") is not True
                for row in nodes
            )
        ):
            raise ValueError("implementation unresolved or incomplete review threads")
        shards = {f"Lean Core tests ({i}/8)" for i in range(8)}
        full = shards | {"Lean Core", "PPO Runtime", "Market Store PostgreSQL"}
        self._ci_run(
            evidence["fast_run_id"],
            head=pr_head,
            branch=branch,
            event="push",
            required={"Fast Push"},
        )
        self._ci_run(
            evidence["full_run_id"],
            head=pr_head,
            branch=branch,
            event="pull_request",
            required=full | {"PR Software Verification"},
        )
        self._ci_run(
            evidence["review_run_id"],
            head=pr_head,
            branch=branch,
            event="pull_request_review",
            required={"Generic Independent Research Review"},
        )
        _, final_material = pull()
        if final_material != first_material:
            raise ValueError("implementation PR changed during gate")
        self.identity()
        return merge

    def require_reviewed_implementation(
        self, main: str, evidence: dict[str, Any]
    ) -> None:
        self._implementation_observed = False
        chain, integrated = _implementation_review_chain(evidence)
        if (
            self._implementation_bytes is None
            or tx._canonical_record(evidence) != self._implementation_bytes
            or self._source_repository is None
            or (self._preview is not None and main != self._preview.new_packet.base_sha)
        ):
            raise ValueError("implementation approval pins differ")
        repo = self._source_repository
        main = _sha(main, "reviewed implementation main")
        # Explicit refresh covers every normal merge between the initial
        # writer introduction and the current main. No skipped/reordered
        # checkpoint or merely green unrelated PR can extend the anchor.
        if len(chain) > 1 and chain[-1]["merge_sha"] != main:
            raise ValueError(
                "reviewed implementation successor chain does not end at main"
            )
        previous = None
        for row in chain:
            previous = self._require_reviewed_merge(row, previous=previous)
        assert previous is not None
        _git(repo, "merge-base", "--is-ancestor", previous, main)
        _pinned_tree(self, repo, main)
        _require_reviewed_runtime_sources(
            repo, main, previous, Path(__file__).resolve().parent.parent
        )
        shards = {f"Lean Core tests ({i}/8)" for i in range(8)}
        full = shards | {"Lean Core", "PPO Runtime", "Market Store PostgreSQL"}
        self._ci_run(
            integrated,
            head=main,
            branch="main",
            event="push",
            required=full | {"Fast Push", "Main Integrated Software Verification"},
        )
        self.identity()
        self._implementation_observed = True

    def require_expected_new_ci(
        self,
        preview: ExpiredRolloverPreview,
        *,
        active_observed: bool = False,
        before_creation: bool = False,
    ) -> None:
        self.require_identity(preview)

        def scan() -> dict[int, tuple[int, int, str, str | None]]:
            value = _mapping(
                self._request_json(
                    "GET",
                    "actions/runs",
                    query={"branch": self._new_branch, "per_page": "100", "page": "1"},
                ),
                "new epoch workflow roster",
            )
            rows = value.get("workflow_runs")
            count = value.get("total_count")
            if (
                type(count) is not int
                or not 0 <= count <= 1
                or type(rows) is not list
                or len(rows) != count
            ):
                raise ValueError("unexpected new epoch workflow count")
            result = {}
            for row in rows:
                ident = _ci_identity(
                    row,
                    head=preview.candidate_head_sha,
                    branch=self._new_branch,
                    event="push",
                    completed=False,
                )
                if ident[1] != 1:
                    raise ValueError("new epoch CI was rerun before projection")
                result[ident[0]] = ident
            return result

        first = scan()
        second = scan()
        if before_creation and (first or second or self._observed_new_ci):
            raise ValueError("prospective epoch has prior workflow history")
        if active_observed and not second:
            raise ValueError("active new epoch workflow is absent from its census")
        # Persist observations across the whole ref/projection transaction,
        # not just a single pair of GETs. A disappearance or replacement is
        # uncertainty, even when each individual scan looks internally stable.
        observed = self._observed_new_ci
        for current in (first, second):
            if not observed.keys() <= current.keys():
                raise ValueError(
                    "observed new epoch workflow disappeared or changed identity"
                )
            for rid, old in observed.items():
                new = current[rid]
                if old[2] == "completed" and new != old:
                    raise ValueError("new epoch completed CI identity changed")
            observed = current
        self._observed_new_ci = observed
        self.identity()

    def require_prospective_clock(self, preview: ExpiredRolloverPreview) -> int:
        now = _utc_us(tx._clock())
        timing = preview.after_projection.lease_timing
        if (
            timing is None
            or not max(timing.heartbeat_us, preview.observed_at_us)
            <= now
            < timing.expires_us
            or (self._clock_us is not None and now < self._clock_us)
        ):
            raise ValueError("production prospective lease clock expired or regressed")
        self._clock_us = now
        return now

    def dispatch_refs(self, preview: ExpiredRolloverPreview, candidate_oid: str) -> str:
        with self._lock:
            if (
                not self._enabled
                or self._ref_attempted
                or self._preview != preview
                or self._candidate != candidate_oid
                or not self._rollover_authorized()
                or not self._implementation_observed
            ):
                raise ValueError(
                    "production ref dispatch not enabled by exact owner transaction"
                )
            self._require_policy_dispatch_review(preview)
            self.require_identity(preview)
            if tx._read_refs(self, preview) != tx._expected_refs(
                preview, candidate_oid, after=False
            ):
                raise ValueError("production dispatch before refs differ")
            self.require_rollover_authorization(
                self._owner_comment, self._authorization_body
            )
            self.require_prospective_clock(preview)
            variables = tx._ref_update_variables(preview, candidate_oid)
            self._ref_attempted = True
            ack = _mapping(
                self._graphql(_UPDATE_REF_MUTATION, variables).get("updateRefs"),
                "production ref acknowledgement",
            )
            expected = variables["input"]["clientMutationId"]
            if (
                type(ack.get("clientMutationId")) is not str
                or ack["clientMutationId"] != expected
            ):
                raise ValueError("production ref acknowledgement differs")
            self._ref_ack = True
            return str(expected)

    def dispatch_projection(self, preview: ExpiredRolloverPreview) -> int:
        with self._lock:
            if (
                not self._enabled
                or self._projection_attempted
                or not self._ref_ack
                or self._preview != preview
                or self._candidate is None
                or not self._rollover_authorized()
            ):
                raise ValueError(
                    "production projection requires exact acknowledged ref transaction"
                )
            self._require_policy_dispatch_review(preview)
            self.require_identity(preview)
            if (
                inspect_expired_rollover(
                    preview, candidate_oid=self._candidate, api=self
                )["state"]
                != "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
            ):
                raise ValueError("production projection before image differs")
            if tx._read_refs(self, preview) != tx._expected_refs(
                preview, self._candidate, after=True
            ):
                raise ValueError("production projection ref fence differs")
            self.require_rollover_authorization(
                self._owner_comment, self._authorization_body
            )
            self.require_prospective_clock(preview)
            cid = preview.old_comment_id
            self._projection_attempted = True
            row = self._exchange(
                "PATCH",
                f"{_REPO_URL}/issues/comments/{cid}",
                {"body": preview.new_comment_body},
            )
            user = _mapping(row.get("user"), "production projection publisher")
            if (
                _positive(row.get("id"), "returned comment id") != cid
                or _positive(user.get("id"), "returned publisher") != OWNER_ID
                or row.get("issue_url")
                != f"{_REPO_URL}/issues/{preview.before_projection.issue_number}"
                or row.get("body") != preview.new_comment_body
            ):
                raise ValueError("production projection acknowledgement differs")
            _text(row.get("updated_at"), "production projection updated_at")
            return cid


def _historical_pr_timestamp(value: object, name: str) -> str:
    """Validate canonical GitHub REST UTC seconds without changing evidence bytes."""
    if (
        type(value) is not str
        or re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", value
        )
        is None
    ):
        raise ValueError(f"{name} must be exact UTC seconds")
    try:
        datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError:
        raise ValueError(f"{name} must be exact UTC seconds") from None
    return value


def _visible_pr_history(
    api: GitObjectReadApi, branches: tuple[str, ...]
) -> list[dict[str, Any]]:
    """Two bounded state=all head/base-filtered scans; do not discard old PRs."""

    def scan() -> list[dict[str, Any]]:
        seen: dict[int, dict[str, Any]] = {}
        for branch in branches:
            if not _agent_branch(branch):
                raise ValueError("PR history branch is not a fenced agent ref")
            for key, value in (("head", OWNER_LOGIN + ":" + branch), ("base", branch)):
                scope_seen: set[int] = set()
                for page in range(1, 102):
                    rows = api._request_json(
                        "GET",
                        "pulls",
                        query={
                            "state": "all",
                            key: value,
                            "per_page": "100",
                            "page": str(page),
                        },
                    )
                    if (
                        type(rows) is not list
                        or len(rows) > 100
                        or (page == 101 and rows)
                    ):
                        raise ValueError(
                            "visible historical PR page incomplete or over bound"
                        )
                    for raw in rows:
                        row = _mapping(raw, "historical PR")
                        number, head, base, base_sha, head_repository, head_branch = (
                            _pull_identity(row, REPOSITORY)
                        )
                        if number in scope_seen:
                            raise ValueError("duplicate historical PR in one query")
                        scope_seen.add(number)
                        if key == "head" and (
                            head_repository != REPOSITORY.casefold()
                            or head_branch != branch
                        ):
                            raise ValueError(
                                "historical PR head filter identity differs"
                            )
                        if key == "base" and base != branch:
                            raise ValueError(
                                "historical PR base filter identity differs"
                            )
                        if head_repository is None:
                            raise ValueError("historical PR head repository unknown")
                        for side in ("base", "head"):
                            repo = _mapping(
                                _mapping(row.get(side), "historical PR side").get(
                                    "repo"
                                ),
                                "historical PR repository",
                            )
                            if (
                                side == "base"
                                or head_repository == REPOSITORY.casefold()
                            ):
                                if (
                                    _positive(repo.get("id"), "historical PR repo id")
                                    != REPOSITORY_ID
                                    or repo.get("node_id") != REPOSITORY_NODE_ID
                                ):
                                    raise ValueError(
                                        "historical PR local repository identity differs"
                                    )
                        if row.get("state") != "closed":
                            raise ValueError(
                                "open affected historical PR requires HOLD"
                            )
                        closed = _historical_pr_timestamp(
                            row.get("closed_at"), "PR closed_at"
                        )
                        if "merged_at" not in row:
                            raise ValueError("historical PR merged_at missing")
                        merged = row["merged_at"]
                        if merged is not None:
                            merged = _historical_pr_timestamp(merged, "PR merged_at")
                        entry = {
                            "number": number,
                            "id": _positive(row.get("id"), "historical PR id"),
                            "node_id": _text(row.get("node_id"), "historical PR node"),
                            "head_repository": head_repository,
                            "head_branch": head_branch,
                            "head_sha": head,
                            "base_branch": base,
                            "base_sha": base_sha,
                            "closed_at": closed,
                            "merged_at": merged,
                            "updated_at": _historical_pr_timestamp(
                                row.get("updated_at"), "PR updated_at"
                            ),
                        }
                        if number in seen and seen[number] != entry:
                            raise ValueError("historical PR observation drift")
                        seen[number] = entry
                    if len(rows) < 100:
                        break
        if len({r["id"] for r in seen.values()}) != len(seen) or len(
            {r["node_id"] for r in seen.values()}
        ) != len(seen):
            raise ValueError("historical PR identity duplicated")
        return [seen[n] for n in sorted(seen)]

    first = scan()
    if scan() != first:
        raise ValueError("visible historical PR roster changed")
    return first
