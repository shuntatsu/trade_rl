"""Read-only GitHub Issue / PR / branch inventory, never cleanup authority."""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any, TypeGuard

from tools.agent_repo.coordination.github_state import parse_status_comment
from tools.branch_hygiene import BranchInfo, GitHubApi
from tools.github_workflow_ref_guard import (
    _valid_branch_name,
    _validated_branch_names,
    stable_workflow_branch_refs,
    valid_repository_full_name,
)

_SHA = re.compile(r"^[0-9a-f]{40}$")
_TASK_MARKER = "<!-- agent-coordination:"
_MAX_TASK_ISSUE_COMMENTS = 1000
_MAX_ALL_ISSUE_PAGES = 100
_MAX_BULK_COMMENT_PAGES = 400


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ValueError(f"{name} must be a native object with native string keys")
    return value


def _sha(value: Any, name: str) -> str:
    if type(value) is not str or not _SHA.fullmatch(value) or value == "0" * 40:
        raise ValueError(f"{name} must be an exact commit SHA")
    return value


def _number(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _scalar_text(value: Any) -> TypeGuard[str]:
    return type(value) is str and not any(
        0xD800 <= ord(character) <= 0xDFFF for character in value
    )


def _is_pull_request_issue(issue: dict[str, Any]) -> bool:
    """Exclude PR projections only when the REST marker is a native object."""
    if "pull_request" not in issue:
        return False
    _mapping(issue["pull_request"], "Issue pull_request marker")
    return True


def _require_issue_repository_identity(
    row: dict[str, Any], repository: str, label: str
) -> None:
    repository_url = row.get("repository_url")
    if (
        type(repository_url) is not str
        or not repository_url.isascii()
        or repository_url.casefold()
        != f"https://api.github.com/repos/{repository}".casefold()
    ):
        raise ValueError(f"{label} repository identity differs")


def _issue_identity(
    value: Any, repository: str, *, include_closed_issues: bool = False
) -> tuple[int, int, str, str, int, str]:
    """Fix Issue identity, current state and comment count for later readback."""

    issue = _mapping(value, "open Issue")
    number = _number(issue.get("number"), "Issue number")
    issue_id = _number(issue.get("id"), "Issue id")
    node_id = issue.get("node_id")
    _require_issue_repository_identity(issue, repository, "open Issue")
    state = issue.get("state")
    count = issue.get("comments")
    updated_at = issue.get("updated_at")
    if (
        not _scalar_text(node_id)
        or not node_id.strip()
        or type(state) is not str
        or state not in (("open", "closed") if include_closed_issues else ("open",))
    ):
        raise ValueError("open Issue identity or state is invalid")
    if type(count) is not int or count < 0 or count > _MAX_TASK_ISSUE_COMMENTS:
        raise ValueError("open Issue comments count is invalid or unbounded")
    if not _scalar_text(updated_at) or not updated_at.strip():
        raise ValueError("open Issue updated_at is missing")
    return (number, issue_id, node_id, state, count, updated_at)


def _require_comment_issue_identity(
    comment: dict[str, Any], repository: str, issue_number: int
) -> None:
    issue_url = comment.get("issue_url")
    expected_issue_url = (
        f"https://api.github.com/repos/{repository}/issues/{issue_number}"
    )
    if (
        type(issue_url) is not str
        or not issue_url.isascii()
        or issue_url.casefold() != expected_issue_url.casefold()
    ):
        raise ValueError(f"Issue #{issue_number} comment Issue identity differs")


def _comment_snapshot(
    api: GitHubWorkApi, issue_number: int, expected_count: int
) -> tuple[tuple[int, int, str, str], ...]:
    """Require exact comment cardinality and unchanged identity, author and body."""

    return _comment_rows_snapshot(
        api, issue_number, expected_count, api.issue_comments(issue_number)
    )


def _comment_rows_snapshot(
    api: GitHubWorkApi, issue_number: int, expected_count: int, comments: list[Any]
) -> tuple[tuple[int, int, str, str], ...]:
    if type(comments) is not list or len(comments) != expected_count:
        raise RuntimeError(f"Issue #{issue_number} comments count differs from Issue")
    identities: list[tuple[int, int, str, str]] = []
    seen: set[int] = set()
    for raw in comments:
        comment = _mapping(raw, "Issue comment")
        _require_comment_issue_identity(comment, api.repository, issue_number)
        comment_id = _number(comment.get("id"), "Issue comment id")
        if comment_id in seen:
            raise RuntimeError(f"Issue #{issue_number} contains duplicate comment IDs")
        seen.add(comment_id)
        identities.append(_comment_identity(comment, comment_id))
    return tuple(identities)


def _comment_identity(
    comment: dict[str, Any], comment_id: int
) -> tuple[int, int, str, str]:
    publisher = _mapping(comment.get("user"), "Issue comment publisher")
    publisher_id = _number(publisher.get("id"), "Issue comment publisher id")
    body = comment.get("body")
    updated_at = comment.get("updated_at")
    if not _scalar_text(body) or not _scalar_text(updated_at) or not updated_at.strip():
        raise ValueError("Issue comment body or updated_at is malformed")
    return comment_id, publisher_id, body, updated_at


def classify_ancestry(compare: dict[str, Any]) -> str:
    """Interpret the GitHub compare endpoint for PR_HEAD...CURRENT_MAIN."""
    if type(compare) is not dict or any(type(key) is not str for key in compare):
        raise ValueError("compare must be a native object with native string keys")
    ahead = compare.get("ahead_by")
    behind = compare.get("behind_by")
    if type(ahead) is not int or type(behind) is not int or ahead < 0 or behind < 0:
        raise ValueError("compare ahead/behind counts must be nonnegative integers")
    if ahead == 0 and behind == 0:
        comparison_status = "identical"
        relationship = "identical"
    elif ahead > 0 and behind == 0:
        comparison_status = "ahead"
        relationship = "head_in_main"
    elif ahead == 0 and behind > 0:
        comparison_status = "behind"
        relationship = "main_in_head"
    else:
        comparison_status = "diverged"
        relationship = "diverged"
    status = compare.get("status")
    if type(status) is not str or status != comparison_status:
        raise ValueError("GitHub compare status conflicts with ahead/behind counts")
    return relationship


def _pull_identity(
    value: Any, repository: str
) -> tuple[int, str, str, str, str | None, str]:
    """Observed reference identity, including nonlocal heads before projection."""
    if not valid_repository_full_name(repository):
        raise ValueError(
            "repository must be a native ASCII owner/name without dot segments"
        )
    pr = _mapping(value, "open PR")
    number = _number(pr.get("number"), "PR number")
    head = _mapping(pr.get("head"), "PR head")
    base = _mapping(pr.get("base"), "PR base")
    base_repo = _mapping(base.get("repo"), "PR base repository")
    base_full_name = base_repo.get("full_name")
    if (
        not valid_repository_full_name(base_full_name)
        or base_full_name.casefold() != repository.casefold()
    ):
        raise ValueError("PR base points at a different repository")
    base_name = base.get("ref")
    if type(base_name) is not str or not _valid_branch_name(base_name):
        raise ValueError("PR base branch missing or malformed native ref")
    base_sha = _sha(base.get("sha"), "PR base SHA")
    head_sha = _sha(head.get("sha"), "PR head SHA")
    head_repository: str | None = None
    if "repo" not in head:
        raise ValueError("PR head repository is missing")
    head_repo = head["repo"]
    if head_repo is not None:
        head_repo = _mapping(head_repo, "PR head repository")
        head_full_name = head_repo.get("full_name")
        if not valid_repository_full_name(head_full_name):
            raise ValueError("PR head repository requires a native nonblank name")
        head_repository = head_full_name.casefold()
    head_ref = head.get("ref")
    if type(head_ref) is not str or not _valid_branch_name(head_ref):
        raise ValueError("PR head branch missing or malformed native ref")
    return number, head_sha, base_name, base_sha, head_repository, head_ref


def _open_pull_identity(
    value: Any, repository: str
) -> tuple[int, str, str, str, str | None, str]:
    """Validate state on every open-roster observation, not closed merge evidence."""
    pr = _mapping(value, "open PR")
    state = pr.get("state")
    if type(state) is not str or state != "open":
        raise ValueError("open PR state must be native open")
    return _pull_identity(pr, repository)


class GitHubWorkApi:
    """Read-only public adapter; the underlying shared client is not a security boundary."""

    def __init__(self, *, repository: str, token: str) -> None:
        if not valid_repository_full_name(repository):
            raise ValueError(
                "repository must be a native ASCII owner/name without dot segments"
            )
        self._reader = GitHubApi(
            repository=repository, token=token, api_url="https://api.github.com"
        )
        self.repository = repository

    def repository_default_branch(self) -> str:
        return self._reader.repository_default_branch()

    def branches(self) -> tuple[BranchInfo, ...]:
        return self._reader.branches()

    def open_pulls(self) -> list[Any]:
        return self._reader._list_pages("pulls", state="open")

    def open_issues(self) -> list[Any]:
        return self._reader._list_pages("issues", state="open")

    def all_issues(self) -> list[Any]:
        """Bounded state=all listing (including PR rows), not a trusted Task roster."""
        items: list[Any] = []
        for page in range(1, _MAX_ALL_ISSUE_PAGES + 2):
            response = self._reader._request_json(
                "GET",
                "issues",
                query={
                    "state": "all",
                    "sort": "created",
                    "direction": "asc",
                    "per_page": "100",
                    "page": str(page),
                },
            )
            if type(response) is not list or len(response) > 100:
                raise RuntimeError("all Issue page has invalid size or shape")
            if page > _MAX_ALL_ISSUE_PAGES:
                if response:
                    raise RuntimeError("all Issue enumeration exceeds limit")
                return items
            items.extend(response)
            if len(response) < 100:
                return items
        raise RuntimeError("all Issue enumeration is incomplete")

    def issue_comments(self, issue_number: int) -> list[Any]:
        _number(issue_number, "Issue number")
        items: list[Any] = []
        # A full 1000-comment list needs one terminal empty page to prove that
        # the caller was not silently given a truncated pagination result.
        for page in range(1, _MAX_TASK_ISSUE_COMMENTS // 100 + 2):
            response = self._reader._request_json(
                "GET",
                f"issues/{issue_number}/comments",
                query={"per_page": "100", "page": str(page)},
            )
            if type(response) is not list or len(response) > 100:
                raise RuntimeError("Issue comment page has invalid size or shape")
            if page > _MAX_TASK_ISSUE_COMMENTS // 100:
                if response:
                    raise RuntimeError("Issue comment enumeration exceeds limit")
                return items
            for raw in response:
                _require_comment_issue_identity(
                    _mapping(raw, "Issue comment"), self.repository, issue_number
                )
            items.extend(response)
            if len(response) < 100:
                return items
        raise RuntimeError("Issue comment enumeration is incomplete")

    def repository_comment_page(self, page: int) -> list[Any]:
        if type(page) is not int or not 1 <= page <= _MAX_BULK_COMMENT_PAGES:
            raise ValueError("repository comment page outside bounded scope")
        response = self._reader._request_json(
            "GET",
            "issues/comments",
            query={
                "sort": "created",
                "direction": "asc",
                "per_page": "100",
                "page": str(page),
            },
        )
        if type(response) is not list or len(response) > 100:
            raise RuntimeError("repository comment page malformed")
        return response

    def unfinished_workflow_branch_names(self) -> frozenset[str]:
        return self._reader.active_workflow_branch_names()

    def compare_head_to_main(self, head_sha: str, main_sha: str) -> str:
        head = _sha(head_sha, "head_sha")
        main = _sha(main_sha, "main_sha")
        payload = _mapping(
            self._reader._request_json("GET", f"compare/{head}...{main}"), "compare"
        )
        url = payload.get("url")
        expected_url = (
            f"https://api.github.com/repos/{self.repository}/compare/{head}...{main}"
        )
        if (
            type(url) is not str
            or not url.isascii()
            or url.casefold() != expected_url.casefold()
        ):
            raise ValueError("compare URL differs from requested repository and SHAs")
        relation = classify_ancestry(payload)
        base = _sha(
            _mapping(payload.get("base_commit"), "compare base commit").get("sha"),
            "compare base SHA",
        )
        merge_base = _sha(
            _mapping(payload.get("merge_base_commit"), "compare merge base").get("sha"),
            "compare merge base SHA",
        )
        if base != head:
            raise ValueError("compare base differs from requested PR HEAD")
        # These are consistency checks on the supplied REST evidence, not
        # independent Git ancestry proof or permission to retire a ref.
        if head == main:
            consistent = relation == "identical" and merge_base == head
        elif relation == "head_in_main":
            consistent = merge_base == head
        elif relation == "main_in_head":
            consistent = merge_base == main
        elif relation == "diverged":
            consistent = merge_base not in (head, main)
        else:
            consistent = False
        if not consistent:
            raise ValueError(
                "compare merge base conflicts with requested SHAs or status"
            )
        return relation


def _native_rows(value: Any, name: str) -> list[Any]:
    if type(value) is not list:
        raise ValueError(f"{name} must be a native list")
    return value


def _branch_snapshot(value: Any) -> tuple[BranchInfo, ...]:
    if type(value) is not tuple:
        raise ValueError("branch roster must be a native tuple")
    for branch in value:
        if (
            type(branch) is not BranchInfo
            or type(branch.name) is not str
            or not branch.name
            or type(branch.protected) is not bool
        ):
            raise ValueError("branch identity/protection must be native")
        _sha(branch.sha, "branch SHA")
    _validated_branch_names(
        frozenset(branch.name for branch in value),
        invalid_message="branch roster is malformed",
    )
    return value


def _bulk_comment_plan(
    roster: list[Any],
    issues: dict[int, tuple[int, int, str, str, int, str]],
) -> tuple[set[int], int] | None:
    """Use the complete combined roster only to select a cheaper bounded route.

    The old per-Issue route is unchanged when the estimate is unavailable or
    bulk pagination is not cheaper. Actual Issue counts are checked separately.
    """
    individual_pages = sum(row[4] // 100 + 1 for row in issues.values())
    if individual_pages < 32:
        return None
    prs: set[int] = set()
    total = sum(row[4] for row in issues.values())
    for row in roster:
        if "pull_request" not in row:
            continue
        number, count = row.get("number"), row.get("comments")
        if (
            type(number) is not int
            or number < 1
            or number in prs
            or number in issues
            or type(count) is not int
            or count < 0
        ):
            return None
        prs.add(number)
        total += count
    bound = min(individual_pages - 1, _MAX_BULK_COMMENT_PAGES)
    if total // 100 + 1 > bound:
        return None
    return prs, bound


def _bulk_comment_snapshots(
    api: GitHubWorkApi,
    issues: dict[int, tuple[int, int, str, str, int, str]],
    prs: set[int],
    max_pages: int,
) -> dict[int, tuple[tuple[int, int, str, str], ...]]:
    """Exhaust a bounded repository listing, retain exactly the Issue rows.

    PR issue comments are not Task projections. Their bodies are discarded;
    every returned identity must belong to the known combined roster. No
    partial page, duplicate comment or missing Issue count is accepted.
    """
    grouped: dict[int, list[tuple[int, int, str, str]]] = {
        number: [] for number in issues
    }
    seen: set[int] = set()
    prefix = f"https://api.github.com/repos/{api.repository}/issues/".casefold()
    for page in range(1, max_pages + 1):
        rows = api.repository_comment_page(page)
        if type(rows) is not list or len(rows) > 100:
            raise RuntimeError("repository comment page malformed")
        for raw in rows:
            row = _mapping(raw, "repository comment")
            url = row.get("issue_url")
            if (
                type(url) is not str
                or not url.isascii()
                or not url.casefold().startswith(prefix)
            ):
                raise ValueError("repository comment Issue identity differs")
            number_raw = url[len(prefix) :]
            if not re.fullmatch(r"[1-9][0-9]{0,8}", number_raw):
                raise ValueError("repository comment Issue number differs")
            number = int(number_raw)
            _require_comment_issue_identity(row, api.repository, number)
            if number not in issues and number not in prs:
                raise ValueError("repository comment belongs to unknown Issue/PR")
            cid = _number(row.get("id"), "repository comment id")
            if cid in seen:
                raise RuntimeError("duplicate repository comment ID")
            seen.add(cid)
            if number in grouped:
                grouped[number].append(_comment_identity(row, cid))
                if len(grouped[number]) > issues[number][4]:
                    raise RuntimeError(
                        f"Issue #{number} comments count differs from Issue"
                    )
        if len(rows) < 100:
            for number, comments in grouped.items():
                if len(comments) != issues[number][4]:
                    raise RuntimeError(
                        f"Issue #{number} comments count differs from Issue"
                    )
            return {number: tuple(comments) for number, comments in grouped.items()}
    raise RuntimeError("repository comment enumeration is incomplete")


def build_inventory(
    api: GitHubWorkApi,
    *,
    compare_prs: bool = False,
    include_workflow_refs: bool = False,
    include_closed_issues: bool = False,
    bulk_comments: bool = False,
) -> dict[str, Any]:
    """Make a deterministic, non-authoritative snapshot. Never return delete eligibility."""
    if any(
        type(option) is not bool
        for option in (
            compare_prs,
            include_workflow_refs,
            include_closed_issues,
            bulk_comments,
        )
    ):
        raise ValueError("inventory scope options must be native booleans")
    if bulk_comments and not include_closed_issues:
        raise ValueError("bulk comments require all visible Issues and PRs")
    repository = api.repository
    if not valid_repository_full_name(repository):
        raise ValueError(
            "repository must be a native ASCII owner/name without dot segments"
        )
    default = api.repository_default_branch()
    if type(default) is not str or not default:
        raise ValueError("default branch must be a native nonempty string")
    branches = _branch_snapshot(api.branches())
    main_candidates = [branch for branch in branches if branch.name == default]
    if len(main_candidates) != 1:
        raise RuntimeError("default branch is absent or ambiguous")
    main_sha = _sha(main_candidates[0].sha, "main SHA")

    branch_tips = {branch.name: _sha(branch.sha, "branch SHA") for branch in branches}
    if len(branch_tips) != len(branches):
        raise RuntimeError("branch list contains duplicate names")

    open_names = {default, "provenance/branch-retention"}
    pulls: list[dict[str, Any]] = []
    pull_identities: list[tuple[int, str, str, str, str | None, str]] = []
    seen_pr_numbers: set[int] = set()
    for item in _native_rows(api.open_pulls(), "open PR roster"):
        identity = _open_pull_identity(item, repository)
        number, head_sha, base_name, base_sha, head_repository, head_ref = identity
        head_name = head_ref if head_repository == repository.casefold() else None
        if number in seen_pr_numbers:
            raise RuntimeError(f"duplicate open PR number: {number}")
        seen_pr_numbers.add(number)
        pull_identities.append(identity)
        if base_name not in branch_tips:
            raise RuntimeError(f"PR base ref is absent: #{number}")
        open_names.add(base_name)
        if head_name is not None:
            if branch_tips.get(head_name) != head_sha:
                raise RuntimeError(f"local PR head tip is absent or changed: #{number}")
            open_names.add(head_name)
        # A forked or unavailable head is not comparable as a local branch tip.
        # Unknown ancestry remains explicit; this inventory never permits cleanup.
        relation_to_main = "not_checked"
        if compare_prs:
            relation_to_main = (
                api.compare_head_to_main(head_sha, main_sha)
                if head_name is not None
                else "nonlocal_head_uncompared"
            )
        pulls.append(
            {
                "number": number,
                "head_sha": head_sha,
                "head_ref": head_name,
                "base": base_name,
                "base_sha": base_sha,
                "relation_to_main": relation_to_main,
            }
        )

    task_branches: set[str] = set()
    task_ids: set[str] = set()
    open_issues = 0
    closed_issues = 0
    task_projections: list[dict[str, Any]] = []

    def issue_roster() -> tuple[list[Any], set[int]]:
        rows = _native_rows(
            api.all_issues() if include_closed_issues else api.open_issues(),
            "all visible Issue roster"
            if include_closed_issues
            else "open Issue roster",
        )
        # Issue and PR rows share a number namespace, including closed PRs.
        # Check before filtering markers or fetching any Issue comments.
        issue_numbers: set[int] = set()
        marker_numbers: set[int] = set()
        for raw in rows:
            row = _mapping(raw, "Issue")
            marker = _is_pull_request_issue(row)
            number = _number(row.get("number"), "Issue number")
            if marker:
                _require_issue_repository_identity(row, repository, "PR marker")
                # A marker need not claim a URL; a supplied identity must agree.
                if "url" in row["pull_request"]:
                    url = row["pull_request"]["url"]
                    expected = (
                        f"https://api.github.com/repos/{repository}/pulls/{number}"
                    )
                    if (
                        type(url) is not str
                        or not url.isascii()
                        or url.casefold() != expected.casefold()
                    ):
                        raise ValueError("PR marker URL identity differs")
            if (marker and number in issue_numbers) or (
                not marker and number in marker_numbers
            ):
                raise RuntimeError("Issue/PR number collision in Issue roster")
            if marker and number in marker_numbers:
                raise RuntimeError("duplicate PR marker number in Issue roster")
            (marker_numbers if marker else issue_numbers).add(number)
        return rows, marker_numbers

    issue_identities: dict[int, tuple[int, int, str, str, int, str]] = {}
    issue_comments: dict[int, tuple[tuple[int, int, str, str], ...]] = {}
    seen_issue_ids: set[int] = set()
    seen_issue_node_ids: set[str] = set()
    seen_comment_ids: set[int] = set()
    roster, expected_marker_numbers = issue_roster()
    for item in roster:
        issue = _mapping(item, "open Issue")
        if _is_pull_request_issue(issue):
            continue
        issue_identity = _issue_identity(
            issue, repository, include_closed_issues=include_closed_issues
        )
        issue_number = issue_identity[0]
        if issue_number in seen_pr_numbers:
            raise RuntimeError(f"Issue number conflicts with open PR: #{issue_number}")
        if issue_number in issue_identities:
            raise RuntimeError(f"duplicate open Issue number: {issue_number}")
        if (
            issue_identity[1] in seen_issue_ids
            or issue_identity[2] in seen_issue_node_ids
        ):
            raise RuntimeError("open Issue identity is duplicated across numbers")
        seen_issue_ids.add(issue_identity[1])
        seen_issue_node_ids.add(issue_identity[2])
        issue_identities[issue_number] = issue_identity
        if issue_identity[3] == "open":
            open_issues += 1
        else:
            closed_issues += 1
    bulk = _bulk_comment_plan(roster, issue_identities) if bulk_comments else None

    def read_comments() -> dict[int, tuple[tuple[int, int, str, str], ...]]:
        if bulk is not None:
            return _bulk_comment_snapshots(api, issue_identities, *bulk)
        return {
            number: _comment_snapshot(api, number, identity[4])
            for number, identity in issue_identities.items()
        }

    first_comments = read_comments()
    for issue_number, issue_identity in issue_identities.items():
        comments = first_comments[issue_number]
        for comment_id, _author, _body, _timestamp in comments:
            if comment_id in seen_comment_ids:
                raise RuntimeError("duplicate Issue comment ID across open Issues")
            seen_comment_ids.add(comment_id)
        issue_comments[issue_number] = comments
        for comment_id, publisher_id, body, _updated_at in comments:
            if _TASK_MARKER not in body:
                continue
            try:
                record = parse_status_comment(body)
            except ValueError as exc:
                raise RuntimeError(
                    f"Issue #{issue_number} contains an invalid Coordinator projection"
                ) from exc
            if record.task_id in task_ids:
                raise RuntimeError(f"duplicate Coordinator Task ID: {record.task_id}")
            task_ids.add(record.task_id)
            if include_closed_issues:
                task_projections.append(
                    {
                        "issue_number": issue_number,
                        "issue_node_id": issue_identity[2],
                        "issue_state": issue_identity[3],
                        "comment_id": comment_id,
                        "publisher_user_id": publisher_id,
                        "status": record.canonical_payload(),
                    }
                )
            if record.lease_branch is not None:
                task_branches.add(record.lease_branch)

    # The second/third Issue reads and full comment reread catch ordinary
    # changes before publication, but are not an atomic GitHub snapshot.
    def check_pull_roster() -> None:
        observed = [
            _open_pull_identity(item, repository)
            for item in _native_rows(api.open_pulls(), "open PR roster")
        ]
        if sorted(pull_identities, key=lambda row: row[0]) != sorted(
            observed, key=lambda row: row[0]
        ):
            raise RuntimeError("open PR refs changed during inventory")

    check_pull_roster()
    expected_issues = sorted(issue_identities.values())

    def check_issue_roster() -> None:
        roster, marker_numbers = issue_roster()
        rows = [
            _issue_identity(
                issue, repository, include_closed_issues=include_closed_issues
            )
            for issue in (_mapping(item, "Issue") for item in roster)
            if not _is_pull_request_issue(issue)
        ]
        if len(rows) != len(set(row[0] for row in rows)):
            raise RuntimeError("duplicate open Issue number during readback")
        if sorted(rows) != expected_issues:
            raise RuntimeError("open Issue roster or metadata changed during inventory")
        if marker_numbers != expected_marker_numbers:
            raise RuntimeError("PR marker roster changed during inventory")

    check_issue_roster()
    second_comments = read_comments()
    for issue_number, first in sorted(issue_comments.items()):
        if first != second_comments[issue_number]:
            raise RuntimeError(
                f"Issue #{issue_number} comments changed during inventory"
            )
    check_issue_roster()
    if tuple(sorted(_branch_snapshot(api.branches()), key=lambda b: b.name)) != tuple(
        sorted(branches, key=lambda b: b.name)
    ):
        raise RuntimeError("branch tips or protection changed during inventory")

    workflow_refs: tuple[str, ...] = ()
    if include_workflow_refs:
        workflow_refs = stable_workflow_branch_refs(
            api, known_branch_names=frozenset(branch_tips)
        )
        if tuple(
            sorted(_branch_snapshot(api.branches()), key=lambda b: b.name)
        ) != tuple(sorted(branches, key=lambda b: b.name)):
            raise RuntimeError("branch tips or protection changed during workflow scan")

    # Existing refs can acquire or lose PRs during Issue/workflow reads even
    # if every branch tip stays unchanged. Recheck the complete PR roster.
    check_pull_roster()

    final_default = api.repository_default_branch()
    if type(final_default) is not str or final_default != default:
        raise RuntimeError("repository default branch changed during inventory")
    final_repository = api.repository
    if type(final_repository) is not str or final_repository != repository:
        raise RuntimeError("repository identity changed during inventory")

    observed_names = set(open_names) | task_branches | set(workflow_refs)
    branch_rows = []
    for branch in sorted(branches, key=lambda b: b.name):
        if branch.name == default:
            reason = "default"
        elif branch.name == "provenance/branch-retention":
            reason = "retention"
        elif branch.protected:
            reason = "github_protected"
        elif branch.name in open_names:
            reason = "open_pr_ref"
        elif branch.name in task_branches:
            reason = "unverified_task_comment"
        elif branch.name in workflow_refs:
            reason = "unfinished_workflow_ref"
        else:
            reason = "unclassified"
        branch_rows.append(
            {
                "name": branch.name,
                "sha": _sha(branch.sha, "branch SHA"),
                "reason": reason,
            }
        )

    report: dict[str, Any] = {
        "schema": "github_work_inventory_v1",
        "repository": repository,
        "main_sha": main_sha,
        "open_issue_count": open_issues,
        "open_pr_count": len(pulls),
        "task_projection_count": len(task_ids),
        "task_projection_trusted": False,
        "task_scope": "open_issue_comments_only",
        "pr_base_sha_semantics": "historical_ref_not_current_branch_tip",
        "task_registry_complete": False,
        "workflow_activity_checked": False,
        "cleanup_authorized": False,
        "pull_requests": sorted(pulls, key=lambda pr: pr["number"]),
        "branches": branch_rows,
        "unclassified_branches": sorted(
            b.name for b in branches if b.name not in observed_names and not b.protected
        ),
        "warning": (
            "This is a read-only, incomplete Task projection. The author of a "
            "Coordinator-shaped Issue comment has not been authenticated. Closed "
            "Issue leases, unregistered work, active workflow runs, and coordinator "
            "ownership remain unverified; a stable readback is not an atomic "
            "snapshot. Never use as deletion authority."
        ),
    }
    if include_workflow_refs:
        report["unfinished_workflow_branches"] = list(workflow_refs)
        report["unfinished_workflow_branch_names_checked"] = True
        report["warning"] += (
            " Optional double-read checks unfinished workflow branch names only; "
            "run attempts, jobs, artifacts, closed Task leases and authenticated "
            "registry completeness are still unverified."
        )
    if include_closed_issues:
        report["task_scope"] = "all_visible_issue_comments"
        report["closed_issue_count"] = closed_issues
        report["task_projections"] = sorted(
            task_projections, key=lambda row: row["status"]["task_id"]
        )
        report["warning"] = (
            "This is a read-only, non-authoritative projection of visible open "
            "and closed Issue comments. Unregistered or inaccessible Tasks, "
            "deleted comments, Coordinator ownership, complete run/attempt/job "
            "and artifact history, and atomic freshness remain unverified. "
            "Never use as reassignment, Issue close or deletion authority."
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", default="shuntatsu/trade_rl")
    parser.add_argument("--compare-prs", action="store_true")
    parser.add_argument("--include-workflow-refs", action="store_true")
    parser.add_argument("--include-closed-issues", action="store_true")
    args = parser.parse_args()
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        parser.error("GH_TOKEN or GITHUB_TOKEN is required for GitHub inventory")
    api = GitHubWorkApi(repository=args.repository, token=token)
    print(
        json.dumps(
            build_inventory(
                api,
                compare_prs=args.compare_prs,
                include_workflow_refs=args.include_workflow_refs,
                include_closed_issues=args.include_closed_issues,
            ),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
