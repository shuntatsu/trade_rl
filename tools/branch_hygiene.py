from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, NoReturn, Sequence, TypeGuard

from tools.github_workflow_ref_guard import (
    _valid_branch_name,
    _validated_branch_names,
    valid_repository_full_name,
)

API_VERSION = "2022-11-28"
_RETIREMENT_ORIGIN_URLS = frozenset(
    {
        "https://github.com/shuntatsu/trade_rl",
        "https://github.com/shuntatsu/trade_rl.git",
    }
)


@dataclass(frozen=True)
class BranchInfo:
    name: str
    sha: str
    protected: bool


@dataclass(frozen=True)
class OpenPullRequestRefs:
    head_name: str | None
    head_sha: str | None
    base_name: str
    base_sha: str


@dataclass(frozen=True)
class MergedPullRequestSource:
    name: str
    sha: str


@dataclass(frozen=True)
class ConsolidatedPullRequestSource:
    """A closed exact source introduced by an authenticated normal main merge."""

    name: str
    sha: str
    source_pr_number: int
    carrier_pr_number: int


@dataclass(frozen=True)
class BranchDecision:
    branch: BranchInfo
    action: str
    reason: str


def _validate_merge_timestamp(value: object) -> None:
    """Require canonical GitHub REST UTC seconds with Z; reject offsets and fractions."""
    if value is None:
        return
    if type(value) is not str or not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", value
    ):
        raise RuntimeError("merged pull request timestamp is malformed")
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise RuntimeError("merged pull request timestamp is malformed") from exc


def _closed_pr_repository_names(
    head: dict[str, Any], base: dict[str, Any]
) -> tuple[str | None, str]:
    """Validate repository identities before filtering closed PR scope."""
    base_repo = base.get("repo")
    if not isinstance(base_repo, dict):
        raise RuntimeError("closed pull request base repository is malformed")
    base_name = base_repo.get("full_name")
    if not valid_repository_full_name(base_name):
        raise RuntimeError("closed pull request base repository name is malformed")
    if "repo" not in head:
        raise RuntimeError("closed pull request head repository is missing")
    head_repo = head["repo"]
    if head_repo is None:
        # Explicit null represents a deleted source repository.
        return None, base_name
    if not isinstance(head_repo, dict):
        raise RuntimeError("closed pull request head repository is malformed")
    head_name = head_repo.get("full_name")
    if not valid_repository_full_name(head_name):
        raise RuntimeError("closed pull request head repository name is malformed")
    return head_name, base_name


class _WorkflowRosterChanged(RuntimeError):
    """A paginated workflow-status roster was inconsistent during observation."""


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous object members at every JSON nesting level."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object member")
        result[key] = value
    return result


def _finite_json_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("JSON number is not finite")
    return result


def _reject_json_constant(_value: str) -> NoReturn:
    raise ValueError("non-standard JSON constant")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Never forward a GitHub API credential to a redirected destination."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        return None


class GitHubApi:
    def __init__(self, *, repository: str, token: str, api_url: str) -> None:
        if not valid_repository_full_name(repository):
            raise ValueError(
                "repository must use owner/name form with native ASCII names and no dot segments"
            )
        owner, _, name = repository.partition("/")
        self._repository = repository
        self._owner = owner
        self._name = name
        self._token = token
        self._api_url = api_url.rstrip("/")

    def _url(self, suffix: str, query: dict[str, str] | None = None) -> str:
        owner = urllib.parse.quote(self._owner, safe="")
        name = urllib.parse.quote(self._name, safe="")
        base_url = f"{self._api_url}/repos/{owner}/{name}"
        path = suffix.lstrip("/")
        url = f"{base_url}/{path}" if path else base_url
        if query:
            url = f"{url}?{urllib.parse.urlencode(query)}"
        return url

    def _request_json(
        self,
        method: str,
        suffix: str,
        *,
        query: dict[str, str] | None = None,
        body: dict[str, Any] | None = None,
    ) -> Any:
        data = None
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {self._token}",
            "User-Agent": "trade-rl-branch-hygiene",
            "X-GitHub-Api-Version": API_VERSION,
        }
        if body is not None:
            data = json.dumps(body, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self._url(suffix, query),
            data=data,
            method=method,
            headers=headers,
        )
        try:
            with urllib.request.build_opener(_NoRedirectHandler()).open(
                request, timeout=30
            ) as response:
                payload = response.read()
        except urllib.error.HTTPError as exc:
            # Error bodies and reason phrases are untrusted diagnostic input.
            try:
                exc.close()
            except Exception:
                # Cleanup failure must not expose untrusted error diagnostics
                # or turn the rejected response into a successful request.
                pass
            raise RuntimeError(
                f"GitHub API {method} {suffix} failed: HTTP {exc.code}"
            ) from None
        if not payload:
            return None
        try:
            return json.loads(
                payload.decode("utf-8"),
                object_pairs_hook=_unique_json_object,
                parse_constant=_reject_json_constant,
                parse_float=_finite_json_float,
            )
        except (ValueError, RecursionError):
            # Never interpret a duplicate key as last-write-wins or expose
            # untrusted payload bytes in error diagnostics.
            raise RuntimeError(
                f"GitHub API {method} {suffix} response JSON is malformed"
            ) from None

    def _list_pages(self, suffix: str, *, state: str | None = None) -> list[Any]:
        items: list[Any] = []
        page = 1
        while True:
            query = {"per_page": "100", "page": str(page)}
            if state is not None:
                query["state"] = state
            payload = self._request_json("GET", suffix, query=query)
            if not isinstance(payload, list):
                raise RuntimeError(f"GitHub API {suffix} did not return a list")
            # Allow a final empty sentinel after 100 full pages, but never
            # accept a partial roster when the bounded inventory is exceeded.
            if len(payload) > 100 or (page > 100 and payload):
                raise RuntimeError(f"GitHub API {suffix} pagination budget exceeded")
            items.extend(payload)
            if len(payload) < 100:
                return items
            page += 1

    def repository_default_branch(self) -> str:
        payload = self._request_json("GET", "")
        if not isinstance(payload, dict):
            raise RuntimeError("repository metadata is not an object")
        full_name = payload.get("full_name")
        if (
            not valid_repository_full_name(full_name)
            or full_name.casefold() != self._repository.casefold()
        ):
            raise RuntimeError("repository metadata identity differs")
        default_branch = payload.get("default_branch")
        if not isinstance(default_branch, str) or not default_branch:
            raise RuntimeError("repository default_branch is missing")
        return default_branch

    def branches(self) -> tuple[BranchInfo, ...]:
        """Reject observable pagination drift, not claim an atomic snapshot."""
        roster = self._branch_roster()
        # A full first page (including an empty successor) can hide a branch
        # shifted backwards by concurrent deletion. Compare all validated
        # retirement-relevant fields by name, independently of response order.
        if len(roster) >= 100 and {entry.name: entry for entry in roster} != {
            entry.name: entry for entry in self._branch_roster()
        }:
            raise RuntimeError("branch roster changed during pagination")
        return roster

    def _branch_roster(self) -> tuple[BranchInfo, ...]:
        result: list[BranchInfo] = []
        for item in self._list_pages("branches"):
            if not isinstance(item, dict):
                raise RuntimeError("branch entry is not an object")
            commit = item.get("commit")
            if not isinstance(commit, dict):
                raise RuntimeError("branch commit entry is not an object")
            name = item.get("name")
            sha = commit.get("sha")
            protected = item.get("protected")
            if (
                not isinstance(name, str)
                or not isinstance(sha, str)
                or not isinstance(protected, bool)
            ):
                raise RuntimeError("branch entry has an invalid shape")
            result.append(BranchInfo(name=name, sha=sha, protected=protected))
        try:
            _validate_branch_inventory(result)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        return tuple(result)

    def open_pull_request_refs(self) -> tuple[OpenPullRequestRefs, ...]:
        """Reject observable roster drift, not claim an atomic GitHub snapshot."""
        roster = self._open_pull_request_roster()
        # A full first page (even with an empty second page) can hide a PR
        # shifted backwards by a concurrent close. Compare two bounded scans
        # by PR number and retirement-relevant ref identity, not row order.
        if len(roster) >= 100 and roster != self._open_pull_request_roster():
            raise RuntimeError("open pull request roster changed during pagination")
        return tuple(roster.values())

    def _open_pull_request_roster(self) -> dict[int, OpenPullRequestRefs]:
        result: dict[int, OpenPullRequestRefs] = {}
        for item in self._list_pages("pulls", state="open"):
            if not isinstance(item, dict) or item.get("state") != "open":
                raise RuntimeError("open pull request roster is malformed")
            number = item.get("number")
            if type(number) is not int or number <= 0:
                raise RuntimeError("open pull request number is malformed")
            # An overlapping page is observable evidence of an incomplete
            # roster, even if the duplicate carries identical ref fields.
            if number in result:
                raise RuntimeError("duplicate open pull request number")
            head = item.get("head")
            base = item.get("base")
            if not isinstance(head, dict) or not isinstance(base, dict):
                raise RuntimeError("pull request ref entry is not an object")

            base_repo = base.get("repo")
            if not isinstance(base_repo, dict):
                raise RuntimeError("pull request base repository is missing")
            base_repository = base_repo.get("full_name")
            if (
                not valid_repository_full_name(base_repository)
                or base_repository.casefold() != self._repository.casefold()
            ):
                raise RuntimeError("pull request base repository does not match target")
            base_name = base.get("ref")
            base_sha = base.get("sha")
            if (
                not isinstance(base_name, str)
                or not _valid_branch_name(base_name)
                or type(base_sha) is not str
                or not _is_nonzero_oid(base_sha)
            ):
                raise RuntimeError("pull request base ref has an invalid shape")

            head_name: str | None = None
            head_sha: str | None = None
            if "repo" not in head:
                raise RuntimeError("pull request head repository is missing")
            head_repo = head["repo"]
            head_repository: str | None = None
            if head_repo is not None:
                if not isinstance(head_repo, dict):
                    raise RuntimeError("pull request head repository is malformed")
                full_name = head_repo.get("full_name")
                if not valid_repository_full_name(full_name):
                    raise RuntimeError("pull request head repository name is malformed")
                head_repository = full_name.casefold()
            if head_repository == self._repository.casefold():
                raw_head_name = head.get("ref")
                raw_head_sha = head.get("sha")
                if (
                    not isinstance(raw_head_name, str)
                    or not _valid_branch_name(raw_head_name)
                    or type(raw_head_sha) is not str
                    or not _is_nonzero_oid(raw_head_sha)
                ):
                    raise RuntimeError("pull request head ref has an invalid shape")
                head_name = raw_head_name
                head_sha = raw_head_sha

            result[number] = OpenPullRequestRefs(
                head_name=head_name,
                head_sha=head_sha,
                base_name=base_name,
                base_sha=base_sha,
            )
        return result

    def merged_pr_source_refs(
        self, *, include_nested: bool = False
    ) -> tuple[MergedPullRequestSource, ...]:
        """Enumerate exact merged local PR final heads (including nested only on request).

        Normal retirement continues to require direct-main merged PRs. A scoped,
        archive-pinned one-shot may include PRs merged first into an intermediate
        branch, but canonical planning still demands that the exact final source
        SHA be reachable from current main.

        A newly created branch at the main tip is main-reachable but not
        necessarily finished. Only a matching merged PR can retire that ref.
        """

        result: list[MergedPullRequestSource] = []
        seen: set[int] = set()
        for item in self._list_pages("pulls", state="closed"):
            if not isinstance(item, dict) or item.get("state") != "closed":
                raise RuntimeError("closed pull request roster is malformed")
            number = item.get("number")
            if type(number) is not int or number <= 0:
                raise RuntimeError("closed pull request number is malformed")
            if number in seen:
                raise RuntimeError("duplicate closed pull request number")
            seen.add(number)
            if "merged_at" not in item:
                raise RuntimeError("closed pull request timestamp is malformed")
            merged_at = item["merged_at"]
            if merged_at is None:
                continue
            _validate_merge_timestamp(merged_at)
            head = item.get("head")
            base = item.get("base")
            if not isinstance(head, dict) or not isinstance(base, dict):
                raise RuntimeError("merged PR head/base is malformed")
            head_repository, base_repository = _closed_pr_repository_names(head, base)
            if base_repository != self._repository:
                continue
            if not _valid_branch_name(base.get("ref")):
                raise RuntimeError("merged PR base ref is malformed")
            if not include_nested and base.get("ref") != "main":
                continue
            if head_repository != self._repository:
                continue
            name, sha = head.get("ref"), head.get("sha")
            if (
                not isinstance(name, str)
                or not _valid_branch_name(name)
                or not _is_nonzero_oid(sha)
            ):
                raise RuntimeError("merged PR source ref is malformed")
            result.append(MergedPullRequestSource(name, sha))
        return tuple(result)

    def consolidated_pr_source_refs(
        self, branches: Sequence[BranchInfo], *, main_sha: str
    ) -> tuple[ConsolidatedPullRequestSource, ...]:
        """Prove closed constituent tips entered main through a merged carrier PR.

        Never infer retirement from a title, a close reason, or patch equality.
        The first main first-parent commit containing the exact source must be
        the actual two-parent merge of a local merged PR targeting main.
        """
        if self._repository != "shuntatsu/trade_rl" or not _is_nonzero_oid(main_sha):
            raise ValueError("consolidated retirement requires trade_rl/main identity")
        # Read both source and carrier identities from one closed roster.
        # Re-run this proof for each bounded deletion batch.
        branches_by_name = {branch.name: branch.sha for branch in branches}
        if len(branches_by_name) != len(branches):
            raise ValueError("duplicate branch inventory")
        seen: set[int] = set()
        sources: list[tuple[str, str, int]] = []
        carriers: dict[tuple[str, str], int] = {}
        for item in self._list_pages("pulls", state="closed"):
            if not isinstance(item, dict) or item.get("state") != "closed":
                raise RuntimeError("closed pull request roster is malformed")
            number = item.get("number")
            if type(number) is not int or number <= 0:
                raise RuntimeError("closed pull request number is malformed")
            if number in seen:
                raise RuntimeError("duplicate closed pull request number")
            seen.add(number)
            if "merged_at" not in item:
                raise RuntimeError("closed pull request timestamp is malformed")
            merged_at = item["merged_at"]
            _validate_merge_timestamp(merged_at)
            head, base = item.get("head"), item.get("base")
            if not isinstance(head, dict) or not isinstance(base, dict):
                raise RuntimeError("closed pull request refs are malformed")
            head_repository, base_repository = _closed_pr_repository_names(head, base)
            base_name = base.get("ref")
            if base_repository == self._repository and not _valid_branch_name(
                base_name
            ):
                raise RuntimeError("closed local PR base ref is malformed")
            if (
                head_repository != self._repository
                or base_repository != self._repository
            ):
                continue
            name, sha = head.get("ref"), head.get("sha")
            if (
                not isinstance(name, str)
                or not _valid_branch_name(name)
                or not _is_nonzero_oid(sha)
            ):
                raise RuntimeError("closed local PR source ref is malformed")
            if merged_at is not None and base_name == "main":
                merge_sha = item.get("merge_commit_sha")
                if not _is_nonzero_oid(merge_sha):
                    raise RuntimeError("merged main PR commit identity is malformed")
                # GitHub may mark multiple constituent PRs merged at one
                # commit. Only the row matching the actual second parent
                # can serve as the carrier; stable ties need no inference.
                key = (merge_sha, sha)
                carriers[key] = min(number, carriers.get(key, number))
            elif branches_by_name.get(name) == sha:
                sources.append((name, sha, number))
        return _consolidated_source_proofs(main_sha, sources, carriers)

    def active_workflow_branch_names(self) -> frozenset[str]:
        """Return only a complete roster; never combine pages across retries."""
        max_attempts = 8
        for attempt in range(max_attempts):
            try:
                return self._active_workflow_branch_names_once()
            except _WorkflowRosterChanged:
                if attempt == max_attempts - 1:
                    raise
                # Filtered/recent observations may disagree during GitHub status transitions.
                # Restart every status/page; total retry delay is bounded at 25.4 s.
                # Persistent inconsistency still aborts *before* any ref deletion.
                time.sleep(0.2 * (2**attempt))
        raise AssertionError("unreachable workflow roster retry state")

    def _active_workflow_branch_names_once(self) -> frozenset[str]:
        names: set[str] = set()
        run_observations: dict[int, tuple[str, str]] = {}
        for status in ("requested", "waiting", "pending", "queued", "in_progress"):
            page = 1
            expected_total: int | None = None
            seen_run_ids: set[int] = set()
            while True:
                payload = self._request_json(
                    "GET",
                    "actions/runs",
                    query={
                        "status": status,
                        "per_page": "100",
                        "page": str(page),
                    },
                )
                if not isinstance(payload, dict):
                    raise RuntimeError("workflow run list is not an object")
                runs = payload.get("workflow_runs")
                count = payload.get("total_count")
                if not isinstance(runs, list):
                    raise RuntimeError("workflow_runs is not a list")
                if type(count) is not int or count < 0:
                    raise RuntimeError("workflow run total_count is missing or invalid")
                if count >= 1000:
                    raise RuntimeError(
                        "workflow run search meets GitHub's 1000-result limit"
                    )
                if expected_total is None:
                    expected_total = count
                elif count != expected_total:
                    raise _WorkflowRosterChanged(
                        "workflow run total_count changed between pages "
                        f"(status={status}, page={page}, "
                        f"initial_total_count={expected_total}, total_count={count})"
                    )
                remaining = count - (page - 1) * 100
                if remaining < 0 or len(runs) != min(100, remaining):
                    raise _WorkflowRosterChanged(
                        "workflow run pagination is incomplete or exceeds total_count "
                        f"(status={status}, page={page}, total_count={count}, "
                        f"expected_rows={min(100, remaining)}, returned_rows={len(runs)})"
                    )
                for run in runs:
                    if not isinstance(run, dict):
                        raise RuntimeError("workflow run entry is not an object")
                    run_id = run.get("id")
                    if type(run_id) is not int or run_id <= 0:
                        raise RuntimeError("workflow run id is missing or invalid")
                    if run_id in seen_run_ids:
                        raise RuntimeError("duplicate workflow run id within status")
                    seen_run_ids.add(run_id)
                    if run.get("status") != status:
                        raise RuntimeError(
                            "workflow run status differs from requested status"
                        )
                    head_branch = run.get("head_branch")
                    if type(head_branch) is not str or not _valid_branch_name(
                        head_branch
                    ):
                        raise RuntimeError(
                            "unfinished workflow run has missing or malformed head_branch"
                        )
                    previous = run_observations.get(run_id)
                    if previous is not None:
                        # Status transition while reading distinct status rosters:
                        # do not publish even a union of the partial observations.
                        raise _WorkflowRosterChanged(
                            f"workflow run id {run_id} appeared in both "
                            f"{previous[0]} and {status} (page={page})"
                        )
                    run_observations[run_id] = (status, head_branch)
                    names.add(head_branch)
                # A full page cannot prove exhaustion, even if total_count agrees.
                if len(seen_run_ids) == count and len(runs) < 100:
                    break
                page += 1
        self._require_recent_workflow_consistency(run_observations)
        return frozenset(names)

    def _require_recent_workflow_consistency(
        self, filtered: dict[int, tuple[str, str]]
    ) -> None:
        """Corroborate the filtered roster with one unfiltered recent page.

        Even a count-consistent filtered response can omit a visible active run.
        This bounded negative check cannot prove completeness outside the page
        or atomicity across the separate observations.
        """
        payload = self._request_json(
            "GET", "actions/runs", query={"per_page": "100", "page": "1"}
        )
        if not isinstance(payload, dict):
            raise RuntimeError("recent workflow list is not an object")
        runs = payload.get("workflow_runs")
        count = payload.get("total_count")
        if not isinstance(runs, list):
            raise RuntimeError("recent workflow_runs is not a list")
        if type(count) is not int or count < 0:
            raise RuntimeError("recent workflow total_count is missing or invalid")
        if len(runs) != min(100, count) or count < len(filtered):
            raise _WorkflowRosterChanged(
                "recent workflow page count disagrees "
                f"(total_count={count}, expected_rows={min(100, count)}, "
                f"returned_rows={len(runs)}, filtered_runs={len(filtered)})"
            )
        seen: set[int] = set()
        for run in runs:
            if not isinstance(run, dict):
                raise RuntimeError("recent workflow run entry is not an object")
            run_id = run.get("id")
            if type(run_id) is not int or run_id <= 0:
                raise RuntimeError("recent workflow run id is missing or invalid")
            if run_id in seen:
                raise RuntimeError("duplicate recent workflow run id")
            seen.add(run_id)
            status = run.get("status")
            if type(status) is not str or status not in (
                "requested",
                "waiting",
                "pending",
                "queued",
                "in_progress",
                "completed",
            ):
                raise RuntimeError("recent workflow run status is unknown")
            prior = filtered.get(run_id)
            if status == "completed":
                if prior is not None:
                    raise _WorkflowRosterChanged(
                        f"recent workflow run id {run_id} now completed "
                        f"(filtered_status={prior[0]})"
                    )
                continue
            head_branch = run.get("head_branch")
            if type(head_branch) is not str or not _valid_branch_name(head_branch):
                raise RuntimeError(
                    "recent unfinished workflow run has missing or malformed head_branch"
                )
            if prior != (status, head_branch):
                raise _WorkflowRosterChanged(
                    f"recent active workflow run id {run_id} disagrees with filtered roster "
                    f"(recent_status={status}, "
                    f"filtered_status={prior[0] if prior is not None else 'absent'})"
                )

        if count <= 100 and not filtered.keys() <= seen:
            missing = min(filtered.keys() - seen)
            raise _WorkflowRosterChanged(
                f"recent complete workflow page omits filtered workflow run id {missing}"
            )

    def delete_branches_with_leases(self, branches: Sequence[BranchInfo]) -> None:
        if not branches:
            return
        if self._repository != "shuntatsu/trade_rl":
            raise ValueError("branch deletion is restricted to trade_rl")
        if self._api_url != "https://api.github.com":
            raise ValueError("branch deletion requires the exact GitHub API")
        # Revalidate the exact effective Git configuration at each batch.
        # The child environment replaces GIT_CONFIG_COUNT, so inspecting the
        # inherited environment alone could hide a different push destination.
        env = _retirement_push_env(self._token)
        require_retirement_origin(env=env)
        command = [
            "git",
            "push",
            "--atomic",
            "--porcelain",
        ]
        command.extend(
            f"--force-with-lease=refs/heads/{branch.name}:{branch.sha}"
            for branch in branches
        )
        command.append("origin")
        command.extend(f":refs/heads/{branch.name}" for branch in branches)
        process = subprocess.run(
            command,
            text=True,
            capture_output=True,
            check=False,
            env=env,
        )
        if process.returncode != 0:
            detail = process.stderr.strip() or process.stdout.strip()
            raise RuntimeError(f"conditional branch deletion failed: {detail}")


def _retirement_push_env(token: str) -> dict[str, str]:
    credential = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode(
        "ascii"
    )
    # Keep the reversible credential out of argv. Use this same environment
    # for destination validation and for the subsequent push.
    return {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
        "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {credential}",
    }


def open_pull_request_branch_names(
    refs: Sequence[OpenPullRequestRefs],
) -> frozenset[str]:
    names = {ref.base_name for ref in refs}
    names.update(ref.head_name for ref in refs if ref.head_name is not None)
    return frozenset(names)


def reachable_commits(shas: Iterable[str]) -> frozenset[str]:
    ordered = sorted(set(shas))
    if not ordered:
        raise ValueError("at least one anchor SHA is required")
    process = subprocess.run(
        ["git", "rev-list", "--stdin"],
        input="".join(f"{sha}\n" for sha in ordered),
        text=True,
        capture_output=True,
        check=False,
    )
    if process.returncode != 0:
        raise RuntimeError(f"git rev-list failed: {process.stderr.strip()}")
    return frozenset(line for line in process.stdout.splitlines() if line)


def _is_nonzero_oid(value: object) -> TypeGuard[str]:
    return (
        isinstance(value, str)
        and re.fullmatch(r"[0-9a-f]{40}", value) is not None
        and value != "0" * 40
    )


def _git_history(*args: str) -> str:
    return subprocess.check_output(["git", "--no-replace-objects", *args], text=True)


def _consolidated_source_proofs(
    main_sha: str,
    sources: Sequence[tuple[str, str, int]],
    carriers: dict[tuple[str, str], int],
) -> tuple[ConsolidatedPullRequestSource, ...]:
    """Find the first main commit introducing each closed source's history.

    Binary search is valid because each first-parent step contains its
    predecessor's history. A source already on the main first-parent chain
    is never eligible via this alternate proof (e.g. an abandoned no-op PR).
    """
    if not sources:
        return ()
    if _git_history("rev-parse", "--is-shallow-repository").strip() != "false":
        raise RuntimeError("complete Git history required for consolidated retirement")
    history = [
        tuple(line.split())
        for line in _git_history(
            "log", "--first-parent", "--reverse", "--format=%H %P", main_sha
        ).splitlines()
    ]
    if (
        not history
        or len(history[0]) != 1
        or history[-1][0] != main_sha
        or any(not _is_nonzero_oid(oid) for row in history for oid in row)
        or any(
            len(row) < 2 or row[1] != previous[0]
            for previous, row in zip(history, history[1:])
        )
    ):
        raise RuntimeError(
            "incomplete first-parent history for consolidated retirement"
        )
    reachable = frozenset(_git_history("rev-list", main_sha).splitlines())
    first_parent = {row[0] for row in history}
    proof_by_sha: dict[str, int | None] = {}

    for _, sha, _ in sources:
        if sha in proof_by_sha or sha not in reachable or sha in first_parent:
            continue
        low, high = 0, len(history) - 1
        while low < high:
            middle = (low + high) // 2
            result = subprocess.run(
                [
                    "git",
                    "--no-replace-objects",
                    "merge-base",
                    "--is-ancestor",
                    sha,
                    history[middle][0],
                ],
                capture_output=True,
                check=False,
            )
            if result.returncode == 0:
                high = middle
            elif result.returncode == 1:
                low = middle + 1
            else:
                raise RuntimeError("could not establish source commit ancestry")
        row = history[low]
        # A normal merge brings in exactly its second parent's additional
        # ancestry. Its actual merge OID and second parent must be the PR's
        # merge_commit_sha and final head, respectively.
        proof_by_sha[sha] = carriers.get((row[0], row[2])) if len(row) == 3 else None
    return tuple(
        ConsolidatedPullRequestSource(name, sha, number, carrier_number)
        for name, sha, number in sources
        if (carrier_number := proof_by_sha.get(sha)) is not None
    )


# Routine retirement never depends on the separate Coordinator enrollment,
# because an exact ancestor of current main cannot contain unique code history.
# Divergent sources, authoritative research refs and any currently used PR/run
# stay outside this path. No alternate retention/grace planner is active.
# M1 merge handoff requires durable source branch refs even when their
# exact final head is already reachable from main. This exception is scoped
# to the M1 branch namespace and explicitly identified M1 handoff refs.
M1_SOURCE_REF_PREFIX = "fix/m1-"
M1_ADDITIONAL_SOURCE_REFS = frozenset(
    {
        "fix/windows-job-child-pid-marker-20261105",
        "fix/issue1112-m1-audit-20261123",
        "fix/issue1112-junit-nested-counts-20261124",
    }
)


RETIRED_MERGED_PRESERVED_PREFIXES = (
    "provenance/",
    "research/",
    "infra/",
    "seal/",
    "freeze/",
    "run/",
    "evidence/",
    "study/",
    "archive/",
    "audit/",
    "release/",
    "artifact/",
    "coordination/",
    "task/",
    "lease/",
    # A merged PR does not close a Coordinator Task or reconcile its lease.
    "agent/",
)


def _validate_branch_inventory(branches: Sequence[BranchInfo]) -> frozenset[str]:
    """Reject malformed or ambiguous branch identities before retirement."""
    message = "invalid or duplicate branch inventory"
    names: set[str] = set()
    duplicates: set[str] = set()
    for branch in branches:
        if (
            not _valid_branch_name(branch.name)
            or not _is_nonzero_oid(branch.sha)
            or type(branch.protected) is not bool
        ):
            raise ValueError(message)
        if branch.name in names:
            duplicates.add(branch.name)
        names.add(branch.name)
    if duplicates:
        raise ValueError(f"{message}: " + _name_summary("duplicate_names", duplicates))
    return _validated_branch_names(frozenset(names), invalid_message=message)


def plan_merged_retirement(
    branches: Sequence[BranchInfo],
    *,
    default_branch: str,
    open_pull_request_refs: Sequence[OpenPullRequestRefs],
    active_workflow_branches: frozenset[str],
    reachable_from_main: frozenset[str],
    merged_pr_sources: Sequence[MergedPullRequestSource] = (),
    consolidated_pr_sources: Sequence[ConsolidatedPullRequestSource] = (),
) -> tuple[BranchDecision, ...]:
    """Retire exact integrated PR sources, never unclaimed branches."""

    names = _validate_branch_inventory(branches)
    if default_branch not in names or not reachable_from_main:
        raise ValueError(
            "exactly one default branch and complete main history required"
        )

    open_names = open_pull_request_branch_names(open_pull_request_refs)
    merged_sources = {(source.name, source.sha) for source in merged_pr_sources}
    consolidated_sources = {
        (source.name, source.sha) for source in consolidated_pr_sources
    }
    decisions = []
    for branch in sorted(branches, key=lambda entry: entry.name):
        if branch.name == default_branch:
            reason = "default-branch"
        elif branch.protected:
            reason = "protected"
        elif branch.name in open_names:
            reason = "open-pr-ref"
        elif branch.name in active_workflow_branches:
            reason = "active-workflow"
        elif (
            branch.name.startswith(M1_SOURCE_REF_PREFIX)
            or branch.name in M1_ADDITIONAL_SOURCE_REFS
        ):
            reason = "m1-source-preservation"
        elif branch.name.startswith(RETIRED_MERGED_PRESERVED_PREFIXES):
            reason = "reserved-research-or-provenance"
        elif branch.sha not in reachable_from_main:
            reason = "not-in-main-history"
        elif (branch.name, branch.sha) in merged_sources:
            decisions.append(
                BranchDecision(branch, "delete", "exact-merged-pr-in-main")
            )
            continue
        elif (branch.name, branch.sha) in consolidated_sources:
            decisions.append(
                BranchDecision(branch, "delete", "exact-closed-pr-consolidated-in-main")
            )
            continue
        else:
            reason = "no-exact-merged-pr-source"
        decisions.append(BranchDecision(branch, "keep", reason))
    return tuple(decisions)


def _name_summary(category: str, names: set[str]) -> str:
    """Bound diagnostic size without hiding the total number of differing names."""
    sample = [
        ascii(name[:120] + ("..." if len(name) > 120 else ""))
        for name in sorted(names)[:5]
    ]
    return f"{category}={len(names)} [{', '.join(sample)}]"


def _readback_differences(
    expected: dict[str, BranchInfo], actual: dict[str, BranchInfo]
) -> str:
    shared = expected.keys() & actual.keys()
    return "; ".join(
        (
            _name_summary("missing", expected.keys() - actual.keys()),
            _name_summary("unexpected", actual.keys() - expected.keys()),
            _name_summary(
                "sha_changed",
                {name for name in shared if expected[name].sha != actual[name].sha},
            ),
            _name_summary(
                "protection_changed",
                {
                    name
                    for name in shared
                    if expected[name].protected != actual[name].protected
                },
            ),
        )
    )


def _unique_branch_readback(branches: Sequence[BranchInfo]) -> dict[str, BranchInfo]:
    """Reject ambiguous paginated rosters before comparing their contents."""
    by_name: dict[str, BranchInfo] = {}
    duplicates: set[str] = set()
    for branch in branches:
        if branch.name in by_name:
            duplicates.add(branch.name)
        by_name[branch.name] = branch
    if duplicates:
        raise RuntimeError(
            "duplicate branch name in retirement readback: "
            + _name_summary("duplicate_names", duplicates)
        )
    return by_name


def _consolidated_scope(refs: Sequence[str]) -> frozenset[tuple[str, str]]:
    """Exact owner-reviewed selections; history proof alone is not approval."""
    if isinstance(refs, str):
        raise ValueError("consolidated refs must be a sequence of exact ref selections")
    selected: dict[str, str] = {}
    for item in refs:
        if not isinstance(item, str):
            raise ValueError("invalid consolidated ref selection")
        name, sep, sha = item.rpartition("=")
        if not sep or not name or not _is_nonzero_oid(sha):
            raise ValueError("consolidated ref must be branch=exact SHA")
        if name in selected:
            raise ValueError("duplicate consolidated ref selection")
        selected[name] = sha
    return frozenset(selected.items())


def apply_merged_retirement(
    api: GitHubApi,
    decisions: Sequence[BranchDecision],
    *,
    default_branch: str,
    expected_main_sha: str,
    reachable_from_main: frozenset[str],
    max_deletes: int = 100,
    batch_size: int = 10,
    include_nested_merged_prs: bool = False,
    include_consolidated_prs: bool = False,
    approved_consolidated_refs: Sequence[str] = (),
) -> tuple[str, ...]:
    """Delete only exact, revalidated integrated PR main ancestors using atomic SHA leases.

    Before *each* batch the observed PR, workflow and branch inventory must
    still authorize every candidate. After each batch every removed ref is
    read back. Observed mismatches stop further work. The atomic push leases
    only the deleted refs, not main, protection or new PR/workflow references.
    Stale REST observations or drift after the final read can be detected
    only after deletion; a readback failure does not prove no ref was removed.
    """

    if api._repository != "shuntatsu/trade_rl" or default_branch != "main":
        raise ValueError("merged retirement is restricted to trade_rl/main")
    if type(include_nested_merged_prs) is not bool:
        raise ValueError("nested PR evidence switch must be boolean")
    if type(include_consolidated_prs) is not bool:
        raise ValueError("consolidated PR evidence switch must be boolean")
    scope = _consolidated_scope(approved_consolidated_refs)
    if include_consolidated_prs != bool(scope):
        raise ValueError(
            "consolidated apply requires explicit exact ref selections and opt-in"
        )
    if (
        not re.fullmatch(r"[0-9a-f]{40}", expected_main_sha)
        or type(max_deletes) is not int
        or not 1 <= max_deletes <= 100
        or type(batch_size) is not int
        or not 1 <= batch_size <= 20
        or expected_main_sha not in reachable_from_main
    ):
        raise ValueError("invalid retirement bounds or main evidence")

    expected = {entry.branch.name: entry.branch for entry in decisions}
    if len(expected) != len(decisions):
        raise ValueError("duplicate planned branches")
    main = expected.get(default_branch)
    if main is None or main.sha != expected_main_sha:
        raise ValueError("main changed before retirement")

    if include_consolidated_prs:
        # A scoped invocation may never retire an unselected ref, including
        # otherwise eligible ordinary merged sources. All selected refs must
        # match the exact preview, not a changed ref or a direct merged PR.
        queue = [
            entry.branch
            for entry in decisions
            if entry.action == "delete"
            and entry.reason == "exact-closed-pr-consolidated-in-main"
            and (entry.branch.name, entry.branch.sha) in scope
        ]
        if {(branch.name, branch.sha) for branch in queue} != scope:
            raise ValueError("explicit exact ref selection is not eligible in preview")
        if len(queue) > max_deletes:
            raise ValueError("explicit exact ref selection exceeds max-deletes")
    else:
        queue = [entry.branch for entry in decisions if entry.action == "delete"]
    if any(entry.sha not in reachable_from_main for entry in queue):
        raise ValueError("unmerged branch in retirement plan")
    queue = queue[:max_deletes]
    # Closed/merged PR identities are stable: no need to re-download the entire
    # historical 1k+ PR roster before every bounded branch batch.
    if include_nested_merged_prs and queue:
        merged_sources = api.merged_pr_source_refs(include_nested=True)
    else:
        merged_sources = api.merged_pr_source_refs() if queue else ()
    deleted: list[str] = []
    while queue:
        before = _unique_branch_readback(api.branches())
        if before != expected or before.get(default_branch) != main:
            raise RuntimeError(
                "branch or main changed before retirement: "
                + _readback_differences(expected, before)
            )
        # A closed constituent PR can be reopened. Obtain its exact source
        # and carrier evidence again for this batch, not from the preview.
        consolidated = (
            api.consolidated_pr_source_refs(
                tuple(before.values()), main_sha=expected_main_sha
            )
            if include_consolidated_prs
            else ()
        )
        open_refs = api.open_pull_request_refs()
        running = api.active_workflow_branch_names()
        fresh = plan_merged_retirement(
            tuple(before.values()),
            default_branch=default_branch,
            open_pull_request_refs=open_refs,
            active_workflow_branches=running,
            reachable_from_main=reachable_from_main,
            merged_pr_sources=merged_sources,
            consolidated_pr_sources=consolidated,
        )
        eligible = {
            entry.branch
            for entry in fresh
            if entry.action == "delete"
            and (
                not include_consolidated_prs
                or (
                    entry.reason == "exact-closed-pr-consolidated-in-main"
                    and (entry.branch.name, entry.branch.sha) in scope
                )
            )
        }
        batch = queue[:batch_size]
        if any(branch not in eligible for branch in batch):
            raise RuntimeError("PR/workflow/protection changed before retirement")
        # The PR/workflow reads can outlive the initial ref observation.
        # A source-SHA lease does not fence a change to main or protection.
        final_refs = _unique_branch_readback(api.branches())
        if final_refs != before:
            proof = "consolidated" if include_consolidated_prs else "retirement"
            raise RuntimeError(
                f"branch or main changed during {proof} proof: "
                + _readback_differences(before, final_refs)
            )
        # The git transport performs one atomic push with one expected SHA
        # lease per ref: concurrent source writes cannot be silently discarded.
        api.delete_branches_with_leases(tuple(batch))
        after = _unique_branch_readback(api.branches())
        expected_after = {
            name: branch
            for name, branch in before.items()
            if name not in {candidate.name for candidate in batch}
        }
        if after != expected_after:
            raise RuntimeError(
                "post-delete readback differs from exact expected refs: "
                + _readback_differences(expected_after, after)
            )
        deleted.extend(branch.name for branch in batch)
        expected = after
        queue = queue[len(batch) :]
    return tuple(deleted)


# Owner-reviewed exact identities in #1057 comment 7212724691.
# This is NOT a general retirement rule or a Task/lease authorization.
_APPROVED_20261127_MAIN = (
    (
        "fix/issue1112-junit-nested-counts-20261124",
        "d56a8299b940965875b1e5ad687ee53ffab5c1eb",
    ),
    ("fix/issue1112-m1-audit-20261123", "f066b2ebbf293c0ec7de8826234a3191e1275fb3"),
    ("fix/m1-e2e-audit-1112-20261122", "4a8d90e7ca86ec4f64ebf3a71cd96bdd0e9c9a16"),
    (
        "fix/m1-exact-fee-exhaustion-20261127",
        "a1653a642aad5c111d16f5e638e6fb8253a12832",
    ),
    (
        "fix/m1-m2-canonical-identity-boundaries-20261127",
        "43542e42ceedebeab2489942fae2e4defca41a61",
    ),
    (
        "fix/m1-m2-evidence-clock-units-20261127",
        "7fd662aa75b5c542ac17c6e80cbbb8c24cb6ff73",
    ),
    (
        "fix/m1-m2-strict-artifact-json-readers-20261127",
        "1c2cda5559558bf2628c7238c4c53e8023d76d02",
    ),
    (
        "fix/m1-m2-strict-config-json-20261127",
        "2825f432e92b7f173b9a4c1ffe6aee029da7dba2",
    ),
    (
        "fix/m1-m2-strict-json-unicode-20261127",
        "7fa3be3311e2ee2df9cc8d63a0771e46ebff0bac",
    ),
)
_APPROVED_20261127_CLOUD = (
    (
        "feat/divergence-cloud-follow-20261123",
        "01a762a5d16a7fc0d3cca880937689926b73c04f",
    ),
    (
        "feat/divergence-ichimoku-mtf-20261123",
        "e0ee297c04260179caac44021536935e9e85f025",
    ),
    (
        "feat/divergence-regime-gate-20261123",
        "8f5ae2b547b0114e1f58ea571b5bce7f8b6a6d40",
    ),
    (
        "feat/divergence-short-null-controls-20261123",
        "6f29d480c36a411b0165c3ef78bda4e1b1092ec1",
    ),
    ("research/cloud-adx-atr-20261124", "a617a89f4902c7c0462af821621f4f09b085e2e5"),
    (
        "research/cloud-regime-switch-20261124",
        "a9683e7d9fd51baa82e284ba45243b3e2d7a2ef9",
    ),
    (
        "research/family-divergence-quorum-20261124",
        "1a718c65eef5cdf8f0d100445056be4f7b059759",
    ),
)
_APPROVED_20261127_SUCCESSOR = (
    "prepare/cloud-regime-switch-screen-20261124",
    "04bad8c4c80e4fedc6b428483f305b433ded7fdd",
)


def plan_approved_20261127_retirement(
    branches: Sequence[BranchInfo],
    *,
    expected_main_sha: str,
    open_pull_request_refs: Sequence[OpenPullRequestRefs],
    active_workflow_branches: frozenset[str],
    reachable_from_main: frozenset[str],
    reachable_from_successor: frozenset[str],
    merged_pr_sources: Sequence[MergedPullRequestSource] = (),
    consolidated_pr_sources: Sequence[ConsolidatedPullRequestSource] = (),
) -> tuple[BranchInfo, ...]:
    """Select only the unchanged, individually approved redundant refs."""
    by_name = _unique_branch_readback(branches)
    if any(
        not branch.name
        or not _is_nonzero_oid(branch.sha)
        or type(branch.protected) is not bool
        for branch in branches
    ):
        raise ValueError("invalid branch roster")
    main = by_name.get("main")
    if (
        main is None
        or main.sha != expected_main_sha
        or main.sha not in reachable_from_main
    ):
        raise RuntimeError("main identity or ancestry changed")
    blocked = (
        open_pull_request_branch_names(open_pull_request_refs)
        | active_workflow_branches
    )
    sources = {(s.name, s.sha) for s in merged_pr_sources}
    sources.update((s.name, s.sha) for s in consolidated_pr_sources)
    cloud_names = {name for name, _ in _APPROVED_20261127_CLOUD}
    if cloud_names.intersection(by_name):
        anchor_name, anchor_sha = _APPROVED_20261127_SUCCESSOR
        anchor = by_name.get(anchor_name)
        if (
            anchor is None
            or anchor.sha != anchor_sha
            or anchor_sha not in reachable_from_successor
        ):
            raise RuntimeError("retained Cloud successor missing or changed")
    selected: list[BranchInfo] = []
    for name, sha in (*_APPROVED_20261127_MAIN, *_APPROVED_20261127_CLOUD):
        branch = by_name.get(name)
        if branch is None:
            continue  # Already absent; do not expand the approved scope.
        if branch.sha != sha or branch.protected or name in blocked:
            raise RuntimeError(f"approved ref changed, protected or active: {name}")
        if name in cloud_names:
            if (
                sha == _APPROVED_20261127_SUCCESSOR[1]
                or sha not in reachable_from_successor
            ):
                raise RuntimeError(f"Cloud source not in retained successor: {name}")
        elif sha not in reachable_from_main or (name, sha) not in sources:
            raise RuntimeError(f"exact merged/consolidated M1 proof missing: {name}")
        selected.append(branch)
    return tuple(selected)


def _verify_approved_20261127_backup(
    backup_git_dir: Path, required: Sequence[tuple[str, str]]
) -> None:
    """Verify the pre-existing independent local object/ref copy, never create one."""
    backup = backup_git_dir.resolve()
    current = Path(
        _git_history("rev-parse", "--path-format=absolute", "--git-common-dir").strip()
    ).resolve()
    if (
        backup == current
        or not backup.is_dir()
        or not (backup / "HEAD").is_file()
        or not (backup / "objects").is_dir()
        or (backup / "objects").is_symlink()
        or (backup / "commondir").exists()
    ):
        raise ValueError("independent pre-existing Git backup required")
    for path in (
        backup / "objects/info/alternates",
        backup / "objects/info/http-alternates",
        backup / "info/grafts",
        backup / "shallow",
    ):
        if path.exists() or path.is_symlink():
            raise ValueError("backup must not depend on alternate or shallow history")

    def reject_walk_error(error: OSError) -> None:
        raise error

    for relative in (
        "HEAD",
        "config",
        "config.worktree",
        "packed-refs",
        "commondir",
        "objects",
        "refs",
        "info",
        "reftable",
    ):
        if (backup / relative).is_symlink():
            raise ValueError("backup must contain local objects and metadata")
    for relative in ("objects", "refs", "info", "reftable"):
        root = backup / relative
        if root.exists():
            for directory, dirs, files in os.walk(
                root, followlinks=False, onerror=reject_walk_error
            ):
                if any(
                    (Path(directory) / name).is_symlink() for name in (*dirs, *files)
                ):
                    raise ValueError("backup must contain local objects and metadata")
    if any((backup / "objects/pack").glob("*.promisor")):
        raise ValueError("backup must contain local objects")
    # Do not inherit object-directory, alternate, or config overrides from the
    # caller. This verifies a local copy, not off-site durability.
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }
    env.update(
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_NO_REPLACE_OBJECTS="1",
        GIT_NO_LAZY_FETCH="1",
    )
    command = ["git", "--no-replace-objects", f"--git-dir={backup}"]
    try:
        for name, sha in required:
            actual = subprocess.check_output(
                [*command, "rev-parse", "--verify", f"refs/remotes/origin/{name}"],
                text=True,
                env=env,
            ).strip()
            if actual != sha:
                raise RuntimeError(f"backup ref differs: {name}")
            subprocess.run(
                [*command, "cat-file", "-e", f"{sha}^{{commit}}"], env=env, check=True
            )
        subprocess.run(
            [*command, "fsck", "--full", "--no-dangling", "--no-progress"],
            env=env,
            check=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError("backup Git integrity/ref verification failed") from error


def run_approved_20261127_retirement(
    api: GitHubApi,
    *,
    apply: bool,
    backup_git_dir: Path,
    max_deletes: int,
) -> tuple[tuple[BranchInfo, ...], tuple[str, ...]]:
    """One bounded atomic batch, with current-main source and exact readback."""
    # Ref and object reads must refer to the checkout containing this module,
    # not another repository selected via Git environment overrides.
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1]:
        raise ValueError("approved retirement requires the source repository root")
    if any(
        key.startswith("GIT_CONFIG")
        or key
        in {
            "GIT_DIR",
            "GIT_COMMON_DIR",
            "GIT_WORK_TREE",
            "GIT_OBJECT_DIRECTORY",
            "GIT_ALTERNATE_OBJECT_DIRECTORIES",
            "GIT_INDEX_FILE",
            "GIT_NAMESPACE",
            "GIT_REPLACE_REF_BASE",
            "GIT_SHALLOW_FILE",
            "GIT_GRAFT_FILE",
        }
        for key in os.environ
    ):
        raise ValueError("approved retirement rejects GIT_ repository/config overrides")
    if (
        api._repository != "shuntatsu/trade_rl"
        or api._api_url != "https://api.github.com"
        or api.repository_default_branch() != "main"
    ):
        raise ValueError("approved retirement is restricted to trade_rl/main")
    if type(apply) is not bool:
        raise ValueError("invalid apply mode")
    if type(max_deletes) is not int or not 1 <= max_deletes <= 100:
        raise ValueError("invalid max-deletes")
    require_retirement_origin()
    before = _unique_branch_readback(api.branches())
    local_main = _git_history("rev-parse", "refs/remotes/origin/main").strip()
    if before.get("main") is None or before["main"].sha != local_main:
        raise RuntimeError("local main history differs from current GitHub ref")
    if apply and Path(__file__).read_bytes() != subprocess.check_output(
        [
            "git",
            "--no-replace-objects",
            "cat-file",
            "blob",
            f"{local_main}:tools/branch_hygiene.py",
        ],
        env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull},
    ):
        raise RuntimeError(
            "approved apply must execute the accepted current main source"
        )
    if _git_history("rev-parse", "--is-shallow-repository").strip() != "false":
        raise RuntimeError("complete main/successor history required")
    grafts = Path(_git_history("rev-parse", "--git-path", "info/grafts").strip())
    if grafts.exists() or grafts.is_symlink():
        raise RuntimeError("grafted ancestry is not accepted")
    main_history = frozenset(_git_history("rev-list", local_main).splitlines())
    cloud = tuple((n, h) for n, h in _APPROVED_20261127_CLOUD if n in before)
    successor_history: frozenset[str] = frozenset()
    if cloud:
        anchor_name, anchor_sha = _APPROVED_20261127_SUCCESSOR
        if (
            before.get(anchor_name) is None
            or before[anchor_name].sha != anchor_sha
            or _git_history("rev-parse", f"refs/remotes/origin/{anchor_name}").strip()
            != anchor_sha
        ):
            raise RuntimeError("retained Cloud successor missing or changed")
        successor_history = frozenset(_git_history("rev-list", anchor_sha).splitlines())
    _verify_approved_20261127_backup(
        backup_git_dir, (*_APPROVED_20261127_CLOUD, _APPROVED_20261127_SUCCESSOR)
    )
    merged = api.merged_pr_source_refs()
    consolidated = api.consolidated_pr_source_refs(
        tuple(before.values()), main_sha=local_main
    )
    opened = api.open_pull_request_refs()
    running = api.active_workflow_branch_names()
    selected = plan_approved_20261127_retirement(
        tuple(before.values()),
        expected_main_sha=local_main,
        open_pull_request_refs=opened,
        active_workflow_branches=running,
        reachable_from_main=main_history,
        reachable_from_successor=successor_history,
        merged_pr_sources=merged,
        consolidated_pr_sources=consolidated,
    )
    if len(selected) > max_deletes:
        raise ValueError("approved exact scope exceeds max-deletes")
    if _unique_branch_readback(api.branches()) != before:
        raise RuntimeError("branch/main/successor changed during approved proof")
    # A ref lease cannot fence the creation of PR or workflow references.
    # Observe activity again after the final branch snapshot and reject drift.
    # Manual operator quiescence is still necessary: these APIs are not atomic.
    if (
        frozenset(api.open_pull_request_refs()) != frozenset(opened)
        or api.active_workflow_branch_names() != running
    ):
        raise RuntimeError("PR/workflow activity changed during approved proof")
    if not apply or not selected:
        return selected, ()
    api.delete_branches_with_leases(selected)
    expected = {
        name: branch for name, branch in before.items() if branch not in selected
    }
    after = _unique_branch_readback(api.branches())
    if after != expected:
        raise RuntimeError(
            "approved post-delete readback differs: "
            + _readback_differences(expected, after)
        )
    post_opened = api.open_pull_request_refs()
    post_running = api.active_workflow_branch_names()
    if frozenset(post_opened) != frozenset(opened) or post_running != running:
        raise RuntimeError(
            "PR/workflow activity changed after approved delete; no automatic retry"
        )
    return selected, tuple(branch.name for branch in selected)


def require_retirement_origin(*, env: dict[str, str] | None = None) -> None:
    """Do not let an exact-SHA lease target an unrelated checkout or remote."""

    # A standalone preflight must inspect the same effective Git settings
    # as the eventual transport; the empty token is never used for network I/O.
    if env is None:
        env = _retirement_push_env("")
    for argv in (
        ("git", "remote", "get-url", "--all", "origin"),
        ("git", "remote", "get-url", "--push", "--all", "origin"),
    ):
        actual = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            check=True,
            env=env,
        ).stdout.splitlines()
        if len(actual) != 1 or actual[0] not in _RETIREMENT_ORIGIN_URLS:
            raise RuntimeError(
                "merged retirement requires the exact trade_rl HTTPS origin"
            )


def render_merged_retirement_summary(
    decisions: Sequence[BranchDecision], *, deleted: Sequence[str], apply: bool
) -> str:
    candidates = [item for item in decisions if item.action == "delete"]
    remaining = len(candidates) - len(deleted)
    return "\n".join(
        (
            "## Main-merged branch retirement",
            f"- mode: {'apply' if apply else 'dry-run'}",
            f"- inspected: {len(decisions)}",
            f"- eligible main ancestors at observation: {len(candidates)}",
            f"- deleted and verified: {len(deleted)}",
            f"- remaining eligible (may require a fresh check): {remaining}",
            "- unmerged, open-PR, active-workflow, protected and research refs are retained",
            *(
                f"- consolidated candidate (not approved): {ascii(item.branch.name)}={item.branch.sha}"
                for item in candidates
                if not apply and item.reason == "exact-closed-pr-consolidated-in-main"
            ),
            *(f"- retired: `{name}`" for name in deleted),
            "",
        )
    )


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "--apply is disabled without --retire-merged. "
            "Inspect merged-PR main-ancestor refs using exact SHA checks."
        )
    )
    parser.add_argument(
        "--repository", required=True, help="GitHub repository in owner/name form"
    )
    parser.add_argument(
        "--api-url",
        default=os.environ.get("GITHUB_API_URL", "https://api.github.com"),
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN"),
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="disabled without --retire-merged (main ancestor refs only)",
    )
    parser.add_argument("--retire-merged", action="store_true")
    parser.add_argument(
        "--include-consolidated",
        action="store_true",
        help="also verify closed constituent sources via exact normal main merge ancestry",
    )
    parser.add_argument(
        "--consolidated-ref",
        action="append",
        default=[],
        metavar="BRANCH=SHA",
        help="apply only this owner-reviewed exact consolidated source (repeatable)",
    )
    parser.add_argument(
        "--retire-approved-20261127",
        action="store_true",
        help="manual exact 16-ref exception recorded in #1057; never used by scheduled cleanup",
    )
    parser.add_argument("--backup-git-dir", type=Path)
    parser.add_argument("--max-deletes", type=int, default=100)
    parser.add_argument("--summary", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if not args.retire_merged:
        raise RuntimeError(
            "obsolete retention planner disabled: bulk apply is disabled; use --retire-merged "
            "for a read-only preview or --retire-merged --apply for exact-SHA retirement"
        )
    scope = _consolidated_scope(args.consolidated_ref)
    if (args.apply and args.include_consolidated and not scope) or (
        scope and not (args.apply and args.include_consolidated)
    ):
        raise ValueError(
            "consolidated apply requires explicit exact ref selections and opt-in"
        )
    if args.retire_approved_20261127:
        if args.include_consolidated or scope or args.backup_git_dir is None:
            raise ValueError(
                "approved mode requires a backup and no consolidated selections"
            )
        if (
            args.repository != "shuntatsu/trade_rl"
            or args.api_url != "https://api.github.com"
        ):
            raise ValueError("approved mode requires the exact GitHub repository/API")
    elif args.backup_git_dir is not None:
        raise ValueError("backup is accepted only in the approved manual mode")
    if not args.token:
        raise RuntimeError("GH_TOKEN or GITHUB_TOKEN is required")
    api = GitHubApi(repository=args.repository, token=args.token, api_url=args.api_url)
    if args.retire_approved_20261127:
        backup_git_dir = args.backup_git_dir
        if not isinstance(backup_git_dir, Path):
            raise ValueError("approved mode requires a backup Git directory")
        selected, deleted = run_approved_20261127_retirement(
            api,
            apply=args.apply,
            backup_git_dir=backup_git_dir,
            max_deletes=args.max_deletes,
        )
        summary = "\n".join(
            (
                "## Approved 2026-11-27 redundant ref retirement",
                f"- mode: {'apply' if args.apply else 'dry-run'}",
                f"- eligible exact refs: {len(selected)}",
                f"- deleted and verified: {len(deleted)}",
                *(
                    f"- {'retired' if args.apply else 'candidate'}: {b.name}={b.sha}"
                    for b in selected
                ),
            )
        )
        print(summary)
        if args.summary is not None:
            args.summary.write_text(summary + "\n", encoding="utf-8")
        return 0
    default_branch = api.repository_default_branch()
    branches = api.branches()
    open_refs = api.open_pull_request_refs()
    active_branches = api.active_workflow_branch_names()
    if args.repository != "shuntatsu/trade_rl" or default_branch != "main":
        raise RuntimeError("merged branch retirement is limited to trade_rl/main")
    main_refs = [branch for branch in branches if branch.name == default_branch]
    if len(main_refs) != 1:
        raise RuntimeError("cannot identify unique main")
    # The workflow fetches the complete main history before this check.
    local_main = subprocess.run(
        ["git", "rev-parse", f"refs/remotes/origin/{default_branch}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if local_main != main_refs[0].sha:
        raise RuntimeError("local main history differs from current GitHub ref")
    reachable_from_main = reachable_commits((local_main,))
    merged_sources = api.merged_pr_source_refs()
    consolidated_sources = (
        api.consolidated_pr_source_refs(branches, main_sha=local_main)
        if args.include_consolidated
        else ()
    )
    decisions = plan_merged_retirement(
        branches,
        default_branch=default_branch,
        open_pull_request_refs=open_refs,
        active_workflow_branches=active_branches,
        reachable_from_main=reachable_from_main,
        merged_pr_sources=merged_sources,
        consolidated_pr_sources=consolidated_sources,
    )
    if args.apply:
        require_retirement_origin()
    deleted = (
        apply_merged_retirement(
            api,
            decisions,
            default_branch=default_branch,
            expected_main_sha=local_main,
            reachable_from_main=reachable_from_main,
            max_deletes=args.max_deletes,
            include_consolidated_prs=args.include_consolidated,
            approved_consolidated_refs=args.consolidated_ref,
        )
        if args.apply
        else ()
    )
    summary = render_merged_retirement_summary(
        decisions, deleted=deleted, apply=args.apply
    )
    print(summary)
    if args.summary is not None:
        args.summary.write_text(summary + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
