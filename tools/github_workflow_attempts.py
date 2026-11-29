"""Read-only, single-run GitHub Actions attempt observation; never cleanup authority.

The ordinary run-scoped jobs endpoint may return an empty list even when the
attempt-scoped endpoint contains jobs. Always inspect the exact run attempt.
A coherent observation of one run does NOT establish a complete repository
workflow roster or allow Task enrollment, reconciliation, or branch deletion.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple, Protocol

from tools.github_workflow_ref_guard import _valid_branch_name

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_RUN_STATES = frozenset(
    {
        "requested",
        "waiting",
        "pending",
        "queued",
        "in_progress",
        "completed",
    }
)
_PAGE_SIZE = 100
_MAX_JOBS = 10_000
_CONCLUSIONS = frozenset(
    {
        "success",
        "failure",
        "cancelled",
        "skipped",
        "neutral",
        "timed_out",
        "action_required",
        "stale",
    }
)


class _RunIdentity(NamedTuple):
    run_id: int
    attempt: int
    branch: str
    head_sha: str
    status: str
    conclusion: str | None
    updated_at: str


class WorkflowReadApi(Protocol):
    """The narrow GET-only surface needed for one run-attempt observation."""

    def _request_json(
        self,
        method: str,
        suffix: str,
        *,
        query: dict[str, str] | None = None,
    ) -> Any: ...


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ValueError(f"{name} must be a native JSON object")
    return value


def _positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive native integer")
    return value


def _text(value: Any, name: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    return value


def _scalar_text(value: Any, name: str) -> str:
    text = _text(value, name)
    if any(0xD800 <= ord(character) <= 0xDFFF for character in text):
        raise ValueError(f"{name} must be UTF-8 text")
    return text


def _sha(value: Any, name: str) -> str:
    if type(value) is not str or not _SHA_RE.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase 40-hex SHA")
    if value == "0" * 40:
        raise ValueError(f"{name} must not be a null SHA")
    return value


def validate_workflow_state(
    value: Mapping[str, Any],
    *,
    name: str,
) -> tuple[str, str | None]:
    """Validate explicit native state/conclusion fields in read-only observations."""
    value = _mapping(value, name)
    status = value.get("status")
    if type(status) is not str or status not in _RUN_STATES:
        raise ValueError(f"{name} status is unknown")
    if "conclusion" not in value:
        raise ValueError(f"{name} conclusion is missing")
    conclusion = value["conclusion"]
    if status == "completed":
        if type(conclusion) is not str or conclusion not in _CONCLUSIONS:
            raise ValueError(f"completed {name} conclusion is unknown")
    elif conclusion is not None:
        raise ValueError(f"unfinished {name} cannot have a conclusion")
    return status, conclusion


def validate_attempt_job_states(
    status: str,
    conclusion: str | None,
    jobs: Sequence[Mapping[str, Any]],
) -> None:
    """Use the same run/job consistency rules at both producer and consumer."""
    status, conclusion = validate_workflow_state(
        {"status": status, "conclusion": conclusion}, name="run"
    )
    if type(jobs) is not list and type(jobs) is not tuple:
        raise ValueError("attempt jobs must be a native list or tuple")
    for job in jobs:
        job = _mapping(job, "job")
        _scalar_text(job.get("name"), "job name")
        job_status, job_conclusion = validate_workflow_state(job, name="job")
        if status == "completed" and job_status != "completed":
            raise ValueError("completed run contains unfinished attempt jobs")
        if (
            status == "completed"
            and conclusion == "success"
            and job_conclusion not in {"success", "skipped", "neutral"}
        ):
            raise ValueError("successful run contains failed or cancelled attempt jobs")


def _run_identity(raw: Any, *, run_id: int) -> _RunIdentity:
    run = _mapping(raw, "workflow run")
    if _positive_int(run.get("id"), "run id") != run_id:
        raise ValueError("workflow run id changed")
    attempt = _positive_int(run.get("run_attempt"), "run attempt")
    branch = _text(run.get("head_branch"), "workflow head branch")
    if not _valid_branch_name(branch):
        raise ValueError("workflow head branch is malformed")
    head = _sha(run.get("head_sha"), "workflow head SHA")
    status, conclusion = validate_workflow_state(run, name="run")
    updated = _scalar_text(run.get("updated_at"), "workflow update time")
    return _RunIdentity(run_id, attempt, branch, head, status, conclusion, updated)


def _job_identity(
    raw: Any,
    *,
    run_id: int,
    attempt: int,
    branch: str,
    head: str,
) -> dict[str, Any]:
    job = _mapping(raw, "workflow job")
    job_id = _positive_int(job.get("id"), "job id")
    if _positive_int(job.get("run_id"), "job run_id") != run_id:
        raise ValueError("job belongs to another run")
    if _positive_int(job.get("run_attempt"), "job run_attempt") != attempt:
        raise ValueError("job belongs to another run attempt")
    if _sha(job.get("head_sha"), "job head SHA") != head:
        raise ValueError("job head SHA differs from workflow run")
    if _text(job.get("head_branch"), "job head branch") != branch:
        raise ValueError("job head branch differs from workflow run")
    name = _scalar_text(job.get("name"), "job name")
    status, conclusion = validate_workflow_state(job, name="job")
    return {"id": job_id, "name": name, "status": status, "conclusion": conclusion}


def observe_workflow_attempt(reader: WorkflowReadApi, *, run_id: int) -> dict[str, Any]:
    """Verify one exact run attempt with bounded full pagination and a run readback.

    Does not query unscoped ``/runs/{id}/jobs`` or infer the absence of other
    runs, Tasks, branches, PRs, or artifacts from this single observation.
    Any ambiguous, partial, changing, or unavailable input raises rather than
    returning a safe/no-active-work conclusion.
    """

    run_id = _positive_int(run_id, "run id")
    endpoint = f"actions/runs/{run_id}"
    identity = _run_identity(reader._request_json("GET", endpoint), run_id=run_id)
    _, attempt, branch, head, status, conclusion, _ = identity
    attempt_endpoint = f"{endpoint}/attempts/{attempt}/jobs"
    jobs: list[dict[str, Any]] = []
    seen: set[int] = set()
    expected_total: int | None = None
    page = 1
    while True:
        raw_page = _mapping(
            reader._request_json(
                "GET",
                attempt_endpoint,
                query={"per_page": str(_PAGE_SIZE), "page": str(page)},
            ),
            "attempt jobs page",
        )
        total = raw_page.get("total_count")
        if type(total) is not int or not 1 <= total <= _MAX_JOBS:
            raise ValueError("attempt job total_count must be bounded and nonzero")
        if expected_total is None:
            expected_total = total
        elif total != expected_total:
            raise ValueError("attempt job total_count changed between pages")
        records = raw_page.get("jobs")
        remaining = total - len(jobs)
        if type(records) is not list or len(records) != min(_PAGE_SIZE, remaining):
            raise ValueError("attempt job pagination is incomplete or inconsistent")
        for raw_job in records:
            item = _job_identity(
                raw_job, run_id=run_id, attempt=attempt, branch=branch, head=head
            )
            if item["id"] in seen:
                raise ValueError("duplicate workflow job id")
            seen.add(item["id"])
            jobs.append(item)
        # A full final page does not establish exhaustion, even if count matches.
        if len(jobs) == total and len(records) < _PAGE_SIZE:
            break
        page += 1

    # This is a race detector, not a remote snapshot transaction.
    if _run_identity(reader._request_json("GET", endpoint), run_id=run_id) != identity:
        raise ValueError("workflow run changed during attempt observation")
    validate_attempt_job_states(status, conclusion, jobs)
    return {
        "schema": "github_workflow_attempt_observation_v1",
        "run_id": run_id,
        "run_attempt": attempt,
        "head_branch": branch,
        "head_sha": head,
        "status": status,
        "conclusion": conclusion,
        "job_count": len(jobs),
        "jobs": sorted(jobs, key=lambda item: item["id"]),
        "job_source": "attempt_scoped_only",
        "scope": "single_run_attempt",
        "workflow_activity_checked": False,
        "task_registry_complete": False,
        "cleanup_authorized": False,
    }


def main(argv: list[str] | None = None) -> int:
    """Run an explicit read-only audit of exactly one GitHub Actions attempt."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", default="shuntatsu/trade_rl")
    parser.add_argument("--run-id", type=int, required=True)
    args = parser.parse_args(argv)
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        parser.error("GH_TOKEN or GITHUB_TOKEN is required for GitHub workflow audit")

    # Keep the mutable GitHub client implementation out of pure coordination code.
    # This entrypoint only calls its GET method, never write/cleanup APIs.
    from tools.branch_hygiene import GitHubApi

    reader = GitHubApi(
        repository=args.repository, token=token, api_url="https://api.github.com"
    )
    report = observe_workflow_attempt(reader, run_id=args.run_id)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


__all__ = [
    "observe_workflow_attempt",
    "validate_workflow_state",
    "validate_attempt_job_states",
]


if __name__ == "__main__":
    raise SystemExit(main())
