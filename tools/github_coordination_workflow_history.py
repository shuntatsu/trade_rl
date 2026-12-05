"""Bounded GET-only census of visible Actions runs on one exact lease ref.

Enumerate all visible runs and each numbered attempt, not just the latest
attempt. Repeat the complete observation. This neither recovers deleted
history nor proves global quiescence, writer identity, or lease authority.
A run on an earlier HEAD needs a separate historical-source reconciliation;
never silently discard it from the current fenced census.
"""

from __future__ import annotations

import re
from typing import Any

from tools.agent_repo.coordination.leases import lease_branch_name
from tools.github_coordination_registry_snapshot import _ref_state, _repository_state
from tools.github_workflow_artifacts import _Run, _scan_artifacts
from tools.github_workflow_attempts import (
    WorkflowReadApi,
    _job_identity,
    _mapping,
    _positive_int,
    _run_identity,
    _RunIdentity,
    _scalar_text,
    _sha,
    validate_attempt_job_states,
)
from tools.github_workflow_ref_guard import (
    _valid_branch_name,
    valid_repository_full_name,
)

# GitHub's filtered workflow-run listing has a 1,000-result search bound.
# Refuse saturation rather than mistaking a capped listing for exhaustion.
_MAX_RUNS = 999
_MAX_ATTEMPTS_PER_RUN = 64
_MAX_TOTAL_ATTEMPTS = 256
_MAX_JOBS = 10_000
_MAX_TOTAL_JOBS = 50_000
_PAGE = 100
_FENCE = re.compile(
    r"agent/([A-Za-z0-9][A-Za-z0-9._-]*)/e([0-9]{4,19})-([a-z0-9]+(?:-[a-z0-9]+)*)"
)


def observe_fenced_workflow_history(
    api: WorkflowReadApi,
    *,
    repository: str,
    repository_id: int,
    repository_node_id: str,
    branch: str,
    head_sha: str,
) -> dict[str, Any]:
    """Bind two complete visible censuses to exact repo/ref/HEAD pins.

    Uses explicit attempt metadata and attempt-scoped jobs for every numbered
    attempt, even when the latest run has been rerun. Both run and head
    repositories must be the pinned repository. All attempts must be terminal.
    Artifact metadata is only the current run-scoped listing, never an
    attempt binding or a complete historical byte inventory. Latest-attempt
    observations retain the existing expired-lease HOLD consumer schema.
    """
    if not valid_repository_full_name(repository):
        raise ValueError("repository must be a native owner/name")
    _positive_int(repository_id, "repository id")
    _scalar_text(repository_node_id, "repository node id")
    match = _FENCE.fullmatch(branch) if _valid_branch_name(branch) else None
    if match is None:
        raise ValueError("expected a fenced agent branch")
    task, epoch, owner = match.groups()
    if lease_branch_name(task, int(epoch), owner) != branch:
        raise ValueError("expected a canonical fenced agent branch")
    _sha(head_sha, "fenced HEAD")

    def source() -> None:
        if _repository_state(api, repository) != (repository_id, repository_node_id):
            raise ValueError("pinned repository identity differs")
        if _ref_state(api, f"refs/heads/{branch}") != head_sha:
            raise ValueError("pinned lease branch tip differs")

    def identity(raw: Any, run_id: int) -> _RunIdentity:
        row = _mapping(raw, "run")
        for key in ("repository", "head_repository"):
            repo = _mapping(row.get(key), key)
            if (
                _positive_int(repo.get("id"), key) != repository_id
                or _scalar_text(repo.get("node_id"), key) != repository_node_id
                or type(repo.get("full_name")) is not str
                or repo["full_name"] != repository
            ):
                raise ValueError("workflow repository identity differs")
        value = _run_identity(row, run_id=run_id)
        if value.branch != branch or value.head_sha != head_sha:
            raise ValueError("workflow head differs from pinned lease source")
        if value.status != "completed":
            raise ValueError("unfinished workflow attempt requires HOLD")
        if value.attempt > _MAX_ATTEMPTS_PER_RUN:
            raise ValueError("attempt count exceeds observation bound")
        return value

    def scan_runs() -> tuple[_RunIdentity, ...]:
        rows: dict[int, _RunIdentity] = {}
        total = None
        page = 1
        while True:
            value = _mapping(
                api._request_json(
                    "GET",
                    "actions/runs",
                    query={"branch": branch, "per_page": str(_PAGE), "page": str(page)},
                ),
                "branch workflow page",
            )
            count = value.get("total_count")
            if type(count) is not int or not 0 <= count <= _MAX_RUNS:
                raise ValueError("branch run count exceeds complete-listing bound")
            if total is None:
                total = count
            remaining = total - len(rows)
            raw = value.get("workflow_runs")
            if (
                count != total
                or remaining < 0
                or type(raw) is not list
                or len(raw) != min(_PAGE, remaining)
            ):
                raise ValueError("branch workflow pagination differs")
            for item in raw:
                item = _mapping(item, "listed run")
                run_id = _positive_int(item.get("id"), "run id")
                if run_id in rows:
                    raise ValueError("duplicate visible run")
                rows[run_id] = identity(item, run_id)
            if len(rows) == total and len(raw) < _PAGE:
                if sum(r.attempt for r in rows.values()) > _MAX_TOTAL_ATTEMPTS:
                    raise ValueError("total attempt count exceeds observation bound")
                return tuple(rows[key] for key in sorted(rows))
            page += 1

    def scan_jobs(run: _RunIdentity) -> list[dict[str, Any]]:
        rows: dict[int, dict[str, Any]] = {}
        total = None
        page = 1
        while True:
            value = _mapping(
                api._request_json(
                    "GET",
                    f"actions/runs/{run.run_id}/attempts/{run.attempt}/jobs",
                    query={"per_page": str(_PAGE), "page": str(page)},
                ),
                "attempt jobs page",
            )
            count = value.get("total_count")
            if type(count) is not int or not 1 <= count <= _MAX_JOBS:
                raise ValueError("attempt job count must be bounded and nonzero")
            if total is None:
                total = count
            remaining = total - len(rows)
            raw = value.get("jobs")
            if (
                count != total
                or remaining < 0
                or type(raw) is not list
                or len(raw) != min(_PAGE, remaining)
            ):
                raise ValueError("attempt job pagination differs")
            for item in raw:
                job = _job_identity(
                    item,
                    run_id=run.run_id,
                    attempt=run.attempt,
                    branch=branch,
                    head=head_sha,
                )
                if job["id"] in rows:
                    raise ValueError("duplicate job in attempt")
                rows[job["id"]] = job
            if len(rows) == total and len(raw) < _PAGE:
                jobs = [rows[key] for key in sorted(rows)]
                validate_attempt_job_states(run.status, run.conclusion, jobs)
                return jobs
            page += 1

    def read_run(listed: _RunIdentity) -> dict[str, Any]:
        endpoint = f"actions/runs/{listed.run_id}"
        if identity(api._request_json("GET", endpoint), listed.run_id) != listed:
            raise ValueError("latest run differs from branch roster")
        attempts = []
        for number in range(1, listed.attempt + 1):
            attempt_path = f"{endpoint}/attempts/{number}"
            current = identity(api._request_json("GET", attempt_path), listed.run_id)
            if current.attempt != number or (
                number == listed.attempt and current != listed
            ):
                raise ValueError("exact numbered attempt differs")
            jobs = scan_jobs(current)
            if (
                identity(api._request_json("GET", attempt_path), listed.run_id)
                != current
            ):
                raise ValueError("attempt changed during job observation")
            attempts.append(
                {
                    "schema": "github_workflow_attempt_observation_v1",
                    "scope": "single_run_attempt",
                    "job_source": "attempt_scoped_only",
                    "run_id": current.run_id,
                    "run_attempt": number,
                    "head_branch": branch,
                    "head_sha": head_sha,
                    "status": current.status,
                    "conclusion": current.conclusion,
                    "updated_at": current.updated_at,
                    "jobs": jobs,
                    "job_count": len(jobs),
                    "workflow_activity_checked": False,
                    "task_registry_complete": False,
                    "cleanup_authorized": False,
                }
            )
        run = _Run(*listed, repository_id, repository_id)
        artifacts = _scan_artifacts(api, run)
        if identity(api._request_json("GET", endpoint), listed.run_id) != listed:
            raise ValueError("latest run changed during full observation")
        return {"run_id": listed.run_id, "attempts": attempts, "artifacts": artifacts}

    def observe() -> list[dict[str, Any]]:
        source()
        result = []
        seen_jobs: set[int] = set()
        seen_artifacts: set[int] = set()
        seen_nodes: set[str] = set()
        for listed in scan_runs():
            record = read_run(listed)
            for attempt in record["attempts"]:
                for job in attempt["jobs"]:
                    if job["id"] in seen_jobs:
                        raise ValueError("job ID repeated across attempts or runs")
                    seen_jobs.add(job["id"])
                    if len(seen_jobs) > _MAX_TOTAL_JOBS:
                        raise ValueError("total job count exceeds observation bound")
            for art in record["artifacts"]:
                if art["id"] in seen_artifacts or art["node_id"] in seen_nodes:
                    raise ValueError("artifact identity repeated across runs")
                seen_artifacts.add(art["id"])
                seen_nodes.add(art["node_id"])
            result.append(record)
        source()
        return result

    first = observe()
    second = observe()
    if second != first:
        raise ValueError("visible workflow census changed")
    latest = []
    artifact_observations = []
    for row in first:
        attempt = row["attempts"][-1]
        latest.append({k: v for k, v in attempt.items() if k != "updated_at"})
        artifact_observations.append(
            {
                "schema": "github_workflow_artifact_observation_v1",
                "repository": repository,
                "repository_id": repository_id,
                "run_id": row["run_id"],
                "run_attempt_observed": attempt["run_attempt"],
                "head_branch": branch,
                "head_sha": head_sha,
                "status": attempt["status"],
                "conclusion": attempt["conclusion"],
                "artifact_count": len(row["artifacts"]),
                "artifacts": row["artifacts"],
                "scope": "single_run_all_attempts_current_artifacts",
                "artifact_metadata_double_read": True,
                "artifact_attempt_binding_verified": False,
                "artifact_bytes_verified": False,
                "artifact_history_complete": False,
                "workflow_activity_checked": False,
                "task_registry_complete": False,
                "lease_reassignment_authorized": False,
                "cleanup_authorized": False,
            }
        )
    return {
        "schema": "fenced_visible_workflow_history_v1",
        "repository": repository,
        "repository_id": repository_id,
        "repository_node_id": repository_node_id,
        "branch": branch,
        "head_sha": head_sha,
        "run_count": len(first),
        "attempt_count": sum(len(row["attempts"]) for row in first),
        "job_count": sum(a["job_count"] for row in first for a in row["attempts"]),
        "artifact_count": sum(len(row["artifacts"]) for row in first),
        "runs": first,
        "latest_attempts": latest,
        "artifact_observations": artifact_observations,
        "visible_census_double_read": True,
        "historical_roster_complete": False,
        "artifact_history_complete": False,
        "artifact_bytes_verified": False,
        "workflow_activity_checked": False,
        "task_registry_complete": False,
        "authoritative_registry_established": False,
        "lease_reassignment_authorized": False,
        "cleanup_authorized": False,
    }


__all__ = ["observe_fenced_workflow_history"]
