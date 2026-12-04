"""Branch-wide visible workflow history is evidence, never lease authority."""

from copy import deepcopy

import pytest

from tools.github_coordination_workflow_history import observe_fenced_workflow_history

REPO = "shuntatsu/trade_rl"
NODE = "R_123"
RID = 123
BRANCH = "agent/task/e0001-agent-a"
HEAD = "a" * 40


def repo():
    return {"id": RID, "node_id": NODE, "full_name": REPO}


def run(run_id=101, attempt=2, status="completed"):
    return dict(
        id=run_id,
        run_attempt=attempt,
        head_branch=BRANCH,
        head_sha=HEAD,
        status=status,
        conclusion="success" if status == "completed" else None,
        updated_at="2026-12-04T08:00:00Z",
        repository=repo(),
        head_repository=repo(),
    )


def job(run_id, attempt):
    return dict(
        id=run_id * 100 + attempt,
        run_id=run_id,
        run_attempt=attempt,
        head_branch=BRANCH,
        head_sha=HEAD,
        name="synthetic",
        status="completed",
        conclusion="success",
    )


class Api:
    def __init__(self, fault=None, *, count=1):
        self.fault = fault
        self.runs = [run(101 + i) for i in range(count)]
        self.calls = []
        self.scans = 0
        self.ref_reads = 0
        self.repo_reads = 0
        self.job_reads = {}
        self.artifact_reads = {}

    def _request_json(self, method, suffix, *, query=None):
        assert method == "GET"
        self.calls.append((suffix, query))
        if suffix == "":
            self.repo_reads += 1
            result = repo()
            if self.fault == "repo-drift" and self.repo_reads > 1:
                result["id"] += 1
            return result
        if suffix == "git/ref/heads/" + BRANCH:
            self.ref_reads += 1
            return {
                "ref": "refs/heads/" + BRANCH,
                "object": {
                    "type": "commit",
                    "sha": "b" * 40
                    if self.fault == "ref-drift" and self.ref_reads > 1
                    else HEAD,
                },
            }
        if suffix == "actions/runs":
            assert query and query["branch"] == BRANCH and query["per_page"] == "100"
            page = int(query["page"])
            if page == 1:
                self.scans += 1
            rows = deepcopy(self.runs)
            if self.fault == "new-run" and self.scans > 1:
                rows.append(run(999))
            if self.fault == "duplicate-run":
                rows.append(deepcopy(rows[0]))
            if self.fault == "foreign-repo":
                rows[0]["head_repository"]["id"] += 1
            if self.fault == "wrong-head":
                rows[0]["head_sha"] = "b" * 40
            if self.fault == "unfinished":
                rows[0].update(status="queued", conclusion=None)
            if self.fault == "too-many":
                return {"total_count": 1000, "workflow_runs": []}
            return {
                "total_count": len(rows) + (self.fault == "incomplete-page"),
                "workflow_runs": rows[(page - 1) * 100 : page * 100],
            }
        parts = suffix.split("/")
        rid = int(parts[2])
        latest = (
            run(999)
            if self.fault == "new-run" and rid == 999 and self.scans > 1
            else deepcopy(next(x for x in self.runs if x["id"] == rid))
        )
        if len(parts) == 3:
            if self.fault == "latest-drift":
                latest["run_attempt"] += 1
            return latest
        if parts[3] == "artifacts":
            self.artifact_reads[rid] = self.artifact_reads.get(rid, 0) + 1
            if self.fault == "artifact-drift" and self.artifact_reads[rid] > 1:
                return {
                    "total_count": 1,
                    "artifacts": [
                        dict(
                            id=500,
                            node_id="A_500",
                            name="new",
                            size_in_bytes=1,
                            expired=False,
                            digest=None,
                            workflow_run={
                                "id": rid,
                                "repository_id": RID,
                                "head_repository_id": RID,
                                "head_branch": BRANCH,
                                "head_sha": HEAD,
                            },
                        )
                    ],
                }
            return {"total_count": 0, "artifacts": []}
        assert parts[3] == "attempts"
        attempt = int(parts[4])
        if len(parts) == 5:
            if self.fault == "missing-attempt" and attempt == 1:
                raise ValueError("unavailable historical attempt")
            result = run(rid, attempt)
            if self.fault == "wrong-attempt":
                result["run_attempt"] += 1
            return result
        assert parts[5] == "jobs"
        key = (rid, attempt)
        self.job_reads[key] = self.job_reads.get(key, 0) + 1
        result = job(rid, attempt)
        if self.fault == "job-drift" and self.job_reads[key] > 1:
            result["name"] = "changed"
        if self.fault == "wrong-job-attempt":
            result["run_attempt"] += 1
        if self.fault == "duplicate-job":
            result["id"] = 1
        return {"total_count": 1, "jobs": [result]}


def observe(api, **kw):
    return observe_fenced_workflow_history(
        api,
        **(
            {
                "repository": REPO,
                "repository_id": RID,
                "repository_node_id": NODE,
                "branch": BRANCH,
                "head_sha": HEAD,
            }
            | kw
        ),
    )


def test_all_attempts_and_current_artifacts_bound_to_exact_ref():
    api = Api()
    result = observe(api)
    assert result["run_count"] == 1
    assert result["attempt_count"] == 2
    assert result["job_count"] == 2
    assert [a["run_attempt"] for a in result["runs"][0]["attempts"]] == [1, 2]
    assert result["runs"][0]["artifacts"] == []
    assert result["latest_attempts"][0]["run_attempt"] == 2
    assert result["artifact_observations"][0]["run_attempt_observed"] == 2
    assert api.scans == 2
    for key in (
        "historical_roster_complete",
        "artifact_history_complete",
        "artifact_bytes_verified",
        "lease_reassignment_authorized",
        "cleanup_authorized",
    ):
        assert result[key] is False


def test_no_runs_is_only_visible_zero():
    result = observe(Api(count=0))
    assert result["run_count"] == result["attempt_count"] == 0
    assert result["historical_roster_complete"] is False


@pytest.mark.parametrize(
    "fault",
    [
        "repo-drift",
        "ref-drift",
        "new-run",
        "duplicate-run",
        "foreign-repo",
        "wrong-head",
        "unfinished",
        "too-many",
        "incomplete-page",
        "latest-drift",
        "missing-attempt",
        "wrong-attempt",
        "job-drift",
        "wrong-job-attempt",
        "duplicate-job",
        "artifact-drift",
    ],
)
def test_fails_closed(fault):
    with pytest.raises(ValueError):
        observe(Api(fault))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"branch": "main"},
        {"branch": "agent/../e0001-a"},
        {"branch": "agent/task/e0000-a"},
        {"branch": "agent/task/e00001-a"},
        {"branch": "agent/task/e0001-A"},
        {"branch": "agent/task/e0001-a--b"},
        {"head_sha": "0" * 40},
        {"repository_id": True},
        {"repository_node_id": ""},
    ],
)
def test_invalid_pins_refused_before_read(kwargs):
    api = Api()
    with pytest.raises(ValueError):
        observe(api, **kwargs)
    assert not api.calls


def test_full_first_page_requires_empty_successor():
    api = Api(count=100)
    result = observe(api)
    assert result["run_count"] == 100
    assert sum(s == "actions/runs" and q["page"] == "2" for s, q in api.calls) == 2


def test_census_remains_compatible_with_expired_lease_hold():
    from dataclasses import replace

    from tests.tools.test_github_lease_reconciliation_integration import (
        BASE,
        NOW,
        _actual_inputs,
    )
    from tools.github_lease_reconciliation import inspect_expired_lease_evidence

    snapshot, lease, inventory = _actual_inputs()
    # Bind the real reconciliation model to the synthetic wire source.
    lease = replace(lease, task_id="task", lease_branch=BRANCH, head_sha=HEAD)
    entry = snapshot.registry.entries[0]
    entry = replace(
        entry,
        status=replace(
            entry.status, task_id="task", lease_branch=BRANCH, head_sha=HEAD
        ),
    )
    registry = replace(snapshot.registry, entries=(entry,))
    snapshot = replace(
        snapshot,
        registry=registry,
        registry_digest=registry.digest(),
        repository_node_id=NODE,
    )
    for row in inventory["branches"]:
        if row["name"].startswith("agent/"):
            row["name"], row["sha"] = BRANCH, HEAD
    inventory["unfinished_workflow_branches"] = []
    result = observe(Api())
    report = inspect_expired_lease_evidence(
        snapshot,
        lease,
        inventory,
        expected_main_sha=BASE,
        attempts=result["latest_attempts"],
        artifacts=result["artifact_observations"],
        now=NOW,
    )
    assert report["sampled_run_ids"] == [101]
    assert report["decision"] == "HOLD"
    assert report["lease_reassignment_authorized"] is False
