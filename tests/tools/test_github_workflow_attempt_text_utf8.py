"""Reject non-scalar text in read-only workflow attempt evidence."""

from __future__ import annotations

import pytest

from tools.github_workflow_attempts import (
    observe_workflow_attempt,
    validate_attempt_job_states,
)


class _Reader:
    def __init__(self, updated: str, name: str) -> None:
        self.updated = updated
        self.name = name
        self.requests: list[str] = []

    def _request_json(
        self, method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> object:
        assert method == "GET"
        self.requests.append(suffix)
        identity = {"head_branch": "main", "head_sha": "a" * 40}
        state = {"status": "completed", "conclusion": "success"}
        if suffix == "actions/runs/1":
            return {
                **identity,
                **state,
                "id": 1,
                "run_attempt": 1,
                "updated_at": self.updated,
            }
        assert suffix == "actions/runs/1/attempts/1/jobs"
        assert query == {"per_page": "100", "page": "1"}
        return {
            "total_count": 1,
            "jobs": [
                {
                    **identity,
                    **state,
                    "id": 2,
                    "run_id": 1,
                    "run_attempt": 1,
                    "name": self.name,
                }
            ],
        }


@pytest.mark.parametrize("bad", ["x\ud800", "\udfff", "\ud83d\ude00"])
def test_non_scalar_run_update_rejected_before_jobs(bad: str) -> None:
    reader = _Reader(bad, "test")
    with pytest.raises(ValueError, match="workflow update time"):
        observe_workflow_attempt(reader, run_id=1)
    assert reader.requests == ["actions/runs/1"]


@pytest.mark.parametrize("bad", ["x\ud800", "\udfff", "\ud83d\ude00"])
def test_non_scalar_job_name_rejected(bad: str) -> None:
    reader = _Reader("2026-11-29T00:00:00Z", bad)
    with pytest.raises(ValueError, match="job name"):
        observe_workflow_attempt(reader, run_id=1)
    assert reader.requests == ["actions/runs/1", "actions/runs/1/attempts/1/jobs"]


@pytest.mark.parametrize("bad", ["x\ud800", "\udfff", "\ud83d\ude00"])
def test_direct_job_validator_rejects_non_scalar_name(bad: str) -> None:
    with pytest.raises(ValueError, match="job name"):
        validate_attempt_job_states(
            "completed",
            "success",
            [{"name": bad, "status": "completed", "conclusion": "success"}],
        )


@pytest.mark.parametrize("name", ["test", "日本語😀"])
def test_valid_scalar_job_name_preserved(name: str) -> None:
    reader = _Reader("2026-11-29T00:00:00Z", name)
    report = observe_workflow_attempt(reader, run_id=1)
    assert report["jobs"][0]["name"] == name
    assert report["cleanup_authorized"] is False
    assert report["task_registry_complete"] is False
    validate_attempt_job_states("completed", "success", report["jobs"])
