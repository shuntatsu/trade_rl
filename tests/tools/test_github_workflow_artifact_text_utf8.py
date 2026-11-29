"""Reject non-scalar identity text before publishing artifact observations."""

from __future__ import annotations

import pytest

from tools.github_workflow_artifacts import observe_workflow_artifacts

REPOSITORY = "owner/example"
RUN = "actions/runs/1"
ARTIFACTS = f"{RUN}/artifacts"


class Reader:
    def __init__(self) -> None:
        self.repo: dict[str, object] = {
            "full_name": REPOSITORY,
            "id": 2,
            "node_id": "R_2",
        }
        self.run: dict[str, object] = {
            "id": 1,
            "run_attempt": 1,
            "head_branch": "main",
            "head_sha": "a" * 40,
            "status": "completed",
            "conclusion": "success",
            "updated_at": "2026-11-29T00:00:00Z",
            "repository": {"id": 2},
            "head_repository": {"id": 2},
        }
        self.artifact: dict[str, object] = {
            "id": 3,
            "node_id": "A_3",
            "name": "evidence",
            "size_in_bytes": 100,
            "expired": False,
            "digest": None,
            "workflow_run": {
                "id": 1,
                "repository_id": 2,
                "head_repository_id": 2,
                "head_branch": "main",
                "head_sha": "a" * 40,
            },
        }
        self.calls: list[str] = []

    def _request_json(
        self, method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> object:
        assert method == "GET"
        self.calls.append(suffix)
        if suffix == "":
            return self.repo.copy()
        if suffix == RUN:
            return self.run.copy()
        assert suffix == ARTIFACTS
        assert query == {"per_page": "100", "page": "1"}
        return {"total_count": 1, "artifacts": [self.artifact.copy()]}


def observe(reader: Reader) -> dict[str, object]:
    return observe_workflow_artifacts(reader, expected_repository=REPOSITORY, run_id=1)


@pytest.mark.parametrize("bad", ["x\ud800", "\udfff", "\ud83d\ude00"])
@pytest.mark.parametrize(
    ("record", "key", "message", "calls"),
    [
        ("repo", "node_id", "repository node id", [""]),
        ("run", "updated_at", "run updated_at", ["", RUN]),
        ("artifact", "node_id", "artifact node_id", ["", RUN, ARTIFACTS]),
        ("artifact", "name", "artifact name", ["", RUN, ARTIFACTS]),
    ],
)
def test_non_scalar_artifact_evidence_refused(
    bad: str, record: str, key: str, message: str, calls: list[str]
) -> None:
    reader = Reader()
    getattr(reader, record)[key] = bad
    with pytest.raises(ValueError, match=message):
        observe(reader)
    assert reader.calls == calls


@pytest.mark.parametrize("text", ["evidence", "日本語\U0001f600", "e\u0301"])
def test_scalar_artifact_evidence_preserves_text_and_authority(text: str) -> None:
    reader = Reader()
    reader.repo["node_id"] = text
    reader.artifact["node_id"] = text
    reader.artifact["name"] = text
    report = observe(reader)
    assert report["artifacts"] == [
        {
            "id": 3,
            "node_id": text,
            "name": text,
            "size_in_bytes": 100,
            "expired": False,
            "digest": None,
        }
    ]
    assert report["artifact_metadata_double_read"] is True
    for flag in (
        "artifact_attempt_binding_verified",
        "artifact_bytes_verified",
        "artifact_history_complete",
        "workflow_activity_checked",
        "task_registry_complete",
        "lease_reassignment_authorized",
        "cleanup_authorized",
    ):
        assert report[flag] is False
    assert reader.calls == ["", RUN, ARTIFACTS, ARTIFACTS, RUN, ""]
