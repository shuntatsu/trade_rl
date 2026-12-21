from __future__ import annotations

from copy import deepcopy

import pytest

from tools.github_coordination_cooperative_bootstrap import (
    OWNER_LOGIN,
    REPOSITORY,
    REPOSITORY_ID,
    REPOSITORY_NODE_ID,
)
from tools.github_coordination_cooperative_rollover_http import _visible_pr_history
from tools.github_work_inventory import _pull_identity

_BRANCH = "agent/task/e0001-shuntatsu"


def _row(base_ref: str) -> dict:
    repo = {
        "full_name": REPOSITORY,
        "id": REPOSITORY_ID,
        "node_id": REPOSITORY_NODE_ID,
    }
    return {
        "number": 123,
        "id": 456,
        "node_id": "PR_test",
        "state": "closed",
        "closed_at": "2026-12-01T00:00:00Z",
        "updated_at": "2026-12-01T00:00:00Z",
        "merged_at": None,
        "head": {"ref": _BRANCH, "sha": "a" * 40, "repo": repo},
        "base": {"ref": base_ref, "sha": "b" * 40, "repo": repo},
    }


class _HistoryReader:
    def __init__(self, *bases: str):
        self.bases = iter(bases)
        self.calls = []

    def _request_json(self, method, path, *, query):
        assert method == "GET" and path == "pulls"
        self.calls.append(dict(query))
        assert query["state"] == "all"
        assert query["page"] == "1" and query["per_page"] == "100"
        if query.get("head") == f"{OWNER_LOGIN}:{_BRANCH}":
            return [deepcopy(_row(next(self.bases)))]
        assert query.get("base") == _BRANCH
        return []


@pytest.mark.parametrize(
    "bad",
    [
        "bad ref",
        "feature/*",
        "foo/../bar",
        "x.lock",
        "foo//bar",
        "x\ud800",
        "foo@{bar",
        "foo.",
    ],
)
def test_history_rejects_malformed_base_on_head_filtered_read(bad):
    reader = _HistoryReader(bad, bad)
    with pytest.raises(ValueError, match="PR base branch"):
        _visible_pr_history(reader, (_BRANCH,))


@pytest.mark.parametrize("valid", ["main", "release/日本語"])
def test_history_preserves_valid_base_identity(valid):
    reader = _HistoryReader(valid, valid)
    assert _visible_pr_history(reader, (_BRANCH,)) == [
        {
            "number": 123,
            "id": 456,
            "node_id": "PR_test",
            "head_repository": REPOSITORY.casefold(),
            "head_branch": _BRANCH,
            "head_sha": "a" * 40,
            "base_branch": valid,
            "base_sha": "b" * 40,
            "closed_at": "2026-12-01T00:00:00Z",
            "merged_at": None,
            "updated_at": "2026-12-01T00:00:00Z",
        }
    ]
    assert len(reader.calls) == 4


def test_history_rejects_malformed_base_during_readback():
    reader = _HistoryReader("main", "foo/*")
    with pytest.raises(ValueError, match="PR base branch"):
        _visible_pr_history(reader, (_BRANCH,))


@pytest.mark.parametrize("bad", [None, 1, False, "", " ", "x/.", "x\\y"])
def test_shared_pr_identity_refuses_non_native_or_malformed_base(bad):
    with pytest.raises(ValueError, match="PR base branch"):
        _pull_identity(_row(bad), REPOSITORY)
