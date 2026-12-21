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


def _row(base_ref: object, *, head_ref: object = _BRANCH) -> dict:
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
        "head": {"ref": head_ref, "sha": "a" * 40, "repo": repo},
        "base": {"ref": base_ref, "sha": "b" * 40, "repo": repo},
    }


class _HistoryReader:
    def __init__(self, *bases: object, scope="head", heads=(_BRANCH, _BRANCH)):
        self.bases = iter(bases)
        self.heads = iter(heads)
        self.scope = scope
        self.calls = []

    def _request_json(self, method, path, *, query):
        assert method == "GET" and path == "pulls"
        self.calls.append(dict(query))
        assert query["state"] == "all"
        assert query["page"] == "1" and query["per_page"] == "100"
        if query.get("head") == f"{OWNER_LOGIN}:{_BRANCH}":
            scope = "head"
        else:
            assert query.get("base") == _BRANCH
            scope = "base"
        if scope == self.scope:
            return [deepcopy(_row(next(self.bases), head_ref=next(self.heads)))]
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
    assert len(reader.calls) == 1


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
    assert len(reader.calls) == 3
    assert reader.calls[0] == reader.calls[2]


class _ForeignRef(str):
    pass


@pytest.mark.parametrize(
    "bad", [None, 1, False, "", " ", "x/.", "x\\y", _ForeignRef("main")]
)
def test_shared_pr_identity_refuses_non_native_or_malformed_base(bad):
    with pytest.raises(ValueError, match="PR base branch"):
        _pull_identity(_row(bad), REPOSITORY)


@pytest.mark.parametrize("bad", [None, 1, False, _ForeignRef("main")])
def test_history_rejects_non_native_base(bad):
    reader = _HistoryReader(bad, bad)
    with pytest.raises(ValueError, match="PR base branch"):
        _visible_pr_history(reader, (_BRANCH,))
    assert len(reader.calls) == 1


def test_base_filtered_history_preserves_valid_foreign_branch_name():
    head = "feature/日本語"
    reader = _HistoryReader(_BRANCH, _BRANCH, scope="base", heads=(head, head))
    rows = _visible_pr_history(reader, (_BRANCH,))
    assert len(rows) == 1
    assert (rows[0]["base_branch"], rows[0]["head_branch"]) == (_BRANCH, head)
    assert (rows[0]["base_sha"], rows[0]["head_sha"]) == ("b" * 40, "a" * 40)
    assert len(reader.calls) == 4
    assert reader.calls[0] == reader.calls[2]
    assert reader.calls[1] == reader.calls[3]
    assert reader.calls[1]["base"] == _BRANCH


@pytest.mark.parametrize("scan", [1, 2])
@pytest.mark.parametrize(
    ("side", "bad", "message"),
    [
        ("base", "feature/*", "PR base branch"),
        ("base", None, "PR base branch"),
        ("base", _ForeignRef(_BRANCH), "PR base branch"),
        ("head", "feature/*", "PR head branch"),
        ("head", _ForeignRef("feature/ok"), "PR head branch"),
    ],
)
def test_base_filtered_history_validates_each_side_on_both_scans(
    scan, side, bad, message
):
    bases = [_BRANCH, _BRANCH]
    heads = ["feature/ok", "feature/ok"]
    (bases if side == "base" else heads)[scan - 1] = bad
    reader = _HistoryReader(*bases, scope="base", heads=tuple(heads))
    with pytest.raises(ValueError, match=message):
        _visible_pr_history(reader, (_BRANCH,))
    assert len(reader.calls) == 2 * scan
    assert reader.calls[-1]["base"] == _BRANCH
