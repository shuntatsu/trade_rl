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


_MISSING_TIMESTAMP = object()


class _ForeignTimestamp(str):
    pass


class _TimestampReader(_HistoryReader):
    def __init__(self, field, first, second, *, scope):
        bases = ("main", "main") if scope == "head" else (_BRANCH, _BRANCH)
        super().__init__(*bases, scope=scope)
        self.field = field
        self.values = iter((first, second))

    def _request_json(self, method, path, *, query):
        rows = super()._request_json(method, path, query=query)
        for row in rows:
            value = next(self.values)
            if value is _MISSING_TIMESTAMP:
                del row[self.field]
            else:
                row[self.field] = value
        return rows


@pytest.mark.parametrize("scope", ["head", "base"])
@pytest.mark.parametrize("scan", [1, 2])
@pytest.mark.parametrize("field", ["closed_at", "merged_at", "updated_at"])
@pytest.mark.parametrize(
    "bad",
    [
        "not-a-time",
        "2026-02-30T00:00:00Z",
        "2026-12-01T24:00:00Z",
        "2026-12-01T00:00:00+00:00",
        "2026-12-01T00:00:00.000Z",
        "2026-12-01 00:00:00Z",
        "2026-12-01T00:00:00Z\n",
        "２０２６-12-01T00:00:00Z",
        "0000-01-01T00:00:00Z",
        "2025-02-29T00:00:00Z",
        "2026-13-01T00:00:00Z",
        "2026-12-31T23:59:60Z",
        "",
        1,
        False,
        _ForeignTimestamp("2026-12-01T00:00:00Z"),
    ],
)
def test_history_rejects_noncanonical_pr_timestamp(scope, scan, field, bad):
    good = "2026-12-01T00:00:00Z"
    # A malformed first observation must fail even when the second agrees.
    # A malformed second observation must fail at ingestion, not generic drift.
    first = bad if scan == 1 else good
    reader = _TimestampReader(field, first, bad, scope=scope)
    with pytest.raises(ValueError, match=rf"PR {field}.*UTC seconds"):
        _visible_pr_history(reader, (_BRANCH,))
    assert len(reader.calls) == 2 * scan - (scope == "head")


@pytest.mark.parametrize("scope", ["head", "base"])
@pytest.mark.parametrize("field", ["closed_at", "merged_at", "updated_at"])
def test_history_preserves_canonical_pr_timestamp_bytes(scope, field):
    value = "2024-02-29T23:59:59Z"
    reader = _TimestampReader(field, value, value, scope=scope)
    rows = _visible_pr_history(reader, (_BRANCH,))
    assert len(rows) == 1 and rows[0][field] == value
    assert type(rows[0][field]) is str
    assert len(reader.calls) == 4


@pytest.mark.parametrize("scope", ["head", "base"])
def test_history_preserves_explicit_unmerged_null(scope):
    reader = _TimestampReader("merged_at", None, None, scope=scope)
    rows = _visible_pr_history(reader, (_BRANCH,))
    assert len(rows) == 1 and rows[0]["merged_at"] is None
    assert len(reader.calls) == 4


@pytest.mark.parametrize("scope", ["head", "base"])
@pytest.mark.parametrize("scan", [1, 2])
@pytest.mark.parametrize("field", ["closed_at", "updated_at"])
@pytest.mark.parametrize("bad", [None, _MISSING_TIMESTAMP], ids=["null", "missing"])
def test_history_rejects_null_or_missing_required_timestamp(scope, scan, field, bad):
    first = bad if scan == 1 else "2026-12-01T00:00:00Z"
    reader = _TimestampReader(field, first, bad, scope=scope)
    with pytest.raises(ValueError, match=rf"PR {field}.*UTC seconds"):
        _visible_pr_history(reader, (_BRANCH,))
    assert len(reader.calls) == 2 * scan - (scope == "head")


@pytest.mark.parametrize("scope", ["head", "base"])
@pytest.mark.parametrize("scan", [1, 2])
def test_history_rejects_missing_merged_at(scope, scan):
    first = _MISSING_TIMESTAMP if scan == 1 else None
    reader = _TimestampReader("merged_at", first, _MISSING_TIMESTAMP, scope=scope)
    with pytest.raises(ValueError, match="historical PR merged_at missing"):
        _visible_pr_history(reader, (_BRANCH,))
    assert len(reader.calls) == 2 * scan - (scope == "head")
