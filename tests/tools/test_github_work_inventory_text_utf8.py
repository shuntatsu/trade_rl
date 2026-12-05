"""Reject non-scalar Unicode at read-only work inventory Issue boundaries."""

from __future__ import annotations

import pytest

from tools.github_work_inventory import _comment_snapshot, _issue_identity


def _issue() -> dict[str, object]:
    return {
        "number": 1057,
        "id": 123456,
        "node_id": "I_TEST_1057",
        "repository_url": "https://api.github.com/repos/owner/repo",
        "state": "open",
        "comments": 1,
        "updated_at": "2026-11-29T00:00:00Z",
    }


class _CommentReader:
    repository = "owner/repo"

    def __init__(self, row: dict[str, object]) -> None:
        self.row = row

    def issue_comments(self, issue_number: int) -> list[dict[str, object]]:
        assert issue_number == 1057
        return [self.row]


def _comment() -> dict[str, object]:
    return {
        "id": 123,
        "issue_url": "https://api.github.com/repos/owner/repo/issues/1057",
        "user": {"id": 456},
        "body": "normal",
        "updated_at": "2026-11-29T00:00:00Z",
    }


@pytest.mark.parametrize("field", ["node_id", "updated_at"])
@pytest.mark.parametrize("text", ["x\ud800", "x\udfff", "\ud83d\ude00"])
def test_issue_identity_rejects_non_scalar_text(field: str, text: str) -> None:
    row = _issue()
    row[field] = text
    with pytest.raises(ValueError):
        _issue_identity(row, "owner/repo")


@pytest.mark.parametrize("field", ["body", "updated_at"])
@pytest.mark.parametrize("text", ["x\ud800", "x\udfff", "\ud83d\ude00"])
def test_comment_snapshot_rejects_non_scalar_text(field: str, text: str) -> None:
    row = _comment()
    row[field] = text
    with pytest.raises(ValueError, match="body or updated_at is malformed"):
        _comment_snapshot(_CommentReader(row), 1057, 1)  # type: ignore[arg-type]


def test_issue_identity_preserves_scalar_text() -> None:
    row = _issue()
    row["node_id"] = "ID_日本\U0001f600"
    row["updated_at"] = "時刻\U0001f600"
    assert _issue_identity(row, "owner/repo") == (
        1057,
        123456,
        "ID_日本\U0001f600",
        "open",
        1,
        "時刻\U0001f600",
    )


@pytest.mark.parametrize("body", ["", "  ", "日本\U0001f600\n二行目"])
def test_comment_snapshot_preserves_scalar_text(body: str) -> None:
    row = _comment()
    row["body"] = body
    row["updated_at"] = "時刻\U0001f600"
    result = _comment_snapshot(_CommentReader(row), 1057, 1)  # type: ignore[arg-type]
    assert result == ((123, 456, body, "時刻\U0001f600"),)
