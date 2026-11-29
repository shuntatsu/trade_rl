"""Enrollment source observations must contain strict UTF-8 scalar text."""

from __future__ import annotations

import pytest

from tools.github_coordination_enrollment_audit import _issue_state, _repository_state

REPO = "shuntatsu/trade-rl-coordination-disposable"


class _ReadApi:
    def __init__(self, row: dict[str, object], suffix: str) -> None:
        self.row = row
        self.suffix = suffix
        self.calls: list[tuple[str, str]] = []

    def _request_json(
        self, method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> object:
        self.calls.append((method, suffix))
        assert (method, suffix, query) == ("GET", self.suffix, None)
        return self.row


def _observe(field: str, value: str) -> str:
    if field == "repository node_id":
        api = _ReadApi(
            {"id": 123, "node_id": value, "full_name": REPO, "default_branch": "main"},
            "",
        )
        observed = _repository_state(api, REPO)[1]
    else:
        row: dict[str, object] = {
            "id": 456,
            "number": 1067,
            "node_id": "I_issue",
            "state": "open",
            "repository_url": f"https://api.github.com/repos/{REPO}",
            "updated_at": "2026-11-22T10:00:00Z",
        }
        row["node_id" if field == "Issue node ID" else "updated_at"] = value
        api = _ReadApi(row, "issues/1067")
        observed = _issue_state(api, REPO, 1067)[2 if field == "Issue node ID" else 3]
    assert api.calls == [("GET", api.suffix)]
    return observed


@pytest.mark.parametrize(
    "field", ["repository node_id", "Issue node ID", "Issue updated_at"]
)
@pytest.mark.parametrize("value", ["x\ud800", "x\udfff", "x\ud83d\ude00"])
def test_rejects_non_scalar_response_text(field: str, value: str) -> None:
    with pytest.raises(ValueError, match=field):
        _observe(field, value)


@pytest.mark.parametrize(
    "field", ["repository node_id", "Issue node ID", "Issue updated_at"]
)
@pytest.mark.parametrize("value", ["plain", "日本語\U0001f600"])
def test_preserves_scalar_response_text(field: str, value: str) -> None:
    assert _observe(field, value) == value
