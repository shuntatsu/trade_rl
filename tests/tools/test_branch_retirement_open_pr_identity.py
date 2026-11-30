"""Synthetic open-PR identity oracles for canonical branch retirement."""

from __future__ import annotations

import pytest

from tools.branch_hygiene import (
    BranchInfo,
    GitHubApi,
    MergedPullRequestSource,
    plan_merged_retirement,
)

_REPO = "shuntatsu/trade_rl"
_MAIN = "a" * 40
_SOURCE = "b" * 40
_BRANCH = "fix/synthetic"


def _api(
    monkeypatch: pytest.MonkeyPatch,
    fields: dict[str, object],
    *,
    base_fields: dict[str, object] | None = None,
    additional_heads: tuple[dict[str, object], ...] = (),
) -> GitHubApi:
    api = GitHubApi(
        repository=_REPO, token="synthetic", api_url="https://api.github.test"
    )
    payload = [
        {
            "number": 123 + index,
            "state": "open",
            "head": {"ref": _BRANCH, "sha": _SOURCE, **head_fields},
            "base": {
                "ref": "main",
                "sha": _MAIN,
                "repo": {"full_name": _REPO},
                **(base_fields or {}),
            },
        }
        for index, head_fields in enumerate((fields, *additional_heads))
    ]

    def fake_pages(suffix: str, *, state: str | None = None) -> list[dict]:
        assert suffix == "pulls" and state == "open"
        return payload

    monkeypatch.setattr(api, "_list_pages", fake_pages)
    return api


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"repo": 7},
        {"repo": {}},
        {"repo": {"full_name": None}},
        {"repo": {"full_name": ""}},
        {"repo": {"full_name": " \t"}},
        {"repo": {"full_name": "shuntatsu/trade_rl "}},
        {"repo": {"full_name": "shuntatsu//trade_rl"}},
        {"repo": {"full_name": "\u017fhuntatsu/trade_rl"}},
    ],
)
def test_incomplete_open_head_repository_aborts(
    monkeypatch: pytest.MonkeyPatch,
    fields: dict[str, object],
) -> None:
    with pytest.raises(RuntimeError, match="head repository"):
        _api(monkeypatch, fields).open_pull_request_refs()


@pytest.mark.parametrize(
    ("repo", "expected"),
    [
        ({"full_name": _REPO}, "keep"),
        ({"full_name": "SHUNTATSU/Trade_RL"}, "keep"),
        ({"full_name": "other/fork"}, "delete"),
        (None, "delete"),
    ],
)
def test_open_pr_identity_protects_only_local_head(
    monkeypatch: pytest.MonkeyPatch,
    repo: object,
    expected: str,
) -> None:
    api = _api(monkeypatch, {"repo": repo})
    result = plan_merged_retirement(
        (BranchInfo("main", _MAIN, False), BranchInfo(_BRANCH, _SOURCE, False)),
        default_branch="main",
        open_pull_request_refs=api.open_pull_request_refs(),
        active_workflow_branches=frozenset(),
        reachable_from_main=frozenset((_MAIN, _SOURCE)),
        merged_pr_sources=(MergedPullRequestSource(_BRANCH, _SOURCE),),
    )
    candidate = next(item for item in result if item.branch.name == _BRANCH)
    assert candidate.action == expected
    assert candidate.reason == (
        "open-pr-ref" if expected == "keep" else "exact-merged-pr-in-main"
    )


def test_apply_rechecks_head_repository_before_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.branch_hygiene import apply_merged_retirement

    api = _api(monkeypatch, {})
    branches = (BranchInfo("main", _MAIN, False), BranchInfo(_BRANCH, _SOURCE, False))
    sources = (MergedPullRequestSource(_BRANCH, _SOURCE),)
    reachable = frozenset((_MAIN, _SOURCE))
    preview = plan_merged_retirement(
        branches,
        default_branch="main",
        open_pull_request_refs=(),
        active_workflow_branches=frozenset(),
        reachable_from_main=reachable,
        merged_pr_sources=sources,
    )
    calls: list[object] = []
    monkeypatch.setattr(api, "branches", lambda: branches)
    monkeypatch.setattr(api, "merged_pr_source_refs", lambda: sources)
    monkeypatch.setattr(api, "active_workflow_branch_names", frozenset)
    monkeypatch.setattr(api, "delete_branches_with_leases", calls.append)
    with pytest.raises(RuntimeError, match="head repository"):
        apply_merged_retirement(
            api,
            preview,
            default_branch="main",
            expected_main_sha=_MAIN,
            reachable_from_main=reachable,
        )
    assert calls == []


@pytest.mark.parametrize(
    "fields",
    [
        {"ref": ""},
        {"ref": "fix//synthetic"},
        {"ref": "fix/synthetic "},
        {"ref": "fix/\ud800"},
        {"ref": 123},
        {"sha": ""},
        {"sha": "0" * 40},
        {"sha": "G" * 40},
        {"sha": None},
    ],
)
@pytest.mark.parametrize("side", ["head", "base"])
def test_malformed_local_ref_aborts_stale_preview(
    monkeypatch: pytest.MonkeyPatch,
    fields: dict[str, object],
    side: str,
) -> None:
    from tools.branch_hygiene import apply_merged_retirement

    # A local PR was created after the retirement preview. An invalid
    # ref observation cannot authorize deletion of the old merged source.
    api = _api(
        monkeypatch,
        {
            "repo": {"full_name": _REPO if side == "head" else "other/fork"},
            **(fields if side == "head" else {}),
        },
        base_fields=(
            {"ref": _BRANCH, "sha": _SOURCE, **fields} if side == "base" else None
        ),
    )
    branches = (BranchInfo("main", _MAIN, False), BranchInfo(_BRANCH, _SOURCE, False))
    sources = (MergedPullRequestSource(_BRANCH, _SOURCE),)
    reachable = frozenset((_MAIN, _SOURCE))
    preview = plan_merged_retirement(
        branches,
        default_branch="main",
        open_pull_request_refs=(),
        active_workflow_branches=frozenset(),
        reachable_from_main=reachable,
        merged_pr_sources=sources,
    )
    calls: list[object] = []
    monkeypatch.setattr(api, "branches", lambda: branches)
    monkeypatch.setattr(api, "merged_pr_source_refs", lambda: sources)
    monkeypatch.setattr(api, "active_workflow_branch_names", frozenset)
    monkeypatch.setattr(api, "delete_branches_with_leases", calls.append)
    with pytest.raises(RuntimeError) as error:
        apply_merged_retirement(
            api,
            preview,
            default_branch="main",
            expected_main_sha=_MAIN,
            reachable_from_main=reachable,
        )
    assert calls == []
    assert str(error.value) == f"pull request {side} ref has an invalid shape"


@pytest.mark.parametrize(
    "heads",
    [
        (
            {"repo": {"full_name": "other/fork"}},
            {"repo": {"full_name": "SHUNTATSU/Trade_RL"}},
        ),
        (
            {"repo": {"full_name": "SHUNTATSU/Trade_RL"}},
            {"repo": {"full_name": "other/fork"}},
        ),
        ({"repo": {"full_name": _REPO}},),
    ],
)
def test_apply_rechecks_new_local_open_pr(
    monkeypatch: pytest.MonkeyPatch,
    heads: tuple[dict[str, object], ...],
) -> None:
    from tools.branch_hygiene import apply_merged_retirement

    api = _api(monkeypatch, heads[0], additional_heads=heads[1:])
    branches = (BranchInfo("main", _MAIN, False), BranchInfo(_BRANCH, _SOURCE, False))
    sources = (MergedPullRequestSource(_BRANCH, _SOURCE),)
    reachable = frozenset((_MAIN, _SOURCE))
    preview = plan_merged_retirement(
        branches,
        default_branch="main",
        open_pull_request_refs=(),
        active_workflow_branches=frozenset(),
        reachable_from_main=reachable,
        merged_pr_sources=sources,
    )
    calls: list[object] = []
    monkeypatch.setattr(api, "branches", lambda: branches)
    monkeypatch.setattr(api, "merged_pr_source_refs", lambda: sources)
    monkeypatch.setattr(api, "active_workflow_branch_names", frozenset)
    monkeypatch.setattr(api, "delete_branches_with_leases", calls.append)
    with pytest.raises(
        RuntimeError, match="PR/workflow/protection changed before retirement"
    ):
        apply_merged_retirement(
            api,
            preview,
            default_branch="main",
            expected_main_sha=_MAIN,
            reachable_from_main=reachable,
        )
    assert calls == []
