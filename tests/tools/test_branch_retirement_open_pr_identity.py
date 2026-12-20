"""Synthetic open-PR identity oracles for canonical branch retirement."""

from __future__ import annotations

import io
import json
import urllib.parse
import urllib.request

import pytest

from tools.branch_hygiene import (
    BranchInfo,
    GitHubApi,
    MergedPullRequestSource,
    apply_merged_retirement,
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
        {"repo": {"full_name": "./."}},
        {"repo": {"full_name": "../.."}},
        {"repo": {"full_name": "other/."}},
        {"repo": {"full_name": "../fork"}},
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
        {"sha": "B" * 40},
        {"sha": "b" * 39},
        {"sha": "b" * 41},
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


@pytest.mark.parametrize("name", [_REPO, "SHUNTATSU/Trade_RL"])
def test_nondefault_base_is_protected_independently_of_fork_head(monkeypatch, name):
    api = _api(
        monkeypatch,
        {"repo": {"full_name": "other/fork"}},
        base_fields={"ref": _BRANCH, "sha": _SOURCE, "repo": {"full_name": name}},
    )
    result = plan_merged_retirement(
        (BranchInfo("main", _MAIN, False), BranchInfo(_BRANCH, _SOURCE, False)),
        default_branch="main",
        open_pull_request_refs=api.open_pull_request_refs(),
        active_workflow_branches=frozenset(),
        reachable_from_main=frozenset((_MAIN, _SOURCE)),
        merged_pr_sources=(MergedPullRequestSource(_BRANCH, _SOURCE),),
    )
    assert (
        next(item for item in result if item.branch.name == _BRANCH).reason
        == "open-pr-ref"
    )


@pytest.mark.parametrize(
    "name",
    [
        None,
        7,
        "",
        "shuntatsu//trade_rl",
        "shuntatsu/trade_rl ",
        "\u017fhuntatsu/trade_rl",
        "other/fork",
    ],
)
def test_invalid_base_repository_aborts(monkeypatch, name):
    api = _api(monkeypatch, {"repo": None}, base_fields={"repo": {"full_name": name}})
    with pytest.raises(RuntimeError, match="base repository does not match target"):
        api.open_pull_request_refs()


@pytest.mark.parametrize(
    "case",
    [
        "local-head",
        "malformed-head",
        "mixed-case-base",
        "foreign-head",
        "stable-full-page",
        "reordered",
        "malformed-page",
        "duplicate-number",
        "backward-shift",
        "ref-drift",
        "missing-number",
        "boolean-number",
        "wrong-state",
        "dot-head",
    ],
)
def test_retirement_revalidates_second_open_pr_page_at_transport_boundary(
    monkeypatch, case
):
    """Exercise HTTP pagination and retirement admission with fake I/O only."""
    api = GitHubApi(
        repository=_REPO, token="synthetic", api_url="https://api.github.test"
    )
    branches = [BranchInfo("main", _MAIN, False), BranchInfo(_BRANCH, _SOURCE, False)]
    preview = plan_merged_retirement(
        tuple(branches),
        default_branch="main",
        open_pull_request_refs=(),
        active_workflow_branches=frozenset(),
        reachable_from_main=frozenset((_MAIN, _SOURCE)),
        merged_pr_sources=(MergedPullRequestSource(_BRANCH, _SOURCE),),
    )

    def row(number, *, head_repo="other/fork", base_repo=_REPO, base_ref="main"):
        return {
            "number": number,
            "state": "open",
            "head": {"ref": _BRANCH, "sha": _SOURCE, "repo": {"full_name": head_repo}},
            "base": {
                "ref": base_ref,
                "sha": _SOURCE if base_ref == _BRANCH else _MAIN,
                "repo": {"full_name": base_repo},
            },
        }

    last = row(101)
    if case == "duplicate-number":
        last = row(100)
    elif case == "missing-number":
        del last["number"]
    elif case == "boolean-number":
        last["number"] = True
    elif case == "wrong-state":
        last["state"] = "closed"
    elif case == "backward-shift":
        last["head"]["repo"] = {"full_name": _REPO}
    elif case == "local-head":
        last["head"]["repo"] = {"full_name": "SHUNTATSU/Trade_RL"}
    elif case == "malformed-head":
        del last["head"]["repo"]
    elif case == "dot-head":
        last["head"]["repo"] = {"full_name": "../.."}
    elif case == "mixed-case-base":
        last = row(101, base_repo="SHUNTATSU/Trade_RL", base_ref=_BRANCH)
    closed = row(102, head_repo=_REPO)
    closed.update(state="closed", merged_at="2026-11-01T00:00:00Z")
    requests = []
    deletion_calls = []

    def fake_urlopen(self, request, *, timeout):
        url = urllib.parse.urlsplit(request.full_url)
        query = urllib.parse.parse_qs(url.query)
        assert url.scheme == "https" and url.netloc == "api.github.test"
        assert request.get_method() == "GET" and timeout == 30
        assert request.get_header("Authorization") == "Bearer synthetic"
        assert query["per_page"] == ["100"]
        page = int(query["page"][0])
        suffix = url.path.removeprefix(f"/repos/{_REPO}/")
        requests.append(
            (suffix, query.get("state", query.get("status", [None]))[0], page)
        )
        if suffix == "branches":
            assert page == 1
            payload = [
                {"name": b.name, "commit": {"sha": b.sha}, "protected": b.protected}
                for b in branches
            ]
        elif suffix == "pulls" and query["state"] == ["closed"]:
            assert page == 1
            payload = [closed]
        elif suffix == "pulls" and query["state"] == ["open"]:
            assert page in (1, 2)
            scan = requests.count(("pulls", "open", 1))
            if case == "backward-shift":
                # PR 1 closes between page reads; local PR 101 moves to page 1.
                payload = (
                    [row(i) for i in range(1, 101)]
                    if scan == 1 and page == 1
                    else [row(i) for i in range(2, 101)] + [last]
                    if page == 1
                    else []
                )
            elif case == "ref-drift" and scan > 1 and page == 2:
                payload = [row(101, head_repo=_REPO)]
            elif case == "stable-full-page":
                payload = [row(i) for i in range(1, 101)] if page == 1 else []
            elif case == "reordered" and scan > 1:
                payload = [row(i) for i in range(101, 1, -1)] if page == 1 else [row(1)]
            else:
                payload = (
                    [row(i) for i in range(1, 101)]
                    if page == 1
                    else (
                        [last] if case != "malformed-page" else {"unexpected": "object"}
                    )
                )
        elif suffix == "actions/runs":
            assert page == 1
            payload = {"total_count": 0, "workflow_runs": []}
        else:
            pytest.fail(f"unexpected HTTP request: {url.path}")
        return io.BytesIO(json.dumps(payload).encode())

    def record_deletion(batch):
        deletion_calls.append(tuple(batch))
        assert tuple(batch) == (BranchInfo(_BRANCH, _SOURCE, False),)
        branches.remove(batch[0])

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", fake_urlopen)
    monkeypatch.setattr(api, "delete_branches_with_leases", record_deletion)

    def apply():
        return apply_merged_retirement(
            api,
            preview,
            default_branch="main",
            expected_main_sha=_MAIN,
            reachable_from_main=frozenset((_MAIN, _SOURCE)),
        )

    if case in {"foreign-head", "stable-full-page", "reordered"}:
        assert apply() == (_BRANCH,)
        assert deletion_calls == [(BranchInfo(_BRANCH, _SOURCE, False),)]
        assert branches == [BranchInfo("main", _MAIN, False)]
        assert requests.count(("branches", None, 1)) == 3
    else:
        expected = {
            "local-head": "PR/workflow/protection changed before retirement",
            "mixed-case-base": "PR/workflow/protection changed before retirement",
            "malformed-head": "pull request head repository is missing",
            "malformed-page": "GitHub API pulls did not return a list",
            "duplicate-number": "duplicate open pull request number",
            "backward-shift": "open pull request roster changed during pagination",
            "ref-drift": "open pull request roster changed during pagination",
            "missing-number": "open pull request number is malformed",
            "boolean-number": "open pull request number is malformed",
            "wrong-state": "open pull request roster is malformed",
            "dot-head": "pull request head repository name is malformed",
        }[case]
        with pytest.raises(RuntimeError, match=f"^{expected}$"):
            apply()
        assert deletion_calls == []
        assert branches == [
            BranchInfo("main", _MAIN, False),
            BranchInfo(_BRANCH, _SOURCE, False),
        ]
    assert [item for item in requests if item[1] == "open"] == [
        ("pulls", "open", 1),
        ("pulls", "open", 2),
    ] * (
        2
        if case
        in {
            "foreign-head",
            "stable-full-page",
            "reordered",
            "backward-shift",
            "ref-drift",
            "local-head",
            "mixed-case-base",
        }
        else 1
    )
