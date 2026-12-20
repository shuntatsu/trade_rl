from __future__ import annotations

from dataclasses import dataclass

import pytest

from tools.branch_hygiene import (
    BranchInfo,
    MergedPullRequestSource,
    OpenPullRequestRefs,
    apply_merged_retirement,
    plan_merged_retirement,
)

A = "a" * 40
B = "b" * 40
C = "c" * 40
D = "d" * 40
E = "e" * 40


def _refs(name: str = "feature/open", sha: str = C) -> OpenPullRequestRefs:
    return OpenPullRequestRefs(name, sha, "main", A)


def test_only_main_ancestors_without_current_owners_are_eligible() -> None:
    branches = (
        BranchInfo("main", A, False),
        BranchInfo("feature/integrated", B, False),
        BranchInfo("feature/open", C, False),
        BranchInfo("feature/unfinished-ci", B, False),
        BranchInfo("feature/divergent", D, False),
        BranchInfo("feature/protected", B, True),
        BranchInfo("research/integrated", B, False),
        BranchInfo("provenance/branch-retention", B, False),
        BranchInfo("infra/retained", B, False),
    )
    decisions = plan_merged_retirement(
        branches,
        default_branch="main",
        open_pull_request_refs=(_refs(),),
        active_workflow_branches=frozenset({"feature/unfinished-ci"}),
        reachable_from_main=frozenset({A, B, C}),
        merged_pr_sources=(MergedPullRequestSource("feature/integrated", B),),
    )
    by_name = {item.branch.name: item for item in decisions}
    assert {item.branch.name for item in decisions if item.action == "delete"} == {
        "feature/integrated"
    }
    assert by_name["feature/open"].reason == "open-pr-ref"
    assert by_name["feature/unfinished-ci"].reason == "active-workflow"
    assert by_name["feature/divergent"].reason == "not-in-main-history"
    assert by_name["research/integrated"].action == "keep"
    assert by_name["infra/retained"].action == "keep"


@pytest.mark.parametrize(
    "branch_name",
    (
        "fix/m1-target-sizing-representability-20261106",
        "fix/m1-order-intent-notional-underflow-20261106",
        "fix/m1-liquidity-zero-notional-20261106",
        "fix/m1-bookstate-strict-underflow-atomicity-20261106",
        "fix/m1-carry-cashflow-underflow-20261106",
        "fix/windows-job-child-pid-marker-20261105",
        "fix/issue1112-m1-audit-20261123",
        "fix/issue1112-junit-nested-counts-20261124",
    ),
)
def test_m1_merged_source_refs_are_preserved(branch_name: str) -> None:
    branch = BranchInfo(branch_name, B, False)
    decisions = plan_merged_retirement(
        (BranchInfo("main", A, False), branch),
        default_branch="main",
        open_pull_request_refs=(),
        active_workflow_branches=frozenset(),
        reachable_from_main=frozenset({A, B}),
        merged_pr_sources=(MergedPullRequestSource(branch_name, B),),
    )
    result = next(item for item in decisions if item.branch.name == branch_name)
    assert result.action == "keep"
    assert result.reason == "m1-source-preservation"


@pytest.mark.parametrize(
    "invalid",
    [
        (BranchInfo("main", A, False), BranchInfo("main", B, False)),
        (BranchInfo("feature/a", A, False),),
        (BranchInfo("main", "no-sha", False),),
    ],
)
def test_missing_duplicate_or_malformed_main_inventory_is_rejected(
    invalid: tuple[BranchInfo, ...],
) -> None:
    with pytest.raises(ValueError):
        plan_merged_retirement(
            invalid,
            default_branch="main",
            open_pull_request_refs=(),
            active_workflow_branches=frozenset(),
            reachable_from_main=frozenset({A, B}),
        )


@dataclass
class FakeApi:
    _repository: str = "shuntatsu/trade_rl"

    def __post_init__(self) -> None:
        self.current = [
            BranchInfo("main", A, False),
            BranchInfo("feature/done", B, False),
        ]
        self.pr_refs: tuple[OpenPullRequestRefs, ...] = ()
        self.running: frozenset[str] = frozenset()
        self.merged = [MergedPullRequestSource("feature/done", B)]
        self.deleted: list[str] = []
        self.post_fail = False

    def branches(self) -> tuple[BranchInfo, ...]:
        return tuple(self.current)

    def open_pull_request_refs(self) -> tuple[OpenPullRequestRefs, ...]:
        return self.pr_refs

    def active_workflow_branch_names(self) -> frozenset[str]:
        return self.running

    def merged_pr_source_refs(self) -> tuple[MergedPullRequestSource, ...]:
        return tuple(self.merged)

    def delete_branches_with_leases(self, branches: tuple[BranchInfo, ...]) -> None:
        self.deleted.extend(item.name for item in branches)
        if not self.post_fail:
            self.current = [
                entry for entry in self.current if entry.name not in self.deleted
            ]


def _plan(api: FakeApi):
    return plan_merged_retirement(
        api.branches(),
        default_branch="main",
        open_pull_request_refs=(),
        active_workflow_branches=frozenset(),
        reachable_from_main=frozenset({A, B}),
        merged_pr_sources=api.merged_pr_source_refs(),
    )


def _apply(api: FakeApi):
    return apply_merged_retirement(
        api,
        _plan(api),
        default_branch="main",
        expected_main_sha=A,
        reachable_from_main=frozenset({A, B}),
        max_deletes=10,
    )


def test_exact_tip_and_post_delete_readback() -> None:
    api = FakeApi()
    assert _apply(api) == ("feature/done",)
    assert api.deleted == ["feature/done"]
    assert [entry.name for entry in api.current] == ["main"]


def test_apply_preserves_m1_merged_ref_while_retiring_unrelated_source() -> None:
    api = FakeApi()
    m1_name = "fix/m1-carry-cashflow-underflow-20261106"
    api.current.append(BranchInfo(m1_name, B, False))
    api.merged.append(MergedPullRequestSource(m1_name, B))

    assert _apply(api) == ("feature/done",)
    assert api.deleted == ["feature/done"]
    assert {entry.name for entry in api.current} == {"main", m1_name}


@pytest.mark.parametrize(
    "change",
    [
        "branch-moved",
        "main-moved",
        "new-pr",
        "unfinished-workflow",
        "protected",
        "wrong-repo",
        "merged-evidence-disappeared",
    ],
)
def test_pre_delete_changes_abort_without_mutating(change: str) -> None:
    api = FakeApi()
    decisions = _plan(api)
    if change == "branch-moved":
        api.current[1] = BranchInfo("feature/done", C, False)
    elif change == "main-moved":
        api.current[0] = BranchInfo("main", D, False)
    elif change == "new-pr":
        api.pr_refs = (_refs("feature/done", B),)
    elif change == "unfinished-workflow":
        api.running = frozenset({"feature/done"})
    elif change == "protected":
        api.current[1] = BranchInfo("feature/done", B, True)
    elif change == "merged-evidence-disappeared":
        api.merged = []
    else:
        api._repository = "different/repo"
    with pytest.raises((RuntimeError, ValueError)):
        apply_merged_retirement(
            api,
            decisions,
            default_branch="main",
            expected_main_sha=A,
            reachable_from_main=frozenset({A, B}),
        )
    assert api.deleted == []


def test_missing_post_delete_readback_is_not_success() -> None:
    api = FakeApi()
    api.post_fail = True
    with pytest.raises(RuntimeError, match="post-delete"):
        _apply(api)


def test_bulk_legacy_apply_remains_disabled_without_explicit_merged_mode() -> None:
    from tools.branch_hygiene import main

    with pytest.raises(RuntimeError, match="apply is disabled"):
        main(["--repository", "shuntatsu/trade_rl", "--apply"])


def test_retirement_origin_requires_exact_read_and_push_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    from tools.branch_hygiene import require_retirement_origin

    urls = iter(
        [
            "https://github.com/shuntatsu/trade_rl.git",
            "https://github.com/shuntatsu/trade_rl.git",
        ]
    )

    def ok_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args[0], 0, next(urls) + "\n", "")

    monkeypatch.setattr(subprocess, "run", ok_run)
    require_retirement_origin()

    urls = iter(
        [
            "https://github.com/shuntatsu/trade_rl.git",
            "https://github.com/shuntatsu/trade-strategy-workbench.git",
        ]
    )
    with pytest.raises(RuntimeError, match="exact trade_rl HTTPS origin"):
        require_retirement_origin()


def test_apply_respects_max_delete_and_keeps_other_integrated_refs() -> None:
    api = FakeApi()
    api.current.extend(
        [
            BranchInfo("feature/done2", C, False),
            BranchInfo("feature/done3", D, False),
        ]
    )
    decisions = plan_merged_retirement(
        api.branches(),
        default_branch="main",
        open_pull_request_refs=(),
        active_workflow_branches=frozenset(),
        reachable_from_main=frozenset({A, B, C, D}),
        merged_pr_sources=tuple(api.merged)
        + (
            MergedPullRequestSource("feature/done2", C),
            MergedPullRequestSource("feature/done3", D),
        ),
    )
    api.merged.extend(
        [
            MergedPullRequestSource("feature/done2", C),
            MergedPullRequestSource("feature/done3", D),
        ]
    )
    deleted = apply_merged_retirement(
        api,
        decisions,
        default_branch="main",
        expected_main_sha=A,
        reachable_from_main=frozenset({A, B, C, D}),
        max_deletes=2,
        batch_size=1,
    )
    assert deleted == ("feature/done", "feature/done2")
    assert "feature/done3" in [branch.name for branch in api.current]


def test_unsupported_delete_bound_is_rejected_before_any_write() -> None:
    api = FakeApi()
    with pytest.raises(ValueError, match="bounds"):
        apply_merged_retirement(
            api,
            _plan(api),
            default_branch="main",
            expected_main_sha=A,
            reachable_from_main=frozenset({A, B}),
            max_deletes=101,
        )
    assert api.deleted == []


def test_fresh_unclaimed_branch_at_main_commit_must_not_be_deleted() -> None:
    # A new writer may create a branch before committing or opening a PR.
    # Main ancestry alone does not prove that branch is retired work.
    fresh = BranchInfo("feature/new-active", A, False)
    decisions = plan_merged_retirement(
        (BranchInfo("main", A, False), fresh),
        default_branch="main",
        open_pull_request_refs=(),
        active_workflow_branches=frozenset(),
        reachable_from_main=frozenset({A}),
    )
    result = next(item for item in decisions if item.branch.name == fresh.name)
    assert result.action == "keep"
    assert result.reason == "no-exact-merged-pr-source"


def test_merged_pr_evidence_must_bind_branch_name_and_exact_sha() -> None:
    branch = BranchInfo("feature/merged", B, False)
    for evidence in (
        (),
        (MergedPullRequestSource("feature/unrelated", B),),
        (MergedPullRequestSource("feature/merged", C),),
    ):
        decisions = plan_merged_retirement(
            (BranchInfo("main", A, False), branch),
            default_branch="main",
            open_pull_request_refs=(),
            active_workflow_branches=frozenset(),
            reachable_from_main=frozenset({A, B, C}),
            merged_pr_sources=evidence,
        )
        actual = next(item for item in decisions if item.branch.name == branch.name)
        assert actual.action == "keep"
        assert actual.reason == "no-exact-merged-pr-source"


def test_only_closed_and_merged_local_pr_final_heads_count_as_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="shuntatsu/trade_rl", token="fake", api_url="https://github.invalid"
    )

    def entry(
        pr_number: int,
        name: str,
        sha: str,
        merged: bool = True,
        head_repo: str | None = "shuntatsu/trade_rl",
    ) -> dict[str, object]:
        return {
            "number": pr_number,
            "state": "closed",
            "merged_at": "2026-11-06T00:00:00Z" if merged else None,
            "head": {
                "ref": name,
                "sha": sha,
                "repo": {"full_name": head_repo} if head_repo else None,
            },
            "base": {"ref": "main", "repo": {"full_name": "shuntatsu/trade_rl"}},
        }

    monkeypatch.setattr(
        api,
        "_list_pages",
        lambda *args, **kwargs: [
            entry(1, "feature/merged", B),
            entry(2, "feature/closed-unmerged", B, merged=False),
            entry(3, "feature/fork", B, head_repo="different/repo"),
            entry(4, "feature/deleted", B, head_repo=None),
        ],
    )
    assert api.merged_pr_source_refs() == (
        MergedPullRequestSource("feature/merged", B),
    )


@pytest.mark.parametrize("readback_index", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("variant", ["identical", "protected", "different-sha"])
def test_duplicate_branch_readback_aborts_retirement(
    monkeypatch: pytest.MonkeyPatch, readback_index: int, variant: str
) -> None:
    api = FakeApi()
    api.current.append(BranchInfo("feature/second", B, False))
    api.merged.append(MergedPullRequestSource("feature/second", B))
    decisions = _plan(api)
    original = api.branches
    calls = 0

    def duplicate_readback() -> tuple[BranchInfo, ...]:
        nonlocal calls
        calls += 1
        roster = original()
        if calls == readback_index:
            # Calls 1/2 and 4/5 are pre-delete; 3/6 are post-delete.
            # Inject once, with the last occurrence matching the roster.
            name = {
                1: "feature/done",
                2: "feature/done",
                4: "feature/second",
                5: "feature/second",
            }.get(calls, "main")
            entry = next(branch for branch in roster if branch.name == name)
            duplicate = BranchInfo(
                name,
                C if variant == "different-sha" else entry.sha,
                variant == "protected",
            )
            return (duplicate, *roster)
        return roster

    monkeypatch.setattr(api, "branches", duplicate_readback)
    with pytest.raises(RuntimeError, match="duplicate branch"):
        apply_merged_retirement(
            api,
            decisions,
            default_branch="main",
            expected_main_sha=A,
            reachable_from_main=frozenset({A, B}),
            batch_size=1,
        )
    assert calls == readback_index
    assert api.deleted == ["feature/done", "feature/second"][: readback_index // 3]


@pytest.mark.parametrize("readback_index", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize(
    ("mutation", "category", "name"),
    [
        ("missing", "missing", "feature/keep"),
        ("unexpected", "unexpected", "feature/new"),
        ("sha", "sha_changed", "feature/keep"),
        ("protection", "protection_changed", "feature/keep"),
    ],
)
def test_roster_mismatch_reports_category_and_stops_next_batch(
    monkeypatch: pytest.MonkeyPatch,
    readback_index: int,
    mutation: str,
    category: str,
    name: str,
) -> None:
    api = FakeApi()
    api.current.extend(
        [BranchInfo("feature/second", B, False), BranchInfo("feature/keep", C, False)]
    )
    api.merged.append(MergedPullRequestSource("feature/second", B))
    decisions = _plan(api)
    original = api.branches
    calls = 0

    def changed_readback() -> tuple[BranchInfo, ...]:
        nonlocal calls
        calls += 1
        roster = original()
        if calls != readback_index:
            return roster
        if mutation == "missing":
            return tuple(entry for entry in roster if entry.name != name)
        if mutation == "unexpected":
            return (*roster, BranchInfo(name, D, False))
        return tuple(
            BranchInfo(
                name, D if mutation == "sha" else entry.sha, mutation == "protection"
            )
            if entry.name == name
            else entry
            for entry in roster
        )

    monkeypatch.setattr(api, "branches", changed_readback)
    with pytest.raises(RuntimeError) as error:
        apply_merged_retirement(
            api,
            decisions,
            default_branch="main",
            expected_main_sha=A,
            reachable_from_main=frozenset({A, B}),
            batch_size=1,
        )
    message = str(error.value)
    expected_phase = {
        1: "before retirement",
        2: "during retirement proof",
        0: "post-delete",
    }[readback_index % 3]
    assert expected_phase in message
    assert f"{category}=1" in message
    assert name in message
    assert calls == readback_index
    assert api.deleted == ["feature/done", "feature/second"][: readback_index // 3]


def test_duplicate_readback_diagnostic_names_the_duplicate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeApi()
    decisions = _plan(api)
    roster = api.branches()
    monkeypatch.setattr(api, "branches", lambda: (*roster, roster[1]))
    with pytest.raises(RuntimeError, match="duplicate branch") as error:
        apply_merged_retirement(
            api,
            decisions,
            default_branch="main",
            expected_main_sha=A,
            reachable_from_main=frozenset({A, B}),
        )
    assert "feature/done" in str(error.value)
    assert api.deleted == []


def test_roster_diagnostic_is_bounded_and_counts_all_differences() -> None:
    api = FakeApi()
    decisions = _plan(api)
    api.current.extend(
        BranchInfo(f"feature/extra-{index:03d}", C, False) for index in range(40)
    )
    with pytest.raises(RuntimeError) as error:
        apply_merged_retirement(
            api,
            decisions,
            default_branch="main",
            expected_main_sha=A,
            reachable_from_main=frozenset({A, B}),
        )
    message = str(error.value)
    assert "unexpected=40" in message
    assert "feature/extra-000" in message
    assert "feature/extra-039" not in message
    assert len(message) < 1000
    assert api.deleted == []


@pytest.mark.parametrize("different", [False, True])
def test_paginated_api_duplicate_is_refused_before_any_deletion(
    monkeypatch: pytest.MonkeyPatch, different: bool
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="shuntatsu/trade_rl", token="fake", api_url="https://github.invalid"
    )
    branches = (
        BranchInfo("main", A, False),
        BranchInfo("feature/done", B, False),
        *(BranchInfo(f"feature/keep-{index:03d}", C, False) for index in range(98)),
    )
    decisions = plan_merged_retirement(
        branches,
        default_branch="main",
        open_pull_request_refs=(),
        active_workflow_branches=frozenset(),
        reachable_from_main=frozenset({A, B}),
        merged_pr_sources=(MergedPullRequestSource("feature/done", B),),
    )
    pages: list[int] = []

    def row(branch: BranchInfo) -> dict[str, object]:
        return {
            "name": branch.name,
            "commit": {"sha": branch.sha},
            "protected": branch.protected,
        }

    def request(
        method: str, suffix: str, *, query: dict[str, str]
    ) -> list[dict[str, object]]:
        assert method == "GET" and suffix == "branches"
        assert query["per_page"] == "100"
        page = int(query["page"])
        pages.append(page)
        if page == 1:
            return [row(branch) for branch in branches]
        assert page == 2
        return [row(BranchInfo("feature/done", C if different else B, different))]

    def unexpected_delete(_branches: tuple[BranchInfo, ...]) -> None:
        pytest.fail("ambiguous paginated readback must not reach deletion")

    monkeypatch.setattr(api, "_request_json", request)
    monkeypatch.setattr(
        api,
        "merged_pr_source_refs",
        lambda: (MergedPullRequestSource("feature/done", B),),
    )
    monkeypatch.setattr(api, "delete_branches_with_leases", unexpected_delete)
    with pytest.raises(RuntimeError, match="duplicate_names=1.*feature/done"):
        apply_merged_retirement(
            api,
            decisions,
            default_branch="main",
            expected_main_sha=A,
            reachable_from_main=frozenset({A, B}),
        )
    assert pages == [1, 2]


def test_audit_ref_is_preserved_even_with_exact_merged_source() -> None:
    branch = BranchInfo("audit/m1-retained", B, False)
    decisions = plan_merged_retirement(
        (BranchInfo("main", A, False), branch),
        default_branch="main",
        open_pull_request_refs=(),
        active_workflow_branches=frozenset(),
        reachable_from_main=frozenset({A, B}),
        merged_pr_sources=(MergedPullRequestSource(branch.name, B),),
    )
    assert next(item for item in decisions if item.branch == branch).action == "keep"


def test_merged_fenced_agent_lease_ref_is_preserved_without_task_end_proof() -> None:
    from tools.agent_repo.coordination.leases import lease_branch_name

    api = FakeApi()
    lease_ref = lease_branch_name("T1057-HEAD-ADVANCE-20261203", 1, "shuntatsu")
    api.current.append(BranchInfo(lease_ref, B, False))
    api.merged.append(MergedPullRequestSource(lease_ref, B))
    # A merged PR is not evidence of Task completion or lease reconciliation.
    assert _apply(api) == ("feature/done",)
    assert api.deleted == ["feature/done"]
    assert {entry.name for entry in api.current} == {"main", lease_ref}


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    "mode", ["duplicate", "conflicting", "missing", "bool", "zero"]
)
def test_closed_pr_identity_rejected(
    monkeypatch: pytest.MonkeyPatch, nested: bool, mode: str
) -> None:
    from tools.branch_hygiene import GitHubApi

    repo = "shuntatsu/trade_rl"
    api = GitHubApi(
        repository=repo, token="synthetic", api_url="https://api.github.test"
    )
    row = {
        "number": 17,
        "state": "closed",
        "merged_at": "2026-12-01T01:02:03Z",
        "head": {"ref": "fix/synthetic", "sha": "2" * 40, "repo": {"full_name": repo}},
        "base": {"ref": "main", "repo": {"full_name": repo}},
    }
    if mode == "duplicate":
        rows = [row, dict(row)]
    elif mode == "conflicting":
        rows = [row, dict(row, merged_at=None)]
    elif mode == "missing":
        rows = [{k: v for k, v in row.items() if k != "number"}]
    elif mode == "bool":
        rows = [dict(row, number=True)]
    else:
        rows = [dict(row, number=0)]
    monkeypatch.setattr(api, "_list_pages", lambda *args, **kwargs: rows)
    with pytest.raises(RuntimeError, match="closed pull request number"):
        api.merged_pr_source_refs(include_nested=nested)
