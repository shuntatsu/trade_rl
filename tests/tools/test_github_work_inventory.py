"""Read-only GitHub work inventory safety and direction regressions."""

from __future__ import annotations

import pytest

from tools.agent_repo.coordination.github_state import (
    TaskStatusRecord,
    render_status_comment,
)
from tools.agent_repo.coordination.leases import lease_branch_name
from tools.agent_repo.coordination.model import TaskPhase
from tools.branch_hygiene import BranchInfo
from tools.github_work_inventory import (
    GitHubWorkApi,
    build_inventory,
    classify_ancestry,
)


class FakeWorkApi:
    repository = "shuntatsu/trade_rl"

    def __init__(self) -> None:
        self.issue_comments_by_id: dict[int, list[dict[str, object]]] = {}
        self.fail_comments = False
        self.pull_rows: list[dict[str, object]] = []
        self.issue_rows: list[dict[str, object]] = [{"number": 810}]
        self.branch_rows = (
            BranchInfo("main", "a" * 40, False),
            BranchInfo("feature/unregistered", "b" * 40, False),
            BranchInfo("provenance/branch-retention", "c" * 40, False),
        )

    def repository_default_branch(self) -> str:
        return "main"

    def branches(self) -> tuple[BranchInfo, ...]:
        return self.branch_rows

    def open_pulls(self) -> list[dict[str, object]]:
        return self.pull_rows

    def open_issues(self) -> list[dict[str, object]]:
        return [
            {
                "id": 100000 + int(row.get("number", 0)),
                "node_id": f"I_TEST_{row.get('number')}",
                "repository_url": f"https://api.github.com/repos/{self.repository}",
                "state": "open",
                "updated_at": "2026-11-04T00:00:00Z",
                "comments": len(
                    self.issue_comments_by_id.get(int(row.get("number", 0)), [])
                ),
                **row,
            }
            for row in self.issue_rows
        ]

    def issue_comments(self, issue_number: int) -> list[dict[str, object]]:
        if self.fail_comments:
            raise RuntimeError("GitHub API unreachable")
        return [
            {
                "id": 1000000 * issue_number + index + 1,
                "issue_url": f"https://api.github.com/repos/{self.repository}/issues/{issue_number}",
                "user": {"id": 148511409},
                "updated_at": "2026-11-04T00:00:00Z",
                **comment,
            }
            for index, comment in enumerate(
                self.issue_comments_by_id.get(issue_number, [])
            )
        ]

    def compare_head_to_main(self, head_sha: str, main_sha: str) -> str:
        assert main_sha == "a" * 40
        return "head_in_main" if head_sha == "d" * 40 else "main_in_head"


def test_work_inventory_public_adapter_exposes_no_mutating_operations() -> None:
    api = GitHubWorkApi(repository="owner/repo", token="fake")
    assert not hasattr(api, "delete_branches_with_leases")
    assert not hasattr(api, "create_retention_commit")
    assert not hasattr(api, "create_branch_ref")
    assert not hasattr(api, "update_branch_ref")
    assert not hasattr(api, "apply_cleanup")


def test_compare_direction_prevents_closing_ahead_pr() -> None:
    assert (
        classify_ancestry({"status": "ahead", "ahead_by": 10, "behind_by": 0})
        == "head_in_main"
    )
    assert (
        classify_ancestry({"status": "behind", "ahead_by": 0, "behind_by": 10})
        == "main_in_head"
    )
    assert (
        classify_ancestry({"status": "diverged", "ahead_by": 4, "behind_by": 2})
        == "diverged"
    )
    assert (
        classify_ancestry({"status": "identical", "ahead_by": 0, "behind_by": 0})
        == "identical"
    )
    with pytest.raises(ValueError, match="nonnegative integers"):
        classify_ancestry({"status": "ahead", "ahead_by": True, "behind_by": 0})


def test_compare_rejects_missing_or_conflicting_github_status() -> None:
    with pytest.raises(ValueError, match="compare status conflicts"):
        classify_ancestry({"ahead_by": 10, "behind_by": 0})
    with pytest.raises(ValueError, match="compare status conflicts"):
        classify_ancestry({"status": "behind", "ahead_by": 10, "behind_by": 0})
    with pytest.raises(ValueError, match="compare status conflicts"):
        classify_ancestry({"status": "ahead", "ahead_by": 0, "behind_by": 10})


def test_live_adapter_compare_uses_head_to_main_direction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = GitHubWorkApi(repository="owner/repo", token="fake")
    requested: list[tuple[str, str]] = []

    def fake_request(method: str, suffix: str) -> dict[str, object]:
        requested.append((method, suffix))
        return {
            "status": "behind",
            "ahead_by": 0,
            "behind_by": 13,
            "base_commit": {"sha": "c" * 40},
            "merge_base_commit": {"sha": "a" * 40},
            "url": f"https://api.github.com/repos/owner/repo/{suffix}",
        }

    monkeypatch.setattr(api._reader, "_request_json", fake_request)
    head_sha = "c" * 40
    main_sha = "a" * 40
    assert api.compare_head_to_main(head_sha, main_sha) == "main_in_head"
    assert requested == [("GET", f"compare/{head_sha}...{main_sha}")]


def test_local_pr_identity_handles_repository_name_casing() -> None:
    api = FakeWorkApi()
    api.repository = "Shuntatsu/Trade_RL"
    api.branch_rows += (BranchInfo("feature/current", "d" * 40, False),)
    api.pull_rows = [
        {
            "state": "open",
            "number": 123,
            "head": {
                "ref": "feature/current",
                "sha": "d" * 40,
                "repo": {"full_name": "shuntatsu/trade_rl"},
            },
            "base": {
                "ref": "main",
                "sha": "a" * 40,
                "repo": {"full_name": "shuntatsu/trade_rl"},
            },
        }
    ]

    report = build_inventory(api, compare_prs=True)  # type: ignore[arg-type]
    pull = report["pull_requests"][0]
    assert pull["head_ref"] == "feature/current"
    assert pull["relation_to_main"] == "head_in_main"
    assert report["cleanup_authorized"] is False


def test_live_adapter_open_query_uses_shared_client_pagination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = GitHubWorkApi(repository="Shuntatsu/Trade_RL", token="fake")
    calls: list[tuple[str, str, dict[str, str] | None]] = []

    def fake_request(
        method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> list[object]:
        calls.append((method, suffix, query))
        return []

    monkeypatch.setattr(api._reader, "_request_json", fake_request)
    assert api.open_pulls() == []
    assert api.open_issues() == []
    assert calls == [
        (
            "GET",
            "pulls",
            {"per_page": "100", "page": "1", "state": "open"},
        ),
        (
            "GET",
            "issues",
            {"per_page": "100", "page": "1", "state": "open"},
        ),
    ]


def test_unregistered_branch_is_never_deletion_authority() -> None:
    report = build_inventory(FakeWorkApi())  # type: ignore[arg-type]
    assert report["cleanup_authorized"] is False
    assert report["task_registry_complete"] is False
    assert report["unclassified_branches"] == ["feature/unregistered"]


def test_open_stacked_pr_refs_are_protected_and_ancestry_is_explicit() -> None:
    api = FakeWorkApi()
    api.branch_rows += (
        BranchInfo("feature/stack", "d" * 40, False),
        BranchInfo("stack/base", "e" * 40, False),
    )
    api.pull_rows = [
        {
            "state": "open",
            "number": 999,
            "head": {
                "ref": "feature/stack",
                "sha": "d" * 40,
                "repo": {"full_name": api.repository},
            },
            "base": {
                "ref": "stack/base",
                "sha": "e" * 40,
                "repo": {"full_name": api.repository},
            },
        }
    ]
    report = build_inventory(api, compare_prs=True)  # type: ignore[arg-type]
    reasons = {row["name"]: row["reason"] for row in report["branches"]}
    assert reasons["feature/stack"] == "open_pr_ref"
    assert reasons["stack/base"] == "open_pr_ref"
    assert report["pull_requests"][0]["relation_to_main"] == "head_in_main"
    assert report["cleanup_authorized"] is False


@pytest.mark.parametrize(
    "head_repo",
    [
        pytest.param({"full_name": "someone/fork"}, id="foreign-fork"),
        pytest.param(None, id="unavailable-head-repo"),
    ],
)
def test_nonlocal_pr_ancestry_is_explicitly_uncompared(
    monkeypatch: pytest.MonkeyPatch,
    head_repo: dict[str, str] | None,
) -> None:
    api = FakeWorkApi()
    api.pull_rows = [
        {
            "state": "open",
            "number": 123,
            "head": {
                "ref": "feature/fork",
                "sha": "d" * 40,
                "repo": head_repo,
            },
            "base": {
                "ref": "main",
                "sha": "a" * 40,
                "repo": {"full_name": api.repository},
            },
        }
    ]

    def unexpected_compare(head_sha: str, main_sha: str) -> str:
        raise AssertionError("nonlocal head cannot be compared as a local SHA")

    monkeypatch.setattr(api, "compare_head_to_main", unexpected_compare)
    report = build_inventory(api, compare_prs=True)  # type: ignore[arg-type]
    pull = report["pull_requests"][0]
    assert pull["head_ref"] is None
    assert pull["relation_to_main"] == "nonlocal_head_uncompared"
    assert report["cleanup_authorized"] is False
    assert report["task_registry_complete"] is False


def test_local_pr_head_must_match_branch_but_base_sha_can_be_old() -> None:
    api = FakeWorkApi()
    api.branch_rows += (BranchInfo("feature/current", "d" * 40, False),)
    pr = {
        "state": "open",
        "number": 123,
        "head": {
            "ref": "feature/current",
            "sha": "d" * 40,
            "repo": {"full_name": api.repository},
        },
        "base": {
            "ref": "main",
            "sha": "b" * 40,
            "repo": {"full_name": api.repository},
        },
    }
    api.pull_rows = [pr]
    report = build_inventory(api)  # type: ignore[arg-type]
    assert report["pull_requests"][0]["base_sha"] == "b" * 40
    assert report["main_sha"] == "a" * 40
    assert report["pr_base_sha_semantics"] == "historical_ref_not_current_branch_tip"
    assert report["cleanup_authorized"] is False

    pr["head"] = {
        "ref": "feature/current",
        "sha": "c" * 40,
        "repo": {"full_name": api.repository},
    }
    with pytest.raises(RuntimeError, match="local PR head tip"):
        build_inventory(api)  # type: ignore[arg-type]

    pr["head"] = {
        "ref": "feature/missing",
        "sha": "d" * 40,
        "repo": {"full_name": api.repository},
    }
    with pytest.raises(RuntimeError, match="local PR head tip"):
        build_inventory(api)  # type: ignore[arg-type]


def test_coordinator_projection_only_protects_never_authorizes() -> None:
    api = FakeWorkApi()
    branch = lease_branch_name("T810-01", 2, "agent-a")
    api.branch_rows += (BranchInfo(branch, "f" * 40, False),)
    status = TaskStatusRecord(
        task_id="T810-01",
        task_revision=1,
        task_contract_digest="0" * 64,
        phase=TaskPhase.EXECUTING,
        condition="healthy",
        base_sha="a" * 40,
        owner="agent-a",
        lease_epoch=2,
        lease_branch=branch,
        head_sha="f" * 40,
    )
    api.issue_comments_by_id[810] = [{"body": render_status_comment(status)}]
    report = build_inventory(api)  # type: ignore[arg-type]
    reasons = {row["name"]: row["reason"] for row in report["branches"]}
    assert report["task_projection_count"] == 1
    assert reasons[branch] == "unverified_task_comment"
    assert report["task_projection_trusted"] is False
    assert report["cleanup_authorized"] is False


def test_duplicate_or_malformed_coordinator_state_fails_closed() -> None:
    api = FakeWorkApi()
    projection = TaskStatusRecord(
        task_id="T810-01",
        task_revision=1,
        task_contract_digest="0" * 64,
        phase=TaskPhase.EXECUTING,
        condition="healthy",
        base_sha="a" * 40,
    )
    api.issue_comments_by_id[810] = [{"body": render_status_comment(projection)}] * 2
    with pytest.raises(RuntimeError, match="duplicate Coordinator"):
        build_inventory(api)  # type: ignore[arg-type]

    api.issue_comments_by_id[810] = [
        {"body": "<!-- agent-coordination:T810-01 --> malformed"}
    ]
    with pytest.raises(RuntimeError, match="invalid Coordinator"):
        build_inventory(api)  # type: ignore[arg-type]


def test_work_inventory_rejects_changed_branch_tip_during_readback() -> None:
    api = FakeWorkApi()
    first = api.branch_rows
    calls = 0

    def moving_branches() -> tuple[BranchInfo, ...]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return first
        return (
            first[0],
            BranchInfo("feature/unregistered", "e" * 40, False),
            first[2],
        )

    api.branches = moving_branches  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="branch tips or protection changed"):
        build_inventory(api)  # type: ignore[arg-type]


def test_work_inventory_rejects_pr_created_during_readback() -> None:
    api = FakeWorkApi()
    calls = 0

    def changing_prs() -> list[dict[str, object]]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return []
        return [
            {
                "state": "open",
                "number": 1057,
                "head": {"sha": "a" * 40, "ref": "feature/new", "repo": None},
                "base": {
                    "ref": "main",
                    "sha": "a" * 40,
                    "repo": {"full_name": api.repository},
                },
            }
        ]

    api.open_pulls = changing_prs  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="open PR refs changed"):
        build_inventory(api)  # type: ignore[arg-type]


def test_work_inventory_rejects_duplicate_pr_and_issue_pages() -> None:
    api = FakeWorkApi()
    pr = {
        "state": "open",
        "number": 100,
        "head": {
            "sha": "d" * 40,
            "ref": "feature/pr",
            "repo": {"full_name": api.repository},
        },
        "base": {
            "ref": "main",
            "sha": "a" * 40,
            "repo": {"full_name": api.repository},
        },
    }
    api.branch_rows += (BranchInfo("feature/pr", "d" * 40, False),)
    api.pull_rows = [pr, pr]
    with pytest.raises(RuntimeError, match="duplicate open PR"):
        build_inventory(api)  # type: ignore[arg-type]

    api.pull_rows = []
    api.issue_rows = [{"number": 810}, {"number": 810}]
    with pytest.raises(RuntimeError, match="duplicate open Issue"):
        build_inventory(api)  # type: ignore[arg-type]


def test_partial_github_failure_does_not_produce_snapshot() -> None:
    api = FakeWorkApi()
    api.fail_comments = True
    with pytest.raises(RuntimeError, match="GitHub API unreachable"):
        build_inventory(api)  # type: ignore[arg-type]


def test_work_inventory_opt_in_marks_unfinished_workflow_branches() -> None:
    api = FakeWorkApi()
    calls = 0

    def active() -> frozenset[str]:
        nonlocal calls
        calls += 1
        return frozenset({"feature/unregistered", "main"})

    setattr(api, "unfinished_workflow_branch_names", active)
    report = build_inventory(api, include_workflow_refs=True)  # type: ignore[arg-type]
    reasons = {row["name"]: row["reason"] for row in report["branches"]}
    assert reasons["feature/unregistered"] == "unfinished_workflow_ref"
    assert report["unfinished_workflow_branches"] == ["feature/unregistered", "main"]
    assert report["unfinished_workflow_branch_names_checked"] is True
    assert report["workflow_activity_checked"] is False
    assert report["task_registry_complete"] is False
    assert report["cleanup_authorized"] is False
    assert "feature/unregistered" not in report["unclassified_branches"]
    assert calls == 2


def test_work_inventory_legacy_default_does_not_scan_workflows() -> None:
    api = FakeWorkApi()

    def forbidden_scan() -> frozenset[str]:
        raise AssertionError("default inventory must not start a new API scan")

    setattr(api, "unfinished_workflow_branch_names", forbidden_scan)
    report = build_inventory(api)  # type: ignore[arg-type]
    assert "unfinished_workflow_branches" not in report
    assert "unfinished_workflow_branch_names_checked" not in report
    assert report["workflow_activity_checked"] is False
    assert report["unclassified_branches"] == ["feature/unregistered"]


def test_work_inventory_workflow_branch_drift_is_not_silent() -> None:
    api = FakeWorkApi()
    calls = 0

    def drift() -> frozenset[str]:
        nonlocal calls
        calls += 1
        return frozenset({"main"}) if calls == 1 else frozenset()

    setattr(api, "unfinished_workflow_branch_names", drift)
    with pytest.raises(RuntimeError, match="unfinished workflow refs changed"):
        build_inventory(api, include_workflow_refs=True)  # type: ignore[arg-type]


def test_work_inventory_missing_workflow_branch_is_unknown_not_safe() -> None:
    api = FakeWorkApi()
    setattr(
        api,
        "unfinished_workflow_branch_names",
        lambda: frozenset({"deleted-while-pending"}),
    )
    with pytest.raises(RuntimeError, match="missing local branches"):
        build_inventory(api, include_workflow_refs=True)  # type: ignore[arg-type]


def test_work_inventory_workflow_api_failure_rejects_snapshot() -> None:
    api = FakeWorkApi()

    def transport_failure() -> frozenset[str]:
        raise RuntimeError("GitHub workflow pagination failed")

    setattr(api, "unfinished_workflow_branch_names", transport_failure)
    with pytest.raises(RuntimeError, match="pagination failed"):
        build_inventory(api, include_workflow_refs=True)  # type: ignore[arg-type]


def test_work_inventory_rechecks_branch_tips_after_workflow_scan() -> None:
    api = FakeWorkApi()
    setattr(api, "unfinished_workflow_branch_names", lambda: frozenset({"main"}))
    first = api.branch_rows
    calls = 0

    def moving_branches() -> tuple[BranchInfo, ...]:
        nonlocal calls
        calls += 1
        if calls <= 2:
            return first
        return (
            first[0],
            BranchInfo("feature/unregistered", "e" * 40, False),
            first[2],
        )

    api.branches = moving_branches  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="changed during workflow scan"):
        build_inventory(api, include_workflow_refs=True)  # type: ignore[arg-type]


def test_live_work_inventory_workflow_scan_reuses_branch_hygiene_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = GitHubWorkApi(repository="owner/repo", token="fake")
    calls = 0

    def active_workflows() -> frozenset[str]:
        nonlocal calls
        calls += 1
        return frozenset({"main"})

    monkeypatch.setattr(api._reader, "active_workflow_branch_names", active_workflows)
    assert api.unfinished_workflow_branch_names() == frozenset({"main"})
    assert calls == 1


def _complete_issue_row(
    *, number: int = 810, comments: int = 1, updated_at: str = "2026-11-04T00:00:00Z"
) -> dict[str, object]:
    return {
        "number": number,
        "id": number + 100000,
        "node_id": f"I_ISSUE_{number}",
        "state": "open",
        "updated_at": updated_at,
        "comments": comments,
    }


def _ordinary_comment(
    *,
    comment_id: int = 901,
    body: str = "Ordinary discussion",
    author_id: int = 77,
    issue_number: int = 810,
) -> dict[str, object]:
    return {
        "id": comment_id,
        "issue_url": f"https://api.github.com/repos/shuntatsu/trade_rl/issues/{issue_number}",
        "user": {"id": author_id},
        "body": body,
        "updated_at": "2026-11-04T00:01:00Z",
    }


def test_issue_comment_snapshot_is_read_twice_without_promoting_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeWorkApi()
    api.issue_rows = [_complete_issue_row()]
    api.issue_comments_by_id[810] = [_ordinary_comment()]
    reads: list[int] = []
    original = api.issue_comments

    def tracked_comments(issue_number: int) -> list[dict[str, object]]:
        reads.append(issue_number)
        return original(issue_number)

    monkeypatch.setattr(api, "issue_comments", tracked_comments)
    report = build_inventory(api)  # type: ignore[arg-type]
    assert reads == [810, 810]
    assert report["task_registry_complete"] is False
    assert report["cleanup_authorized"] is False


def test_edited_comment_body_or_author_between_passes_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for field, replacement in (("body", "edited"), ("user", {"id": 78})):
        api = FakeWorkApi()
        api.issue_rows = [_complete_issue_row()]
        comment = _ordinary_comment()
        calls = 0

        def changing_comments(issue_number: int) -> list[dict[str, object]]:
            nonlocal calls
            calls += 1
            row = dict(comment)
            if calls == 2:
                row[field] = replacement
            return [row]

        monkeypatch.setattr(api, "issue_comments", changing_comments)
        with pytest.raises((ValueError, RuntimeError), match="comment"):
            build_inventory(api)  # type: ignore[arg-type]


def test_issue_updated_at_drift_with_same_issue_number_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeWorkApi()
    api.issue_rows = [_complete_issue_row()]
    api.issue_comments_by_id[810] = [_ordinary_comment()]
    calls = 0

    def moving_issues() -> list[dict[str, object]]:
        nonlocal calls
        calls += 1
        return [
            _complete_issue_row(
                updated_at="2026-11-04T00:01:00Z"
                if calls == 2
                else "2026-11-04T00:00:00Z"
            )
        ]

    monkeypatch.setattr(api, "open_issues", moving_issues)
    with pytest.raises((ValueError, RuntimeError), match="Issue"):
        build_inventory(api)  # type: ignore[arg-type]


def test_incomplete_comment_count_does_not_produce_work_inventory() -> None:
    api = FakeWorkApi()
    api.issue_rows = [_complete_issue_row(comments=2)]
    api.issue_comments_by_id[810] = [_ordinary_comment()]
    with pytest.raises((ValueError, RuntimeError), match="comment"):
        build_inventory(api)  # type: ignore[arg-type]


def test_duplicate_comment_ids_are_rejected_even_without_task_marker() -> None:
    api = FakeWorkApi()
    api.issue_rows = [_complete_issue_row(comments=2)]
    api.issue_comments_by_id[810] = [
        _ordinary_comment(),
        _ordinary_comment(body="other"),
    ]
    with pytest.raises((ValueError, RuntimeError), match="comment"):
        build_inventory(api)  # type: ignore[arg-type]


def test_new_task_marker_after_first_issue_comment_observation_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeWorkApi()
    api.issue_rows = [_complete_issue_row(comments=1)]
    calls = 0
    old = _ordinary_comment()

    def changing_comments(issue_number: int) -> list[dict[str, object]]:
        nonlocal calls
        calls += 1
        return (
            [old]
            if calls == 1
            else [_ordinary_comment(body="<!-- agent-coordination:T810-NEW -->")]
        )

    monkeypatch.setattr(api, "issue_comments", changing_comments)
    with pytest.raises((ValueError, RuntimeError), match="comment"):
        build_inventory(api)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "invalid",
    [
        {"id": True},
        {"id": 0},
        {"user": {"id": True}},
        {"user": None},
        {"updated_at": ""},
    ],
)
def test_malformed_comment_identity_does_not_produce_work_inventory(
    invalid: dict[str, object],
) -> None:
    api = FakeWorkApi()
    api.issue_rows = [_complete_issue_row()]
    api.issue_comments_by_id[810] = [{**_ordinary_comment(), **invalid}]
    with pytest.raises((ValueError, RuntimeError), match="comment"):
        build_inventory(api)  # type: ignore[arg-type]


def test_issue_identity_collisions_across_distinct_numbers_are_rejected() -> None:
    for collision in ("id", "node_id"):
        api = FakeWorkApi()
        first = _complete_issue_row(number=810, comments=0)
        second = _complete_issue_row(number=811, comments=0)
        second[collision] = first[collision]
        api.issue_rows = [first, second]
        with pytest.raises((ValueError, RuntimeError), match="Issue identity"):
            build_inventory(api)  # type: ignore[arg-type]


def test_comment_id_reused_across_open_issues_is_rejected() -> None:
    api = FakeWorkApi()
    api.issue_rows = [
        _complete_issue_row(number=810, comments=1),
        _complete_issue_row(number=811, comments=1),
    ]
    api.issue_comments_by_id[810] = [_ordinary_comment(comment_id=100)]
    api.issue_comments_by_id[811] = [
        _ordinary_comment(comment_id=100, issue_number=811)
    ]
    with pytest.raises((ValueError, RuntimeError), match="comment ID"):
        build_inventory(api)  # type: ignore[arg-type]


def test_issue_comment_mutation_during_second_pass_rejected_without_task_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeWorkApi()
    api.issue_rows = [_complete_issue_row(comments=1)]
    original = _ordinary_comment()
    count = 0

    def drop_comments(issue_number: int) -> list[dict[str, object]]:
        nonlocal count
        count += 1
        return [original] if count == 1 else []

    monkeypatch.setattr(api, "issue_comments", drop_comments)
    with pytest.raises((ValueError, RuntimeError), match="comment"):
        build_inventory(api)  # type: ignore[arg-type]


def test_live_comment_adapter_refuses_more_than_bounded_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = GitHubWorkApi(repository="shuntatsu/trade_rl", token="fake")
    called_pages: list[int] = []

    def fake_request(
        method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> list[dict[str, object]]:
        assert method == "GET"
        assert suffix == "issues/810/comments"
        assert query is not None and query["per_page"] == "100"
        page = int(query["page"])
        called_pages.append(page)
        assert page <= 11
        return [_ordinary_comment()] * (100 if page <= 10 else 1)

    monkeypatch.setattr(api._reader, "_request_json", fake_request)
    with pytest.raises(RuntimeError, match="comment.*limit|comment.*bound"):
        api.issue_comments(810)
    assert called_pages == list(range(1, 12))


def test_live_comment_adapter_accepts_exact_limit_with_empty_terminal_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = GitHubWorkApi(repository="shuntatsu/trade_rl", token="fake")
    called_pages: list[int] = []

    def fake_request(
        method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> list[dict[str, object]]:
        assert method == "GET" and suffix == "issues/810/comments"
        assert query is not None
        page = int(query["page"])
        called_pages.append(page)
        return [_ordinary_comment()] * (100 if page <= 10 else 0)

    monkeypatch.setattr(api._reader, "_request_json", fake_request)
    assert len(api.issue_comments(810)) == 1000
    assert called_pages == list(range(1, 12))


def test_issue_list_bound_to_selected_repository_and_refuses_foreign_issue() -> None:
    api = FakeWorkApi()
    api.issue_rows = [
        {
            **_complete_issue_row(comments=0),
            "repository_url": "https://api.github.com/repos/another/project",
        }
    ]
    with pytest.raises((ValueError, RuntimeError), match="open Issue repository"):
        build_inventory(api)  # type: ignore[arg-type]


@pytest.mark.parametrize("include_workflow_refs", [False, True])
def test_work_inventory_rejects_default_branch_drift(
    include_workflow_refs: bool,
) -> None:
    api = FakeWorkApi()
    selected = "main"
    events: list[str] = []
    original_branches = api.branches

    def default_branch() -> str:
        events.append("default")
        return selected

    def branches() -> tuple[BranchInfo, ...]:
        nonlocal selected
        events.append("branches")
        rows = original_branches()
        if events.count("branches") == (3 if include_workflow_refs else 2):
            selected = "feature/unregistered"
        return rows

    def workflow_refs() -> frozenset[str]:
        events.append("workflow")
        return frozenset({"main"})

    api.repository_default_branch = default_branch  # type: ignore[method-assign]
    api.branches = branches  # type: ignore[method-assign]
    setattr(api, "unfinished_workflow_branch_names", workflow_refs)
    with pytest.raises(RuntimeError, match="default branch changed"):
        build_inventory(api, include_workflow_refs=include_workflow_refs)  # type: ignore[arg-type]
    expected = ["default", "branches", "branches"]
    if include_workflow_refs:
        expected += ["workflow", "workflow", "branches"]
    assert events == [*expected, "default"]


@pytest.mark.parametrize("include_workflow_refs", [False, True])
@pytest.mark.parametrize("default", ["main", "feature/unregistered"])
def test_work_inventory_stable_default_branch(
    include_workflow_refs: bool, default: str
) -> None:
    api = FakeWorkApi()
    calls = 0

    def default_branch() -> str:
        nonlocal calls
        calls += 1
        return default

    api.repository_default_branch = default_branch  # type: ignore[method-assign]
    setattr(api, "unfinished_workflow_branch_names", lambda: frozenset({"main"}))
    report = build_inventory(api, include_workflow_refs=include_workflow_refs)  # type: ignore[arg-type]
    assert calls == 2
    assert report["main_sha"] == ("a" if default == "main" else "b") * 40
    assert [
        row["name"] for row in report["branches"] if row["reason"] == "default"
    ] == [default]
    assert report["cleanup_authorized"] is False
    assert report["task_registry_complete"] is False


def test_work_inventory_default_branch_readback_failure() -> None:
    api = FakeWorkApi()
    calls = 0

    def default_branch() -> str:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("default branch API unavailable")
        return "main"

    api.repository_default_branch = default_branch  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="default branch API unavailable"):
        build_inventory(api)  # type: ignore[arg-type]


@pytest.mark.parametrize("location", ["main", "branch", "PR head", "PR base"])
def test_inventory_rejects_zero_oid_as_commit(location: str) -> None:
    api = FakeWorkApi()
    zero = "0" * 40
    if location == "main":
        api.branch_rows = (BranchInfo("main", zero, False), *api.branch_rows[1:])
    elif location == "branch":
        api.branch_rows += (BranchInfo("feature/zero", zero, False),)
    else:
        api.pull_rows = [
            {
                "state": "open",
                "number": 123,
                "head": {
                    "ref": "feature/fork",
                    "sha": zero if location == "PR head" else "d" * 40,
                    "repo": {"full_name": "someone/fork"},
                },
                "base": {
                    "ref": "main",
                    "sha": zero if location == "PR base" else "a" * 40,
                    "repo": {"full_name": api.repository},
                },
            }
        ]
    with pytest.raises(ValueError, match="exact commit SHA"):
        build_inventory(api)  # type: ignore[arg-type]


@pytest.mark.parametrize("location", ["head", "main"])
def test_compare_rejects_zero_oid_before_http(
    monkeypatch: pytest.MonkeyPatch, location: str
) -> None:
    api = GitHubWorkApi(repository="owner/repo", token="fake")

    def unexpected_request(*args: object, **kwargs: object) -> object:
        raise AssertionError("zero OID must be rejected before HTTP")

    monkeypatch.setattr(api._reader, "_request_json", unexpected_request)
    with pytest.raises(ValueError, match="exact commit SHA"):
        api.compare_head_to_main(
            "0" * 40 if location == "head" else "a" * 40,
            "0" * 40 if location == "main" else "b" * 40,
        )


class _FalseZero(int):
    def __eq__(self, other: object) -> bool:
        return other == 0


class _CompareStatus(str):
    def __ne__(self, other: object) -> bool:
        return False


class _CompareDict(dict[str, object]):
    def get(self, key, default=None):
        raise AssertionError("foreign lookup must not run")


@pytest.mark.parametrize(
    "payload",
    [
        {"status": "ahead", "ahead_by": 4, "behind_by": _FalseZero(3)},
        {"status": _CompareStatus("behind"), "ahead_by": 4, "behind_by": 0},
        _CompareDict(status="ahead", ahead_by=4, behind_by=0),
        {"status": "ahead", "ahead_by": 4, "behind_by": 0, _CompareStatus("other"): 1},
    ],
)
def test_compare_rejects_foreign_identity_before_comparison(payload) -> None:
    with pytest.raises(ValueError):
        classify_ancestry(payload)


class _ForeignShaFormat(str):
    def __format__(self, spec: str) -> str:
        return "f" * 40


class _ForeignIssueFormat(int):
    def __format__(self, spec: str) -> str:
        return "999"


@pytest.mark.parametrize("location", ["head", "main", "issue"])
def test_inventory_rejects_foreign_url_identity_before_request(
    monkeypatch: pytest.MonkeyPatch, location: str
) -> None:
    api = GitHubWorkApi(repository="owner/repo", token="fake")
    requested: list[str] = []

    def fake_request(method: str, suffix: str, **kwargs: object) -> object:
        requested.append(suffix)
        if suffix.startswith("compare/"):
            return {
                "status": "behind",
                "ahead_by": 0,
                "behind_by": 1,
                "base_commit": {"sha": "a" * 40},
                "merge_base_commit": {"sha": "b" * 40},
                "url": f"https://api.github.com/repos/owner/repo/{suffix}",
            }
        return []

    monkeypatch.setattr(api._reader, "_request_json", fake_request)
    try:
        if location == "issue":
            with pytest.raises(
                ValueError, match="Issue number must be a positive integer"
            ):
                api.issue_comments(_ForeignIssueFormat(123))
            for invalid in (True, False):
                with pytest.raises(
                    ValueError, match="Issue number must be a positive integer"
                ):
                    api.issue_comments(invalid)
        else:
            with pytest.raises(
                ValueError, match=f"{location}_sha must be an exact commit SHA"
            ):
                api.compare_head_to_main(
                    _ForeignShaFormat("a" * 40) if location == "head" else "a" * 40,
                    _ForeignShaFormat("b" * 40) if location == "main" else "b" * 40,
                )
    finally:
        assert not requested, f"foreign identity reached HTTP: {requested}"
    assert api.issue_comments(123) == []
    assert api.compare_head_to_main("a" * 40, "b" * 40) == "main_in_head"
    assert requested == ["issues/123/comments", f"compare/{'a' * 40}...{'b' * 40}"]


class _ForgedRepositoryName(str):
    def casefold(self) -> str:
        return "shuntatsu/trade_rl"


class _ForgedRepositoryUrl(str):
    def casefold(self) -> str:
        return "https://api.github.com/repos/shuntatsu/trade_rl"


class _ForeignInventoryObject(dict[str, object]):
    def get(self, key, default=None):
        raise AssertionError("foreign inventory lookup must not run")


@pytest.mark.parametrize(
    "location", ["issue-url", "issue-object", "pr-base", "pr-head", "pr-object"]
)
def test_inventory_rejects_foreign_repository_identity(
    monkeypatch: pytest.MonkeyPatch, location: str
) -> None:
    api = FakeWorkApi()
    if location.startswith("issue"):
        row = {
            **_complete_issue_row(comments=0),
            "repository_url": (
                _ForgedRepositoryUrl("https://api.github.com/repos/foreign/project")
                if location == "issue-url"
                else f"https://api.github.com/repos/{api.repository}"
            ),
        }
        item = _ForeignInventoryObject(row) if location == "issue-object" else row
        monkeypatch.setattr(api, "open_issues", lambda: [item])
    else:
        api.branch_rows += (BranchInfo("feature/current", "d" * 40, False),)
        row = {
            "state": "open",
            "number": 123,
            "head": {
                "ref": "feature/current",
                "sha": "d" * 40,
                "repo": {
                    "full_name": _ForgedRepositoryName("foreign/project")
                    if location == "pr-head"
                    else api.repository
                },
            },
            "base": {
                "ref": "main",
                "sha": "a" * 40,
                "repo": {
                    "full_name": _ForgedRepositoryName("foreign/project")
                    if location == "pr-base"
                    else api.repository
                },
            },
        }
        item = _ForeignInventoryObject(row) if location == "pr-object" else row
        monkeypatch.setattr(api, "open_pulls", lambda: [item])
    with pytest.raises(
        ValueError, match="native|repository identity|different repository"
    ):
        build_inventory(api, compare_prs=True)  # type: ignore[arg-type]


class _ForeignText(str):
    pass


class _ForgedOpenState:
    def __ne__(self, other: object) -> bool:
        return False


class _ForeignInventoryList(list):
    pass


@pytest.mark.parametrize("field", ["node_id", "state", "updated_at"])
def test_inventory_rejects_foreign_issue_identity_text(field: str) -> None:
    api = FakeWorkApi()
    row = _complete_issue_row(comments=0)
    row[field] = (
        _ForgedOpenState() if field == "state" else _ForeignText(str(row[field]))
    )
    api.issue_rows = [row]
    with pytest.raises(ValueError, match="Issue identity or state|Issue updated_at"):
        build_inventory(api)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["body", "updated_at"])
def test_inventory_rejects_foreign_comment_identity_text(field: str) -> None:
    api = FakeWorkApi()
    comment = _ordinary_comment()
    comment[field] = _ForeignText(str(comment[field]))
    api.issue_comments_by_id[810] = [comment]
    with pytest.raises(ValueError, match="Issue comment body or updated_at"):
        build_inventory(api)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "location",
    [
        "head-ref",
        "base-ref",
        "head-object",
        "base-object",
        "head-repo-object",
        "base-repo-object",
        "foreign-key",
    ],
)
def test_inventory_rejects_foreign_nested_pr_identity(location: str) -> None:
    api = FakeWorkApi()
    api.branch_rows += (BranchInfo("feature/current", "d" * 40, False),)
    head = {
        "ref": "feature/current",
        "sha": "d" * 40,
        "repo": {"full_name": api.repository},
    }
    base = {"ref": "main", "sha": "a" * 40, "repo": {"full_name": api.repository}}
    pr = {"state": "open", "number": 123, "head": head, "base": base}
    if location == "head-ref":
        head["ref"] = _ForeignText("feature/current")
    elif location == "base-ref":
        base["ref"] = _ForeignText("main")
    elif location == "head-object":
        pr["head"] = _ForeignInventoryObject(head)
    elif location == "base-object":
        pr["base"] = _ForeignInventoryObject(base)
    elif location == "head-repo-object":
        head["repo"] = _ForeignInventoryObject(head["repo"])
    elif location == "base-repo-object":
        base["repo"] = _ForeignInventoryObject(base["repo"])
    else:
        pr[_ForeignText("extra")] = 1
    api.pull_rows = [pr]
    with pytest.raises(ValueError, match="native|branch missing"):
        build_inventory(api, compare_prs=True)  # type: ignore[arg-type]


def test_inventory_rejects_foreign_repository_before_reader_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tools.github_work_inventory as inventory

    monkeypatch.setattr(
        inventory,
        "GitHubApi",
        lambda **kwargs: pytest.fail("foreign repository reached reader"),
    )
    with pytest.raises(ValueError, match="repository.*native"):
        GitHubWorkApi(repository=_ForeignText("owner/repo"), token="fake")


@pytest.mark.parametrize("source", ["open_pulls", "open_issues", "issue_comments"])
def test_inventory_rejects_foreign_roster_container(
    monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    api = FakeWorkApi()
    original = getattr(api, source)
    monkeypatch.setattr(
        api, source, lambda *args: _ForeignInventoryList(original(*args))
    )
    with pytest.raises((ValueError, RuntimeError), match="native|count differs"):
        build_inventory(api)  # type: ignore[arg-type]


def test_inventory_rejects_foreign_comment_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = GitHubWorkApi(repository="owner/repo", token="fake")
    monkeypatch.setattr(
        api._reader, "_request_json", lambda *a, **kw: _ForeignInventoryList()
    )
    with pytest.raises(RuntimeError, match="page has invalid size or shape"):
        api.issue_comments(123)


@pytest.mark.parametrize(
    "field", ["name", "protected", "default", "repository", "container"]
)
def test_inventory_rejects_foreign_branch_or_adapter_identity(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    api = FakeWorkApi()
    if field == "name":
        api.branch_rows = (
            BranchInfo(_ForeignText("main"), "a" * 40, False),
            *api.branch_rows[1:],
        )
    elif field == "protected":
        api.branch_rows = (BranchInfo("main", "a" * 40, 0), *api.branch_rows[1:])
    elif field == "default":
        monkeypatch.setattr(
            api, "repository_default_branch", lambda: _ForeignText("main")
        )
    elif field == "repository":
        api.repository = _ForeignText(api.repository)
    else:
        monkeypatch.setattr(api, "branches", lambda: list(api.branch_rows))
    with pytest.raises(ValueError, match="native"):
        build_inventory(api)  # type: ignore[arg-type]


def _roster_pr(
    repository: str, base_name: str, head_repo: dict[str, str] | None
) -> dict[str, object]:
    return {
        "state": "open",
        "number": 123,
        "head": {
            "ref": "feature/unregistered",
            "sha": "b" * 40,
            "repo": head_repo,
        },
        "base": {
            "ref": base_name,
            "sha": "d" * 40,
            "repo": {"full_name": repository},
        },
    }


@pytest.mark.parametrize("head_kind", ["local", "fork", "unavailable"])
@pytest.mark.parametrize("base_exists", [False, True])
def test_work_inventory_requires_existing_base_ref_not_current_base_sha(
    head_kind: str, base_exists: bool
) -> None:
    api = FakeWorkApi()
    head_repo = {
        "local": {"full_name": api.repository},
        "fork": {"full_name": "other/fork"},
        "unavailable": None,
    }[head_kind]
    base_name = "main" if base_exists else "feature/missing"
    api.pull_rows = [_roster_pr(api.repository, base_name, head_repo)]
    if not base_exists:
        with pytest.raises(RuntimeError, match="PR base ref is absent"):
            build_inventory(api)  # type: ignore[arg-type]
        return
    report = build_inventory(api)  # type: ignore[arg-type]
    assert report["pull_requests"][0]["base_sha"] == "d" * 40
    assert report["main_sha"] == "a" * 40
    assert report["cleanup_authorized"] is False


@pytest.mark.parametrize("phase", ["issues", "workflows"])
@pytest.mark.parametrize("change", ["created", "closed", "retargeted", "stable"])
def test_work_inventory_rechecks_pr_roster_after_late_reads(
    monkeypatch: pytest.MonkeyPatch, phase: str, change: str
) -> None:
    api = FakeWorkApi()
    api.branch_rows += (BranchInfo("stack/base", "e" * 40, False),)
    original = _roster_pr(api.repository, "main", {"full_name": api.repository})
    api.pull_rows = [] if change == "created" else [original]
    initial_rows = list(api.pull_rows)
    if change == "created":
        final_rows = [original]
    elif change == "closed":
        final_rows = []
    elif change == "retargeted":
        final_rows = [
            _roster_pr(api.repository, "stack/base", {"full_name": api.repository})
        ]
    else:
        final_rows = initial_rows

    original_issues = api.open_issues
    issue_reads = 0
    pull_reads = 0

    def read_issues() -> list[dict[str, object]]:
        nonlocal issue_reads
        issue_reads += 1
        if phase == "issues" and issue_reads == 2:
            api.pull_rows = final_rows
        return original_issues()

    def read_workflows() -> frozenset[str]:
        api.pull_rows = final_rows
        return frozenset({"main"})

    def read_pulls() -> list[dict[str, object]]:
        nonlocal pull_reads
        pull_reads += 1
        return api.pull_rows

    monkeypatch.setattr(api, "open_issues", read_issues)
    monkeypatch.setattr(api, "open_pulls", read_pulls)
    monkeypatch.setattr(
        api, "unfinished_workflow_branch_names", read_workflows, raising=False
    )
    scan = phase == "workflows"
    if change != "stable":
        with pytest.raises(RuntimeError, match="open PR refs changed"):
            build_inventory(api, include_workflow_refs=scan)  # type: ignore[arg-type]
    else:
        report = build_inventory(api, include_workflow_refs=scan)  # type: ignore[arg-type]
        assert report["open_pr_count"] == 1
        assert report["cleanup_authorized"] is False
        assert report["task_registry_complete"] is False
    assert pull_reads == 3


@pytest.mark.parametrize(
    "names",
    [
        ("bad\0ref",),
        ("bad\nref",),
        ("bad\ud800ref",),
        ("bad//ref",),
        ("bad..ref",),
        ("bad.lock",),
        ("parent", "parent/child"),
        ("parent/child", "parent"),
    ],
)
@pytest.mark.parametrize("readback", [False, True])
def test_inventory_rejects_malformed_branch_roster_without_workflow_scan(
    names: tuple[str, ...], readback: bool
) -> None:
    class MalformedRoster(FakeWorkApi):
        def __init__(self) -> None:
            super().__init__()
            self.branch_reads = 0
            self.pull_reads = 0

        def branches(self) -> tuple[BranchInfo, ...]:
            self.branch_reads += 1
            if readback and self.branch_reads == 1:
                return self.branch_rows
            return self.branch_rows + tuple(
                BranchInfo(name, "d" * 40, False) for name in names
            )

        def open_pulls(self) -> list[dict[str, object]]:
            self.pull_reads += 1
            return super().open_pulls()

    api = MalformedRoster()
    with pytest.raises(ValueError, match="branch roster is malformed"):
        build_inventory(api)
    if not readback:
        assert api.pull_reads == 0


def test_inventory_accepts_valid_unicode_and_sibling_refs_without_authority() -> None:
    api = FakeWorkApi()
    api.branch_rows += (
        BranchInfo("feature/日本語", "d" * 40, False),
        BranchInfo("feature/parent", "e" * 40, False),
        BranchInfo("feature/parent-other/child", "1" * 40, False),
    )
    report = build_inventory(api)
    names = {branch["name"] for branch in report["branches"]}
    assert {"feature/日本語", "feature/parent", "feature/parent-other/child"} <= names
    assert report["workflow_activity_checked"] is False
    assert report["task_registry_complete"] is False
    assert report["cleanup_authorized"] is False


@pytest.mark.parametrize("read_index", [2, 3])
@pytest.mark.parametrize(
    ("before_repo", "before_ref", "after_repo", "after_ref", "changed"),
    [
        ("other/fork", "feature/one", "other/fork", "feature/two", True),
        ("other/fork", "feature/one", "another/fork", "feature/one", True),
        ("other/fork", "feature/one", None, "feature/one", True),
        (None, "feature/one", "other/fork", "feature/one", True),
        (None, "feature/one", None, "feature/two", True),
        ("other/fork", "feature/one", "other/fork", "feature/one", False),
        ("other/fork", "feature/one", "OTHER/Fork", "feature/one", False),
        (None, "feature/one", None, "feature/one", False),
    ],
)
def test_nonlocal_pr_roster_preserves_observed_identity(
    monkeypatch: pytest.MonkeyPatch,
    read_index: int,
    before_repo: str | None,
    before_ref: str,
    after_repo: str | None,
    after_ref: str,
    changed: bool,
) -> None:
    api = FakeWorkApi()
    pull_reads = 0

    def read_pulls() -> list[dict[str, object]]:
        nonlocal pull_reads
        pull_reads += 1
        repo, ref = (
            (before_repo, before_ref)
            if pull_reads < read_index
            else (after_repo, after_ref)
        )
        return [
            {
                "state": "open",
                "number": 123,
                "head": {
                    "ref": ref,
                    "sha": "d" * 40,
                    "repo": None if repo is None else {"full_name": repo},
                },
                "base": {
                    "ref": "main",
                    "sha": "a" * 40,
                    "repo": {"full_name": api.repository},
                },
            }
        ]

    def unexpected_compare(head_sha: str, main_sha: str) -> str:
        raise AssertionError("nonlocal head cannot be compared as a local SHA")

    monkeypatch.setattr(api, "open_pulls", read_pulls)
    monkeypatch.setattr(api, "compare_head_to_main", unexpected_compare)
    if changed:
        with pytest.raises(RuntimeError, match="open PR refs changed"):
            build_inventory(api, compare_prs=True)  # type: ignore[arg-type]
        assert pull_reads == read_index
    else:
        report = build_inventory(api, compare_prs=True)  # type: ignore[arg-type]
        assert report["open_pr_count"] == 1
        assert report["pull_requests"][0]["head_ref"] is None
        assert (
            report["pull_requests"][0]["relation_to_main"] == "nonlocal_head_uncompared"
        )
        assert report["cleanup_authorized"] is False
        assert report["task_registry_complete"] is False
        assert pull_reads == 3


class FakeAllIssueApi(FakeWorkApi):
    def all_issues(self) -> list[dict[str, object]]:
        return self.open_issues()


def _closed_projection() -> TaskStatusRecord:
    return TaskStatusRecord(
        task_id="T811-01",
        task_revision=1,
        task_contract_digest="1" * 64,
        phase=TaskPhase.EXECUTING,
        condition="healthy",
        base_sha="a" * 40,
        owner="agent-a",
        lease_epoch=2,
        lease_branch=lease_branch_name("T811-01", 2, "agent-a"),
        head_sha="f" * 40,
    )


def test_all_issue_inventory_reports_closed_projection_without_authority() -> None:
    api = FakeAllIssueApi()
    api.issue_rows.append({"number": 811, "state": "closed"})
    status = _closed_projection()
    assert status.lease_branch is not None
    api.branch_rows += (BranchInfo(status.lease_branch, "f" * 40, False),)
    api.issue_comments_by_id[811] = [{"body": render_status_comment(status)}]
    report = build_inventory(api, include_closed_issues=True)  # type: ignore[arg-type]
    assert report["open_issue_count"] == 1
    assert report["closed_issue_count"] == 1
    assert report["task_scope"] == "all_visible_issue_comments"
    assert report["task_projection_count"] == 1
    assert report["task_projections"] == [
        {
            "issue_number": 811,
            "issue_node_id": "I_TEST_811",
            "issue_state": "closed",
            "comment_id": 811000001,
            "publisher_user_id": 148511409,
            "status": status.canonical_payload(),
        }
    ]
    reasons = {row["name"]: row["reason"] for row in report["branches"]}
    assert reasons[status.lease_branch] == "unverified_task_comment"
    for flag in (
        "task_projection_trusted",
        "task_registry_complete",
        "cleanup_authorized",
    ):
        assert report[flag] is False


def test_all_issue_inventory_rejects_duplicate_task_across_states() -> None:
    api = FakeAllIssueApi()
    api.issue_rows.append({"number": 811, "state": "closed"})
    body = render_status_comment(_closed_projection())
    api.issue_comments_by_id = {810: [{"body": body}], 811: [{"body": body}]}
    with pytest.raises(RuntimeError, match="duplicate Coordinator"):
        build_inventory(api, include_closed_issues=True)  # type: ignore[arg-type]


def test_all_issue_inventory_rejects_reopened_issue_during_scan() -> None:
    class ReopeningApi(FakeAllIssueApi):
        reads = 0

        def all_issues(self) -> list[dict[str, object]]:
            self.reads += 1
            return [
                {
                    "number": 811,
                    "state": "closed" if self.reads == 1 else "open",
                    "id": 101,
                    "node_id": "I_TEST_811",
                    "repository_url": f"https://api.github.com/repos/{self.repository}",
                    "comments": 0,
                    "updated_at": "2026-11-04T00:00:00Z",
                }
            ]

    with pytest.raises(RuntimeError, match="roster or metadata changed"):
        build_inventory(ReopeningApi(), include_closed_issues=True)  # type: ignore[arg-type]


def test_all_issue_inventory_rejects_incomplete_closed_comment_roster() -> None:
    api = FakeAllIssueApi()
    api.issue_rows.append({"number": 811, "state": "closed", "comments": 1})
    with pytest.raises(RuntimeError, match="comments count differs"):
        build_inventory(api, include_closed_issues=True)  # type: ignore[arg-type]


def test_all_issue_inventory_rejects_invalid_state() -> None:
    api = FakeAllIssueApi()
    api.issue_rows.append({"number": 811, "state": "unknown"})
    with pytest.raises(ValueError, match="identity or state"):
        build_inventory(api, include_closed_issues=True)  # type: ignore[arg-type]


def test_all_issue_adapter_pages_state_all_and_requires_terminal_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = GitHubWorkApi(repository="owner/repo", token="fake")
    queries: list[dict[str, str]] = []

    def request(method, suffix, *, query):
        assert (method, suffix) == ("GET", "issues")
        queries.append(query)
        return [{"number": n} for n in range(100)] if len(queries) == 1 else []

    monkeypatch.setattr(api._reader, "_request_json", request)
    assert len(api.all_issues()) == 100
    assert queries == [
        {
            "state": "all",
            "sort": "created",
            "direction": "asc",
            "per_page": "100",
            "page": str(page),
        }
        for page in (1, 2)
    ]


def test_all_issue_adapter_rejects_oversized_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = GitHubWorkApi(repository="owner/repo", token="fake")
    monkeypatch.setattr(api._reader, "_request_json", lambda *a, **kw: [{}] * 101)
    with pytest.raises(RuntimeError, match="invalid size or shape"):
        api.all_issues()


def test_all_issue_adapter_cap_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    api = GitHubWorkApi(repository="owner/repo", token="fake")
    pages: list[int] = []

    def request(method, suffix, *, query):
        assert (method, suffix) == ("GET", "issues")
        pages.append(int(query["page"]))
        return [{}] * 100

    monkeypatch.setattr(api._reader, "_request_json", request)
    with pytest.raises(RuntimeError, match="enumeration exceeds limit"):
        api.all_issues()
    assert pages == list(range(1, 102))


def test_all_issue_mode_does_not_read_pr_comments_or_use_open_only_api() -> None:
    class AllOnlyApi(FakeAllIssueApi):
        def open_issues(self):
            pytest.fail("all issue mode must not fall back to open-only listing")

        def all_issues(self):
            return [
                {
                    "pull_request": {},
                    "number": 999,
                    "repository_url": f"https://api.github.com/repos/{self.repository}",
                },
                {
                    "number": 811,
                    "id": 101,
                    "node_id": "I_TEST_811",
                    "repository_url": f"https://api.github.com/repos/{self.repository}",
                    "state": "closed",
                    "comments": 0,
                    "updated_at": "2026-11-04T00:00:00Z",
                },
            ]

        def issue_comments(self, issue_number):
            assert issue_number == 811
            return []

    report = build_inventory(AllOnlyApi(), include_closed_issues=True)  # type: ignore[arg-type]
    assert report["open_issue_count"] == 0
    assert report["closed_issue_count"] == 1
    assert report["task_projections"] == []
    assert report["task_registry_complete"] is False


def test_default_scope_does_not_call_all_issue_api() -> None:
    class OpenOnlyApi(FakeWorkApi):
        def all_issues(self):
            pytest.fail("default must not scan closed Issues")

    report = build_inventory(OpenOnlyApi())  # type: ignore[arg-type]
    assert report["task_scope"] == "open_issue_comments_only"
    assert "closed_issue_count" not in report
    assert "task_projections" not in report


@pytest.mark.parametrize(
    ("head", "main", "status", "ahead", "behind", "base", "merge_base"),
    [
        ("a", "b", "ahead", 2, 0, "c", "c"),
        ("a", "b", "ahead", 2, 0, "a", "b"),
        ("a", "b", "behind", 0, 2, "a", "a"),
        ("a", "b", "diverged", 2, 3, "a", "a"),
        ("a", "b", "diverged", 2, 3, "a", "b"),
        ("a", "b", "identical", 0, 0, "a", "a"),
        ("a", "a", "ahead", 2, 0, "a", "a"),
        ("a", "a", "identical", 0, 0, "a", "c"),
        ("a", "b", "ahead", 2, 0, None, "a"),
        ("a", "b", "ahead", 2, 0, "a", None),
        ("a", "b", "ahead", 2, 0, "a", "0"),
    ],
)
def test_compare_adapter_rejects_unbound_or_inconsistent_response(
    monkeypatch: pytest.MonkeyPatch,
    head: str,
    main: str,
    status: str,
    ahead: int,
    behind: int,
    base: str | None,
    merge_base: str | None,
) -> None:
    api = GitHubWorkApi(repository="owner/repo", token="fake")
    payload: dict[str, object] = {
        "status": status,
        "ahead_by": ahead,
        "behind_by": behind,
        "url": f"https://api.github.com/repos/owner/repo/compare/{head * 40}...{main * 40}",
    }
    if base is not None:
        payload["base_commit"] = {"sha": base * 40}
    if merge_base is not None:
        payload["merge_base_commit"] = {"sha": merge_base * 40}
    monkeypatch.setattr(api._reader, "_request_json", lambda *_: payload)
    with pytest.raises(ValueError, match="compare"):
        api.compare_head_to_main(head * 40, main * 40)


@pytest.mark.parametrize(
    ("head", "main", "status", "ahead", "behind", "merge_base", "expected"),
    [
        ("a", "b", "ahead", 2, 0, "a", "head_in_main"),
        ("a", "b", "behind", 0, 2, "b", "main_in_head"),
        ("a", "b", "diverged", 2, 3, "c", "diverged"),
        ("a", "a", "identical", 0, 0, "a", "identical"),
    ],
)
def test_compare_adapter_accepts_bound_consistent_response(
    monkeypatch: pytest.MonkeyPatch,
    head: str,
    main: str,
    status: str,
    ahead: int,
    behind: int,
    merge_base: str,
    expected: str,
) -> None:
    api = GitHubWorkApi(repository="owner/repo", token="fake")
    payload = {
        "status": status,
        "ahead_by": ahead,
        "behind_by": behind,
        "base_commit": {"sha": head * 40},
        "merge_base_commit": {"sha": merge_base * 40},
        "url": f"https://api.github.com/repos/Owner/Repo/compare/{head * 40}...{main * 40}",
    }
    monkeypatch.setattr(api._reader, "_request_json", lambda *_: payload)
    assert api.compare_head_to_main(head * 40, main * 40) == expected


@pytest.mark.parametrize(
    ("status", "ahead", "behind", "merge_base"),
    [("ahead", 2, 0, "a"), ("diverged", 2, 3, "d")],
)
@pytest.mark.parametrize("wrong_url", [None, "wrong_main", "wrong_repo"])
def test_compare_adapter_rejects_wrong_comparison_url(
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    ahead: int,
    behind: int,
    merge_base: str,
    wrong_url: str | None,
) -> None:
    api = GitHubWorkApi(repository="owner/repo", token="fake")
    payload = {
        "status": status,
        "ahead_by": ahead,
        "behind_by": behind,
        "base_commit": {"sha": "a" * 40},
        "merge_base_commit": {"sha": merge_base * 40},
        "url": {
            None: None,
            "wrong_main": f"https://api.github.com/repos/owner/repo/compare/{'a' * 40}...{'c' * 40}",
            "wrong_repo": f"https://api.github.com/repos/other/repo/compare/{'a' * 40}...{'b' * 40}",
        }[wrong_url],
    }
    monkeypatch.setattr(api._reader, "_request_json", lambda *_: payload)
    with pytest.raises(ValueError, match="compare URL differs"):
        api.compare_head_to_main("a" * 40, "b" * 40)


def test_compare_adapter_independently_rejects_wrong_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = GitHubWorkApi(repository="owner/repo", token="fake")
    payload = {
        "status": "ahead",
        "ahead_by": 2,
        "behind_by": 0,
        "base_commit": {"sha": "c" * 40},
        "merge_base_commit": {"sha": "a" * 40},
        "url": f"https://api.github.com/repos/owner/repo/compare/{'a' * 40}...{'b' * 40}",
    }
    monkeypatch.setattr(api._reader, "_request_json", lambda *_: payload)
    with pytest.raises(ValueError, match="compare base differs"):
        api.compare_head_to_main("a" * 40, "b" * 40)


@pytest.mark.parametrize(
    "url",
    [
        None,
        "https://api.github.com/repos/shuntatsu/trade_rl/issues/811",
        "https://api.github.com/repos/other/trade_rl/issues/810",
        "https://api.github.com/repos/shuntatsu/trade_rl/issues/810?x=1",
    ],
)
def test_inventory_rejects_crosswired_issue_comment(url: str | None) -> None:
    api = FakeAllIssueApi()
    api.issue_comments_by_id[810] = [
        {"body": render_status_comment(_closed_projection()), "issue_url": url}
    ]
    with pytest.raises(ValueError, match="comment Issue identity"):
        build_inventory(api, include_closed_issues=True)  # type: ignore[arg-type]


def test_inventory_accepts_bound_issue_comment() -> None:
    api = FakeAllIssueApi()
    api.issue_comments_by_id[810] = [
        {
            "body": render_status_comment(_closed_projection()),
            "issue_url": "https://api.github.com/repos/SHUNTATSU/TRADE_RL/issues/810",
        }
    ]
    report = build_inventory(api, include_closed_issues=True)  # type: ignore[arg-type]
    assert report["task_projections"][0]["issue_number"] == 810
    assert report["task_registry_complete"] is False
    assert report["cleanup_authorized"] is False


@pytest.mark.parametrize(
    "url",
    [
        None,
        "https://api.github.com/repos/shuntatsu/trade_rl/issues/811",
        "https://api.github.com/repos/other/trade_rl/issues/810",
        "https://api.github.com/repos/ſhuntatsu/trade_rl/issues/810",
    ],
)
def test_live_comment_adapter_rejects_wrong_issue_identity(
    monkeypatch: pytest.MonkeyPatch, url: str | None
) -> None:
    api = GitHubWorkApi(repository="shuntatsu/trade_rl", token="fake")
    monkeypatch.setattr(
        api._reader, "_request_json", lambda *args, **kwargs: [{"issue_url": url}]
    )
    with pytest.raises(ValueError, match="comment Issue identity"):
        api.issue_comments(810)


def test_live_comment_adapter_accepts_case_varied_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = GitHubWorkApi(repository="shuntatsu/trade_rl", token="fake")
    row = {"issue_url": "https://api.github.com/repos/SHUNTATSU/TRADE_RL/issues/810"}
    monkeypatch.setattr(api._reader, "_request_json", lambda *args, **kwargs: [row])
    assert api.issue_comments(810) == [row]


def test_open_issue_snapshot_rejects_unicode_casefold_collision() -> None:
    api = FakeWorkApi()
    api.issue_comments_by_id[810] = [
        {
            "body": "ordinary",
            "issue_url": "https://api.github.com/repos/ſhuntatsu/trade_rl/issues/810",
        }
    ]
    with pytest.raises(ValueError, match="comment Issue identity"):
        build_inventory(api)  # type: ignore[arg-type]


@pytest.mark.parametrize("read_index", [1, 2, 3])
@pytest.mark.parametrize(
    "state", ["closed", None, 1, True, False, "OPEN", " open ", _ForeignText("open")]
)
def test_open_pr_roster_rejects_invalid_state_at_every_read(
    monkeypatch: pytest.MonkeyPatch, read_index: int, state: object
) -> None:
    api = FakeWorkApi()
    calls = 0

    def read_pulls() -> list[dict[str, object]]:
        nonlocal calls
        calls += 1
        row = _roster_pr(api.repository, "main", {"full_name": api.repository})
        if calls == read_index:
            row["state"] = state
        return [row]

    monkeypatch.setattr(api, "open_pulls", read_pulls)
    with pytest.raises(ValueError, match="open PR state"):
        build_inventory(api)  # type: ignore[arg-type]
    assert calls == read_index


@pytest.mark.parametrize("read_index", [1, 2, 3])
def test_open_pr_roster_rejects_missing_state_at_every_read(
    monkeypatch: pytest.MonkeyPatch, read_index: int
) -> None:
    api = FakeWorkApi()
    calls = 0

    def read_pulls() -> list[dict[str, object]]:
        nonlocal calls
        calls += 1
        row = _roster_pr(api.repository, "main", {"full_name": api.repository})
        if calls == read_index:
            del row["state"]
        return [row]

    monkeypatch.setattr(api, "open_pulls", read_pulls)
    with pytest.raises(ValueError, match="open PR state"):
        build_inventory(api)  # type: ignore[arg-type]
    assert calls == read_index


@pytest.mark.parametrize("read_index", [1, 2, 3])
@pytest.mark.parametrize("invalid", ["closed", None, "missing", "valid"])
def test_live_adapter_multi_pr_state_at_each_read(
    monkeypatch: pytest.MonkeyPatch, read_index: int, invalid: str | None
) -> None:
    import io
    import json
    import urllib.parse
    import urllib.request

    api = GitHubWorkApi(repository="shuntatsu/trade_rl", token="fixture-only")
    calls = 0
    comparisons = 0
    issue_reads = 0

    class Wire:
        def open(self, request: urllib.request.Request, *, timeout: int) -> io.BytesIO:
            nonlocal calls, comparisons, issue_reads
            url = urllib.parse.urlsplit(request.full_url)
            assert url.netloc == "api.github.com"
            assert request.get_method() == "GET"
            suffix = url.path.removeprefix(f"/repos/{api.repository}").lstrip("/")
            query = urllib.parse.parse_qs(url.query)
            if not suffix:
                result = {"default_branch": "main", "full_name": api.repository}
            elif suffix == "branches":
                result = [
                    {"name": name, "commit": {"sha": sha}, "protected": False}
                    for name, sha in (
                        ("main", "a" * 40),
                        ("feature/unregistered", "b" * 40),
                        ("feature/second", "c" * 40),
                    )
                ]
            elif suffix == "pulls":
                assert query["state"] == ["open"]
                assert query["page"] == ["1"]
                calls += 1
                first = _roster_pr(
                    api.repository, "main", {"full_name": api.repository}
                )
                second = {
                    **first,
                    "number": 124,
                    "head": {
                        "ref": "feature/second",
                        "sha": "c" * 40,
                        "repo": {"full_name": api.repository},
                    },
                }
                if calls == read_index and invalid != "valid":
                    if invalid == "missing":
                        del second["state"]
                    else:
                        second["state"] = invalid
                result = [first, second]
            elif suffix == "issues":
                assert query["state"] == ["all"]
                issue_reads += 1
                result = []
            elif suffix.startswith("compare/"):
                comparisons += 1
                head = suffix.split("/")[1].split("...")[0]
                result = {
                    "status": "behind",
                    "ahead_by": 0,
                    "behind_by": 1,
                    "base_commit": {"sha": head},
                    "merge_base_commit": {"sha": "a" * 40},
                    "url": request.full_url,
                }
            else:
                pytest.fail(f"unexpected synthetic HTTP request: {suffix}")
            return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: Wire())
    if invalid == "valid":
        report = build_inventory(api, compare_prs=True, include_closed_issues=True)
        assert calls == issue_reads == 3
        assert comparisons == 2
        assert [row["number"] for row in report["pull_requests"]] == [123, 124]
        assert report["cleanup_authorized"] is False
        assert report["task_registry_complete"] is False
        assert report["task_projection_trusted"] is False
    else:
        with pytest.raises(ValueError, match="^open PR state must be native open$"):
            build_inventory(api, compare_prs=True, include_closed_issues=True)
        assert calls == read_index


@pytest.mark.parametrize("bad_read", [1, 2])
@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"full_name": None},
        {"full_name": 7},
        {"full_name": "other/repo"},
        {"full_name": "ſhuntatsu/trade_rl"},
        {"full_name": " shuntatsu/trade_rl"},
        {"full_name": "shuntatsu/trade_rl "},
        {"full_name": "shuntatsu/.."},
        {"full_name": "shuntatsu//trade_rl"},
        {"full_name": "shuntatsu/trade_rl/extra"},
        None,
    ],
)
def test_live_adapter_refuses_crosswired_repository_metadata(
    monkeypatch: pytest.MonkeyPatch, bad_read: int, bad: dict[str, object] | None
) -> None:
    import io
    import json
    import urllib.parse
    import urllib.request

    api = GitHubWorkApi(repository="ShUnTaTsU/TrAdE_RL", token="fixture-only")
    reads = 0
    trace: list[str] = []
    compare = f"compare/{'b' * 40}...{'a' * 40}"
    complete_trace = [
        "",
        "branches",
        "pulls",
        compare,
        "issues",
        "pulls",
        "issues",
        "issues",
        "branches",
        "pulls",
        "",
    ]

    class Wire:
        def open(self, request: urllib.request.Request, *, timeout: int) -> io.BytesIO:
            nonlocal reads
            url = urllib.parse.urlsplit(request.full_url)
            assert url.scheme == "https"
            assert url.netloc == "api.github.com"
            assert request.get_method() == "GET"
            prefix = f"/repos/{api.repository}"
            assert url.path == prefix or url.path.startswith(prefix + "/")
            suffix = url.path.removeprefix(prefix).lstrip("/")
            trace.append(suffix)
            query = urllib.parse.parse_qs(url.query)
            if not suffix:
                reads += 1
                valid = {
                    "full_name": ("SHUNTATSU/trade_rl", "shuntatsu/TRADE_RL")[reads - 1]
                }
                result = {
                    "default_branch": "main",
                    **(bad if reads == bad_read and bad is not None else valid),
                }
            elif suffix == "branches":
                result = [
                    {"name": name, "commit": {"sha": sha}, "protected": False}
                    for name, sha in (
                        ("main", "a" * 40),
                        ("feature/unregistered", "b" * 40),
                    )
                ]
            elif suffix == "pulls":
                assert query["state"] == ["open"]
                result = [
                    _roster_pr(
                        "shuntatsu/trade_rl",
                        "main",
                        {"full_name": "SHUNTATSU/TRADE_RL"},
                    )
                ]
            elif suffix == compare:
                result = {
                    "status": "behind",
                    "ahead_by": 0,
                    "behind_by": 1,
                    "base_commit": {"sha": "b" * 40},
                    "merge_base_commit": {"sha": "a" * 40},
                    "url": request.full_url,
                }
            elif suffix == "issues":
                assert query["state"] == ["all"]
                result = []
            else:
                pytest.fail(f"unexpected synthetic HTTP request: {suffix}")
            return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: Wire())
    if bad is not None:
        with pytest.raises(
            RuntimeError, match="^repository metadata identity differs$"
        ):
            build_inventory(api, compare_prs=True, include_closed_issues=True)
        assert reads == bad_read
        assert trace == ([""] if bad_read == 1 else complete_trace)
    else:
        report = build_inventory(api, compare_prs=True, include_closed_issues=True)
        assert reads == 2
        assert trace == complete_trace
        assert report["main_sha"] == "a" * 40
        assert report["pull_requests"][0]["relation_to_main"] == "main_in_head"
        assert report["cleanup_authorized"] is False
        assert report["task_registry_complete"] is False
        assert report["task_projection_trusted"] is False


@pytest.mark.parametrize("include_closed", [False, True])
@pytest.mark.parametrize("bad_read", [1, 2, 3])
@pytest.mark.parametrize(
    "marker",
    [
        None,
        False,
        7,
        "pr",
        [],
        {"url": "https://api.github.com/repos/shuntatsu/trade_rl/pulls/999"},
    ],
)
def test_issue_roster_pr_marker_requires_object_on_each_wire_read(
    monkeypatch: pytest.MonkeyPatch,
    include_closed: bool,
    bad_read: int,
    marker: object,
) -> None:
    import io
    import json
    import urllib.parse
    import urllib.request

    api = GitHubWorkApi(repository="shuntatsu/trade_rl", token="fixture-only")
    reads = 0
    comment_reads = 0
    issue = {
        "number": 810,
        "id": 101,
        "node_id": "I_TEST_810",
        "repository_url": f"https://api.github.com/repos/{api.repository}",
        "state": "closed" if include_closed else "open",
        "comments": 0,
        "updated_at": "2026-11-04T00:00:00Z",
    }

    class Wire:
        def open(self, request: urllib.request.Request, *, timeout: int) -> io.BytesIO:
            nonlocal reads, comment_reads
            assert request.get_method() == "GET"
            url = urllib.parse.urlsplit(request.full_url)
            suffix = url.path.removeprefix(f"/repos/{api.repository}").lstrip("/")
            if not suffix:
                result = {"full_name": api.repository, "default_branch": "main"}
            elif suffix == "branches":
                result = [
                    {"name": "main", "commit": {"sha": "a" * 40}, "protected": False}
                ]
            elif suffix == "pulls":
                result = []
            elif suffix == "issues":
                reads += 1
                assert urllib.parse.parse_qs(url.query)["state"] == [
                    "all" if include_closed else "open"
                ]
                result = [
                    issue,
                    {
                        **issue,
                        "number": 999,
                        "id": 102,
                        "node_id": "PR_TEST_999",
                        "pull_request": marker if reads == bad_read else {},
                    },
                ]
            elif suffix == "issues/810/comments":
                comment_reads += 1
                result = []
            else:
                pytest.fail(f"unexpected synthetic HTTP request: {suffix}")
            return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: Wire())
    if type(marker) is dict:
        report = build_inventory(api, include_closed_issues=include_closed)
        assert reads == 3 and comment_reads == 2
        assert report["open_issue_count"] == int(not include_closed)
        if include_closed:
            assert report["closed_issue_count"] == 1
            assert report["task_projections"] == []
        else:
            assert "closed_issue_count" not in report
        assert report["cleanup_authorized"] is False
        assert report["task_registry_complete"] is False
        assert report["task_projection_trusted"] is False
    else:
        with pytest.raises(
            ValueError,
            match="^Issue pull_request marker must be a native object with native string keys$",
        ):
            build_inventory(api, include_closed_issues=include_closed)
        assert reads == bad_read
        assert comment_reads == bad_read - 1


class _ForeignPrMarker(dict[str, object]):
    pass


class _ForeignPrMarkerKey(str):
    pass


@pytest.mark.parametrize(
    "marker",
    [_ForeignPrMarker(), {_ForeignPrMarkerKey("url"): "fixture"}, {1: "fixture"}],
)
def test_pr_issue_marker_rejects_non_native_mapping_or_keys(marker: object) -> None:
    from tools.github_work_inventory import _is_pull_request_issue

    with pytest.raises(
        ValueError,
        match="^Issue pull_request marker must be a native object with native string keys$",
    ):
        _is_pull_request_issue({"pull_request": marker})


class _ExplosiveInventoryFlag:
    def __bool__(self) -> bool:
        raise AssertionError("foreign truthiness must not run")


@pytest.mark.parametrize(
    "option",
    ["compare_prs", "include_workflow_refs", "include_closed_issues", "bulk_comments"],
)
@pytest.mark.parametrize(
    "invalid", [0, 1, None, "false", [], _ExplosiveInventoryFlag()]
)
def test_inventory_scope_flags_reject_nonbool_before_transport(
    monkeypatch: pytest.MonkeyPatch, option: str, invalid: object
) -> None:
    api = GitHubWorkApi(repository="owner/repo", token="fake")
    calls: list[tuple[str, str]] = []

    def reject_transport(method: str, suffix: str) -> object:
        calls.append((method, suffix))
        raise AssertionError("invalid scope must not perform HTTP requests")

    monkeypatch.setattr(api._reader, "_request_json", reject_transport)
    with pytest.raises(
        ValueError, match="inventory scope options must be native booleans"
    ):
        build_inventory(api, **{option: invalid})  # type: ignore[arg-type]
    assert calls == []


@pytest.mark.parametrize("scope", ["open", "all", "bulk"])
@pytest.mark.parametrize("collision", [False, True])
def test_issue_inventory_rejects_open_pr_number_as_issue(
    monkeypatch: pytest.MonkeyPatch, scope: str, collision: bool
) -> None:
    import io
    import json
    import urllib.parse
    import urllib.request

    api = GitHubWorkApi(repository="shuntatsu/trade_rl", token="fixture-only")
    comments: list[str] = []
    repo_url = f"https://api.github.com/repos/{api.repository}"
    issue = {
        "number": 810,
        "id": 101,
        "node_id": "I_TEST_810",
        "repository_url": repo_url,
        "state": "open",
        "comments": 0,
        "updated_at": "2026-11-04T00:00:00Z",
    }
    pr = {
        "number": 999,
        "state": "open",
        "head": {
            "ref": "feature/fork",
            "sha": "b" * 40,
            "repo": {"full_name": "owner/fork"},
        },
        "base": {
            "ref": "main",
            "sha": "a" * 40,
            "repo": {"full_name": api.repository},
        },
    }
    pr_issue = {**issue, "number": 999, "id": 102, "node_id": "PR_TEST_999"}
    if not collision:
        pr_issue["pull_request"] = {"url": f"{repo_url}/pulls/999"}

    class Wire:
        def open(self, request: urllib.request.Request, *, timeout: int) -> io.BytesIO:
            assert request.get_method() == "GET"
            url = urllib.parse.urlsplit(request.full_url)
            suffix = url.path.removeprefix(f"/repos/{api.repository}").lstrip("/")
            if not suffix:
                result = {"full_name": api.repository, "default_branch": "main"}
            elif suffix == "branches":
                result = [
                    {"name": "main", "commit": {"sha": "a" * 40}, "protected": False}
                ]
            elif suffix == "pulls":
                result = [pr]
            elif suffix == "issues":
                result = [issue, pr_issue]
            elif suffix.endswith("/comments"):
                comments.append(suffix)
                result = []
            else:
                pytest.fail(f"unexpected synthetic HTTP request: {suffix}")
            return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: Wire())
    options = {
        "include_closed_issues": scope != "open",
        "bulk_comments": scope == "bulk",
    }
    if collision:
        with pytest.raises(RuntimeError, match="Issue number conflicts with open PR"):
            build_inventory(api, **options)
        assert comments == []
    else:
        report = build_inventory(api, **options)
        assert report["open_issue_count"] == report["open_pr_count"] == 1
        assert comments == ["issues/810/comments"] * 2
        assert report["cleanup_authorized"] is False
        assert report["task_projection_trusted"] is False
        assert report["task_registry_complete"] is False


@pytest.mark.parametrize("scope", ["open", "all", "bulk"])
@pytest.mark.parametrize("collision_at", [None, 1, 2, 3])
@pytest.mark.parametrize(
    "collision_kind",
    [
        "open_pr",
        "mixed",
        "duplicate_marker",
        "marker_disappears",
        "marker_appears",
        "marker_repo",
        "marker_url",
    ],
)
def test_issue_pr_collision_on_real_comment_routes(
    monkeypatch: pytest.MonkeyPatch,
    scope: str,
    collision_at: int | None,
    collision_kind: str,
) -> None:
    import io
    import json
    import urllib.parse
    import urllib.request
    from dataclasses import replace

    api = GitHubWorkApi(repository="shuntatsu/trade_rl", token="fixture-only")
    repo_url = f"https://api.github.com/repos/{api.repository}"
    comment_requests: list[str] = []
    issue_reads = 0
    all_visible = scope != "open"
    mixed_roster = collision_kind != "open_pr"
    duplicate_marker = collision_kind == "duplicate_marker"
    marker_drift = collision_kind in ("marker_disappears", "marker_appears")

    def issue_row(
        number: int, *, state: str = "open", count: int = 0
    ) -> dict[str, object]:
        return {
            "number": number,
            "id": 10000 + number,
            "node_id": f"I_TEST_{number}",
            "repository_url": repo_url,
            "state": state,
            "comments": count,
            "updated_at": "2026-11-04T00:00:00Z",
        }

    ordinary = [issue_row(810, count=1)]
    if all_visible:
        ordinary.append(issue_row(811, state="closed", count=1))
    if scope == "bulk":
        # Force the actual repository-wide route, not the small-roster fallback.
        ordinary.extend(issue_row(number) for number in range(820, 852))
    pr_row = {
        **issue_row(
            999, count=1, state="closed" if mixed_roster and all_visible else "open"
        ),
        "pull_request": {"url": f"{repo_url}/pulls/999"},
    }
    conflicting_issue = issue_row(
        999, state="closed" if all_visible else "open", count=1
    )
    pr = {
        "number": 999,
        "state": "open",
        "head": {
            "ref": "feature/fork",
            "sha": "b" * 40,
            "repo": {"full_name": "owner/fork"},
        },
        "base": {"ref": "main", "sha": "a" * 40, "repo": {"full_name": api.repository}},
    }
    issue_status = replace(
        _closed_projection(),
        task_id="T810-01",
        lease_branch=lease_branch_name("T810-01", 2, "agent-a"),
    )
    pr_status = replace(
        _closed_projection(),
        task_id="T999-01",
        lease_branch=lease_branch_name("T999-01", 2, "agent-a"),
    )
    by_number = {
        810: [
            _ordinary_comment(
                comment_id=901,
                issue_number=810,
                body=render_status_comment(issue_status),
            )
        ],
        811: [_ordinary_comment(comment_id=902, issue_number=811)],
        # A valid Task payload on a PR must never be treated as an Issue projection.
        999: [
            _ordinary_comment(
                comment_id=903, issue_number=999, body=render_status_comment(pr_status)
            )
        ],
    }

    class Wire:
        def open(self, request: urllib.request.Request, *, timeout: int) -> io.BytesIO:
            nonlocal issue_reads
            assert request.get_method() == "GET"
            url = urllib.parse.urlsplit(request.full_url)
            suffix = url.path.removeprefix(f"/repos/{api.repository}").lstrip("/")
            query = urllib.parse.parse_qs(url.query)
            if not suffix:
                result = {"full_name": api.repository, "default_branch": "main"}
            elif suffix == "branches":
                result = [
                    {"name": "main", "commit": {"sha": "a" * 40}, "protected": False},
                    {
                        "name": issue_status.lease_branch,
                        "commit": {"sha": "f" * 40},
                        "protected": False,
                    },
                    {
                        "name": pr_status.lease_branch,
                        "commit": {"sha": "f" * 40},
                        "protected": False,
                    },
                ]
            elif suffix == "pulls":
                assert query == {"state": ["open"], "per_page": ["100"], "page": ["1"]}
                result = [] if mixed_roster else [pr]
            elif suffix == "issues":
                issue_reads += 1
                expected = {
                    "state": ["all" if all_visible else "open"],
                    "per_page": ["100"],
                    "page": ["1"],
                }
                if all_visible:
                    expected.update(sort=["created"], direction=["asc"])
                assert query == expected
                result = [*ordinary, pr_row]
                if issue_reads == collision_at:
                    if collision_kind == "marker_repo":
                        result[-1] = {
                            **pr_row,
                            "repository_url": "https://api.github.com/repos/other/repo",
                        }
                    elif collision_kind == "marker_url":
                        result[-1] = {
                            **pr_row,
                            "pull_request": {"url": f"{repo_url}/pulls/998"},
                        }
                    elif duplicate_marker:
                        result.append(dict(pr_row))
                    elif collision_kind == "marker_disappears":
                        result.pop()
                    elif collision_kind == "marker_appears":
                        result.append(
                            {
                                **issue_row(998),
                                "pull_request": {"url": f"{repo_url}/pulls/998"},
                            }
                        )
                    elif mixed_roster:
                        result.append(conflicting_issue)
                    else:
                        result[-1] = conflicting_issue
            elif suffix == "issues/comments":
                assert scope == "bulk"
                assert query == {
                    "sort": ["created"],
                    "direction": ["asc"],
                    "per_page": ["100"],
                    "page": ["1"],
                }
                comment_requests.append(suffix)
                result = [comment for rows in by_number.values() for comment in rows]
            elif suffix.startswith("issues/") and suffix.endswith("/comments"):
                assert query == {"per_page": ["100"], "page": ["1"]}
                comment_requests.append(suffix)
                result = by_number.get(int(suffix.split("/")[1]), [])
            else:
                pytest.fail(f"unexpected synthetic HTTP request: {suffix}")
            return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: Wire())
    options = {"include_closed_issues": all_visible, "bulk_comments": scope == "bulk"}
    expected_comments = (
        ["issues/comments"]
        if scope == "bulk"
        else ["issues/810/comments", "issues/811/comments"]
        if all_visible
        else ["issues/810/comments"]
    )
    if collision_kind == "marker_repo" and collision_at is not None:
        with pytest.raises(ValueError, match="PR marker repository identity differs"):
            build_inventory(api, **options)
        assert issue_reads == collision_at
        assert comment_requests == expected_comments * (collision_at - 1)
    elif collision_kind == "marker_url" and collision_at is not None:
        with pytest.raises(ValueError, match="PR marker URL identity differs"):
            build_inventory(api, **options)
        assert issue_reads == collision_at
        assert comment_requests == expected_comments * (collision_at - 1)
    elif marker_drift and collision_at is not None:
        # An initial missing marker with a returned PR comment is already
        # rejected on the bulk route as unknown. Otherwise the next roster
        # observation must detect the changed marker set.
        first_bulk_missing = (
            scope == "bulk"
            and collision_kind == "marker_disappears"
            and collision_at == 1
        )
        with pytest.raises(
            ValueError if first_bulk_missing else RuntimeError,
            match=(
                "repository comment belongs to unknown Issue/PR"
                if first_bulk_missing
                else "PR marker roster changed during inventory"
            ),
        ):
            build_inventory(api, **options)
        expected_read = 1 if first_bulk_missing else max(2, collision_at)
        assert issue_reads == expected_read
        assert comment_requests == expected_comments * max(1, expected_read - 1)
    elif collision_at == 1:
        with pytest.raises(
            RuntimeError,
            match=(
                "duplicate PR marker number in Issue roster"
                if duplicate_marker
                else "Issue/PR number collision in Issue roster"
                if mixed_roster
                else "Issue number conflicts with open PR: #999"
            ),
        ):
            build_inventory(api, **options)
        assert issue_reads == 1
        assert comment_requests == []
    elif collision_at is not None:
        with pytest.raises(
            RuntimeError,
            match=(
                "duplicate PR marker number in Issue roster"
                if duplicate_marker
                else "Issue/PR number collision in Issue roster"
                if mixed_roster
                else "open Issue roster or metadata changed during inventory"
            ),
        ):
            build_inventory(api, **options)
        assert issue_reads == collision_at
        assert comment_requests == expected_comments * (collision_at - 1)
    else:
        report = build_inventory(api, **options)
        assert issue_reads == 3
        assert comment_requests == expected_comments * 2
        assert report["open_issue_count"] == 1 + (32 if scope == "bulk" else 0)
        assert report["open_pr_count"] == int(not mixed_roster)
        assert report["task_projection_count"] == 1
        reasons = {row["name"]: row["reason"] for row in report["branches"]}
        assert reasons[issue_status.lease_branch] == "unverified_task_comment"
        assert reasons[pr_status.lease_branch] == "unclassified"
        if all_visible:
            assert report["closed_issue_count"] == 1
            assert report["task_projections"] == [
                {
                    "issue_number": 810,
                    "issue_node_id": "I_TEST_810",
                    "issue_state": "open",
                    "comment_id": 901,
                    "publisher_user_id": 77,
                    "status": issue_status.canonical_payload(),
                }
            ]
        assert report["cleanup_authorized"] is False
        assert report["task_projection_trusted"] is False
        assert report["task_registry_complete"] is False


@pytest.mark.parametrize("scope", ["open", "all", "bulk"])
@pytest.mark.parametrize("bad_read", [1, 2, 3])
@pytest.mark.parametrize("marker_first", [False, True])
def test_combined_issue_roster_rejects_mixed_number_collision(
    scope: str, bad_read: int, marker_first: bool
) -> None:
    class MixedRoster(FakeAllIssueApi):
        reads = 0
        comment_requests: list[int]

        def __init__(self) -> None:
            super().__init__()
            self.comment_requests = []

        def open_issues(self) -> list[dict[str, object]]:
            self.reads += 1
            rows = super().open_issues()
            marker = {
                "number": 999 if self.reads != bad_read else 810,
                "pull_request": {},
                "repository_url": f"https://api.github.com/repos/{self.repository}",
                "state": "open" if scope == "open" else "closed",
                "comments": 0,
            }
            return [marker, *rows] if marker_first else [*rows, marker]

        def issue_comments(self, issue_number: int) -> list[dict[str, object]]:
            self.comment_requests.append(issue_number)
            return super().issue_comments(issue_number)

    api = MixedRoster()
    with pytest.raises(RuntimeError, match="Issue/PR number collision in Issue roster"):
        build_inventory(
            api,  # type: ignore[arg-type]
            include_closed_issues=scope != "open",
            bulk_comments=scope == "bulk",
        )
    assert api.reads == bad_read
    assert api.comment_requests == [810] * (bad_read - 1)


@pytest.mark.parametrize("number", [None, True, 0, -1, "999"])
def test_combined_issue_roster_rejects_invalid_marker_number(number: object) -> None:
    class BadMarker(FakeWorkApi):
        def open_issues(self) -> list[dict[str, object]]:
            return [*super().open_issues(), {"number": number, "pull_request": {}}]

        def issue_comments(self, issue_number: int) -> list[dict[str, object]]:
            pytest.fail("invalid marker number must be refused before comments")

    with pytest.raises(ValueError, match="Issue number must be a positive integer"):
        build_inventory(BadMarker())  # type: ignore[arg-type]


@pytest.mark.parametrize("scope", ["open", "all", "bulk"])
@pytest.mark.parametrize("bad_read", [1, 2, 3])
def test_combined_roster_rejects_duplicate_pr_marker(scope: str, bad_read: int) -> None:
    class DuplicateMarker(FakeAllIssueApi):
        reads = 0

        def __init__(self) -> None:
            super().__init__()
            self.comment_requests: list[int] = []

        def open_issues(self) -> list[dict[str, object]]:
            self.reads += 1
            rows = super().open_issues()
            marker = {
                "number": 999,
                "pull_request": {},
                "comments": 0,
                "repository_url": f"https://api.github.com/repos/{self.repository}",
            }
            return (
                [*rows, marker, dict(marker)]
                if self.reads == bad_read
                else [*rows, marker]
            )

        def issue_comments(self, issue_number: int) -> list[dict[str, object]]:
            self.comment_requests.append(issue_number)
            return super().issue_comments(issue_number)

    api = DuplicateMarker()
    with pytest.raises(
        RuntimeError, match="duplicate PR marker number in Issue roster"
    ):
        build_inventory(
            api,  # type: ignore[arg-type]
            include_closed_issues=scope != "open",
            bulk_comments=scope == "bulk",
        )
    assert api.reads == bad_read
    assert api.comment_requests == [810] * (bad_read - 1)


@pytest.mark.parametrize("scope", ["open", "all", "bulk"])
@pytest.mark.parametrize("replace_marker", [False, True])
def test_marker_set_readback_is_order_independent_but_not_count_only(
    scope: str, replace_marker: bool
) -> None:
    class MarkerReadback(FakeAllIssueApi):
        reads = 0

        def open_issues(self) -> list[dict[str, object]]:
            self.reads += 1
            rows = super().open_issues()
            markers = [
                {
                    "number": 998,
                    "pull_request": {},
                    "comments": 0,
                    "repository_url": f"https://api.github.com/repos/{self.repository}",
                },
                {
                    "number": 999,
                    "pull_request": {},
                    "comments": 0,
                    "repository_url": f"https://api.github.com/repos/{self.repository}",
                },
            ]
            if self.reads == 2:
                markers.reverse()
                if replace_marker:
                    markers[0] = {
                        "number": 997,
                        "pull_request": {},
                        "comments": 0,
                        "repository_url": f"https://api.github.com/repos/{self.repository}",
                    }
            return [*rows, *markers]

    api = MarkerReadback()
    options = {
        "include_closed_issues": scope != "open",
        "bulk_comments": scope == "bulk",
    }
    if replace_marker:
        with pytest.raises(
            RuntimeError, match="PR marker roster changed during inventory"
        ):
            build_inventory(api, **options)  # type: ignore[arg-type]
        assert api.reads == 2
    else:
        report = build_inventory(api, **options)  # type: ignore[arg-type]
        assert api.reads == 3
        assert report["open_issue_count"] == 1
        assert report["task_projection_count"] == 0
        assert report["cleanup_authorized"] is False
        assert report["task_registry_complete"] is False


@pytest.mark.parametrize(
    "repository_url",
    [
        None,
        False,
        7,
        "",
        "https://api.github.com/repos/shuntatsu/trade_rl/",
        "https://api.github.com/repos/\u017fhuntatsu/trade_rl",
        _ForeignPrMarkerKey("https://api.github.com/repos/shuntatsu/trade_rl"),
    ],
)
def test_pr_marker_outer_repository_identity_rejects_invalid(
    repository_url: object,
) -> None:
    class BadMarker(FakeAllIssueApi):
        def open_issues(self) -> list[dict[str, object]]:
            marker = {
                "number": 999,
                "pull_request": {},
                "comments": 0,
                "repository_url": repository_url,
            }
            return [*super().open_issues(), marker]

        def issue_comments(self, issue_number: int) -> list[dict[str, object]]:
            pytest.fail("invalid marker repository must be refused before comments")

    with pytest.raises(ValueError, match="PR marker repository identity differs"):
        build_inventory(BadMarker(), include_closed_issues=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("missing", [False, True])
def test_pr_marker_outer_repository_identity_is_required_and_case_insensitive(
    missing: bool,
) -> None:
    class Marker(FakeAllIssueApi):
        def open_issues(self) -> list[dict[str, object]]:
            marker: dict[str, object] = {
                "number": 999,
                "pull_request": {},
                "comments": 0,
            }
            if not missing:
                marker["repository_url"] = (
                    "HTTPS://API.GITHUB.COM/REPOS/SHUNTATSU/TRADE_RL"
                )
            return [*super().open_issues(), marker]

    if missing:
        with pytest.raises(ValueError, match="PR marker repository identity differs"):
            build_inventory(Marker(), include_closed_issues=True)  # type: ignore[arg-type]
    else:
        report = build_inventory(Marker(), include_closed_issues=True)  # type: ignore[arg-type]
        assert report["open_issue_count"] == 1
        assert report["task_projection_count"] == 0
        assert report["cleanup_authorized"] is False
        assert report["task_registry_complete"] is False


@pytest.mark.parametrize(
    "url",
    [
        None,
        False,
        9,
        "",
        "https://api.github.com/repos/other/repo/pulls/999",
        "https://api.github.com/repos/shuntatsu/trade_rl/pulls/998",
        "https://api.github.com/repos/shuntatsu/trade_rl/pulls/0999",
        "https://api.github.com/repos/shuntatsu/trade_rl/pulls/999/",
        "https://api.github.com/repos/shuntatsu/trade_rl/pulls/999?x=1",
        "https://api.github.com/repos/ſhuntatsu/trade_rl/pulls/999",
        _ForeignPrMarkerKey(
            "https://api.github.com/repos/shuntatsu/trade_rl/pulls/999"
        ),
    ],
)
def test_pr_marker_claimed_url_rejects_invalid_identity(url: object) -> None:
    class BadMarker(FakeAllIssueApi):
        def open_issues(self) -> list[dict[str, object]]:
            return [
                *super().open_issues(),
                {
                    "number": 999,
                    "pull_request": {"url": url},
                    "repository_url": f"https://api.github.com/repos/{self.repository}",
                    "comments": 0,
                },
            ]

        def issue_comments(self, issue_number: int) -> list[dict[str, object]]:
            pytest.fail("invalid marker URL must be refused before comments")

    with pytest.raises(ValueError, match="PR marker URL identity differs"):
        build_inventory(BadMarker(), include_closed_issues=True)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "marker",
    [{}, {"url": "HTTPS://API.GITHUB.COM/REPOS/SHUNTATSU/TRADE_RL/PULLS/999"}],
)
def test_pr_marker_claimed_url_accepts_exact_ascii_or_no_claim(
    marker: dict[str, str],
) -> None:
    class Marker(FakeAllIssueApi):
        def open_issues(self) -> list[dict[str, object]]:
            return [
                *super().open_issues(),
                {
                    "number": 999,
                    "pull_request": marker,
                    "repository_url": f"https://api.github.com/repos/{self.repository}",
                    "comments": 0,
                },
            ]

    report = build_inventory(Marker(), include_closed_issues=True)  # type: ignore[arg-type]
    assert report["open_issue_count"] == 1
    assert report["task_projection_count"] == 0
    assert report["cleanup_authorized"] is False
    assert report["task_registry_complete"] is False
