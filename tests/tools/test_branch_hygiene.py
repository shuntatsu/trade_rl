import base64
from pathlib import Path

import pytest

from tools.branch_hygiene import BranchInfo


def test_delete_uses_atomic_exact_sha_leases(monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.branch_hygiene import GitHubApi

    observed: dict[str, object] = {}
    checked_urls: list[list[str]] = []
    checked_envs: list[object] = []

    class Process:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(command: list[str] | tuple[str, ...], **kwargs: object) -> Process:
        if tuple(command[:3]) == ("git", "remote", "get-url"):
            checked_urls.append(list(command))
            checked_envs.append(kwargs.get("env"))
            result = Process()
            result.stdout = "https://github.com/shuntatsu/trade_rl.git\n"
            return result
        observed["command"] = command
        observed["kwargs"] = kwargs
        return Process()

    monkeypatch.setattr("tools.branch_hygiene.subprocess.run", fake_run)
    api = GitHubApi(
        repository="shuntatsu/trade_rl",
        token="secret-token",
        api_url="https://api.github.com",
    )
    branches = (
        BranchInfo("verify/one", "1" * 40, False),
        BranchInfo("tmp/two", "2" * 40, False),
    )

    api.delete_branches_with_leases(branches)

    assert checked_urls == [
        ["git", "remote", "get-url", "--all", "origin"],
        ["git", "remote", "get-url", "--push", "--all", "origin"],
    ]
    command = observed["command"]
    assert isinstance(command, list)
    assert "--atomic" in command
    assert "--porcelain" in command
    assert (
        f"--force-with-lease=refs/heads/{branches[0].name}:{branches[0].sha}" in command
    )
    assert (
        f"--force-with-lease=refs/heads/{branches[1].name}:{branches[1].sha}" in command
    )
    assert f":refs/heads/{branches[0].name}" in command
    assert f":refs/heads/{branches[1].name}" in command
    assert all("secret-token" not in part for part in command)
    # Base64 still exposes reversible credentials if placed on process argv.
    encoded = base64.b64encode(b"x-access-token:secret-token").decode("ascii")
    assert not any("AUTHORIZATION:" in arg or encoded in arg for arg in command)
    kwargs = observed["kwargs"]
    assert isinstance(kwargs, dict)
    git_env = kwargs["env"]
    assert isinstance(git_env, dict)
    assert len(checked_envs) == 2
    assert all(env is git_env for env in checked_envs)
    assert git_env["GIT_CONFIG_COUNT"] == "1"
    assert git_env["GIT_CONFIG_KEY_0"] == "http.https://github.com/.extraheader"
    assert git_env["GIT_CONFIG_VALUE_0"] == f"AUTHORIZATION: basic {encoded}"


def test_branch_hygiene_workflow_runs_from_default_branch() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    workflow = (
        repository_root / ".github/workflows/retire-merged-pr-branches.yml"
    ).read_text(encoding="utf-8")

    assert "push:" in workflow
    assert "- main" in workflow
    assert "schedule:" in workflow
    assert "workflow_dispatch:" in workflow
    assert "pull_request_target:" not in workflow
    assert "contents: write" in workflow
    assert "--retire-merged --apply --max-deletes 100" in workflow
    assert "if: github.repository == 'shuntatsu/trade_rl'" in workflow
    assert "APPLY_REQUESTED" not in workflow
    assert "pull-requests: read" in workflow
    assert "actions: read" in workflow
    assert "ref: ${{ github.event.repository.default_branch }}" in workflow
    assert "persist-credentials: false" in workflow
    assert "python3 -m tools.branch_hygiene" in workflow


def test_unfinished_workflow_statuses_all_protect_branch_refs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo",
        token="token",
        api_url="https://api.github.test",
    )
    seen_statuses: list[str] = []

    def fake_request(
        method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> dict[str, object]:
        assert method == "GET"
        assert suffix == "actions/runs"
        assert query is not None
        if "status" not in query:
            assert query == {"per_page": "100", "page": "1"}
            return {
                "total_count": len(seen_statuses),
                "workflow_runs": [
                    {"id": i, "status": st, "head_branch": f"task/{st}"}
                    for i, st in enumerate(seen_statuses, 1)
                ],
            }
        status = query["status"]
        seen_statuses.append(status)
        return {
            "total_count": 1,
            "workflow_runs": [
                {
                    "id": len(seen_statuses),
                    "head_branch": f"task/{status}",
                    "status": status,
                }
            ],
        }

    monkeypatch.setattr(api, "_request_json", fake_request)
    assert api.active_workflow_branch_names() == frozenset(
        {f"task/{status}" for status in seen_statuses}
    )
    assert seen_statuses == ["requested", "waiting", "pending", "queued", "in_progress"]


@pytest.mark.parametrize(
    "head_branch_fields",
    [
        pytest.param({}, id="missing"),
        pytest.param({"head_branch": None}, id="null"),
        pytest.param({"head_branch": ""}, id="empty"),
        pytest.param({"head_branch": " \t "}, id="whitespace-only"),
        pytest.param({"head_branch": 7}, id="invalid-type"),
    ],
)
def test_unfinished_workflow_without_branch_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    head_branch_fields: dict[str, object],
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo",
        token="token",
        api_url="https://api.github.test",
    )

    def fake_request(
        method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> dict[str, object]:
        assert method == "GET"
        assert suffix == "actions/runs"
        assert query is not None
        return {
            "total_count": 1,
            "workflow_runs": [
                {"id": 1, "status": query["status"], **head_branch_fields}
            ],
        }

    monkeypatch.setattr(api, "_request_json", fake_request)
    with pytest.raises(RuntimeError, match="head_branch"):
        api.active_workflow_branch_names()


@pytest.mark.parametrize(
    ("count", "should_raise"),
    [(999, False), (1000, True), (1001, True)],
)
def test_unfinished_workflow_search_limit_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    count: int,
    should_raise: bool,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo",
        token="token",
        api_url="https://api.github.test",
    )

    def fake_request(
        method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> dict[str, object]:
        assert method == "GET"
        assert suffix == "actions/runs"
        assert query is not None
        if "status" not in query:
            assert query == {"per_page": "100", "page": "1"}
            return {
                "total_count": count,
                "workflow_runs": [
                    {"id": i, "status": "requested", "head_branch": f"task/{i}"}
                    for i in range(1, min(100, count) + 1)
                ],
            }
        if query["status"] != "requested":
            return {"total_count": 0, "workflow_runs": []}
        page = int(query["page"])
        start = (page - 1) * 100 + 1
        end = min(page * 100, count) + 1
        return {
            "total_count": count,
            "workflow_runs": [
                {"id": i, "status": "requested", "head_branch": f"task/{i}"}
                for i in range(start, end)
            ],
        }

    monkeypatch.setattr(api, "_request_json", fake_request)
    if should_raise:
        with pytest.raises(RuntimeError, match="1000-result limit"):
            api.active_workflow_branch_names()
    else:
        assert api.active_workflow_branch_names() == frozenset(
            f"task/{i}" for i in range(1, count + 1)
        )


def test_unfinished_workflow_missing_result_count_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo",
        token="token",
        api_url="https://api.github.test",
    )

    def fake_request(
        method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> dict[str, object]:
        assert method == "GET"
        assert suffix == "actions/runs"
        return {"workflow_runs": []}

    monkeypatch.setattr(api, "_request_json", fake_request)
    with pytest.raises(RuntimeError, match="total_count"):
        api.active_workflow_branch_names()


@pytest.mark.parametrize(
    ("variant", "error_pattern"),
    [
        ("duplicate-id", "duplicate workflow run id"),
        ("count-drift", "total_count changed between pages"),
        ("status-mismatch", "status differs from requested status"),
        ("missing-id", "workflow run id is missing or invalid"),
    ],
)
def test_unfinished_workflow_scan_rejects_inconsistent_pagination(
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
    error_pattern: str,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo",
        token="token",
        api_url="https://api.github.test",
    )

    def fake_request(
        method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> dict[str, object]:
        assert method == "GET"
        assert suffix == "actions/runs"
        assert query is not None
        status = query["status"]
        page = int(query["page"])
        if status != "requested":
            return {"total_count": 0, "workflow_runs": []}
        if variant == "status-mismatch":
            return {
                "total_count": 1,
                "workflow_runs": [
                    {"id": 1, "status": "completed", "head_branch": "task/1"}
                ],
            }
        if variant == "missing-id":
            return {
                "total_count": 1,
                "workflow_runs": [{"status": status, "head_branch": "task/1"}],
            }
        if page == 1:
            return {
                "total_count": 101,
                "workflow_runs": [
                    {"id": i, "status": status, "head_branch": f"task/{i}"}
                    for i in range(1, 101)
                ],
            }
        if variant == "count-drift":
            return {"total_count": 100, "workflow_runs": []}
        return {
            "total_count": 101,
            "workflow_runs": [{"id": 1, "status": status, "head_branch": "task/1"}],
        }

    monkeypatch.setattr(api, "_request_json", fake_request)
    monkeypatch.setattr("tools.branch_hygiene.time.sleep", lambda _: None)
    with pytest.raises(RuntimeError, match=error_pattern):
        api.active_workflow_branch_names()


def test_transient_workflow_count_mismatch_restarts_the_complete_roster(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo", token="token", api_url="https://api.github.test"
    )
    requested_count = 0
    seen: list[str] = []

    def fake_request(
        method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> dict[str, object]:
        nonlocal requested_count
        assert method == "GET" and suffix == "actions/runs" and query is not None
        if "status" not in query:
            assert requested_count == 2
            return {
                "total_count": 1,
                "workflow_runs": [
                    {"id": 2, "status": "requested", "head_branch": "feature/fresh"}
                ],
            }
        status = query["status"]
        seen.append(status)
        if status == "requested":
            requested_count += 1
            return {
                "total_count": 1,
                "workflow_runs": [
                    {
                        "id": requested_count,
                        "status": status,
                        "head_branch": (
                            "feature/stale" if requested_count == 1 else "feature/fresh"
                        ),
                    }
                ],
            }
        if status == "waiting" and requested_count == 1:
            # GitHub can return inconsistent count and items while jobs transition.
            return {
                "total_count": 2,
                "workflow_runs": [
                    {"id": 10, "status": status, "head_branch": "feature/partial"}
                ],
            }
        return {"total_count": 0, "workflow_runs": []}

    monkeypatch.setattr(api, "_request_json", fake_request)
    monkeypatch.setattr("tools.branch_hygiene.time.sleep", lambda _: None)
    assert api.active_workflow_branch_names() == frozenset({"feature/fresh"})
    assert seen == [
        "requested",
        "waiting",
        "requested",
        "waiting",
        "pending",
        "queued",
        "in_progress",
    ]


def test_bounded_backoff_recovers_after_three_transient_incomplete_rosters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo", token="token", api_url="https://api.github.test"
    )
    attempts = 0
    sleeps: list[float] = []

    def fake_request(
        method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> dict[str, object]:
        nonlocal attempts
        assert method == "GET" and suffix == "actions/runs" and query is not None
        if "status" not in query:
            assert attempts == 4
            return {
                "total_count": 1,
                "workflow_runs": [
                    {"id": 1, "status": "requested", "head_branch": "feature/stable"}
                ],
            }
        status = query["status"]
        if status == "requested":
            attempts += 1
            # GitHub may briefly report a count larger than the returned page.
            # A partial snapshot is never accepted as a branch deletion permit.
            return {
                "total_count": 2 if attempts <= 3 else 1,
                "workflow_runs": [
                    {"id": 1, "status": status, "head_branch": "feature/stable"}
                ],
            }
        return {"total_count": 0, "workflow_runs": []}

    monkeypatch.setattr(api, "_request_json", fake_request)
    monkeypatch.setattr("tools.branch_hygiene.time.sleep", sleeps.append)
    assert api.active_workflow_branch_names() == frozenset({"feature/stable"})
    assert attempts == 4
    assert sleeps == [0.2, 0.4, 0.8]


def test_six_transient_incomplete_workflow_rosters_recover_with_fresh_complete_roster(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Busy CI may shift status counts repeatedly; never reuse partial pages."""
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo", token="token", api_url="https://api.github.test"
    )
    attempted = 0
    statuses_seen: list[tuple[int, str]] = []
    sleeps: list[float] = []

    def fake_request(
        method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> dict[str, object]:
        nonlocal attempted
        assert method == "GET" and suffix == "actions/runs" and query is not None
        assert query["page"] == "1"
        if "status" not in query:
            assert attempted == 7
            return {
                "total_count": 5,
                "workflow_runs": [
                    {"id": 100 + i, "status": st, "head_branch": "task/current"}
                    for i, (a, st) in enumerate(statuses_seen, 1)
                    if a == 7
                ],
            }
        status = query["status"]
        if status == "requested":
            attempted += 1
        statuses_seen.append((attempted, status))
        if attempted <= 6:
            # A mid-transition request is not a complete proof of active refs.
            return {
                "total_count": 2,
                "workflow_runs": [
                    {"id": attempted, "status": status, "head_branch": "task/stale"}
                ],
            }
        return {
            "total_count": 1,
            "workflow_runs": [
                {
                    "id": 100 + len(statuses_seen),
                    "status": status,
                    "head_branch": "task/current",
                }
            ],
        }

    monkeypatch.setattr(api, "_request_json", fake_request)
    monkeypatch.setattr("tools.branch_hygiene.time.sleep", sleeps.append)
    assert api.active_workflow_branch_names() == frozenset({"task/current"})
    assert attempted == 7
    assert statuses_seen == [
        *[(attempt, "requested") for attempt in range(1, 7)],
        *[
            (7, status)
            for status in ("requested", "waiting", "pending", "queued", "in_progress")
        ],
    ]
    assert sleeps == [0.2, 0.4, 0.8, 1.6, 3.2, 6.4]


def test_persistent_workflow_count_mismatch_still_refuses_all_refs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo", token="token", api_url="https://api.github.test"
    )
    calls = 0

    def fake_request(
        method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> dict[str, object]:
        nonlocal calls
        calls += 1
        assert method == "GET" and suffix == "actions/runs" and query is not None
        assert query["status"] == "requested"
        return {
            "total_count": 2,
            "workflow_runs": [
                {"id": 1, "status": "requested", "head_branch": "feature/survives"}
            ],
        }

    monkeypatch.setattr(api, "_request_json", fake_request)
    monkeypatch.setattr("tools.branch_hygiene.time.sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="pagination is incomplete"):
        api.active_workflow_branch_names()
    assert calls == 8


def test_malformed_workflow_entry_is_not_hidden_by_snapshot_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo", token="token", api_url="https://api.github.test"
    )
    calls = 0

    def fake_request(
        method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return {
            "total_count": 1,
            "workflow_runs": [
                {"status": "requested", "head_branch": "feature/missing-id"}
            ],
        }

    monkeypatch.setattr(api, "_request_json", fake_request)
    with pytest.raises(RuntimeError, match="workflow run id"):
        api.active_workflow_branch_names()
    assert calls == 1


def test_unfinished_workflow_overfull_final_page_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo",
        token="token",
        api_url="https://api.github.test",
    )

    def fake_request(
        method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> dict[str, object]:
        assert method == "GET"
        assert suffix == "actions/runs"
        assert query is not None
        status = query["status"]
        if status != "requested":
            return {"total_count": 0, "workflow_runs": []}
        page = int(query["page"])
        ids = range(1, 101) if page == 1 else range(101, 103)
        return {
            "total_count": 101,
            "workflow_runs": [
                {"id": i, "status": status, "head_branch": f"task/{i}"} for i in ids
            ],
        }

    monkeypatch.setattr(api, "_request_json", fake_request)
    monkeypatch.setattr("tools.branch_hygiene.time.sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="pagination"):
        api.active_workflow_branch_names()


def test_unfinished_workflow_exact_final_page_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo",
        token="token",
        api_url="https://api.github.test",
    )

    def fake_request(
        method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> dict[str, object]:
        assert method == "GET"
        assert suffix == "actions/runs"
        assert query is not None
        if "status" not in query:
            assert query == {"per_page": "100", "page": "1"}
            return {
                "total_count": 101,
                "workflow_runs": [
                    {"id": i, "status": "requested", "head_branch": f"task/{i}"}
                    for i in range(2, 102)
                ],
            }
        status = query["status"]
        if status != "requested":
            return {"total_count": 0, "workflow_runs": []}
        page = int(query["page"])
        assert page in (1, 2)
        ids = range(1, 101) if page == 1 else range(101, 102)
        return {
            "total_count": 101,
            "workflow_runs": [
                {"id": i, "status": status, "head_branch": f"task/{i}"} for i in ids
            ],
        }

    monkeypatch.setattr(api, "_request_json", fake_request)
    assert api.active_workflow_branch_names() == frozenset(
        f"task/{i}" for i in range(1, 102)
    )


def test_unfinished_workflow_multiple_status_pages_are_all_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo",
        token="token",
        api_url="https://api.github.test",
    )
    statuses = ("requested", "waiting", "pending", "queued", "in_progress")
    observed_requests: list[tuple[str, int]] = []

    def fake_request(
        method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> dict[str, object]:
        assert method == "GET"
        assert suffix == "actions/runs"
        assert query is not None
        assert query["per_page"] == "100"
        if "status" not in query:
            assert query == {"per_page": "100", "page": "1"}
            return {
                "total_count": len(statuses) * 101,
                "workflow_runs": [
                    {
                        "id": 4000 + i,
                        "status": "in_progress",
                        "head_branch": f"in_progress/task/{i}",
                    }
                    for i in range(2, 102)
                ],
            }
        status = query["status"]
        page = int(query["page"])
        observed_requests.append((status, page))
        assert status in statuses
        assert page in (1, 2)
        ids = range(1, 101) if page == 1 else range(101, 102)
        return {
            "total_count": 101,
            "workflow_runs": [
                {
                    "id": statuses.index(status) * 1000 + i,
                    "status": status,
                    "head_branch": f"{status}/task/{i}",
                }
                for i in ids
            ],
        }

    monkeypatch.setattr(api, "_request_json", fake_request)
    assert api.active_workflow_branch_names() == frozenset(
        f"{status}/task/{i}" for status in statuses for i in range(1, 102)
    )
    assert observed_requests == [
        (status, page) for status in statuses for page in (1, 2)
    ]


def test_branch_hygiene_cli_help_marks_apply_disabled(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tools.branch_hygiene import parse_args

    with pytest.raises(SystemExit) as exited:
        parse_args(["--help"])
    assert exited.value.code == 0
    assert "--apply is disabled" in capsys.readouterr().out


def test_old_retention_planner_is_not_a_live_interface() -> None:
    """Old grace/anchor/delete planners must not compete with current retirement."""
    import tools.branch_hygiene as hygiene

    for obsolete in (
        "plan_cleanup",
        "retention_tip_observations",
        "anchor_shas",
        "anchor_branch_names",
        "merged_pr_retention_title",
        "parse_retention_log",
        "render_summary",
        "apply_cleanup",
    ):
        assert not hasattr(hygiene, obsolete), obsolete


def test_legacy_cli_fails_before_github_api_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Omitting --retire-merged must never load an old deletion inventory."""
    import tools.branch_hygiene as hygiene

    def reject_io(**_kwargs: object) -> None:
        raise AssertionError("unexpected GitHub access")

    monkeypatch.setattr(hygiene, "GitHubApi", reject_io)
    for additional in ((), ("--apply",)):
        with pytest.raises(RuntimeError, match="--retire-merged"):
            hygiene.main(
                ["--repository", "shuntatsu/trade_rl", "--token", "unused", *additional]
            )


def test_repository_root_url_has_no_trailing_slash() -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo",
        token="token",
        api_url="https://api.github.test/",
    )

    assert api._url("") == "https://api.github.test/repos/owner/repo"
    assert (
        api._url("branches", {"page": "1"})
        == "https://api.github.test/repos/owner/repo/branches?page=1"
    )


def test_nested_merged_pr_exact_tip_opt_in_does_not_weaken_normal_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nested-PR evidence is available only when explicitly requested."""
    from tools.branch_hygiene import (
        GitHubApi,
        MergedPullRequestSource,
        plan_merged_retirement,
    )

    repo = "shuntatsu/trade_rl"
    api = GitHubApi(
        repository=repo, token="synthetic", api_url="https://api.github.test"
    )

    def entry(
        pr_number: int, name: str, sha: str, base: str, merged: bool = True
    ) -> dict:
        return {
            "number": pr_number,
            "state": "closed",
            "merged_at": "2026-11-10T03:04:05Z" if merged else None,
            "head": {"ref": name, "sha": sha, "repo": {"full_name": repo}},
            "base": {"ref": base, "repo": {"full_name": repo}},
        }

    closed = [
        entry(1, "fix/direct", "2" * 40, "main"),
        entry(2, "fix/nested", "3" * 40, "fix/intermediate"),
        entry(3, "fix/closed-unmerged", "4" * 40, "main", merged=False),
        entry(4, "fix/remote-base", "5" * 40, "main")
        | {"base": {"ref": "main", "repo": {"full_name": "other/repo"}}},
    ]

    def fake_list_pages(suffix: str, *, state: str | None = None) -> list:
        assert suffix == "pulls" and state == "closed"
        return closed

    monkeypatch.setattr(api, "_list_pages", fake_list_pages)
    assert api.merged_pr_source_refs() == (
        MergedPullRequestSource("fix/direct", "2" * 40),
    )
    merged_nested = api.merged_pr_source_refs(include_nested=True)
    assert merged_nested == (
        MergedPullRequestSource("fix/direct", "2" * 40),
        MergedPullRequestSource("fix/nested", "3" * 40),
    )

    branches = (
        BranchInfo("main", "1" * 40, False),
        BranchInfo("fix/direct", "2" * 40, False),
        BranchInfo("fix/nested", "3" * 40, False),
        BranchInfo("fix/closed-unmerged", "4" * 40, False),
    )
    kws = {
        "default_branch": "main",
        "open_pull_request_refs": (),
        "active_workflow_branches": frozenset(),
        "reachable_from_main": frozenset(x.sha for x in branches),
    }
    before = plan_merged_retirement(
        branches, merged_pr_sources=api.merged_pr_source_refs(), **kws
    )
    assert [d.branch.name for d in before if d.action == "delete"] == ["fix/direct"]
    after = plan_merged_retirement(branches, merged_pr_sources=merged_nested, **kws)
    assert [d.branch.name for d in after if d.action == "delete"] == [
        "fix/direct",
        "fix/nested",
    ]


@pytest.mark.parametrize("count", [100, 900])
@pytest.mark.parametrize("extra_run", [False, True])
def test_full_workflow_page_requires_empty_successor(
    monkeypatch: pytest.MonkeyPatch, count: int, extra_run: bool
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo", token="token", api_url="https://api.github.test"
    )
    pages: list[int] = []

    def fake_request(
        method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> dict[str, object]:
        assert method == "GET" and suffix == "actions/runs" and query is not None
        if "status" not in query:
            assert not extra_run
            assert query == {"per_page": "100", "page": "1"}
            return {
                "total_count": count,
                "workflow_runs": [
                    {"id": i, "status": "queued", "head_branch": f"task/{i}"}
                    for i in range(1, min(100, count) + 1)
                ],
            }
        status = query["status"]
        if status != "queued":
            return {"total_count": 0, "workflow_runs": []}
        page = int(query["page"])
        pages.append(page)
        ids = range((page - 1) * 100 + 1, min(page * 100, count) + 1)
        if page == count // 100 + 1 and extra_run:
            ids = range(count + 1, count + 2)
        return {
            "total_count": count,
            "workflow_runs": [
                {"id": i, "status": status, "head_branch": f"task/{i}"} for i in ids
            ],
        }

    monkeypatch.setattr(api, "_request_json", fake_request)
    monkeypatch.setattr("tools.branch_hygiene.time.sleep", lambda _: None)
    expected_pages = list(range(1, count // 100 + 2))
    if extra_run:
        with pytest.raises(RuntimeError, match="pagination"):
            api.active_workflow_branch_names()
        assert pages == expected_pages * 8
    else:
        assert api.active_workflow_branch_names() == frozenset(
            f"task/{i}" for i in range(1, count + 1)
        )
        assert pages == expected_pages


@pytest.mark.parametrize("same_branch", [True, False])
def test_workflow_run_repeated_across_statuses_is_inconsistent(
    monkeypatch: pytest.MonkeyPatch,
    same_branch: bool,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo", token="token", api_url="https://api.github.test"
    )
    calls: list[str] = []
    sleeps: list[float] = []

    def get(method, suffix, *, query=None):
        assert method == "GET" and suffix == "actions/runs"
        assert query is not None and query["page"] == "1"
        status = query["status"]
        calls.append(status)
        if status in ("requested", "waiting"):
            return {
                "total_count": 1,
                "workflow_runs": [
                    {
                        "id": 17,
                        "status": status,
                        "head_branch": (
                            "feature/first"
                            if same_branch or status == "requested"
                            else "feature/second"
                        ),
                    }
                ],
            }
        return {"total_count": 0, "workflow_runs": []}

    monkeypatch.setattr(api, "_request_json", get)
    monkeypatch.setattr("tools.branch_hygiene.time.sleep", sleeps.append)
    with pytest.raises(RuntimeError, match=r"workflow run id 17.*requested.*waiting"):
        api.active_workflow_branch_names()
    assert calls == ["requested", "waiting"] * 8
    assert len(sleeps) == 7


def test_cross_status_drift_discards_entire_scan_before_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo", token="token", api_url="https://api.github.test"
    )
    attempts = 0
    calls: list[str] = []
    sleeps: list[float] = []

    def get(method, suffix, *, query=None):
        nonlocal attempts
        assert method == "GET" and suffix == "actions/runs"
        if "status" not in query:
            assert attempts == 2
            return {
                "total_count": 1,
                "workflow_runs": [
                    {"id": 21, "status": "in_progress", "head_branch": "feature/fresh"}
                ],
            }
        status = query["status"]
        calls.append(status)
        if status == "requested":
            attempts += 1
        if attempts == 1 and status in ("requested", "waiting"):
            return {
                "total_count": 1,
                "workflow_runs": [
                    {
                        "id": 17,
                        "status": status,
                        "head_branch": f"feature/discard-{status}",
                    }
                ],
            }
        if attempts == 2 and status == "in_progress":
            return {
                "total_count": 1,
                "workflow_runs": [
                    {"id": 21, "status": status, "head_branch": "feature/fresh"}
                ],
            }
        return {"total_count": 0, "workflow_runs": []}

    monkeypatch.setattr(api, "_request_json", get)
    monkeypatch.setattr("tools.branch_hygiene.time.sleep", sleeps.append)
    assert api.active_workflow_branch_names() == frozenset({"feature/fresh"})
    assert calls == [
        "requested",
        "waiting",
        "requested",
        "waiting",
        "pending",
        "queued",
        "in_progress",
    ]
    assert sleeps == [0.2]


def test_incomplete_workflow_page_reports_exact_safe_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo",
        token="do-not-print-token",
        api_url="https://api.github.test",
    )

    def get(method, suffix, *, query=None):
        assert method == "GET" and suffix == "actions/runs"
        if query["status"] == "in_progress":
            return {"total_count": 2, "workflow_runs": []}
        return {"total_count": 0, "workflow_runs": []}

    monkeypatch.setattr(api, "_request_json", get)
    monkeypatch.setattr("tools.branch_hygiene.time.sleep", lambda _: None)
    with pytest.raises(RuntimeError) as error:
        api.active_workflow_branch_names()
    message = str(error.value)
    for field in (
        "status=in_progress",
        "page=1",
        "total_count=2",
        "expected_rows=2",
        "returned_rows=0",
    ):
        assert field in message
    assert "do-not-print-token" not in message


@pytest.mark.parametrize(
    "variant", ["omitted", "wrong-status", "wrong-branch", "completed"]
)
def test_recent_page_disagreement_restarts_entire_workflow_roster(
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo", token="token", api_url="https://api.github.test"
    )
    calls: list[str] = []
    sleeps: list[float] = []

    def get(method, suffix, *, query=None):
        assert method == "GET" and suffix == "actions/runs"
        assert query is not None and query["page"] == "1"
        status = query.get("status")
        calls.append(status or "recent")
        if status is None:
            return {
                "total_count": 1,
                "workflow_runs": [
                    {
                        "id": 71,
                        "status": "completed"
                        if variant == "completed"
                        else "in_progress",
                        "head_branch": "feature/other"
                        if variant == "wrong-branch"
                        else "feature/active",
                    }
                ],
            }
        if variant != "omitted" and status == (
            "queued" if variant == "wrong-status" else "in_progress"
        ):
            return {
                "total_count": 1,
                "workflow_runs": [
                    {
                        "id": 71,
                        "status": status,
                        "head_branch": "feature/active",
                    }
                ],
            }
        return {"total_count": 0, "workflow_runs": []}

    monkeypatch.setattr(api, "_request_json", get)
    monkeypatch.setattr("tools.branch_hygiene.time.sleep", sleeps.append)
    with pytest.raises(RuntimeError, match=r"recent.*workflow run id 71"):
        api.active_workflow_branch_names()
    assert (
        calls
        == ["requested", "waiting", "pending", "queued", "in_progress", "recent"] * 8
    )
    assert len(sleeps) == 7


def test_recent_page_omission_recovery_uses_fresh_filtered_roster(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo", token="token", api_url="https://api.github.test"
    )
    attempts = 0
    calls: list[str] = []
    sleeps: list[float] = []
    current = {"id": 71, "status": "in_progress", "head_branch": "feature/active"}

    def get(method, suffix, *, query=None):
        nonlocal attempts
        assert method == "GET" and suffix == "actions/runs"
        status = query.get("status")
        calls.append(status or "recent")
        if status == "requested":
            attempts += 1
        if status is None or (attempts == 2 and status == "in_progress"):
            return {"total_count": 1, "workflow_runs": [current.copy()]}
        if attempts == 1 and status == "waiting":
            return {
                "total_count": 1,
                "workflow_runs": [
                    {"id": 72, "status": "waiting", "head_branch": "feature/discard"}
                ],
            }
        return {"total_count": 0, "workflow_runs": []}

    monkeypatch.setattr(api, "_request_json", get)
    monkeypatch.setattr("tools.branch_hygiene.time.sleep", sleeps.append)
    assert api.active_workflow_branch_names() == frozenset({"feature/active"})
    assert (
        calls
        == ["requested", "waiting", "pending", "queued", "in_progress", "recent"] * 2
    )
    assert sleeps == [0.2]


def test_recent_page_is_bounded_corroboration_not_historical_enumeration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo", token="token", api_url="https://api.github.test"
    )
    calls: list[dict[str, str]] = []

    def get(method, suffix, *, query=None):
        assert method == "GET" and suffix == "actions/runs"
        calls.append(query.copy())
        if "status" not in query:
            return {
                "total_count": 40000,
                "workflow_runs": [
                    {"id": n, "status": "completed", "head_branch": None}
                    for n in range(101, 201)
                ],
            }
        if query["status"] == "in_progress":
            return {
                "total_count": 1,
                "workflow_runs": [
                    {
                        "id": 3,
                        "status": "in_progress",
                        "head_branch": "feature/older-active",
                    }
                ],
            }
        return {"total_count": 0, "workflow_runs": []}

    monkeypatch.setattr(api, "_request_json", get)
    assert api.active_workflow_branch_names() == frozenset({"feature/older-active"})
    assert len(calls) == 6
    assert calls[-1] == {"per_page": "100", "page": "1"}


@pytest.mark.parametrize(
    "variant",
    [
        "short",
        "duplicate",
        "unknown",
        "missing-id",
        "missing-branch",
        "negative-total",
        "bool-total",
        "complete-missing-active",
    ],
)
def test_invalid_recent_workflow_page_fails_closed(
    monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo", token="token", api_url="https://api.github.test"
    )
    current = {"id": 11, "status": "in_progress", "head_branch": "feature/active"}
    calls = 0
    sleeps: list[float] = []

    def get(method, suffix, *, query=None):
        nonlocal calls
        assert method == "GET" and suffix == "actions/runs"
        if "status" in query:
            if query["status"] == "in_progress":
                return {"total_count": 1, "workflow_runs": [current.copy()]}
            return {"total_count": 0, "workflow_runs": []}
        calls += 1
        row = current.copy()
        total = 1
        rows = [row]
        if variant == "short":
            total = 2
        elif variant == "duplicate":
            rows = [row, row.copy()]
            total = 2
        elif variant == "unknown":
            row["status"] = "future-unknown"
        elif variant == "missing-id":
            row.pop("id")
        elif variant == "missing-branch":
            row.pop("head_branch")
        elif variant == "negative-total":
            total = -1
        elif variant == "bool-total":
            total = True
        else:
            rows = [{"id": 12, "status": "completed", "head_branch": None}]
        return {"total_count": total, "workflow_runs": rows}

    monkeypatch.setattr(api, "_request_json", get)
    monkeypatch.setattr("tools.branch_hygiene.time.sleep", sleeps.append)
    with pytest.raises(RuntimeError, match="recent"):
        api.active_workflow_branch_names()
    retryable = variant in ("short", "complete-missing-active")
    assert calls == (8 if retryable else 1)
    assert len(sleeps) == (7 if retryable else 0)


@pytest.mark.parametrize(
    "name",
    [
        "feature/../bad",
        "feature/bad name",
        "feature/x.lock",
        "feature//bad",
        "feature/\ud800",
    ],
)
def test_invalid_active_ref_is_refused_before_recent_scan(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo", token="token", api_url="https://api.github.test"
    )
    calls: list[str | None] = []

    def get(method, suffix, *, query=None):
        assert method == "GET" and suffix == "actions/runs"
        status = query.get("status")
        calls.append(status)
        if status in ("requested", None):
            return {
                "total_count": 1,
                "workflow_runs": [
                    {"id": 11, "status": "requested", "head_branch": name}
                ],
            }
        return {"total_count": 0, "workflow_runs": []}

    monkeypatch.setattr(api, "_request_json", get)
    monkeypatch.setattr(
        "tools.branch_hygiene.time.sleep",
        lambda _: pytest.fail("malformed ref retried"),
    )
    with pytest.raises(RuntimeError, match="head_branch"):
        api.active_workflow_branch_names()
    assert calls == ["requested"]


def test_invalid_recent_active_ref_is_not_transient_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo", token="token", api_url="https://api.github.test"
    )

    def get(method, suffix, *, query=None):
        assert method == "GET" and suffix == "actions/runs"
        if "status" not in query:
            return {
                "total_count": 1,
                "workflow_runs": [
                    {"id": 11, "status": "in_progress", "head_branch": "feature//bad"}
                ],
            }
        return {"total_count": 0, "workflow_runs": []}

    monkeypatch.setattr(api, "_request_json", get)
    monkeypatch.setattr(
        "tools.branch_hygiene.time.sleep",
        lambda _: pytest.fail("malformed ref retried"),
    )
    with pytest.raises(RuntimeError, match="recent.*head_branch"):
        api.active_workflow_branch_names()


@pytest.mark.parametrize(
    "url",
    ["https://example.invalid", "http://api.github.com", "https://api.github.com/path"],
)
def test_delete_transport_requires_canonical_api_origin(monkeypatch, url):
    import subprocess

    from tools.branch_hygiene import GitHubApi

    calls = []

    def record(command, **kwargs):
        calls.append(tuple(command))
        return subprocess.CompletedProcess(
            command, 0, "https://github.com/shuntatsu/trade_rl.git\n", ""
        )

    monkeypatch.setattr("tools.branch_hygiene.subprocess.run", record)
    api = GitHubApi(repository="shuntatsu/trade_rl", token="synthetic", api_url=url)
    with pytest.raises(ValueError, match="exact GitHub API"):
        api.delete_branches_with_leases((BranchInfo("fix/fixture", "1" * 40, False),))
    assert calls == []


@pytest.mark.parametrize(
    ("suffix", "state"), [("branches", None), ("pulls", "open"), ("pulls", "closed")]
)
@pytest.mark.parametrize("count", [9999, 10000, 10001, 10100])
def test_branch_inventory_page_budget(
    monkeypatch: pytest.MonkeyPatch, suffix: str, state: str | None, count: int
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo", token="synthetic", api_url="https://api.github.com"
    )
    seen = []

    def request(method: str, path: str, *, query: dict[str, str]) -> list[int]:
        assert method == "GET" and path == suffix
        assert query.get("state") == state and query["per_page"] == "100"
        page = int(query["page"])
        seen.append(page)
        start = (page - 1) * 100
        return list(range(start, min(start + 100, count)))

    monkeypatch.setattr(api, "_request_json", request)
    if count > 10000:
        with pytest.raises(RuntimeError, match="pagination budget"):
            api._list_pages(suffix, state=state)
        assert seen == list(range(1, 102))
    else:
        assert api._list_pages(suffix, state=state) == list(range(count))
        assert seen == list(range(1, count // 100 + 2))


@pytest.mark.parametrize(
    ("suffix", "state"), [("branches", None), ("pulls", "open"), ("pulls", "closed")]
)
def test_branch_inventory_rejects_oversized_page(
    monkeypatch: pytest.MonkeyPatch, suffix: str, state: str | None
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="owner/repo", token="synthetic", api_url="https://api.github.com"
    )
    seen = []

    def request(method: str, path: str, *, query: dict[str, str]) -> list[int]:
        assert method == "GET" and path == suffix and query.get("state") == state
        page = int(query["page"])
        seen.append(page)
        return list(range(101)) if page == 1 else []

    monkeypatch.setattr(api, "_request_json", request)
    with pytest.raises(RuntimeError, match="pagination budget"):
        api._list_pages(suffix, state=state)
    assert seen == [1]


@pytest.mark.parametrize("consolidated", [False, True])
@pytest.mark.parametrize("base_ref", ["main", "integration/example"])
@pytest.mark.parametrize(
    "merged_at",
    [
        "not-a-timestamp",
        " ",
        "",
        "2026-02-30T03:04:05Z",
        "2025-02-29T00:00:00Z",
        "0000-01-01T00:00:00Z",
        "2026-12-20T03:04:05+00:00",
        "2026-12-20T25:04:05Z",
        "2026-12-20T03:04:60Z",
        "2026-12-20 03:04:05Z",
        "2026-12-20T03:04:05+01:00",
        "2026-12-20T03:04:05Z\n",
        "2026-1-2T03:04:05Z",
        123,
        True,
    ],
)
def test_closed_pr_rejects_invalid_merge_timestamp(
    monkeypatch: pytest.MonkeyPatch,
    consolidated: bool,
    base_ref: str,
    merged_at: object,
) -> None:
    import tools.branch_hygiene as hygiene

    repo = "shuntatsu/trade_rl"
    api = hygiene.GitHubApi(
        repository=repo, token="synthetic", api_url="https://api.github.com"
    )
    row = {
        "number": 1,
        "state": "closed",
        "merged_at": merged_at,
        "head": {"ref": "fix/example", "sha": "2" * 40, "repo": {"full_name": repo}},
        "base": {"ref": base_ref, "repo": {"full_name": repo}},
        "merge_commit_sha": "3" * 40,
    }
    monkeypatch.setattr(api, "_list_pages", lambda *args, **kwargs: [row])
    monkeypatch.setattr(hygiene, "_consolidated_source_proofs", lambda *args: ())
    with pytest.raises(
        RuntimeError, match="merged pull request timestamp is malformed"
    ):
        if consolidated:
            api.consolidated_pr_source_refs((), main_sha="3" * 40)
        else:
            api.merged_pr_source_refs()


@pytest.mark.parametrize("consolidated", [False, True])
@pytest.mark.parametrize(
    "merged_at", [None, "2024-02-29T00:00:00Z", "2026-12-20T23:59:59Z"]
)
def test_closed_pr_merge_timestamp_controls(
    monkeypatch: pytest.MonkeyPatch, consolidated: bool, merged_at: str | None
) -> None:
    import tools.branch_hygiene as hygiene

    repo = "shuntatsu/trade_rl"
    api = hygiene.GitHubApi(
        repository=repo, token="synthetic", api_url="https://api.github.com"
    )
    row = {
        "number": 1,
        "state": "closed",
        "merged_at": merged_at,
        "head": {"ref": "fix/example", "sha": "2" * 40, "repo": {"full_name": repo}},
        "base": {"ref": "main", "repo": {"full_name": repo}},
        "merge_commit_sha": "3" * 40,
    }
    monkeypatch.setattr(api, "_list_pages", lambda *args, **kwargs: [row])
    if consolidated:

        def proofs(main_sha: str, sources: object, carriers: object) -> tuple[()]:
            assert main_sha == "3" * 40
            assert sources == (
                [("fix/example", "2" * 40, 1)] if merged_at is None else []
            )
            assert carriers == ({} if merged_at is None else {("3" * 40, "2" * 40): 1})
            return ()

        monkeypatch.setattr(hygiene, "_consolidated_source_proofs", proofs)
        assert (
            api.consolidated_pr_source_refs(
                (BranchInfo("fix/example", "2" * 40, False),), main_sha="3" * 40
            )
            == ()
        )
    else:
        assert api.merged_pr_source_refs() == (
            ()
            if merged_at is None
            else (hygiene.MergedPullRequestSource("fix/example", "2" * 40),)
        )


@pytest.mark.parametrize("consolidated", [False, True])
def test_closed_pr_rejects_missing_merge_timestamp(
    monkeypatch: pytest.MonkeyPatch, consolidated: bool
) -> None:
    import tools.branch_hygiene as hygiene

    repo = "shuntatsu/trade_rl"
    api = hygiene.GitHubApi(
        repository=repo, token="synthetic", api_url="https://api.github.com"
    )
    row = {
        "number": 1,
        "state": "closed",
        "head": {"ref": "fix/example", "sha": "2" * 40, "repo": {"full_name": repo}},
        "base": {"ref": "main", "repo": {"full_name": repo}},
        "merge_commit_sha": "3" * 40,
    }
    monkeypatch.setattr(api, "_list_pages", lambda *args, **kwargs: [row])
    monkeypatch.setattr(hygiene, "_consolidated_source_proofs", lambda *args: ())
    with pytest.raises(
        RuntimeError, match="^closed pull request timestamp is malformed$"
    ):
        if consolidated:
            api.consolidated_pr_source_refs((), main_sha="3" * 40)
        else:
            api.merged_pr_source_refs()


@pytest.mark.parametrize("consolidated", [False, True])
@pytest.mark.parametrize(
    "head_repo",
    [None, {"full_name": "fork/trade_rl"}, {"full_name": "shuntatsu/trade_rl"}],
)
@pytest.mark.parametrize(
    "base_repo",
    [{"full_name": "shuntatsu/trade_rl"}, {"full_name": "elsewhere/trade_rl"}],
)
@pytest.mark.parametrize("base_ref", ["main", "integration/example"])
@pytest.mark.parametrize("kind", ["missing", "invalid", "offset", "null", "valid"])
def test_closed_pr_timestamp_scope(
    monkeypatch: pytest.MonkeyPatch,
    consolidated: bool,
    head_repo: object,
    base_repo: dict[str, str],
    base_ref: str,
    kind: str,
) -> None:
    import tools.branch_hygiene as hygiene

    repo = "shuntatsu/trade_rl"
    api = hygiene.GitHubApi(
        repository=repo, token="synthetic", api_url="https://api.github.com"
    )
    row: dict[str, object] = {
        "number": 1,
        "state": "closed",
        "head": {"ref": "fix/example", "sha": "2" * 40, "repo": head_repo},
        "base": {"ref": base_ref, "repo": base_repo},
        "merge_commit_sha": "3" * 40,
    }
    if kind != "missing":
        row["merged_at"] = {
            "invalid": "bad",
            "offset": "2026-12-20T03:04:05+00:00",
            "null": None,
            "valid": "2024-02-29T00:00:00Z",
        }[kind]
    monkeypatch.setattr(api, "_list_pages", lambda *args, **kwargs: [row])
    local = head_repo == {"full_name": repo} and base_repo == {"full_name": repo}
    calls: list[tuple[str, object, object]] = []

    def proofs(main_sha: str, sources: object, carriers: object) -> tuple[()]:
        calls.append((main_sha, sources, carriers))
        return ()

    monkeypatch.setattr(hygiene, "_consolidated_source_proofs", proofs)

    def invoke() -> object:
        if consolidated:
            return api.consolidated_pr_source_refs(
                (BranchInfo("fix/example", "2" * 40, False),), main_sha="3" * 40
            )
        return api.merged_pr_source_refs()

    if kind in {"missing", "invalid", "offset"}:
        message = (
            "closed pull request timestamp is malformed"
            if kind == "missing"
            else "merged pull request timestamp is malformed"
        )
        with pytest.raises(RuntimeError, match=f"^{message}$"):
            invoke()
        assert calls == []
    else:
        result = invoke()
        if consolidated:
            assert result == ()
            sources = (
                [("fix/example", "2" * 40, 1)]
                if local and (kind == "null" or base_ref != "main")
                else []
            )
            carriers = (
                {("3" * 40, "2" * 40): 1}
                if local and kind == "valid" and base_ref == "main"
                else {}
            )
            assert calls == [("3" * 40, sources, carriers)]
        else:
            assert result == (
                (hygiene.MergedPullRequestSource("fix/example", "2" * 40),)
                if local and kind == "valid" and base_ref == "main"
                else ()
            )


@pytest.mark.parametrize("entrypoint", ["rest", "planner"])
@pytest.mark.parametrize(
    "bad",
    [
        (BranchInfo("", "3" * 40, False),),
        (BranchInfo("bad name", "3" * 40, False),),
        (BranchInfo("bad/*", "3" * 40, False),),
        (BranchInfo("bad/../ref", "3" * 40, False),),
        (BranchInfo("bad/.lock", "3" * 40, False),),
        (BranchInfo("bad/ref", "0" * 40, False),),
        (BranchInfo("bad/ref", "xyz", False),),
        (
            BranchInfo("prefix", "3" * 40, False),
            BranchInfo("prefix/child", "4" * 40, True),
        ),
        (
            BranchInfo("prefix/child", "4" * 40, True),
            BranchInfo("prefix", "3" * 40, False),
        ),
        (
            BranchInfo("duplicate", "3" * 40, False),
            BranchInfo("duplicate", "3" * 40, False),
        ),
    ],
)
def test_retirement_rejects_malformed_branch_roster(
    monkeypatch: pytest.MonkeyPatch, bad: tuple[BranchInfo, ...], entrypoint: str
) -> None:
    from tools.branch_hygiene import (
        GitHubApi,
        MergedPullRequestSource,
        plan_merged_retirement,
    )

    branches = (
        BranchInfo("main", "1" * 40, False),
        BranchInfo("fix/eligible", "2" * 40, False),
        *bad,
    )
    api = GitHubApi(
        repository="shuntatsu/trade_rl",
        token="synthetic",
        api_url="https://api.github.com",
    )

    def request(method: str, path: str, *, query: dict[str, str]) -> list[dict]:
        assert method == "GET" and path == "branches"
        assert query == {"per_page": "100", "page": "1"}
        return [
            {"name": b.name, "commit": {"sha": b.sha}, "protected": b.protected}
            for b in branches
        ]

    monkeypatch.setattr(api, "_request_json", request)
    # Exercise both the REST ingress and the independently callable planner.
    if entrypoint == "rest":
        with pytest.raises(RuntimeError, match="branch inventory"):
            api.branches()
        return
    with pytest.raises(ValueError, match="branch inventory"):
        plan_merged_retirement(
            branches,
            default_branch="main",
            open_pull_request_refs=(),
            active_workflow_branches=frozenset(),
            reachable_from_main=frozenset({"1" * 40, "2" * 40}),
            merged_pr_sources=(MergedPullRequestSource("fix/eligible", "2" * 40),),
        )


def test_retirement_valid_branch_roster_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.branch_hygiene import (
        GitHubApi,
        MergedPullRequestSource,
        plan_merged_retirement,
    )

    branches = (
        BranchInfo("main", "1" * 40, False),
        BranchInfo("fix/eligible", "2" * 40, False),
        BranchInfo("fix/日本語", "3" * 40, True),
    )
    api = GitHubApi(
        repository="shuntatsu/trade_rl",
        token="synthetic",
        api_url="https://api.github.com",
    )
    monkeypatch.setattr(
        api,
        "_request_json",
        lambda *args, **kwargs: [
            {"name": b.name, "commit": {"sha": b.sha}, "protected": b.protected}
            for b in branches
        ],
    )
    assert api.branches() == branches
    decisions = plan_merged_retirement(
        branches,
        default_branch="main",
        open_pull_request_refs=(),
        active_workflow_branches=frozenset(),
        reachable_from_main=frozenset({"1" * 40, "2" * 40, "3" * 40}),
        merged_pr_sources=(
            MergedPullRequestSource("fix/eligible", "2" * 40),
            MergedPullRequestSource("fix/日本語", "3" * 40),
        ),
    )
    assert [d.branch.name for d in decisions if d.action == "delete"] == [
        "fix/eligible"
    ]


@pytest.mark.parametrize(
    "name,sha,protected",
    [
        (None, "3" * 40, False),
        (1, "3" * 40, False),
        ("bad/ref", None, False),
        ("bad/ref", 1, False),
        ("bad/ref", "3" * 40, 1),
        ("bad/ref", "A" * 40, False),
    ],
)
def test_planner_rejects_malformed_branch_field_types(
    name: object, sha: object, protected: object
) -> None:
    from typing import cast

    from tools.branch_hygiene import plan_merged_retirement

    branch = BranchInfo(cast(str, name), cast(str, sha), cast(bool, protected))
    with pytest.raises(ValueError, match="branch inventory"):
        plan_merged_retirement(
            (BranchInfo("main", "1" * 40, False), branch),
            default_branch="main",
            open_pull_request_refs=(),
            active_workflow_branches=frozenset(),
            reachable_from_main=frozenset({"1" * 40}),
        )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("collision", [False, True])
def test_branch_inventory_namespace_across_pages(
    monkeypatch: pytest.MonkeyPatch, reverse: bool, collision: bool
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="shuntatsu/trade_rl",
        token="synthetic",
        api_url="https://api.github.com",
    )
    first, second = "prefix", "prefix/child" if collision else "prefix-child"
    if reverse:
        first, second = second, first
    names = [first, *(f"keep/{i}" for i in range(99)), second]
    pages: list[int] = []

    def request(method: str, suffix: str, *, query: dict[str, str]) -> list[dict]:
        assert method == "GET" and suffix == "branches"
        assert query["per_page"] == "100"
        page = int(query["page"])
        pages.append(page)
        return [
            {"name": name, "commit": {"sha": "3" * 40}, "protected": False}
            for name in names[(page - 1) * 100 : page * 100]
        ]

    monkeypatch.setattr(api, "_request_json", request)
    if collision:
        with pytest.raises(RuntimeError, match="branch inventory"):
            api.branches()
    else:
        assert [branch.name for branch in api.branches()] == names
    assert pages == ([1, 2] if collision else [1, 2, 1, 2])


@pytest.mark.parametrize(
    "name,sha,protected,diagnostic",
    [
        (None, "3" * 40, False, "branch entry has an invalid shape"),
        (1, "3" * 40, False, "branch entry has an invalid shape"),
        ("bad/ref", None, False, "branch entry has an invalid shape"),
        ("bad/ref", 1, False, "branch entry has an invalid shape"),
        ("bad/ref", "3" * 40, 1, "branch entry has an invalid shape"),
        ("bad/ref", "A" * 40, False, "invalid or duplicate branch inventory"),
        ("bad/ref", "0" * 40, False, "invalid or duplicate branch inventory"),
    ],
)
def test_rest_branch_inventory_rejects_malformed_fields(
    monkeypatch: pytest.MonkeyPatch,
    name: object,
    sha: object,
    protected: object,
    diagnostic: str,
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="shuntatsu/trade_rl",
        token="synthetic",
        api_url="https://api.github.com",
    )
    monkeypatch.setattr(
        api,
        "_request_json",
        lambda *args, **kwargs: [
            {"name": "main", "commit": {"sha": "1" * 40}, "protected": False},
            {"name": name, "commit": {"sha": sha}, "protected": protected},
        ],
    )
    with pytest.raises(RuntimeError) as exc:
        api.branches()
    assert str(exc.value) == diagnostic


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("entrypoint", ["rest", "planner"])
def test_branch_inventory_reports_bounded_cross_page_duplicates(
    monkeypatch: pytest.MonkeyPatch, reverse: bool, entrypoint: str
) -> None:
    from tools.branch_hygiene import GitHubApi, plan_merged_retirement

    long_name = "dup/" + "a" * 130
    duplicates = [long_name, "dup/b", "dup/c", "dup/d", "dup/e", "dup/f"]
    if reverse:
        duplicates.reverse()
    names = [*duplicates, "main", *(f"keep/{i}" for i in range(93)), *duplicates]
    branches = tuple(BranchInfo(name, "3" * 40, False) for name in names)
    expected = (
        "invalid or duplicate branch inventory: duplicate_names=6 "
        "['dup/" + "a" * 116 + "...', 'dup/b', 'dup/c', 'dup/d', 'dup/e']"
    )

    if entrypoint == "planner":
        with pytest.raises(ValueError) as exc:
            plan_merged_retirement(
                branches,
                default_branch="main",
                open_pull_request_refs=(),
                active_workflow_branches=frozenset(),
                reachable_from_main=frozenset({"3" * 40}),
            )
        assert str(exc.value) == expected
        return

    api = GitHubApi(
        repository="shuntatsu/trade_rl",
        token="synthetic",
        api_url="https://api.github.com",
    )
    pages: list[int] = []

    def request(method: str, suffix: str, *, query: dict[str, str]) -> list[dict]:
        assert method == "GET" and suffix == "branches"
        assert query["per_page"] == "100"
        page = int(query["page"])
        pages.append(page)
        return [
            {"name": name, "commit": {"sha": "3" * 40}, "protected": False}
            for name in names[(page - 1) * 100 : page * 100]
        ]

    monkeypatch.setattr(api, "_request_json", request)
    with pytest.raises(RuntimeError) as exc:
        api.branches()
    assert str(exc.value) == expected
    assert pages == [1, 2]


@pytest.mark.parametrize(
    ("scenario", "count"),
    [
        ("shift", 100),
        ("missing", 101),
        ("added", 100),
        ("sha", 101),
        ("protected", 101),
        ("reordered", 101),
        ("stable", 99),
        ("stable", 100),
        ("stable", 101),
        ("malformed", 101),
        ("duplicate", 101),
    ],
)
def test_branch_inventory_pagination_stability(
    monkeypatch: pytest.MonkeyPatch, scenario: str, count: int
) -> None:
    from tools.branch_hygiene import GitHubApi

    api = GitHubApi(
        repository="shuntatsu/trade_rl",
        token="synthetic",
        api_url="https://api.github.com",
    )
    original = [
        {"name": f"keep/{i:03}", "commit": {"sha": "3" * 40}, "protected": False}
        for i in range(count)
    ]
    second = list(original)
    if scenario == "shift":
        # A deletion after page one shifts the former last entry onto page one.
        # The initial full page plus empty page two masks that omitted branch.
        second = [
            *original[1:],
            {"name": "keep/100", "commit": {"sha": "3" * 40}, "protected": False},
        ]
    elif scenario == "missing":
        second.pop(0)
    elif scenario == "added":
        second.append(
            {"name": "keep/100", "commit": {"sha": "3" * 40}, "protected": False}
        )
    elif scenario == "sha":
        second[-1] = {**second[-1], "commit": {"sha": "4" * 40}}
    elif scenario == "protected":
        second[-1] = {**second[-1], "protected": True}
    elif scenario == "reordered":
        second.reverse()
    elif scenario == "malformed":
        second[-1] = {**second[-1], "protected": 1}
    elif scenario == "duplicate":
        second[-1] = second[0]

    pages: list[int] = []
    scan = 0

    def request(method: str, suffix: str, *, query: dict[str, str]) -> list[dict]:
        nonlocal scan
        assert method == "GET" and suffix == "branches"
        assert query["per_page"] == "100"
        page = int(query["page"])
        pages.append(page)
        if page == 1:
            scan += 1
        assert scan <= 2
        roster = original if scan == 1 else second
        return roster[(page - 1) * 100 : page * 100]

    monkeypatch.setattr(api, "_request_json", request)
    if scenario in {"stable", "reordered"}:
        assert [branch.name for branch in api.branches()] == [
            entry["name"] for entry in original
        ]
    else:
        diagnostic = (
            "branch entry has an invalid shape"
            if scenario == "malformed"
            else "invalid or duplicate branch inventory"
            if scenario == "duplicate"
            else "branch roster changed during pagination"
        )
        with pytest.raises(RuntimeError, match=diagnostic):
            api.branches()
    assert pages == ([1] if count < 100 else [1, 2, 1, 2])


@pytest.mark.parametrize(
    ("scenario", "count", "expected_pages"),
    [
        ("stable", 99, [1]),
        ("shrink", 100, [1, 2, 1]),
        ("stable", 200, [1, 2, 3, 1, 2, 3]),
        ("reordered", 201, [1, 2, 3, 1, 2, 3]),
        ("shrink", 201, [1, 2, 3, 1, 2, 3]),
        ("first_scan_delete", 102, [1, 2, 1, 2]),
        ("sha", 201, [1, 2, 3, 1, 2, 3]),
        ("protected", 201, [1, 2, 3, 1, 2, 3]),
    ],
)
def test_branch_inventory_pagination_boundary_oracles(
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    count: int,
    expected_pages: list[int],
) -> None:
    from tools.branch_hygiene import BranchInfo, GitHubApi

    api = GitHubApi(
        repository="shuntatsu/trade_rl",
        token="synthetic",
        api_url="https://api.github.com",
    )
    # Distinct OIDs and mixed protection attributes make the return-value
    # oracle sensitive to field corruption, not merely to the name roster.
    expected = tuple(
        BranchInfo(name=f"keep/{i:03}", sha=f"{i + 1:040x}", protected=i % 2 == 0)
        for i in range(count)
    )
    original = [
        {"name": item.name, "commit": {"sha": item.sha}, "protected": item.protected}
        for item in expected
    ]
    second = list(original)
    if scenario in {"shrink", "first_scan_delete"}:
        second.pop(0)
    elif scenario == "reordered":
        second.reverse()
    elif scenario == "sha":
        second[-1] = {**second[-1], "commit": {"sha": "f" * 40}}
    elif scenario == "protected":
        second[-1] = {**second[-1], "protected": not expected[-1].protected}

    pages: list[int] = []
    scan = 0

    def request(method: str, suffix: str, *, query: dict[str, str]) -> list[dict]:
        nonlocal scan
        assert method == "GET" and suffix == "branches"
        assert query["per_page"] == "100"
        page = int(query["page"])
        pages.append(page)
        if page == 1:
            scan += 1
        assert scan <= 2
        # During the first scan a real offset shift is emulated: page 1
        # predates a deletion, while later pages see the shortened roster.
        roster = (
            second
            if scan == 2 or (scenario == "first_scan_delete" and page > 1)
            else original
        )
        return roster[(page - 1) * 100 : page * 100]

    monkeypatch.setattr(api, "_request_json", request)
    if scenario in {"stable", "reordered"}:
        assert api.branches() == expected
    else:
        with pytest.raises(
            RuntimeError, match="branch roster changed during pagination"
        ):
            api.branches()
    assert pages == expected_pages
