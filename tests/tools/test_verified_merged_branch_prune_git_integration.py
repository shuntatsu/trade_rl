"""Exercise the real Git exact-SHA deletion lease against an isolated bare repo."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tools import branch_hygiene as hygiene
from tools.branch_hygiene import BranchInfo, GitHubApi


def _git(*args: str, cwd: Path | None = None) -> str:
    command = ["git", *(["-C", str(cwd)] if cwd is not None else []), *args]
    return subprocess.run(
        command, text=True, capture_output=True, check=True
    ).stdout.strip()


@pytest.fixture
def isolated_git(tmp_path: Path) -> tuple[Path, Path, str]:
    remote = tmp_path / "isolated.git"
    checkout = tmp_path / "checkout"
    _git("init", "--bare", str(remote))
    _git("init", "-b", "main", str(checkout))
    _git("config", "user.name", "Fixture", cwd=checkout)
    _git("config", "user.email", "fixture@example.invalid", cwd=checkout)
    (checkout / "sample.txt").write_text("seed\n", encoding="utf-8")
    _git("add", "sample.txt", cwd=checkout)
    _git("commit", "-m", "initial", cwd=checkout)
    _git("remote", "add", "origin", str(remote), cwd=checkout)
    _git("push", "origin", "main", cwd=checkout)
    _git("push", "origin", "HEAD:refs/heads/feat/merged", cwd=checkout)
    return checkout, remote, _git("rev-parse", "HEAD", cwd=checkout)


def _remote_tip(remote: Path) -> str | None:
    data = _git("ls-remote", str(remote), "refs/heads/feat/merged")
    return data.split()[0] if data else None


def test_real_atomic_exact_sha_lease_deletes_only_verified_tip(
    isolated_git: tuple[Path, Path, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout, remote, sha = isolated_git
    monkeypatch.chdir(checkout)
    assert _remote_tip(remote) == sha
    monkeypatch.setattr(hygiene, "_RETIREMENT_ORIGIN_URLS", frozenset({str(remote)}))
    api = GitHubApi(
        repository="shuntatsu/trade_rl",
        token="fixture-token",
        api_url="https://api.github.com",
    )
    api.delete_branches_with_leases((BranchInfo("feat/merged", sha, False),))
    assert _remote_tip(remote) is None
    assert _git("rev-parse", "refs/heads/main", cwd=remote) == sha


def test_real_stale_sha_lease_cannot_delete_a_changed_remote_branch(
    isolated_git: tuple[Path, Path, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout, remote, old_sha = isolated_git
    _git("checkout", "-b", "feat/merged", cwd=checkout)
    (checkout / "sample.txt").write_text("new work\n", encoding="utf-8")
    _git("commit", "-am", "advance", cwd=checkout)
    new_sha = _git("rev-parse", "HEAD", cwd=checkout)
    _git("push", "origin", "feat/merged", cwd=checkout)
    monkeypatch.chdir(checkout)
    assert new_sha != old_sha
    monkeypatch.setattr(hygiene, "_RETIREMENT_ORIGIN_URLS", frozenset({str(remote)}))
    api = GitHubApi(
        repository="shuntatsu/trade_rl",
        token="fixture-token",
        api_url="https://api.github.com",
    )
    # A second, otherwise valid lease must not be applied when the first
    # lease fails: the actual two-ref transport must remain atomic.
    _git("update-ref", "refs/heads/feat/second", old_sha, cwd=remote)
    with pytest.raises(RuntimeError, match="conditional branch deletion failed"):
        api.delete_branches_with_leases(
            (
                BranchInfo("feat/merged", old_sha, False),
                BranchInfo("feat/second", old_sha, False),
            )
        )
    assert _remote_tip(remote) == new_sha
    assert _git("rev-parse", "refs/heads/feat/second", cwd=remote) == old_sha
    assert _git("rev-parse", "refs/heads/main", cwd=remote) == old_sha


def test_real_retirement_preserves_fenced_lease_ref(
    isolated_git: tuple[Path, Path, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.agent_repo.coordination.leases import lease_branch_name

    checkout, remote, sha = isolated_git
    lease_ref = lease_branch_name("T1057-HEAD-ADVANCE-20261203", 1, "shuntatsu")
    _git("push", "origin", f"HEAD:refs/heads/{lease_ref}", cwd=checkout)
    monkeypatch.chdir(checkout)
    monkeypatch.setattr(hygiene, "_RETIREMENT_ORIGIN_URLS", frozenset({str(remote)}))

    class IsolatedApi(GitHubApi):
        def branches(self) -> tuple[BranchInfo, ...]:
            rows = _git(
                "for-each-ref",
                "--format=%(refname) %(objectname)",
                "refs/heads",
                cwd=remote,
            )
            return tuple(
                BranchInfo(name.removeprefix("refs/heads/"), oid, False)
                for name, oid in (line.split() for line in rows.splitlines())
            )

        def open_pull_request_refs(self) -> tuple[hygiene.OpenPullRequestRefs, ...]:
            return ()

        def active_workflow_branch_names(self) -> frozenset[str]:
            return frozenset()

        def merged_pr_source_refs(
            self,
            *,
            include_nested: bool = False,
        ) -> tuple[hygiene.MergedPullRequestSource, ...]:
            assert include_nested is False
            return (
                hygiene.MergedPullRequestSource("feat/merged", sha),
                hygiene.MergedPullRequestSource(lease_ref, sha),
            )

    api = IsolatedApi(
        repository="shuntatsu/trade_rl",
        token="fixture-token",
        api_url="https://api.github.com",
    )
    before = api.branches()
    assert {r.name for r in before} == {"main", "feat/merged", lease_ref}
    decisions = hygiene.plan_merged_retirement(
        before,
        default_branch="main",
        open_pull_request_refs=(),
        active_workflow_branches=frozenset(),
        reachable_from_main=frozenset({sha}),
        merged_pr_sources=api.merged_pr_source_refs(),
    )
    assert hygiene.apply_merged_retirement(
        api,
        decisions,
        default_branch="main",
        expected_main_sha=sha,
        reachable_from_main=frozenset({sha}),
    ) == ("feat/merged",)
    assert {r.name: r.sha for r in api.branches()} == {"main": sha, lease_ref: sha}


def test_real_main_replacement_during_activity_read_preserves_source(
    isolated_git: tuple[Path, Path, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout, remote, sha = isolated_git
    tree = _git("rev-parse", "HEAD^{tree}", cwd=checkout)
    # A new root commit is not descended from the previously verified main.
    replacement = _git("commit-tree", tree, "-m", "unrelated root", cwd=checkout)
    _git("push", "origin", f"{replacement}:refs/heads/replacement", cwd=checkout)
    monkeypatch.chdir(checkout)
    monkeypatch.setattr(hygiene, "_RETIREMENT_ORIGIN_URLS", frozenset({str(remote)}))

    class IsolatedApi(GitHubApi):
        def branches(self) -> tuple[BranchInfo, ...]:
            rows = _git(
                "for-each-ref",
                "--format=%(refname) %(objectname)",
                "refs/heads",
                cwd=remote,
            )
            return tuple(
                BranchInfo(name.removeprefix("refs/heads/"), oid, False)
                for name, oid in (line.split() for line in rows.splitlines())
            )

        def open_pull_request_refs(self) -> tuple[hygiene.OpenPullRequestRefs, ...]:
            return ()

        def active_workflow_branch_names(self) -> frozenset[str]:
            # Fault injection in the disposable bare Git repository only:
            # after the initial branch read, but before the deletion dispatch.
            _git("update-ref", "refs/heads/main", replacement, sha, cwd=remote)
            return frozenset()

        def merged_pr_source_refs(
            self, *, include_nested: bool = False
        ) -> tuple[hygiene.MergedPullRequestSource, ...]:
            assert include_nested is False
            return (hygiene.MergedPullRequestSource("feat/merged", sha),)

    api = IsolatedApi(
        repository="shuntatsu/trade_rl",
        token="fixture-token",
        api_url="https://api.github.com",
    )
    decisions = hygiene.plan_merged_retirement(
        api.branches(),
        default_branch="main",
        open_pull_request_refs=(),
        active_workflow_branches=frozenset(),
        reachable_from_main=frozenset({sha}),
        merged_pr_sources=api.merged_pr_source_refs(),
    )
    with pytest.raises(RuntimeError) as exc:
        hygiene.apply_merged_retirement(
            api,
            decisions,
            default_branch="main",
            expected_main_sha=sha,
            reachable_from_main=frozenset({sha}),
        )
    assert _git("rev-parse", "refs/heads/main", cwd=remote) == replacement
    assert _remote_tip(remote) == sha
    assert "changed during retirement proof" in str(exc.value)
