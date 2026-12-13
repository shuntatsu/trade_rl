"""Budget observations only; isolated real Git and malformed input oracles."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Sequence

import pytest

from tools.local_workspace_budget import (
    BudgetError,
    count_local_branches,
    count_worktrees,
    main,
    observe,
)


def git(path: Path, *args: str) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(path), *args], stderr=subprocess.PIPE
    )


def test_real_git_counts_all_registrations_and_local_refs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--allow-empty",
        "-m",
        "initial",
    )
    linked = tmp_path / ("detached\npath" if os.name != "nt" else "detached-path")
    missing = tmp_path / "missing"
    git(repo, "worktree", "add", "--detach", str(linked))
    git(repo, "worktree", "add", "--detach", str(missing))
    git(repo, "worktree", "lock", "--reason", "test", str(linked))
    shutil.rmtree(missing)
    assert main([], cwd=repo) == 0
    assert json.loads(capsys.readouterr().out)["within_budget"] is True
    assert main([], cwd=linked) == 0
    assert json.loads(capsys.readouterr().out)["worktrees"] == 3
    for i in range(10):
        git(repo, "branch", f"task-{i}")
    before = git(repo, "worktree", "list", "--porcelain", "-z")
    refs = git(repo, "for-each-ref", "--format=%(refname)", "refs/heads")
    assert main([], cwd=repo) == 1
    data = json.loads(capsys.readouterr().out)
    assert data == {
        "worktrees": 3,
        "local_branches": 11,
        "target_per_kind": 10,
        "within_budget": False,
        "cleanup_authorized": False,
    }
    assert git(repo, "worktree", "list", "--porcelain", "-z") == before
    assert git(repo, "for-each-ref", "--format=%(refname)", "refs/heads") == refs


def test_exact_boundary_and_independent_limits() -> None:
    def get(worktrees: int, branches: int):
        w = b"".join(
            f"worktree /repo/{i}\0HEAD {'a' * 40}\0detached\0\0".encode()
            for i in range(worktrees)
        )
        b = b"".join(f"refs/heads/task-{i}\n".encode() for i in range(branches))
        return observe(lambda args: w if args[0] == "worktree" else b)

    assert get(10, 10)["within_budget"] is True
    assert get(11, 0)["within_budget"] is False
    assert get(1, 11)["within_budget"] is False


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"worktree /a\0",
        b"worktree /a\0HEAD " + b"a" * 41 + b"\0detached\0\0",
        b"HEAD a\0\0",
        b"worktree /a\0\0worktree /a\0\0",
        b"worktree \0\0",
    ],
)
def test_invalid_worktree_roster(raw: bytes) -> None:
    with pytest.raises(BudgetError):
        count_worktrees(raw)


@pytest.mark.parametrize(
    "raw",
    [
        b"refs/heads/a",
        b"refs/tags/a\n",
        b"refs/heads/a\nrefs/heads/a\n",
        b"refs/heads/\n",
    ],
)
def test_invalid_branch_roster(raw: bytes) -> None:
    with pytest.raises(BudgetError):
        count_local_branches(raw)


def test_roster_drift_is_not_success() -> None:
    w = b"worktree /repo\0HEAD " + b"a" * 40 + b"\0detached\0\0"
    responses = iter([w, b"refs/heads/main\n", w, b"refs/heads/other\n"])
    with pytest.raises(BudgetError, match="changed"):
        observe(lambda _: next(responses))


def test_non_repository_fails_without_success(tmp_path: Path, capsys) -> None:
    assert main([], cwd=tmp_path) == 2
    assert not capsys.readouterr().out


def test_broken_ref_warning_is_not_a_complete_roster(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--allow-empty",
        "-m",
        "initial",
    )
    # Real Git may omit a malformed loose ref, warn on stderr and return 0.
    (repo / ".git" / "refs" / "heads" / "broken").write_text("not-an-oid\n")
    result = subprocess.run(
        ["git", "-C", str(repo), "for-each-ref", "--format=%(refname)", "refs/heads"],
        capture_output=True,
        check=False,
    )
    assert result.stderr
    assert main([], cwd=repo) == 2
    assert not capsys.readouterr().out


def test_newline_in_worktree_path_counts_as_one_registration() -> None:
    raw = b"worktree /repo/new\nline\0HEAD " + b"a" * 40 + b"\0detached\0\0"
    assert count_worktrees(raw) == 1


@pytest.mark.parametrize("selector", ["GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE"])
def test_repository_override_cannot_report_another_budget(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    selector: str,
) -> None:
    repo = tmp_path / "repo"
    other = tmp_path / "other"
    for directory in (repo, other):
        directory.mkdir()
        git(directory, "init", "-b", "main")
        git(
            directory,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--allow-empty",
            "-m",
            "initial",
        )
    for i in range(10):
        git(repo, "branch", f"task-{i}")
    assert main([], cwd=repo) == 1
    capsys.readouterr()
    monkeypatch.setenv(
        selector, str(other if selector == "GIT_WORK_TREE" else other / ".git")
    )
    assert main([], cwd=repo) == 2
    assert not capsys.readouterr().out


@pytest.mark.parametrize("damage", ["missing", "empty"])
def test_silently_omitted_registration_cannot_pass_budget(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], damage: str
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--allow-empty",
        "-m",
        "initial",
    )
    for i in range(10):
        git(repo, "worktree", "add", "--detach", str(tmp_path / f"linked-{i}"))
    assert main([], cwd=repo) == 1
    assert json.loads(capsys.readouterr().out)["worktrees"] == 11
    gitdir = repo / ".git" / "worktrees" / "linked-0" / "gitdir"
    if damage == "missing":
        gitdir.unlink()
    else:
        gitdir.write_bytes(b"")
    # Git silently omits this administrative entry, with a successful status.
    result = subprocess.run(
        ["git", "-C", str(repo), "worktree", "list", "--porcelain", "-z"],
        capture_output=True,
        check=True,
    )
    assert not result.stderr
    assert count_worktrees(result.stdout) == 10
    assert gitdir.parent.is_dir()
    assert main([], cwd=repo) == 2
    output = capsys.readouterr()
    assert not output.out
    assert "incomplete worktree registration roster" in output.err


def test_bare_repository_is_one_registration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "bare"
    repo.mkdir()
    git(repo, "init", "--bare", "-b", "main")
    assert main([], cwd=repo) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["worktrees"] == 1
    assert report["local_branches"] == 0
    assert report["cleanup_authorized"] is False


def test_bare_with_linked_registration_counts_both(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "bare"
    repo.mkdir()
    git(repo, "init", "--bare", "-b", "main")
    seed = tmp_path / "seed"
    seed.mkdir()
    git(seed, "init", "-b", "main")
    git(
        seed,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--allow-empty",
        "-m",
        "initial",
    )
    git(seed, "push", str(repo), "main")
    linked = tmp_path / "linked"
    git(repo, "worktree", "add", "--detach", str(linked), "main")
    for cwd in (repo, linked):
        assert main([], cwd=cwd) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["worktrees"] == 2
        assert report["local_branches"] == 1
        assert report["cleanup_authorized"] is False


def test_dangling_registration_symlink_cannot_pass_budget(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    registrations = repo / ".git" / "worktrees"
    registrations.mkdir()
    try:
        (registrations / "dangling").symlink_to(
            registrations / "absent", target_is_directory=True
        )
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks unavailable")
    assert main([], cwd=repo) == 2
    output = capsys.readouterr()
    assert not output.out
    assert "symlinked worktree registration" in output.err


def test_registration_drift_with_real_git_is_not_success(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools import local_workspace_budget as budget

    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--allow-empty",
        "-m",
        "initial",
    )
    original_read = budget._read
    added = False

    def read(args: Sequence[str], cwd: Path) -> bytes:
        nonlocal added
        if args == budget.WORKTREES and not added:
            git(repo, "worktree", "add", "--detach", str(tmp_path / "linked"))
            added = True
        return original_read(args, cwd)

    monkeypatch.setattr(budget, "_read", read)
    assert main([], cwd=repo) == 2
    assert added
    output = capsys.readouterr()
    assert not output.out
    assert "worktree registrations changed during observation" in output.err


def test_dangling_symbolic_branch_cannot_pass_budget(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--allow-empty",
        "-m",
        "initial",
    )
    for i in range(9):
        git(repo, "branch", f"task-{i}")
    assert main([], cwd=repo) == 0
    assert json.loads(capsys.readouterr().out)["local_branches"] == 10
    git(repo, "symbolic-ref", "refs/heads/dangling", "refs/heads/absent")
    result = subprocess.run(
        ["git", "-C", str(repo), "for-each-ref", "--format=%(refname)", "refs/heads"],
        capture_output=True,
        check=True,
    )
    assert not result.stderr
    assert count_local_branches(result.stdout) == 10
    assert (repo / ".git" / "refs" / "heads" / "dangling").is_file()
    assert main([], cwd=repo) == 2
    output = capsys.readouterr()
    assert not output.out
    assert "incomplete loose local branch roster" in output.err


def test_packed_and_symbolic_branches_count_normally(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--allow-empty",
        "-m",
        "initial",
    )
    git(repo, "branch", "nested/packed")
    git(repo, "pack-refs", "--all", "--prune")
    git(repo, "symbolic-ref", "refs/heads/nested/alias", "refs/heads/main")
    assert main([], cwd=repo) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["local_branches"] == 3
    assert report["cleanup_authorized"] is False


@pytest.mark.parametrize("storage", [b"reftable\n", b"", b"files\nreftable\n"])
def test_unverified_ref_storage_is_not_success(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    storage: bytes,
) -> None:
    from tools import local_workspace_budget as budget

    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    original_read = budget._read

    def read(args: Sequence[str], cwd: Path) -> bytes:
        if args[0] == "config":
            assert tuple(args) == (
                "config",
                "--local",
                "--default",
                "files",
                "--get",
                "extensions.refStorage",
            )
            return storage
        return original_read(args, cwd)

    monkeypatch.setattr(budget, "_read", read)
    assert main([], cwd=repo) == 2
    output = capsys.readouterr()
    assert not output.out
    assert "unsupported local Git ref storage" in output.err


def test_loose_branch_drift_with_real_git_is_not_success(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools import local_workspace_budget as budget

    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--allow-empty",
        "-m",
        "initial",
    )
    original_read = budget._read
    added = False

    def read(args: Sequence[str], cwd: Path) -> bytes:
        nonlocal added
        if args == budget.BRANCHES and not added:
            git(repo, "branch", "concurrent")
            added = True
        return original_read(args, cwd)

    monkeypatch.setattr(budget, "_read", read)
    assert main([], cwd=repo) == 2
    assert added
    output = capsys.readouterr()
    assert not output.out
    assert "loose local branches changed during observation" in output.err


@pytest.mark.parametrize("packed_parent", [True, False])
@pytest.mark.parametrize("child", ["task/child", "task/sub/child"])
def test_conflicting_parent_child_branch_roster_is_not_success(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    packed_parent: bool,
    child: str,
) -> None:
    monkeypatch.setenv("GIT_DEFAULT_REF_FORMAT", "files")
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--allow-empty",
        "-m",
        "initial",
    )
    git(repo, "branch", "task")
    # A punctuation sibling sorts between the parent and child; checking
    # only adjacent sorted refs would miss the conflict.
    git(repo, "branch", "task-extra")
    for valid in ("feat/a", "feat/b", "feat/sub/c"):
        git(repo, "branch", valid)
    git(repo, "pack-refs", "--all", "--prune")
    assert main([], cwd=repo) == 0
    assert json.loads(capsys.readouterr().out)["local_branches"] == 6
    # Git's normal writer rejects this file/directory namespace collision.
    result = subprocess.run(
        ["git", "-C", str(repo), "branch", child],
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0
    if not packed_parent:
        # Re-create the existing packed parent as a loose ref, then drop its
        # packed copy to exercise a cross-storage conflict.
        git(repo, "branch", "-D", "task")
        git(repo, "branch", "task")
    oid = git(repo, "rev-parse", "HEAD").strip()
    packed = repo / ".git" / "packed-refs"
    # Fault injection into a disposable repository only.
    with packed.open("ab") as stream:
        stream.write(oid + b" refs/heads/" + child.encode("ascii") + b"\n")
    result = subprocess.run(
        ["git", "-C", str(repo), "for-each-ref", "--format=%(refname)", "refs/heads"],
        capture_output=True,
        check=True,
    )
    assert not result.stderr
    assert set(result.stdout.splitlines()) == {
        b"refs/heads/main",
        b"refs/heads/task",
        b"refs/heads/task-extra",
        b"refs/heads/" + child.encode("ascii"),
        b"refs/heads/feat/a",
        b"refs/heads/feat/b",
        b"refs/heads/feat/sub/c",
    }
    assert main([], cwd=repo) == 2
    output = capsys.readouterr()
    assert not output.out
    assert "conflicting local branch" in output.err


def test_packed_roster_silent_omission_is_not_success(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_DEFAULT_REF_FORMAT", "files")
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--allow-empty",
        "-m",
        "initial",
    )
    for i in range(10):
        git(repo, "branch", f"task-{i:02}")
        git(repo, "tag", f"tag-{i:02}")
    git(repo, "pack-refs", "--all", "--prune")
    assert main([], cwd=repo) == 1
    assert json.loads(capsys.readouterr().out)["local_branches"] == 11
    packed = repo / ".git" / "packed-refs"
    header, *records = packed.read_bytes().splitlines(keepends=True)
    assert b" sorted " in header
    heads = [row for row in records if b" refs/heads/" in row]
    tags = [row for row in records if b" refs/tags/" in row]
    assert len(heads) == 11 and len(tags) == 10
    # Git trusts the sorted flag; a corrupt order can hide the entire heads
    # namespace from a prefix query without a diagnostic.
    packed.write_bytes(header + b"".join(tags + heads))
    assert main([], cwd=repo) == 2
    output = capsys.readouterr()
    assert not output.out
    assert "incomplete packed local branch roster" in output.err


def test_packed_roster_drift_is_not_success(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from tools import local_workspace_budget as budget

    monkeypatch.setenv("GIT_DEFAULT_REF_FORMAT", "files")
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--allow-empty",
        "-m",
        "initial",
    )
    git(repo, "pack-refs", "--all", "--prune")
    original_read = budget._read
    added = False

    def read(args: Sequence[str], cwd: Path) -> bytes:
        nonlocal added
        if args == budget.BRANCHES and not added:
            git(repo, "branch", "concurrent")
            git(repo, "pack-refs", "--all", "--prune")
            added = True
        return original_read(args, cwd)

    monkeypatch.setattr(budget, "_read", read)
    assert main([], cwd=repo) == 2
    assert added
    output = capsys.readouterr()
    assert not output.out
    assert "packed local branches changed during observation" in output.err


def test_packed_roster_accepts_peeled_tag_and_loose_shadow(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_DEFAULT_REF_FORMAT", "files")
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    identity = ("-c", "user.name=Test", "-c", "user.email=test@example.invalid")
    git(repo, *identity, "commit", "--allow-empty", "-m", "initial")
    git(repo, *identity, "tag", "-a", "tag", "-m", "tag")
    git(repo, "pack-refs", "--all", "--prune")
    git(repo, *identity, "commit", "--allow-empty", "-m", "next")
    assert (repo / ".git" / "refs" / "heads" / "main").is_file()
    assert b"\n^" in (repo / ".git" / "packed-refs").read_bytes()
    assert main([], cwd=repo) == 0
    assert json.loads(capsys.readouterr().out)["local_branches"] == 1


def test_retired_unmerged_ref_archive_transaction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Archive is a reversible local ref move, not proof of main integration."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")

    def commit(message: str) -> None:
        git(
            repo,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--allow-empty",
            "-m",
            message,
        )

    commit("base")
    main_oid = git(repo, "rev-parse", "HEAD").strip()
    git(repo, "checkout", "-b", "old-research")
    (repo / "unique.py").write_bytes(b"unique synthetic research source\n")
    git(repo, "add", "unique.py")
    commit("unique history")
    old_oid = git(repo, "rev-parse", "HEAD").strip()
    git(repo, "checkout", "main")
    assert (
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "merge-base",
                "--is-ancestor",
                old_oid.decode(),
                "main",
            ],
            check=False,
        ).returncode
        == 1
    )

    backup = tmp_path / "backup.git"
    git(repo, "clone", "--bare", "--no-local", str(repo), str(backup))
    assert git(backup, "rev-parse", "refs/heads/old-research").strip() == old_oid
    assert git(backup, "show", "refs/heads/old-research:unique.py") == (
        b"unique synthetic research source\n"
    )
    git(backup, "fsck", "--full", "--strict")
    assert not (backup / "objects" / "info" / "alternates").exists()
    source = "refs/heads/old-research"
    archive = "refs/archive/local-retired/old-research"

    def snapshot() -> bytes:
        return git(repo, "for-each-ref", "--format=%(refname) %(objectname)")

    def relocate(expected_oid: bytes) -> int:
        commands = (
            f"start\ncreate {archive} {old_oid.decode()}\n"
            f"delete {source} {expected_oid.decode()}\nprepare\ncommit\n"
        )
        return subprocess.run(
            ["git", "-C", str(repo), "update-ref", "--stdin"],
            input=commands.encode(),
            capture_output=True,
            check=False,
        ).returncode

    before = snapshot()
    assert relocate(main_oid) != 0
    assert snapshot() == before
    git(repo, "update-ref", archive, main_oid.decode())
    collision = snapshot()
    assert relocate(old_oid) != 0
    assert snapshot() == collision
    git(repo, "update-ref", "-d", archive, main_oid.decode())

    assert relocate(old_oid) == 0
    assert git(repo, "rev-parse", archive).strip() == old_oid
    assert git(repo, "rev-parse", "HEAD").strip() == main_oid
    assert main([], cwd=repo) == 0
    assert json.loads(capsys.readouterr().out)["local_branches"] == 1
    git(repo, "branch", "old-research", archive)
    assert git(repo, "rev-parse", source).strip() == old_oid
    assert git(repo, "rev-parse", archive).strip() == old_oid
    git(repo, "fsck", "--full", "--strict")


def test_retired_unmerged_clean_worktree_can_be_restored_from_backup(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Clean local retirement does not require importing history into main."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")

    def commit(path: Path, message: str) -> None:
        git(
            path,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--allow-empty",
            "-m",
            message,
        )

    commit(repo, "base")
    main_oid = git(repo, "rev-parse", "HEAD").strip()
    linked = tmp_path / "retired"
    git(repo, "worktree", "add", "--detach", str(linked))
    (linked / "unique.py").write_bytes(b"unique synthetic source\n")
    git(linked, "add", "unique.py")
    commit(linked, "unmerged local source")
    oid = git(linked, "rev-parse", "HEAD").strip()
    tree = git(linked, "rev-parse", "HEAD^{tree}")
    assert (
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "merge-base",
                "--is-ancestor",
                oid.decode(),
                "main",
            ],
            check=False,
        ).returncode
        == 1
    )
    assert not git(linked, "status", "--porcelain=v1", "--untracked-files=all")

    backup = tmp_path / "backup.git"
    backup.mkdir()
    git(backup, "init", "--bare")
    git(backup, "fetch", "--no-tags", str(repo), f"{oid.decode()}:refs/heads/preserved")
    assert git(backup, "rev-parse", "refs/heads/preserved").strip() == oid
    assert git(backup, "rev-parse", "refs/heads/preserved^{tree}") == tree
    git(backup, "fsck", "--full", "--strict")
    assert not (backup / "objects" / "info" / "alternates").exists()

    git(repo, "worktree", "remove", str(linked))
    assert not linked.exists()
    assert git(repo, "rev-parse", "HEAD").strip() == main_oid
    assert main([], cwd=repo) == 0
    assert json.loads(capsys.readouterr().out)["worktrees"] == 1

    restored = tmp_path / "restored"
    git(
        repo, "clone", "--no-local", "--branch", "preserved", str(backup), str(restored)
    )
    assert git(restored, "rev-parse", "HEAD").strip() == oid
    assert git(restored, "rev-parse", "HEAD^{tree}") == tree
    assert (restored / "unique.py").read_bytes() == b"unique synthetic source\n"
    assert not git(restored, "status", "--porcelain=v1", "--untracked-files=all")
    git(restored, "fsck", "--full", "--strict")
