"""Observe Git workspace counts for files-backed refs; never authorize cleanup."""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path
from typing import Callable, Sequence

TARGET_PER_KIND = 10
WORKTREES = ("worktree", "list", "--porcelain", "-z")
BRANCHES = ("for-each-ref", "--format=%(refname)", "refs/heads")


class BudgetError(RuntimeError):
    """An incomplete or changing observation is not a passing budget check."""


def count_worktrees(raw: bytes) -> int:
    """Count every registration, including bare, detached, locked and missing."""
    if not raw.endswith(b"\0\0"):
        raise BudgetError("incomplete worktree roster")
    paths: set[bytes] = set()
    for block in raw[:-2].split(b"\0\0"):
        fields = block.split(b"\0")
        path = fields[0].removeprefix(b"worktree ")
        if not fields[0].startswith(b"worktree ") or not path or path in paths:
            raise BudgetError("invalid or duplicate worktree registration")
        identity = fields[1:]
        heads = [f for f in identity if f.startswith(b"HEAD ")]
        if identity == [b"bare"]:
            pass
        elif len(heads) != 1 or not re.fullmatch(
            rb"HEAD (?:[0-9a-f]{40}|[0-9a-f]{64})", heads[0]
        ):
            raise BudgetError("missing or invalid worktree HEAD")
        paths.add(path)
    return len(paths)


def count_local_branches(raw: bytes) -> int:
    """Count refs/heads only; no remote-tracking refs, tags, or stash."""
    if not raw:
        return 0
    if not raw.endswith(b"\n"):
        raise BudgetError("incomplete local branch roster")
    refs = raw[:-1].split(b"\n")
    prefix = b"refs/heads/"
    if len(set(refs)) != len(refs) or any(
        not ref.startswith(prefix) or len(ref) == len(prefix) or b"\0" in ref
        for ref in refs
    ):
        raise BudgetError("invalid or duplicate local branch")
    names = set(refs)
    for ref in refs:
        parent = ref.rpartition(b"/")[0]
        while parent.startswith(prefix):
            if parent in names:
                raise BudgetError("conflicting local branch namespace")
            parent = parent.rpartition(b"/")[0]
    return len(refs)


def observe(read: Callable[[Sequence[str]], bytes]) -> dict[str, int | bool]:
    """Compare two sequential observations; this is not an atomic snapshot."""
    worktrees = read(WORKTREES)
    branches = read(BRANCHES)
    count = count_worktrees(worktrees)
    branch_count = count_local_branches(branches)
    if read(WORKTREES) != worktrees or read(BRANCHES) != branches:
        raise BudgetError("local roster changed during observation")
    return {
        "worktrees": count,
        "local_branches": branch_count,
        "target_per_kind": TARGET_PER_KIND,
        "within_budget": count <= TARGET_PER_KIND and branch_count <= TARGET_PER_KIND,
        "cleanup_authorized": False,
    }


def _read(args: Sequence[str], cwd: Path) -> bytes:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_NO_LAZY_FETCH": "1"},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise BudgetError(f"could not observe local Git {args[0]}") from exc
    # for-each-ref can exit zero while silently omitting a broken ref from
    # stdout and warning on stderr. An incomplete count must not pass.
    if result.stderr:
        raise BudgetError(f"local Git {args[0]} emitted diagnostics")
    return result.stdout


def _registration_names(common_dir: Path) -> frozenset[str]:
    directory = common_dir / "worktrees"
    try:
        try:
            mode = directory.lstat().st_mode
        except FileNotFoundError:
            return frozenset()
        if not stat.S_ISDIR(mode):
            raise BudgetError("invalid worktree registration directory")
        with os.scandir(directory) as entries:
            names = set()
            for entry in entries:
                if entry.is_symlink():
                    raise BudgetError("symlinked worktree registration")
                if entry.is_dir(follow_symlinks=False):
                    names.add(entry.name)
            return frozenset(names)
    except OSError as exc:
        raise BudgetError("could not observe worktree registration directory") from exc


def _common_dir(cwd: Path) -> Path:
    raw = _read(("rev-parse", "--path-format=absolute", "--git-common-dir"), cwd)
    if not raw.endswith(b"\n"):
        raise BudgetError("invalid Git common directory")
    common_dir = Path(os.fsdecode(raw[:-1]))
    try:
        valid = common_dir.is_absolute() and common_dir.is_dir()
    except OSError as exc:
        raise BudgetError("could not observe Git common directory") from exc
    if not valid:
        raise BudgetError("invalid Git common directory")
    return common_dir


def require_native_git_repository() -> None:
    """Refuse selectors that can redirect Git away from the supplied cwd."""
    if any(key in os.environ for key in ("GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE")):
        raise BudgetError("Git repository environment overrides are not supported")


def read_complete_worktree_roster(cwd: Path) -> bytes:
    """Read raw NUL-framed worktrees with an independent registration census."""
    require_native_git_repository()
    # Git can silently omit an administrative directory with a missing or
    # empty gitdir file. The primary worktree plus every linked registration
    # must be accounted for, even when Git reports success without diagnostics.
    common_dir = _common_dir(cwd)
    before = _registration_names(common_dir)
    roster = _read(WORKTREES, cwd)
    if before != _registration_names(common_dir):
        raise BudgetError("worktree registrations changed during observation")
    if count_worktrees(roster) != 1 + len(before):
        raise BudgetError("incomplete worktree registration roster")
    return roster


def _loose_branch_names(common_dir: Path) -> frozenset[bytes]:
    directory = common_dir / "refs" / "heads"
    try:
        try:
            mode = directory.lstat().st_mode
        except FileNotFoundError:
            return frozenset()
        if not stat.S_ISDIR(mode):
            raise BudgetError("invalid loose local branch directory")
        names = set()
        pending = [directory]
        while pending:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    path = Path(entry.path)
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(path)
                    elif not entry.name.endswith(".lock"):
                        names.add(
                            b"refs/heads/"
                            + os.fsencode(path.relative_to(directory).as_posix())
                        )
        return frozenset(names)
    except OSError as exc:
        raise BudgetError("could not observe loose local branch directory") from exc


def _packed_branch_names(common_dir: Path) -> frozenset[bytes]:
    # Git can silently omit records when packed-refs falsely claims sorted order.
    path = common_dir / "packed-refs"
    try:
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            return frozenset()
        if not stat.S_ISREG(mode):
            raise BudgetError("invalid packed local branch file")
        raw = path.read_bytes()
    except OSError as exc:
        raise BudgetError("could not observe packed local branches") from exc
    if raw and not raw.endswith(b"\n"):
        raise BudgetError("incomplete packed local branch file")
    names: set[bytes] = set()
    for row in raw.split(b"\n")[:-1]:
        if row.startswith((b"#", b"^")):
            continue
        oid, separator, ref = row.partition(b" ")
        if (
            not separator
            or not re.fullmatch(rb"[0-9a-f]{40}|[0-9a-f]{64}", oid)
            or not ref
        ):
            raise BudgetError("invalid packed ref record")
        if ref.startswith(b"refs/heads/"):
            if ref in names:
                raise BudgetError("duplicate packed local branch")
            names.add(ref)
    return frozenset(names)


def _read_branches(cwd: Path) -> bytes:
    # for-each-ref silently omits dangling symbolic refs. For the files
    # backend, every loose ref must appear in the roster (packed refs may
    # add entries). Other storage backends lack this independent check.
    storage = _read(
        ("config", "--local", "--default", "files", "--get", "extensions.refStorage"),
        cwd,
    )
    if storage != b"files\n":
        raise BudgetError("unsupported local Git ref storage")
    common_dir = _common_dir(cwd)
    before = _loose_branch_names(common_dir)
    packed_before = _packed_branch_names(common_dir)
    roster = _read(BRANCHES, cwd)
    if before != _loose_branch_names(common_dir):
        raise BudgetError("loose local branches changed during observation")
    if not before.issubset(roster.split(b"\n")):
        raise BudgetError("incomplete loose local branch roster")
    if packed_before != _packed_branch_names(common_dir):
        raise BudgetError("packed local branches changed during observation")
    if not packed_before.issubset(roster.split(b"\n")):
        raise BudgetError("incomplete packed local branch roster")
    return roster


def main(argv: Sequence[str] | None = None, *, cwd: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    start = Path.cwd() if cwd is None else cwd
    try:
        # The counts must describe the repository selected by cwd, not an
        # unrelated Git directory or worktree selected by inherited variables.
        require_native_git_repository()
        report = observe(
            lambda args: (
                read_complete_worktree_roster(start)
                if args == WORKTREES
                else _read_branches(start)
            )
        )
    except BudgetError as exc:
        print(f"local_workspace_budget: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0 if report["within_budget"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
