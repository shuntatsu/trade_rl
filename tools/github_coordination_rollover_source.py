"""Read-only, exact local Git tree proof for a proposed expired-lease rollover.

This deliberately supports only literal file allowlists and exact/directory
deny entries. It neither authenticates remote refs nor issues a lease.
Conflict resolutions are caller pins, not independent approvals.
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from tools.agent_repo.coordination.model import ExecutionMode, TaskPacket, WriteScope

_OID = re.compile(r"[0-9a-f]{40}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_MODES = {"100644": "blob", "100755": "blob", "120000": "blob", "160000": "commit"}
_REGULAR = frozenset(("100644", "100755"))
_MAX_TREE_BYTES = 32 * 1024 * 1024
_MAX_TREE_PATHS = 100_000


def _oid(value: str) -> str:
    if type(value) is not str or not _OID.fullmatch(value) or value == "0" * 40:
        raise ValueError("source proof requires an exact nonzero Git SHA")
    return value


def _path(value: str) -> str:
    if (
        type(value) is not str
        or "\\" in value
        or any(ord(c) < 32 or ord(c) == 127 for c in value)
        or any(part in ("", ".", "..", ".git") for part in value.split("/"))
    ):
        raise ValueError("source proof requires unambiguous relative Git paths")
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError("source proof path must be strict UTF-8") from exc
    return value


def _literal(value: str) -> str:
    value = _path(value)
    if any(c in value for c in "*?[]"):
        raise ValueError("rollover source scope requires literal file paths")
    return value


@dataclass(frozen=True)
class TreeEntry:
    mode: str
    kind: str
    oid: str

    def __post_init__(self) -> None:
        if (
            type(self.mode) is not str
            or type(self.kind) is not str
            or _MODES.get(self.mode) != self.kind
        ):
            raise ValueError("unsupported Git tree entry mode/type")
        _oid(self.oid)


@dataclass(frozen=True)
class RolloverSourceProof:
    task_contract_digest: str
    base_tree: str
    old_tree: str
    main_tree: str
    candidate_tree: str
    task_changed_paths: tuple[str, ...]
    candidate_changed_paths: tuple[str, ...]
    overlap_paths: tuple[str, ...]
    tracked_path_count: int
    remote_identity_verified: bool = field(default=False, init=False)
    independent_review_verified: bool = field(default=False, init=False)
    lease_reassignment_authorized: bool = field(default=False, init=False)
    cleanup_authorized: bool = field(default=False, init=False)


def _git(repo: Path, *args: str) -> bytes:
    # Immutable objects only. Do not use inherited repository/index overrides,
    # replace refs or any mutating Git operation.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0")
    try:
        return subprocess.run(
            ["git", "--no-replace-objects", "-C", str(repo), *args],
            env=env,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("local Git source proof could not read pinned object") from exc


def _read_tree(repo: Path, tree: str) -> dict[str, TreeEntry]:
    tree = _oid(tree)
    if _git(repo, "cat-file", "-t", tree).strip() != b"tree":
        raise ValueError("source pin is not a Git tree")
    raw = _git(repo, "ls-tree", "-r", "-t", "-z", "--full-tree", tree)
    if len(raw) > _MAX_TREE_BYTES or raw.count(b"\0") > _MAX_TREE_PATHS:
        raise ValueError("source tree exceeds proof bound")
    if raw and not raw.endswith(b"\0"):
        raise ValueError("incomplete Git tree listing")
    result: dict[str, TreeEntry] = {}
    directories: set[str] = set()
    try:
        for row in raw.split(b"\0")[:-1]:
            header, name = row.split(b"\t", 1)
            mode, kind, oid = header.decode("ascii").split(" ")
            path = _path(name.decode("utf-8", errors="strict"))
            if path in result or path in directories:
                raise ValueError("duplicate source tree path")
            if mode == "040000" and kind == "tree":
                _oid(oid)
                directories.add(path)
            else:
                result[path] = TreeEntry(mode, kind, oid)
    except UnicodeError as exc:
        raise ValueError("source tree listing is not strict UTF-8") from exc
    required_directories: set[str] = set()
    for path in result:
        parent = path.rpartition("/")[0]
        while parent:
            required_directories.add(parent)
            parent = parent.rpartition("/")[0]
    if directories != required_directories:
        raise ValueError("empty or incomplete source subtree is unsupported")
    return result


def _scope(scope: WriteScope) -> tuple[frozenset[str], frozenset[str], tuple[str, ...]]:
    if type(scope) is not WriteScope or not scope.allow:
        raise ValueError("rollover requires a native nonempty write scope")
    allow = frozenset(_literal(value) for value in scope.allow)
    deny: set[str] = set()
    prefixes: set[str] = set()
    for value in scope.deny:
        if type(value) is not str:
            raise ValueError("deny scope requires native strings")
        if value.endswith("/**"):
            prefixes.add(_literal(value[:-3]) + "/")
        else:
            deny.add(_literal(value))
    return allow, frozenset(deny), tuple(sorted(prefixes))


def verify_rollover_source(
    repo: Path,
    packet: TaskPacket,
    *,
    expected_task_digest: str,
    old_tree: str,
    main_tree: str,
    candidate_tree: str,
    resolutions: dict[str, TreeEntry | None],
) -> RolloverSourceProof:
    """Verify exact three-way conservation and the existing Task's write scope.

    Every nonconflicting path must equal the unambiguous parent result. Every
    true three-way overlap requires exactly one caller-supplied mode/type/OID
    pin (or explicit deletion). The original Task and resulting delta from
    main must both stay inside its literal allowlist and outside deny paths.
    Changed symlinks/gitlinks and unsupported scope patterns fail closed.

    This is a local-object observation only. Caller must separately establish
    commit ancestry, current authenticated refs, independent conflict review,
    historical reconciliation, and the production Coordinator transaction.
    """
    if type(repo) is not type(Path()):
        raise ValueError("source proof requires a native Path")
    if (
        type(packet) is not TaskPacket
        or packet.execution_mode is not ExecutionMode.WRITE
        or type(expected_task_digest) is not str
        or not _DIGEST.fullmatch(expected_task_digest)
        or packet.contract_digest() != expected_task_digest
    ):
        raise ValueError("source proof Task contract differs")
    if type(resolutions) is not dict:
        raise ValueError("resolution pins must be a native dict")
    pins = dict(resolutions)
    for path, entry in pins.items():
        _literal(path)
        if entry is not None and type(entry) is not TreeEntry:
            raise ValueError("resolution requires an exact tree entry or deletion")
    allow, deny, prefixes = _scope(packet.write_scope)

    base_commit = _oid(packet.base_sha)
    if _git(repo, "cat-file", "-t", base_commit).strip() != b"commit":
        raise ValueError("Task base pin must be a commit")
    base_tree = _oid(
        _git(repo, "rev-parse", base_commit + "^{tree}").decode("ascii").strip()
    )
    base = _read_tree(repo, base_tree)
    old = _read_tree(repo, old_tree)
    main = _read_tree(repo, main_tree)
    candidate = _read_tree(repo, candidate_tree)

    task_paths: list[str] = []
    candidate_paths: list[str] = []
    overlaps: list[str] = []
    for path in sorted(base.keys() | old.keys() | main.keys() | candidate.keys()):
        b, o, m, c = (tree.get(path) for tree in (base, old, main, candidate))
        task_changed, candidate_changed = o != b, c != m
        if task_changed:
            task_paths.append(path)
        if candidate_changed:
            candidate_paths.append(path)
        if task_changed or candidate_changed:
            if (
                path not in allow
                or path in deny
                or any(path.startswith(p) for p in prefixes)
            ):
                raise ValueError(f"rollover delta outside permitted Task scope: {path}")
            if any(
                entry is not None and entry.mode not in _REGULAR
                for entry in (b, o, m, c)
            ):
                raise ValueError(f"nonregular changed path unsupported: {path}")
        if o == b:
            expected = m
        elif m == b or o == m:
            expected = o
        else:
            overlaps.append(path)
            if path not in pins:
                raise ValueError(f"missing explicit overlap resolution: {path}")
            expected = pins[path]
        if c != expected:
            raise ValueError(f"candidate does not preserve exact parent result: {path}")
    if set(pins) != set(overlaps):
        raise ValueError("resolution pins differ from exact overlap roster")
    return RolloverSourceProof(
        expected_task_digest,
        base_tree,
        old_tree,
        main_tree,
        candidate_tree,
        tuple(task_paths),
        tuple(candidate_paths),
        tuple(overlaps),
        len(candidate),
    )


__all__ = ["TreeEntry", "RolloverSourceProof", "verify_rollover_source"]
