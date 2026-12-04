"""Exact scope and source-conservation proof against real disposable Git trees."""

from __future__ import annotations

import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from tools.agent_repo.coordination.model import ExecutionMode, TaskPacket, WriteScope
from tools.github_coordination_rollover_source import (
    TreeEntry,
    verify_rollover_source,
)


class Trees:
    def __init__(self, root: Path):
        self.root = root
        self.git("init", "--quiet")
        self.base = {
            "task.txt": b"original",
            "shared.txt": b"base",
            "other.txt": b"old",
        }
        self.old = {**self.base, "task.txt": b"work"}
        self.main = {**self.base, "other.txt": b"upstream", "upstream.txt": b"new"}
        self.merged = {**self.main, "task.txt": b"work"}
        base_tree = self.tree(self.base)
        self.base_commit = self.git(
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit-tree",
            base_tree,
            raw=b"base\n",
        )
        self.packet = TaskPacket(
            task_id="rollover-source",
            task_revision=1,
            parent_issue=1717,
            title="Source",
            objective="Preserve both parents",
            execution_mode=ExecutionMode.WRITE,
            write_scope=WriteScope(
                allow=("task.txt", "shared.txt", "new.txt", "protected/item.txt"),
                deny=("protected/**",),
            ),
            base_sha=self.base_commit,
        )

    def git(self, *args: str, raw: bytes | None = None) -> str:
        return (
            subprocess.check_output(
                ["git", "-C", str(self.root), *args],
                input=raw,
                stderr=subprocess.PIPE,
            )
            .decode()
            .strip()
        )

    def blob(self, data: bytes) -> str:
        return self.git("hash-object", "-w", "--stdin", raw=data)

    def tree(
        self, files: dict[str, bytes], *, modes: dict[str, str] | None = None
    ) -> str:
        self.git("read-tree", "--empty")
        for name, data in files.items():
            mode = (modes or {}).get(name, "100644")
            self.git(
                "update-index",
                "--add",
                "--cacheinfo",
                f"{mode},{self.blob(data)},{name}",
            )
        return self.git("write-tree")

    def verify(self, *, packet=None, digest=None, resolutions=None, modes=None):
        packet = self.packet if packet is None else packet
        return verify_rollover_source(
            self.root,
            packet,
            expected_task_digest=packet.contract_digest() if digest is None else digest,
            old_tree=self.tree(self.old),
            main_tree=self.tree(self.main),
            candidate_tree=self.tree(self.merged, modes=modes),
            resolutions={} if resolutions is None else resolutions,
        )


def test_native_trees_preserve_both_nonoverlapping_changes(tmp_path):
    t = Trees(tmp_path)
    proof = t.verify()
    assert proof.task_changed_paths == ("task.txt",)
    assert proof.candidate_changed_paths == ("task.txt",)
    assert proof.overlap_paths == ()
    assert proof.tracked_path_count == 4
    assert proof.remote_identity_verified is False
    assert proof.lease_reassignment_authorized is False
    assert proof.cleanup_authorized is False


@pytest.mark.parametrize(
    "problem",
    [
        "old_outside_scope",
        "candidate_outside_scope",
        "drop_old",
        "drop_main",
        "drop_new_main",
        "deny_prefix",
        "unsupported_allow_pattern",
        "wrong_digest",
        "unapproved_mode_change",
        "symlink_change",
    ],
)
def test_native_trees_reject_scope_or_conservation_failure(tmp_path, problem):
    t = Trees(tmp_path)
    packet, digest, modes = t.packet, None, None
    if problem == "old_outside_scope":
        t.old["other.txt"] = b"old task illegally changed"
    elif problem == "candidate_outside_scope":
        t.merged["other.txt"] = b"candidate overwrites upstream"
    elif problem == "drop_old":
        t.merged["task.txt"] = t.base["task.txt"]
    elif problem == "drop_main":
        t.merged["other.txt"] = t.base["other.txt"]
    elif problem == "drop_new_main":
        del t.merged["upstream.txt"]
    elif problem == "deny_prefix":
        t.old["protected/item.txt"] = t.merged["protected/item.txt"] = b"not permitted"
    elif problem == "unsupported_allow_pattern":
        packet = replace(packet, write_scope=WriteScope(allow=("*.txt",)))
    elif problem == "wrong_digest":
        digest = "0" * 64
    elif problem == "unapproved_mode_change":
        modes = {"task.txt": "100755"}
    elif problem == "symlink_change":
        modes = {"task.txt": "120000"}
    with pytest.raises(ValueError):
        t.verify(packet=packet, digest=digest, modes=modes)


def test_native_overlap_needs_exact_resolution_pin(tmp_path):
    t = Trees(tmp_path)
    t.old["shared.txt"] = b"task"
    t.main["shared.txt"] = b"main"
    t.merged["shared.txt"] = b"reviewed combination"
    with pytest.raises(ValueError):
        t.verify()
    incorrect = TreeEntry("100644", "blob", t.blob(b"wrong"))
    with pytest.raises(ValueError):
        t.verify(resolutions={"shared.txt": incorrect})
    correct = TreeEntry("100644", "blob", t.blob(t.merged["shared.txt"]))
    p = t.verify(resolutions={"shared.txt": correct})
    assert p.overlap_paths == ("shared.txt",)
    assert p.candidate_changed_paths == ("shared.txt", "task.txt")
    with pytest.raises(ValueError):
        t.verify(resolutions={"shared.txt": correct, "task.txt": None})


def test_native_overlap_can_explicitly_resolve_to_deletion(tmp_path):
    t = Trees(tmp_path)
    t.old["shared.txt"] = b"task"
    t.main["shared.txt"] = b"main"
    del t.merged["shared.txt"]
    proof = t.verify(resolutions={"shared.txt": None})
    assert proof.overlap_paths == ("shared.txt",)


def test_native_identical_parent_changes_need_no_conflict_pin(tmp_path):
    t = Trees(tmp_path)
    t.old["shared.txt"] = t.main["shared.txt"] = t.merged["shared.txt"] = b"same"
    assert t.verify().overlap_paths == ()


def test_native_addition_and_deletion_are_preserved(tmp_path):
    t = Trees(tmp_path)
    del t.old["task.txt"]
    del t.merged["task.txt"]
    t.old["new.txt"] = t.merged["new.txt"] = b"added"
    p = t.verify()
    assert p.task_changed_paths == ("new.txt", "task.txt")


def test_non_tree_object_and_foreign_pins_fail_closed(tmp_path):
    t = Trees(tmp_path)
    tree = t.tree(t.main)
    with pytest.raises(ValueError):
        verify_rollover_source(
            t.root,
            t.packet,
            expected_task_digest=t.packet.contract_digest(),
            old_tree=t.base_commit,
            main_tree=tree,
            candidate_tree=tree,
            resolutions={},
        )

    class Foreign(dict):
        pass

    with pytest.raises(ValueError):
        t.verify(resolutions=Foreign())


def test_native_empty_subtree_is_not_silently_ignored(tmp_path):
    t = Trees(tmp_path)
    ordinary = t.tree(t.merged)
    empty = t.git("mktree", raw=b"")
    raw = subprocess.check_output(["git", "-C", str(t.root), "ls-tree", ordinary])
    candidate = t.git(
        "mktree", raw=raw + f"040000 tree {empty}\tuntracked-directory\n".encode()
    )
    with pytest.raises(ValueError, match="empty or incomplete"):
        verify_rollover_source(
            t.root,
            t.packet,
            expected_task_digest=t.packet.contract_digest(),
            old_tree=t.tree(t.old),
            main_tree=t.tree(t.main),
            candidate_tree=candidate,
            resolutions={},
        )


def test_native_denied_directory_changes_do_not_match_similar_prefix(tmp_path):
    t = Trees(tmp_path)
    t.packet = replace(
        t.packet,
        write_scope=WriteScope(
            allow=("task.txt", "protected-other/item.txt"), deny=("protected/**",)
        ),
    )
    t.old["protected-other/item.txt"] = t.merged["protected-other/item.txt"] = (
        b"allowed"
    )
    proof = t.verify()
    assert proof.task_changed_paths == ("protected-other/item.txt", "task.txt")


def test_native_replacement_ref_does_not_change_pinned_base(tmp_path):
    t = Trees(tmp_path)
    actual_base = t.git("rev-parse", t.base_commit + "^{tree}")
    replacement_tree = t.tree({**t.base, "task.txt": b"replacement"})
    replacement = t.git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit-tree",
        replacement_tree,
        raw=b"replacement\n",
    )
    t.git("replace", t.base_commit, replacement)
    assert t.git("rev-parse", t.base_commit + "^{tree}") == replacement_tree
    assert t.verify().base_tree == actual_base


def test_native_inherited_git_dir_does_not_redirect_source(tmp_path, monkeypatch):
    root = tmp_path / "actual"
    root.mkdir()
    t = Trees(root)
    old, main, candidate = t.tree(t.old), t.tree(t.main), t.tree(t.merged)
    other = tmp_path / "unrelated"
    other.mkdir()
    Trees(other)
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    proof = verify_rollover_source(
        root,
        t.packet,
        expected_task_digest=t.packet.contract_digest(),
        old_tree=old,
        main_tree=main,
        candidate_tree=candidate,
        resolutions={},
    )
    assert proof.candidate_tree == candidate
