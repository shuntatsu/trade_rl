from __future__ import annotations

import hashlib
import json
import subprocess
from unittest.mock import Mock

import pytest

from tools import branch_compaction_20261202 as c
from tools.branch_hygiene import BranchInfo, OpenPullRequestRefs

MAIN = "1" * 40
A = "2" * 40
B = "3" * 40
REG = "4" * 40
ENTRIES = {"fix/m1-old": A, "research/old": B}

# Literal test archive includes two live candidates and 42 absent entries.
TEST_MANIFEST = json.dumps(
    {
        "schema": "trade_rl_remote_branch_compaction_snapshot_v1",
        "repository": "shuntatsu/trade_rl",
        "repository_id": 1103009698,
        "main": MAIN,
        "entries": [{"name": n, "sha": v} for n, v in ENTRIES.items()]
        + [{"name": f"old/absent-{i}", "sha": A} for i in range(42)],
    },
    sort_keys=True,
).encode()


@pytest.fixture(autouse=True)
def pinned_manifest(monkeypatch):
    monkeypatch.setattr(c, "MANIFEST_SHA256", hashlib.sha256(TEST_MANIFEST).hexdigest())
    monkeypatch.setattr(c, "SNAPSHOT_MAIN", MAIN)


def fixture():
    return {
        "main": BranchInfo("main", MAIN, False),
        c.ARCHIVE_REF: BranchInfo(c.ARCHIVE_REF, c.ARCHIVE_OID, False),
        "coordination/task-registry": BranchInfo(
            "coordination/task-registry", REG, False
        ),
        **{n: BranchInfo(n, s, False) for n, s in ENTRIES.items()},
    }


def test_exact_scope():
    before = fixture()
    chosen = c.select_candidates(before, ENTRIES, (), frozenset())
    assert {x.name: x.sha for x in chosen} == ENTRIES


@pytest.mark.parametrize(
    "mode", ["changed", "protected", "open", "active", "archive", "registry", "extra"]
)
def test_refusal(mode):
    before = fixture()
    opened = ()
    active = frozenset()
    if mode == "changed":
        before["fix/m1-old"] = BranchInfo("fix/m1-old", B, False)
    elif mode == "protected":
        before["fix/m1-old"] = BranchInfo("fix/m1-old", A, True)
    elif mode == "open":
        opened = (OpenPullRequestRefs("fix/m1-old", A, "main", MAIN),)
    elif mode == "active":
        active = frozenset({"research/old"})
    elif mode == "archive":
        before[c.ARCHIVE_REF] = BranchInfo(c.ARCHIVE_REF, B, False)
    elif mode == "registry":
        del before["coordination/task-registry"]
    elif mode == "extra":
        before["unlisted"] = BranchInfo("unlisted", A, False)
        chosen = c.select_candidates(before, ENTRIES, (), frozenset())
        assert "unlisted" not in {x.name for x in chosen}
        return
    with pytest.raises(ValueError):
        c.select_candidates(before, ENTRIES, opened, active)


@pytest.mark.parametrize(
    "name", ["main", "coordination/x", "task/x", "lease/x", "agent/x", c.ARCHIVE_REF]
)
def test_never_delete_live_names(name):
    before = fixture()
    with pytest.raises(ValueError):
        c.select_candidates(before, {name: A}, (), frozenset())


def test_absent_not_recreated_or_deleted():
    before = fixture()
    del before["fix/m1-old"]
    assert c.select_candidates(before, ENTRIES, (), frozenset()) == (
        before["research/old"],
    )


def test_preflight_and_atomic_dispatch(monkeypatch):
    before = fixture()
    api = Mock()
    api.branches.return_value = tuple(before.values())
    api.open_pull_request_refs.return_value = ()
    api.active_workflow_branch_names.return_value = frozenset()
    assert c.retire(api, TEST_MANIFEST, apply=False, expected_main_sha=MAIN) == tuple(
        before[n] for n in ENTRIES
    )
    api.delete_branches_with_leases.assert_not_called()
    after = tuple(v for k, v in before.items() if k not in ENTRIES)
    api.branches.side_effect = [
        tuple(before.values()),
        tuple(before.values()),
        tuple(before.values()),
        after,
    ]
    c.retire(api, TEST_MANIFEST, apply=True, expected_main_sha=MAIN)
    api.delete_branches_with_leases.assert_called_once_with(
        tuple(before[n] for n in ENTRIES)
    )


def test_drift_no_dispatch():
    api = Mock()
    before = fixture()
    after = dict(before)
    after["main"] = BranchInfo("main", B, False)
    api.branches.side_effect = [tuple(before.values()), tuple(after.values())]
    api.open_pull_request_refs.return_value = ()
    api.active_workflow_branch_names.return_value = frozenset()
    with pytest.raises(RuntimeError):
        c.retire(api, TEST_MANIFEST, apply=True, expected_main_sha=MAIN)
    api.delete_branches_with_leases.assert_not_called()


def test_uncertain_mutation_not_retried():
    api = Mock()
    api.branches.return_value = tuple(fixture().values())
    api.open_pull_request_refs.return_value = ()
    api.active_workflow_branch_names.return_value = frozenset()
    api.delete_branches_with_leases.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        c.retire(api, TEST_MANIFEST, apply=True, expected_main_sha=MAIN)
    api.delete_branches_with_leases.assert_called_once()


def test_main_changed_before_first_read():
    api = Mock()
    before = fixture()
    before["main"] = BranchInfo("main", B, False)
    api.branches.return_value = tuple(before.values())
    with pytest.raises(ValueError):
        c.retire(api, TEST_MANIFEST, apply=True, expected_main_sha=MAIN)
    api.delete_branches_with_leases.assert_not_called()


@pytest.mark.parametrize("change", ["ref", "pr", "workflow"])
def test_drift_during_durable_intent(change):
    api = Mock()
    before = fixture()
    api.branches.return_value = tuple(before.values())
    api.open_pull_request_refs.return_value = ()
    api.active_workflow_branch_names.return_value = frozenset()

    def intent(selected):
        if change == "ref":
            before[c.ARCHIVE_REF] = BranchInfo(c.ARCHIVE_REF, B, False)
            api.branches.return_value = tuple(before.values())
        elif change == "pr":
            api.open_pull_request_refs.return_value = (
                OpenPullRequestRefs("fix/m1-old", A, "main", MAIN),
            )
        else:
            api.active_workflow_branch_names.return_value = frozenset({"research/old"})

    with pytest.raises(RuntimeError):
        c.retire(
            api,
            TEST_MANIFEST,
            apply=True,
            expected_main_sha=MAIN,
            before_dispatch=intent,
        )
    api.delete_branches_with_leases.assert_not_called()


def test_post_dispatch_mismatch_never_retries():
    api = Mock()
    api.branches.return_value = tuple(fixture().values())
    api.open_pull_request_refs.return_value = ()
    api.active_workflow_branch_names.return_value = frozenset()
    with pytest.raises(RuntimeError):
        c.retire(api, TEST_MANIFEST, apply=True, expected_main_sha=MAIN)
    api.delete_branches_with_leases.assert_called_once()


def test_tampered_manifest_refused_before_http():
    api = Mock()
    with pytest.raises(ValueError):
        c.retire(api, TEST_MANIFEST + b" ", apply=True, expected_main_sha=MAIN)
    api.branches.assert_not_called()


def test_real_atomic_git_lease_preserves_all_on_conflict(tmp_path, monkeypatch):
    # Exercise actual local git transport, never GitHub or a real token.
    from tools import branch_hygiene as h

    remote = tmp_path / "remote.git"
    local = tmp_path / "local"
    subprocess.run(
        ["git", "init", "--bare", str(remote)], check=True, capture_output=True
    )
    subprocess.run(["git", "init", str(local)], check=True, capture_output=True)

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(local), *args], text=True
        ).strip()

    git("config", "user.name", "test")
    git("config", "user.email", "test@example.invalid")
    git("commit", "--allow-empty", "-m", "first")
    old = git("rev-parse", "HEAD")
    git("commit", "--allow-empty", "-m", "second")
    newer = git("rev-parse", "HEAD")
    git("remote", "add", "origin", str(remote))
    git(
        "push",
        "origin",
        f"{old}:refs/heads/main",
        f"{old}:refs/heads/old-a",
        f"{newer}:refs/heads/old-b",
    )
    monkeypatch.chdir(local)
    monkeypatch.setattr(h, "require_retirement_origin", lambda **kw: None)
    monkeypatch.setattr(
        h, "_retirement_push_env", lambda token: dict(__import__("os").environ)
    )
    api = h.GitHubApi(
        repository="shuntatsu/trade_rl",
        token="synthetic",
        api_url="https://api.github.com",
    )
    with pytest.raises(RuntimeError):
        api.delete_branches_with_leases(
            (BranchInfo("old-a", old, False), BranchInfo("old-b", old, False))
        )

    def refs():
        return dict(
            x.split("\t")[::-1]
            for x in git("ls-remote", "--heads", "origin").splitlines()
        )

    assert refs() == {
        "refs/heads/main": old,
        "refs/heads/old-a": old,
        "refs/heads/old-b": newer,
    }
    api.delete_branches_with_leases(
        (BranchInfo("old-a", old, False), BranchInfo("old-b", newer, False))
    )
    assert refs() == {"refs/heads/main": old}


_INTEGRATED_JOBS = (
    "Fast Push",
    "Lean Core",
    "PPO Runtime",
    "Market Store PostgreSQL",
    "Main Integrated Software Verification",
    *(f"Lean Core tests ({i}/8)" for i in range(8)),
)


@pytest.mark.parametrize("bad_job", [None, *_INTEGRATED_JOBS])
def test_current_integrated_gate_after_ui_retirement(monkeypatch, bad_job):
    """Only the obsolete UI job is gone; all remaining exact-head jobs are hard."""
    api = Mock()
    api.branches.return_value = tuple(fixture().values())
    monkeypatch.setattr(c, "_git_history", lambda *args: c.ARCHIVE_TREE)
    monkeypatch.setattr(c.subprocess, "check_output", lambda *args: TEST_MANIFEST)
    jobs = [
        {"name": name, "status": "completed", "conclusion": "success"}
        for name in _INTEGRATED_JOBS
        if name != bad_job
    ]
    api._request_json.side_effect = [
        {
            "id": 1103009698,
            "node_id": "R_kgDOQb6Xog",
            "default_branch": "main",
            "full_name": c.REPO,
        },
        {
            "sha": c.ARCHIVE_OID,
            "tree": {"sha": c.ARCHIVE_TREE},
            "parents": [
                {"sha": v} for v in (MAIN, *c._manifest(TEST_MANIFEST).values())
            ],
        },
        {
            "total_count": 1,
            "workflow_runs": [
                {
                    "id": 1,
                    "path": ".github/workflows/ci.yml",
                    "head_sha": MAIN,
                    "head_branch": "main",
                    "event": "push",
                    "status": "completed",
                    "conclusion": "success",
                }
            ],
        },
        {"total_count": len(jobs), "jobs": jobs},
    ]
    entries = c._manifest(TEST_MANIFEST)
    if bad_job is None:
        c._live_gate(api, MAIN, entries)
    else:
        with pytest.raises(ValueError, match="integrated required jobs incomplete"):
            c._live_gate(api, MAIN, entries)
    api.delete_branches_with_leases.assert_not_called()
