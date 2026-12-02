"""Owner-only exact snapshot retirement for the 2026-12-02 branch compaction.

No normal or scheduled retirement policy is changed. The immutable archive and
independent backup preserve all selected history, including non-main history.
The caller must quiesce other writers; PR/run reference creation is not fenced
atomically by a Git ref SHA lease.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from tools.branch_hygiene import (
    BranchInfo,
    GitHubApi,
    OpenPullRequestRefs,
    _git_history,
    _is_nonzero_oid,
    _unique_branch_readback,
    _verify_approved_20261127_backup,
    open_pull_request_branch_names,
    require_retirement_origin,
)
from tools.github_coordination_cooperative_bootstrap import _BootstrapApi
from tools.github_workflow_ref_guard import _valid_branch_name

REPO = "shuntatsu/trade_rl"
ARCHIVE_REF = "archive/branch-compaction-20261202"
ARCHIVE_OID = "54955fc712fa3649a0943e2e88c4e04a40722192"
ARCHIVE_TREE = "d124e62fe25b13254175449cfc6e5431b53d5c68"
MANIFEST_SHA256 = "624ac26085a2c33d741329205badd83934d18a17816f25791d00b0decb23bbd1"
BUNDLE_SHA256 = "14193705f153afdaa9d503e296eef5a5bb469053654052890a98d7dfd998a5af"
SNAPSHOT_MAIN = "05ed56fea7467b5dccfced452d1b85fe6f68a637"
REGISTRY = "coordination/task-registry"


def _allowed_name(name: str) -> bool:
    return (
        type(name) is str
        and _valid_branch_name(name)
        and name not in ("main", ARCHIVE_REF)
        and not name.startswith(("coordination/", "task/", "lease/", "agent/"))
    )


def select_candidates(
    before: Mapping[str, BranchInfo],
    entries: Mapping[str, str],
    opened: Sequence[OpenPullRequestRefs],
    running: frozenset[str],
) -> tuple[BranchInfo, ...]:
    """Select only unchanged exact archive entries; never add a live ref."""
    if "main" not in before or REGISTRY not in before:
        raise ValueError("main and live registry must remain")
    anchor = before.get(ARCHIVE_REF)
    if anchor is None or anchor.sha != ARCHIVE_OID:
        raise ValueError("immutable archive ref missing or changed")
    blocked = open_pull_request_branch_names(opened) | running
    selected = []
    for name, sha in entries.items():
        if not _allowed_name(name) or not _is_nonzero_oid(sha):
            raise ValueError("invalid or live ref in exact compaction scope")
        branch = before.get(name)
        if branch is None:
            continue
        if branch.sha != sha or branch.protected or name in blocked:
            raise ValueError(
                f"exact compaction ref changed, protected or active: {name}"
            )
        selected.append(branch)
    return tuple(selected)


def retire(
    api: GitHubApi,
    archive_manifest: bytes,
    *,
    apply: bool,
    expected_main_sha: str,
    before_dispatch: Callable[[tuple[BranchInfo, ...]], None] | None = None,
) -> tuple[BranchInfo, ...]:
    """One atomic batch. No expansion, retry, rollback or force update."""
    if type(apply) is not bool:
        raise ValueError("apply must be a boolean")
    entries = _manifest(archive_manifest)
    before = _unique_branch_readback(api.branches())
    if (
        not _is_nonzero_oid(expected_main_sha)
        or before.get("main") is None
        or before["main"].sha != expected_main_sha
    ):
        raise ValueError("current main differs before selection")
    if any(
        not _valid_branch_name(n)
        or not _is_nonzero_oid(b.sha)
        or type(b.protected) is not bool
        for n, b in before.items()
    ):
        raise ValueError("invalid remote roster")
    opened = frozenset(api.open_pull_request_refs())
    running = api.active_workflow_branch_names()
    selected = select_candidates(before, entries, tuple(opened), running)
    if (
        _unique_branch_readback(api.branches()) != before
        or frozenset(api.open_pull_request_refs()) != opened
        or api.active_workflow_branch_names() != running
    ):
        raise RuntimeError("ref/PR/workflow observation changed before compaction")
    if not apply or not selected:
        return selected
    if before_dispatch is not None:
        before_dispatch(selected)
    if (
        _unique_branch_readback(api.branches()) != before
        or frozenset(api.open_pull_request_refs()) != opened
        or api.active_workflow_branch_names() != running
    ):
        raise RuntimeError("ref/PR/workflow changed during durable intent")
    api.delete_branches_with_leases(selected)
    expected = {n: b for n, b in before.items() if b not in selected}
    if (
        _unique_branch_readback(api.branches()) != expected
        or frozenset(api.open_pull_request_refs()) != opened
        or api.active_workflow_branch_names() != running
    ):
        raise RuntimeError(
            "post-compaction observation differs; reconcile without retry"
        )
    return selected


def _manifest(raw: bytes) -> dict[str, str]:
    if type(raw) is not bytes or hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("exact archive manifest digest differs")
    data = json.loads(raw)
    if (
        data["schema"] != "trade_rl_remote_branch_compaction_snapshot_v1"
        or data["repository"] != REPO
        or data["repository_id"] != 1103009698
        or data["main"] != SNAPSHOT_MAIN
        or len(data["entries"]) != 44
    ):
        raise ValueError("archive scope identity differs")
    entries = {x["name"]: x["sha"] for x in data["entries"]}
    if len(entries) != 44 or any(
        not _allowed_name(n) or not _is_nonzero_oid(s) for n, s in entries.items()
    ):
        raise ValueError("invalid exact archive roster")
    return entries


def _local_archive(backup: Path) -> dict[str, str]:
    raw = (backup / "manifest.json").read_bytes()
    entries = _manifest(raw)
    bundle = backup / "branch-histories.bundle"
    with bundle.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != BUNDLE_SHA256:
            raise ValueError("backup bundle digest differs")
    _verify_approved_20261127_backup(
        backup / "restore-verification.git",
        (*entries.items(), ("main", SNAPSHOT_MAIN)),
    )
    return entries


def _verify_checkout() -> str:
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1]:
        raise ValueError("execute from the source repository root")
    if any(k.startswith("GIT_") for k in os.environ):
        raise ValueError("reject Git repository/config environment overrides")
    if _git_history("rev-parse", "--is-shallow-repository").strip() != "false":
        raise ValueError("full clone required")
    if _git_history("status", "--porcelain").strip():
        raise ValueError("clean dedicated checkout required")
    grafts = Path(_git_history("rev-parse", "--git-path", "info/grafts").strip())
    if grafts.exists() or grafts.is_symlink():
        raise ValueError("grafted history not allowed")
    require_retirement_origin()
    return _git_history("rev-parse", "HEAD").strip()


def _live_gate(api: GitHubApi, head: str, entries: Mapping[str, str]) -> None:
    meta = api._request_json("GET", "")
    if (
        meta.get("id") != 1103009698
        or meta.get("node_id") != "R_kgDOQb6Xog"
        or meta.get("default_branch") != "main"
        or meta.get("full_name") != REPO
    ):
        raise ValueError("repository identity differs")
    refs = _unique_branch_readback(api.branches())
    if refs.get("main") is None or refs["main"].sha != head:
        raise ValueError("checkout must be current main")
    if refs.get(ARCHIVE_REF) is None or refs[ARCHIVE_REF].sha != ARCHIVE_OID:
        raise ValueError("remote archive anchor differs")
    commit = api._request_json("GET", f"git/commits/{ARCHIVE_OID}")
    if (
        commit.get("sha") != ARCHIVE_OID
        or commit["tree"]["sha"] != ARCHIVE_TREE
        or [p["sha"] for p in commit["parents"]] != [SNAPSHOT_MAIN, *entries.values()]
    ):
        raise ValueError("immutable archive parents/tree differ")
    if _git_history("rev-parse", f"{ARCHIVE_OID}^{{tree}}").strip() != ARCHIVE_TREE:
        raise ValueError("local archive tree differs")
    raw = subprocess.check_output(
        ["git", "--no-replace-objects", "show", f"{ARCHIVE_OID}:manifest.json"]
    )
    if _manifest(raw) != entries:
        raise ValueError("local archive manifest differs")
    # Require current integrated CI, not any historical success.
    result = api._request_json(
        "GET",
        "actions/runs",
        query={"head_sha": head, "event": "push", "per_page": "100"},
    )
    runs = result["workflow_runs"]
    if result["total_count"] != len(runs) or len(runs) > 100:
        raise ValueError("incomplete integrated CI observation")
    eligible = [
        r
        for r in runs
        if r["path"] == ".github/workflows/ci.yml"
        and r["head_sha"] == head
        and r["head_branch"] == "main"
        and r["event"] == "push"
    ]
    if not eligible:
        raise ValueError("no current integrated CI")
    latest = max(eligible, key=lambda r: r["id"])
    if latest["status"] != "completed" or latest["conclusion"] != "success":
        raise ValueError("current integrated CI not successful")
    payload = api._request_json(
        "GET", f"actions/runs/{latest['id']}/jobs", query={"per_page": "100"}
    )
    jobs = payload["jobs"]
    if payload["total_count"] != len(jobs) or len(jobs) > 100:
        raise ValueError("incomplete integrated job observation")
    required = {
        "Fast Push",
        "Lean Core",
        "PPO Runtime",
        "Human Guide",
        "Market Store PostgreSQL",
        "Main Integrated Software Verification",
    }
    required.update(f"Lean Core tests ({i}/8)" for i in range(8))
    if len({j["name"] for j in jobs}) != len(jobs) or not required.issubset(
        j["name"]
        for j in jobs
        if j["status"] == "completed" and j["conclusion"] == "success"
    ):
        raise ValueError("integrated required jobs incomplete")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-dir", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--confirm-manifest")
    parser.add_argument("--quiesced", action="store_true")
    args = parser.parse_args(argv)
    try:
        head = _verify_checkout()
        entries = _local_archive(args.backup_dir)
        if args.apply and (
            args.confirm_manifest != MANIFEST_SHA256 or not args.quiesced
        ):
            raise ValueError(
                "explicit exact manifest confirmation and writer quiescence required"
            )
        if not args.apply and (args.confirm_manifest is not None or args.quiesced):
            raise ValueError("confirmation is for explicit apply only")
        if not sys.stdin.isatty() or not sys.stderr.isatty():
            raise ValueError("trusted operator terminal required")
        journal = args.backup_dir / "compaction-dispatch.json"
        if os.path.lexists(journal):
            raise ValueError("existing dispatch evidence: reconcile, never rerun")
        result = subprocess.run(
            ["gh", "auth", "token", "--hostname", "github.com"],
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
        )
        if result.returncode != 0 or not result.stdout.strip():
            raise ValueError("normal owner terminal authentication required")
        token = result.stdout.strip()
        _BootstrapApi(token).identity()
        api = GitHubApi(repository=REPO, token=token, api_url="https://api.github.com")
        _live_gate(api, head, entries)

        def durable_intent(selected: tuple[BranchInfo, ...]) -> None:
            # Recheck immutable archive and current main immediately before
            # committing the exclusive local dispatch-intent slot.
            _BootstrapApi(token).identity()
            _live_gate(api, head, entries)
            fd = os.open(
                journal, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
            )
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(
                    {
                        "main": head,
                        "archive": ARCHIVE_OID,
                        "manifest_sha256": MANIFEST_SHA256,
                        "selected": {b.name: b.sha for b in selected},
                    },
                    stream,
                    sort_keys=True,
                )
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            directory = os.open(args.backup_dir, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)

        selected = retire(
            api,
            (args.backup_dir / "manifest.json").read_bytes(),
            apply=args.apply,
            expected_main_sha=head,
            before_dispatch=durable_intent,
        )
        print(
            json.dumps(
                {
                    "mode": "apply" if args.apply else "preview",
                    "archive": ARCHIVE_OID,
                    "manifest_sha256": MANIFEST_SHA256,
                    "selected": {b.name: b.sha for b in selected},
                    "deleted_and_verified": len(selected) if args.apply else 0,
                    "remote_branch_count": len(api.branches()),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        # Transport errors can contain sensitive material; never print raw errors.
        print(
            "HOLD:",
            type(exc).__name__,
            "; preserve archive/journal; no automatic retry",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
