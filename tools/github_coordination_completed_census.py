"""Read-only current census after a verified v4 repair and parent Issue closure.

Unlike the historical repair writer, this does not require the obsolete open
Issue/before-projection image. Scope is one retained, completed registered Task.
It never constructs a candidate, resolves an intent, or grants write authority.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tools import github_coordination_cooperative_rollover as core
from tools import github_coordination_rollover_transaction as tx
from tools import github_coordination_terminal_transaction as terminal
from tools.agent_repo.coordination.github_state import render_status_comment
from tools.github_coordination_cooperative_bootstrap import (
    OWNER_ID,
    REGISTRY_PATH,
    REGISTRY_REF,
    REPOSITORY,
    REPOSITORY_ID,
    REPOSITORY_NODE_ID,
)
from tools.github_coordination_cooperative_rollover_http import (
    _require_runtime_sources,
    _WriterApi,
)
from tools.github_coordination_lease_history import (
    _reject_duplicate_keys,
    observe_retained_lease_history,
)
from tools.github_coordination_production_rollover_preview import (
    _history_counts,
    _Inventory,
    _pinned_tree,
)
from tools.github_coordination_production_workflow_history import (
    production_conditional_reads,
)
from tools.github_coordination_registry_snapshot import (
    RegistryRefSnapshot,
    _ref_state,
    observe_registry_snapshot,
)
from tools.github_coordination_rollover_source import _git
from tools.github_coordination_terminal_observation import (
    _observe_refreshed_integration,
)
from tools.github_lease_reconciliation import (
    _inspect_visible_registry,
    _main_first_parent_chain,
    _sha,
)
from tools.github_work_inventory import _comment_snapshot, _issue_identity


def observe_completed_terminal_census(
    token: str,
    *,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_original_journal_sha256: str,
    expected_repair_journal_sha256: str,
    expected_main_sha: str,
    current_main_evidence: dict[str, Any],
    source_repository: Path,
    journal_directory: Path,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Recheck a single closed Task's current material; no mutation or retry.

    The previously verified v4 receipt is historical evidence, not current
    authority. The current software gate is one exact normal merge plus its
    integrated Full CI, not an extension of the historical writer chain.
    """

    def stage(name: str) -> None:
        if progress is not None:
            progress(name)

    stage("LOCAL_PINS")
    before = _sha(expected_before_oid, "census predecessor")
    candidate = _sha(expected_candidate_oid, "census registry")
    main = _sha(expected_main_sha, "census main")
    original_sha = core._digest_pin(
        expected_original_journal_sha256, "original journal"
    )
    repair_sha = core._digest_pin(expected_repair_journal_sha256, "repair journal")
    chain, integrated = core._implementation_review_chain(current_main_evidence)
    if len(chain) != 1 or chain[0]["merge_sha"] != main:
        raise ValueError("census current main checkpoint differs")
    if type(source_repository) is not type(Path()):
        raise ValueError("census requires native source repository")
    source = source_repository.resolve(strict=True)
    # Freeze the native reviewed checkpoint and verify the runtime before network I/O.
    evidence = {**chain[0], "integrated_run_id": integrated}
    _require_runtime_sources(source, main, Path(__file__).resolve().parent.parent)
    directory = terminal._open_journal_directory(journal_directory, exclusive=False)
    try:
        identity = tx._directory_identity(os.fstat(directory))
        preserved = terminal._preserved_files(directory, exclude="")
        name = f"terminal-{before}.jsonl"
        repair_name = terminal._terminal_readback_name(before)
        original = terminal._read_terminal_journal(directory, name)
        intent = original[0][0]["intent"]
        repair = terminal._read_terminal_repair(
            directory, original, require_verified=True
        )
        receipt = repair[0][-1]["receipt"]
        manifest = receipt["manifest"]
        if (
            original[1] != original_sha
            or repair[1] != repair_sha
            or intent["candidate_oid"] != candidate
            or receipt["schema"] != "cooperative_terminal_projection_repair_v4"
            or terminal._read_terminal_readback(directory, original)
            != (receipt, repair_sha)
            or core._digest(
                {k: v[1] for k, v in preserved.items() if k not in (name, repair_name)}
            )
            != manifest["preserved_journals_sha256"]
        ):
            raise ValueError("completed census journal pins differ")
        terminal._require_no_unresolved_terminal(directory)
        terminal._ack_rollover(directory, intent, None)
        _, obs = terminal._witness(intent["history_message"])
        stage("REGISTRY_AND_HISTORY")
        api = terminal._TerminalAckReadApi(token, intent=intent, source=source)
        api.require_approval()
        api.identity()

        def snapshot() -> RegistryRefSnapshot:
            value = observe_registry_snapshot(
                api,
                expected_repository=REPOSITORY,
                ref_name=REGISTRY_REF,
                registry_path=REGISTRY_PATH,
                expected_repository_identity=(REPOSITORY_ID, REPOSITORY_NODE_ID),
            )
            if value.ref_oid != candidate or _ref_state(api, "refs/heads/main") != main:
                raise ValueError("completed census source refs differ")
            return value

        first = snapshot()
        if len(first.registry.entries) != 1:
            raise ValueError("completed census requires one exact registered Task")
        entry = first.registry.entries[0]
        status = entry.status
        if status.canonical_payload() != obs["proposed_status"]:
            raise ValueError("completed census registry Task differs")
        retained = observe_retained_lease_history(
            api, snapshot=first, expected_root_oid=obs["registry_root_oid"]
        )
        retained_refs: dict[str, str] = {}
        for epoch in retained.retained:
            branch = epoch.projection.status.lease_branch
            if branch is None or branch in retained_refs:
                raise ValueError("completed census retained fence differs")
            retained_refs[branch] = _sha(
                epoch.projection.status.head_sha, "retained HEAD"
            )
        if status.lease_branch is None or status.head_sha is None:
            raise ValueError("completed census retained fence differs")
        affected = {**retained_refs, status.lease_branch: status.head_sha}
        if affected != obs["affected_refs"]:
            raise ValueError("completed census affected ref pins differ")
        fenced = set(affected) | {REGISTRY_REF.removeprefix("refs/heads/")}

        def inventory() -> tuple[dict[str, Any], dict[str, Any]]:
            value = api.inventory()
            tips = {row["name"]: row["sha"] for row in value["branches"]}
            if (
                len(tips) != len(value["branches"])
                or value["main_sha"] != main
                or tips.get("main") != main
                or tips.get(REGISTRY_REF.removeprefix("refs/heads/")) != candidate
                or any(tips.get(k) != v for k, v in affected.items())
                or fenced.intersection(value["unfinished_workflow_branches"])
                or any(
                    row["head_ref"] in fenced or row["base"] in fenced
                    for row in value["pull_requests"]
                )
            ):
                raise ValueError(
                    "completed census ref fence or affected activity differs"
                )
            checked = _inspect_visible_registry(
                first.registry,
                value,
                tips,
                publisher_id=OWNER_ID,
                retained_branches=retained_refs,
            )
            if checked["visible_closed_task_count"] != 1:
                raise ValueError("completed census requires a closed Task Issue")
            return value, checked

        def projection() -> tuple[
            tuple[int, int, str, str, int, str], tuple[tuple[int, int, str, str], ...]
        ]:
            issue = _issue_identity(
                api._request_json("GET", f"issues/{entry.issue_number}"),
                REPOSITORY,
                include_closed_issues=True,
            )
            if issue[:4] != (
                entry.issue_number,
                obs["issue_identity"][0],
                entry.issue_node_id,
                "closed",
            ):
                raise ValueError("completed census closed Task identity differs")
            rows = _comment_snapshot(_Inventory(api), entry.issue_number, issue[4])
            target = [row for row in rows if row[0] == obs["comment_id"]]
            if (
                len(target) != 1
                or target[0][1] != OWNER_ID
                or target[0][2] != render_status_comment(status)
            ):
                raise ValueError("completed census canonical projection differs")
            return issue, rows

        stage("VISIBLE_INVENTORY")
        inventory_before, counts = inventory()
        projection_before = projection()
        _pinned_tree(api, source, main)
        historical_main = manifest["main_sha"]
        ancestry = _main_first_parent_chain(api, base=historical_main, current=main)
        if ancestry != _git(
            source, "rev-list", "--first-parent", f"{historical_main}..{main}"
        ).decode("ascii").split() + [historical_main]:
            raise ValueError("completed census main ancestry differs")
        stage("HISTORICAL_TASK_REVIEW_AND_CI")
        prs = api.historical_prs(tuple(sorted(affected)))
        histories = core._validate_histories(api.workflow_histories(affected), affected)
        if (
            core._digest(prs) != obs["historical_pr_sha256"]
            or core._digest(histories) != obs["workflow_history_sha256"]
        ):
            raise ValueError(
                "completed census historical PR or workflow evidence differs"
            )
        semantic = _observe_refreshed_integration(
            token, observation=obs, before_oid=before, source_repository=source
        )
        if semantic != manifest["refreshed_integration_evidence_sha256"]:
            raise ValueError("completed census historical integration evidence differs")

        # A current read-only audit does not need to re-authorize the old writer
        # or extend its bounded successor chain. Review this exact current merge.
        stage("CURRENT_MAIN_REVIEW_AND_CI")
        current = _WriterApi(
            token,
            task_id=status.task_id,
            epoch=obs["epoch"] - 1,
            source_repository=source,
            implementation=evidence,
            enabled=False,
        )
        parents = (
            _git(source, "show", "-s", "--format=%P", main).decode("ascii").split()
        )
        if (
            len(parents) != 2
            or current._require_reviewed_merge(chain[0], previous=parents[0]) != main
        ):
            raise ValueError("completed census current main checkpoint differs")
        current._ci_run(
            integrated,
            head=main,
            branch="main",
            event="push",
            required={f"Lean Core tests ({i}/8)" for i in range(8)}
            | {
                "Lean Core",
                "PPO Runtime",
                "Market Store PostgreSQL",
                "Fast Push",
                "Main Integrated Software Verification",
            },
        )
        stage("FINAL_READBACK")
        _require_runtime_sources(source, main, Path(__file__).resolve().parent.parent)
        if (
            inventory() != (inventory_before, counts)
            or projection() != projection_before
            or snapshot() != first
        ):
            raise ValueError("completed census current material changed")
        api.require_approval()
        api.identity()
        if (
            tx._directory_identity(os.fstat(directory)) != identity
            or tx._directory_identity(journal_directory.lstat()) != identity
            or terminal._preserved_files(directory, exclude="") != preserved
        ):
            raise ValueError("completed census journals changed")
        run_count, attempt_count, job_count, artifact_count = _history_counts(
            tuple(histories)
        )
        return {
            "schema": "completed_terminal_census_v1",
            "repository": REPOSITORY,
            "main_sha": main,
            "registry_oid": candidate,
            "registry_digest": first.registry_digest,
            "registry_root_oid": retained.root_oid,
            "task_id": status.task_id,
            "comment_id": obs["comment_id"],
            "current_main_evidence": evidence,
            "authenticated_owner_id": OWNER_ID,
            "retained_ref_count": len(retained_refs),
            "visible_open_issue_count": inventory_before["open_issue_count"],
            "visible_closed_issue_count": inventory_before["closed_issue_count"],
            "visible_open_pr_count": inventory_before["open_pr_count"],
            "visible_unfinished_workflow_branches": inventory_before[
                "unfinished_workflow_branches"
            ],
            "preserved_journals_sha256": core._digest(
                {k: v[1] for k, v in preserved.items()}
            ),
            "current_main_review_verified": True,
            "historical_task_integration_verified": True,
            "terminal_journal_verified": True,
            "original_journal_sha256": original_sha,
            "repair_journal_sha256": repair_sha,
            "inventory_sha256": core._digest(inventory_before),
            "historical_pr_sha256": core._digest(prs),
            "workflow_history_sha256": core._digest(histories),
            "historical_task_integration_sha256": semantic,
            "visible_run_count": run_count,
            "visible_attempt_count": attempt_count,
            "visible_job_count": job_count,
            "visible_artifact_count": artifact_count,
            **counts,
            "task_registry_complete": False,
            "authoritative_registry_established": False,
            "historical_roster_complete": False,
            "external_writers_excluded": False,
            "production_dispatch_authorized": False,
            "lease_reassignment_authorized": False,
            "cleanup_authorized": False,
            "parent_acceptance_established": False,
            "retry_authorized": False,
            "remote_writes": False,
        }
    finally:
        os.close(directory)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pins-json", type=Path, required=True)
    parser.add_argument("--source-repository", type=Path, required=True)
    parser.add_argument("--journal-directory", type=Path, required=True)
    args = parser.parse_args()
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        parser.error("provision an authenticated owner token")
    started = time.monotonic()
    current_stage = "CLI_PINS"

    def show_progress(name: str) -> None:
        nonlocal current_stage
        current_stage = name
        print(
            json.dumps(
                {
                    "stage": name,
                    "elapsed_sec": int(time.monotonic() - started),
                    "remote_writes": False,
                },
                sort_keys=True,
            ),
            file=sys.stderr,
            flush=True,
        )

    try:
        with args.pins_json.open("rb") as stream:
            raw = stream.read(65537)
        if len(raw) > 65536:
            raise ValueError("census pins exceed bound")
        pins = json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
        if type(pins) is not dict or set(pins) != {
            "expected_before_oid",
            "expected_candidate_oid",
            "expected_original_journal_sha256",
            "expected_repair_journal_sha256",
            "expected_main_sha",
            "current_main_evidence",
        }:
            raise ValueError("census pin fields differ")
        with production_conditional_reads(token) as stats:
            result = observe_completed_terminal_census(
                token,
                **pins,
                source_repository=args.source_repository,
                journal_directory=args.journal_directory,
                progress=show_progress,
            )
            print(
                json.dumps(
                    {
                        **result,
                        "conditional_gets": stats.requests,
                        "server_304": stats.not_modified,
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print(
            json.dumps(
                {
                    "result": "COMPLETED_CENSUS_HOLD",
                    "error_type": type(exc).__name__,
                    "failed_stage": current_stage,
                    "remote_writes": False,
                    "retry_authorized": False,
                },
                sort_keys=True,
            )
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
