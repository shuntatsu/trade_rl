"""Read-only fresh material for an interrupted terminal projection.

The original intent, journal and historical merge evidence remain immutable.
This observation may describe a later main or unrelated inventory changes;
it never reanchors a writer, substitutes for owner acceptance, or dispatches.
"""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

from tools import github_coordination_cooperative_rollover as core
from tools import github_coordination_rollover_transaction as tx
from tools import github_coordination_terminal_transaction as terminal
from tools.github_coordination_cooperative_bootstrap import (
    OWNER_ID,
    REGISTRY_REF,
    REPOSITORY,
)
from tools.github_coordination_lease_history import _read_commit
from tools.github_coordination_terminal_history import _native_json, _reader
from tools.github_coordination_terminal_observation import (
    _observe_refreshed_integration,
    _TerminalReadApi,
)
from tools.github_lease_reconciliation import _inspect_visible_registry, _sha


def observe_terminal_repair_refresh(
    token: str,
    *,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_evidence_sha256: str,
    expected_journal_sha256: str,
    expected_main_sha: str,
    source_repository: Path,
    journal_directory: Path,
    refresh_integration_evidence: bool = False,
) -> dict[str, Any]:
    """Bind fresh read-only evidence before any original projection intent.

    Read back the same original durable journal and immutable Registry after
    image with the old Issue projection. Recheck the original owner comment,
    affected histories and actual historical task merge/CI evidence. Bind
    the complete current visible inventory twice instead of treating drift
    as authorized by the old digest. Current reviewed writer implementation,
    fresh owner acceptance and a dedicated durable repair path remain
    separate requirements. Explicit refresh_integration_evidence=True
    separately binds current semantic Task-gate evidence, preserving the
    original raw digest rather than pretending it was reconstructed.
    No remote writes or new journal records.
    """
    if type(refresh_integration_evidence) is not bool:
        raise ValueError("terminal integration refresh requires native boolean")
    if type(source_repository) is not type(Path()):
        raise ValueError("terminal refresh requires native source repository")
    before = _sha(expected_before_oid, "terminal refresh before")
    candidate = _sha(expected_candidate_oid, "terminal refresh candidate")
    main = _sha(expected_main_sha, "terminal refresh current main")
    evidence = core._digest_pin(expected_evidence_sha256, "terminal refresh evidence")
    journal_digest = core._digest_pin(
        expected_journal_sha256, "terminal refresh journal"
    )
    name = f"terminal-{before}.jsonl"
    directory = terminal._open_journal_directory(journal_directory, exclusive=False)
    try:
        identity = tx._directory_identity(os.fstat(directory))
        preserved = terminal._preserved_files(directory, exclude=name)
        original = terminal._read_terminal_journal(directory, name)
        rows, digest = original
        intent = rows[0]["intent"]
        stage = rows[-1]["stage"]
        if (
            digest != journal_digest
            or intent["candidate_oid"] != candidate
            or intent["evidence_sha256"] != evidence
        ):
            raise ValueError("terminal refresh original journal pins differ")
        if stage not in terminal._REPAIR_SOURCE_STAGES:
            raise ValueError(
                "terminal refresh requires original journal before projection dispatch"
            )
        if (
            terminal._terminal_readback_name(before) in preserved
            or terminal._repair_readback_name(before) in preserved
        ):
            raise ValueError(
                "terminal refresh cannot supersede existing repair or readback"
            )
        terminal._require_no_unresolved_terminal(
            directory, pending_readback=(name, stage)
        )
        _, obs = terminal._witness(intent["history_message"])

        def check_journals() -> None:
            if (
                terminal._read_terminal_journal(directory, name, expected=intent)
                != original
                or terminal._preserved_files(directory, exclude=name) != preserved
                or tx._directory_identity(os.fstat(directory)) != identity
                or tx._directory_identity(journal_directory.lstat()) != identity
            ):
                raise ValueError("terminal refresh journal changed")

        def image() -> dict[str, Any]:
            result = terminal.inspect_cooperative_terminal_task(
                token,
                expected_before_oid=before,
                expected_candidate_oid=candidate,
                expected_evidence_sha256=evidence,
                expected_main_sha=main,
                source_repository=source_repository,
                journal_directory=journal_directory,
            )
            if (
                result["state"] != "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
                or result["journal_sha256"] != digest
                or result["journal_stage"] != stage
                or result["registry_oid"] != candidate
                or result["main_sha"] != main
                or result["terminal_journal_resolution_pending"] is not True
                or result["terminal_projection_repair_journal_stage"] is not None
            ):
                raise ValueError(
                    "terminal refresh requires exact unresolved before projection and after Registry"
                )
            return result

        first_image = image()
        api = terminal._TerminalAckReadApi(
            token, intent=intent, source=source_repository
        )
        api.require_approval()
        old = _read_commit(api, _reader(api), repository=REPOSITORY, oid=before)
        status = terminal._task_status(obs, after=False)
        if status.lease_branch is None:
            raise ValueError("terminal refresh Task branch absent")
        affected = obs["affected_refs"]
        retained = {k: v for k, v in affected.items() if k != status.lease_branch}
        registry_branch = REGISTRY_REF.removeprefix("refs/heads/")
        fenced = set(affected) | {registry_branch}

        def inventory() -> dict[str, Any]:
            value = api.inventory()
            _native_json(value)
            tips = {row["name"]: row["sha"] for row in value["branches"]}
            if (
                len(tips) != len(value["branches"])
                or value["main_sha"] != main
                or tips.get("main") != main
                or tips.get(registry_branch) != candidate
                or any(tips.get(branch) != oid for branch, oid in affected.items())
                or fenced.intersection(value["unfinished_workflow_branches"])
                or any(
                    row["head_ref"] in fenced or row["base"] in fenced
                    for row in value["pull_requests"]
                )
            ):
                raise ValueError(
                    "terminal refresh ref fence differs or active affected work"
                )
            _inspect_visible_registry(
                old.registry,
                value,
                tips,
                publisher_id=OWNER_ID,
                retained_branches=retained,
            )
            return value

        def affected_histories() -> tuple[str, str]:
            historical_pr = core._digest(api.historical_prs(tuple(sorted(affected))))
            workflow = core._digest(
                core._validate_histories(api.workflow_histories(affected), affected)
            )
            if (
                historical_pr != obs["historical_pr_sha256"]
                or workflow != obs["workflow_history_sha256"]
            ):
                raise ValueError(
                    "terminal refresh affected PR or workflow history differs"
                )
            return historical_pr, workflow

        first_inventory = inventory()
        historical_pr, workflow = affected_histories()

        # Verify the actual historical task integration gate, independent of
        # any future current-writer review. Never transplant its runtime pin.
        if refresh_integration_evidence:
            refreshed_integration = _observe_refreshed_integration(
                token,
                observation=obs,
                before_oid=before,
                source_repository=source_repository,
            )
            # The old raw-response hash is immutable historical evidence, not
            # a claim that its unrecoverable raw payload matches today's API.
            integration = obs["integration_evidence_sha256"]
        else:
            refreshed_integration = None
            reader = _TerminalReadApi(
                token,
                task_id=obs["task_id"],
                epoch=obs["epoch"] - 1,
                candidate_oid=before,
                source_repository=source_repository,
                implementation=obs["merge_evidence"],
            )
            chain, integrated = core._implementation_review_chain(obs["merge_evidence"])
            reader.begin_integration_observation()
            reader._require_reviewed_merge(chain[0], previous=status.base_sha)
            reader._ci_run(
                integrated,
                head=obs["merge_sha"],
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
            integration = reader.finish_integration_observation()
            if integration != obs["integration_evidence_sha256"]:
                raise ValueError(
                    "terminal refresh historical integration evidence differs"
                )
        api.require_approval()
        if tx._canonical_record(inventory()) != tx._canonical_record(first_inventory):
            raise ValueError(
                "terminal refresh fresh inventory changed during observation"
            )
        if affected_histories() != (historical_pr, workflow):
            raise ValueError(
                "terminal refresh affected history changed during observation"
            )
        api.require_approval()
        if (
            refreshed_integration is not None
            and _observe_refreshed_integration(
                token,
                observation=obs,
                before_oid=before,
                source_repository=source_repository,
            )
            != refreshed_integration
        ):
            raise ValueError(
                "refreshed integration evidence changed during observation"
            )
        if image() != first_image:
            raise ValueError("terminal refresh image changed during observation")
        check_journals()

        normalized = deepcopy(first_inventory)
        for row in normalized["branches"]:
            if row["name"] == registry_branch:
                row["sha"] = before
        binding = {
            "schema": (
                "terminal_repair_fresh_material_observation_v2"
                if refresh_integration_evidence
                else "terminal_repair_fresh_material_observation_v1"
            ),
            "repository": REPOSITORY,
            "state": first_image["state"],
            "before_oid": before,
            "candidate_oid": candidate,
            "journal_sha256": digest,
            "journal_stage": stage,
            "original_evidence_sha256": evidence,
            "original_owner_comment_id": intent["owner_comment_id"],
            "original_history_sha256": terminal._hash(
                intent["history_message"].encode()
            ),
            "historical_main_sha": obs["main_sha"],
            "current_main_sha": main,
            "original_inventory_sha256": obs["inventory_sha256"],
            "fresh_inventory_sha256": core._digest(first_inventory),
            "fresh_inventory": deepcopy(first_inventory),
            "preserved_journals_sha256": core._digest(
                {key: value[1] for key, value in preserved.items()}
            ),
            "original_inventory_matches": core._digest(normalized)
            == obs["inventory_sha256"],
            "affected_refs": deepcopy(affected),
            "historical_pr_sha256": historical_pr,
            "workflow_history_sha256": workflow,
            "integration_evidence_sha256": integration,
            **(
                {"refreshed_integration_evidence_sha256": refreshed_integration}
                if refreshed_integration is not None
                else {}
            ),
            "fresh_inventory_observed": True,
            "current_implementation_reviewed": False,
            "fresh_owner_acceptance_established": False,
            "current_material_reconciled": False,
            "terminal_dispatch_authorized": False,
            "remote_writes": False,
            **terminal._FLAGS,
        }
        return {**binding, "binding_sha256": core._digest(binding)}
    finally:
        os.close(directory)


__all__ = ["observe_terminal_repair_refresh"]
