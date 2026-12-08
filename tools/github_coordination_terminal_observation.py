"""Read-only evidence for terminal reconciliation of a verified rollover Task.

This is not an enrollment transition or an executable registry proposal. It
uses the actual historical lease for merge-time checks, never renews it, and
leaves terminal publication, owner approval and parent acceptance separate.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from tools import github_coordination_cooperative_rollover as core
from tools import github_coordination_rollover_transaction as tx
from tools.agent_repo.coordination.github_state import render_status_comment
from tools.agent_repo.coordination.leases import _utc_us
from tools.agent_repo.coordination.model import TaskCondition, TaskPhase
from tools.github_coordination_cooperative_projection import _open_journal_directory
from tools.github_coordination_cooperative_rollover_http import _pinned_tree, _WriterApi
from tools.github_coordination_issue_projection import _stable_issue_comments
from tools.github_coordination_partial_reconciliation import _verify_prior_resolution
from tools.github_coordination_rollover_source import _git
from tools.github_lease_reconciliation import _main_first_parent_chain, _object, _sha


def _merge_time(value: object) -> int:
    # GitHub REST returns UTC timestamps at second precision. Require the
    # entire represented second to be inside the historical lease interval.
    if (
        type(value) is not str
        or re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", value
        )
        is None
    ):
        raise ValueError("terminal merge time must be exact UTC seconds")
    return _utc_us(datetime.fromisoformat(value[:-1] + "+00:00"))


class _TerminalReadApi(_WriterApi):
    """Reuse the exact review/CI readers without enabling their mutation route.

    Capture the actual responses used by each integration gate, not a second
    uncorrelated read of the review receipt or latest attempt. All evidence
    routes are unconditional authenticated GETs (or fixed GraphQL queries).
    """

    def __init__(
        self,
        token: str,
        *,
        task_id: str,
        epoch: int,
        candidate_oid: str,
        source_repository: Path,
        implementation: dict[str, Any],
    ) -> None:
        super().__init__(
            token,
            task_id=task_id,
            epoch=epoch,
            candidate_oid=candidate_oid,
            source_repository=source_repository,
            implementation=implementation,
            enabled=False,
        )
        self._capture: dict[str, str] | None = None

    def _record_read(self, route: object, value: object) -> None:
        if self._capture is not None:
            key, digest = core._digest(route), core._digest(value)
            if self._capture.setdefault(key, digest) != digest:
                raise ValueError("terminal integration evidence changed during gate")

    def _request_json(
        self, method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> Any:
        result = super()._request_json(method, suffix, query=query)
        if suffix.startswith("pulls/") or suffix.startswith("actions/runs/"):
            self._record_read([method, suffix, query], result)
        return result

    def _graphql(self, document: str, variables: dict[str, Any]) -> dict[str, Any]:
        result = super()._graphql(document, variables)
        self._record_read([document, variables], result)
        return result

    def begin_integration_observation(self) -> None:
        if self._capture is not None:
            raise ValueError("terminal integration observation already active")
        self._capture = {}

    def finish_integration_observation(self) -> str:
        if not self._capture:
            raise ValueError("terminal integration evidence not captured")
        result = core._digest(self._capture)
        self._capture = None
        return result


def _semantic_integration_material(route: object, value: object) -> object:
    """Only gate-relevant evidence; never freeze unrelated repository statistics.

    This is a new digest domain, not a reconstruction of the historical raw
    HTTP digest. Keep review bodies, attempt identity, all job outcomes and the
    exact selected GraphQL review-thread response. The actual gate still
    validates the original full authenticated responses.
    """
    from tools.github_coordination_cooperative_rollover_http import _READ_REVIEW_THREADS

    def pick(raw: object, fields: tuple[str, ...]) -> dict[str, Any]:
        row = _object(raw, "semantic integration row")
        return {key: row[key] for key in fields if key in row}

    def repo(raw: object) -> dict[str, Any]:
        return pick(raw, ("id", "node_id", "full_name"))

    def user(raw: object) -> dict[str, Any] | None:
        return None if raw is None else pick(raw, ("id",))

    if type(route) is not list:
        raise ValueError("semantic integration route differs")
    if len(route) == 2 and route[0] == _READ_REVIEW_THREADS:
        return value
    if len(route) != 3 or route[0] != "GET" or type(route[1]) is not str:
        raise ValueError("semantic integration route differs")
    path = route[1]
    if re.fullmatch(r"pulls/[1-9][0-9]*", path):
        row = _object(value, "semantic integration PR")
        result = pick(
            row,
            (
                "id",
                "node_id",
                "number",
                "state",
                "merged",
                "draft",
                "merge_commit_sha",
                "merged_at",
                "closed_at",
                "updated_at",
            ),
        )
        result["user"] = user(row.get("user"))
        for name in ("base", "head"):
            side = _object(row.get(name), "semantic integration PR side")
            result[name] = {
                **pick(side, ("ref", "sha")),
                "repo": repo(side.get("repo")),
            }
        return result
    if re.fullmatch(r"pulls/[1-9][0-9]*/reviews", path):
        if type(value) is not list:
            raise ValueError("semantic integration review roster differs")
        return [
            {
                **pick(row, ("id", "commit_id", "state", "body", "submitted_at")),
                "user": user(_object(row, "semantic integration review").get("user")),
            }
            for row in value
        ]
    if re.fullmatch(r"actions/runs/[1-9][0-9]*", path):
        row = _object(value, "semantic integration CI")
        return {
            **pick(
                row,
                (
                    "id",
                    "node_id",
                    "run_attempt",
                    "workflow_id",
                    "name",
                    "path",
                    "event",
                    "head_branch",
                    "head_sha",
                    "status",
                    "conclusion",
                    "created_at",
                    "run_started_at",
                    "updated_at",
                ),
            ),
            **{key: repo(row.get(key)) for key in ("repository", "head_repository")},
        }
    if re.fullmatch(r"actions/runs/[1-9][0-9]*/attempts/[1-9][0-9]*/jobs", path):
        row = _object(value, "semantic integration jobs")
        jobs = row.get("jobs")
        if type(jobs) is not list:
            raise ValueError("semantic integration job roster differs")
        return {
            "total_count": row.get("total_count"),
            "jobs": [
                pick(
                    job,
                    (
                        "id",
                        "run_id",
                        "run_attempt",
                        "head_branch",
                        "head_sha",
                        "name",
                        "status",
                        "conclusion",
                        "started_at",
                        "completed_at",
                    ),
                )
                for job in jobs
            ],
        }
    raise ValueError("semantic integration route differs")


class _TerminalSemanticReadApi(_TerminalReadApi):
    """Separate semantic capture for explicitly refreshed historical evidence."""

    def _record_read(self, route: object, value: object) -> None:
        if self._capture is not None:
            super()._record_read(
                route,
                {
                    "schema": "terminal_integration_semantic_evidence_v1",
                    "material": _semantic_integration_material(route, value),
                },
            )


def _observe_refreshed_integration(
    token: str,
    *,
    observation: dict[str, Any],
    before_oid: str,
    source_repository: Path,
) -> str:
    """Re-run the actual exact historical Task gate using a new evidence domain.

    The immutable terminal candidate reconstruction validates the original
    lease window and historical source. Also compare the live PR merge time,
    base and head to that witness, before and after the complete gate.
    """
    obs = observation
    previous = _object(obs["previous_status"], "terminal prior status")
    chain, integrated = core._implementation_review_chain(obs["merge_evidence"])
    if len(chain) != 1:
        raise ValueError("refreshed historical integration requires one Task PR")
    pin = chain[0]
    if (
        pin["pr_number"] != obs["pr_number"]
        or pin["pr_head_sha"] != previous["head_sha"]
        or pin["merge_sha"] != obs["merge_sha"]
    ):
        raise ValueError("refreshed historical integration pins differ")
    reader = _TerminalSemanticReadApi(
        token,
        task_id=obs["task_id"],
        epoch=obs["epoch"] - 1,
        candidate_oid=before_oid,
        source_repository=source_repository,
        implementation=obs["merge_evidence"],
    )

    def require_pr() -> None:
        row = _object(
            reader._request_json("GET", f"pulls/{pin['pr_number']}"),
            "refreshed historical Task PR",
        )
        head = _object(row.get("head"), "refreshed Task head")
        base = _object(row.get("base"), "refreshed Task base")
        if (
            row.get("merged_at") != obs["merged_at"]
            or head.get("ref") != previous["lease_branch"]
            or head.get("sha") != previous["head_sha"]
            or base.get("sha") != previous["base_sha"]
        ):
            raise ValueError("refreshed historical Task PR identity/time differs")

    reader.begin_integration_observation()
    require_pr()
    if (
        reader._require_reviewed_merge(pin, previous=previous["base_sha"])
        != obs["merge_sha"]
    ):
        raise ValueError("refreshed historical normal merge differs")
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
    require_pr()
    return reader.finish_integration_observation()


def _observe_terminal_task(
    token: str,
    *,
    task_id: str,
    epoch: int,
    expected_before_oid: str,
    expected_registry_oid: str,
    expected_registry_root_oid: str,
    expected_rollover_journal_sha256: str,
    expected_rollover_evidence_sha256: str,
    expected_main_sha: str,
    source_repository: Path,
    journal_directory: Path,
    merge_evidence: dict[str, Any],
    locked_directory: int | None = None,
) -> dict[str, Any]:
    """Verify a merged registered HEAD, without changing refs, journals or status.

    Supported scope: the current registry tip is the exact successor of a
    VERIFIED cooperative rollover, and its unchanged registered HEAD was
    normally merged against its registered base while the lease was current.
    Later main commits must retain that merge on first-parent history. This
    is historical integration evidence, not a new review/CI of later main.
    """
    if (
        type(epoch) is not int
        or not 2 <= epoch < 10**19
        or type(source_repository) is not type(Path())
    ):
        raise ValueError(
            "terminal observation requires a rollover epoch and native Git path"
        )
    before = _sha(expected_before_oid, "rollover predecessor")
    registry = _sha(expected_registry_oid, "terminal registry")
    root = _sha(expected_registry_root_oid, "registry root")
    main = _sha(expected_main_sha, "observed main")
    journal_digest = core._digest_pin(
        expected_rollover_journal_sha256, "rollover journal"
    )
    evidence_digest = core._digest_pin(
        expected_rollover_evidence_sha256, "rollover evidence"
    )
    chain, integrated = core._implementation_review_chain(merge_evidence)
    if len(chain) != 1:
        raise ValueError("terminal observation requires exactly one Task PR")
    pins = chain[0]
    head, merged = pins["pr_head_sha"], pins["merge_sha"]
    directory = (
        _open_journal_directory(journal_directory, exclusive=False)
        if locked_directory is None
        else locked_directory
    )
    try:
        identity = tx._directory_identity(os.fstat(directory))
        names = tuple(sorted(os.listdir(directory)))
        name = f"rollover-{before}.jsonl"
        first = tx._read_journal(directory, name, expected=None, schema=core._SCHEMA)
        if first[1] != journal_digest or first[0][-1]["stage"] != "VERIFIED":
            raise ValueError(
                "terminal observation requires the exact VERIFIED rollover journal"
            )
        intent = first[0][0]["intent"]
        # The historical owner authorization is checked as part of reconstructing
        # the original immutable proposal. It is not a terminal authorization.
        api = _TerminalReadApi(
            token,
            task_id=task_id,
            epoch=epoch - 1,
            candidate_oid=registry,
            source_repository=source_repository,
            implementation={**pins, "integrated_run_id": integrated},
        )
        api.identity()
        preview, manifest = core._reconstruct_recovery_intent(
            api, intent, before=before, candidate=registry, digest=evidence_digest
        )
        old = preview.after_projection.status
        timing = preview.after_projection.lease_timing
        if (
            old.task_id != task_id
            or old.lease_epoch != epoch
            or old.head_sha != head
            or old.phase is not TaskPhase.PLANNED
            or old.condition is not TaskCondition.STALE
            or old.pr_id is not None
            or timing is None
            or old.lease_branch is None
            or preview.expected_registry_root_oid != root
        ):
            raise ValueError(
                "terminal observation does not bind the registered rollover Task"
            )
        branch = old.lease_branch
        expected_refs = replace(
            tx._expected_refs(preview, registry, after=True), main=main
        )

        def check_refs() -> None:
            if tx._read_refs(api, preview) != expected_refs:
                raise ValueError("terminal current refs differ")

        check_refs()
        snapshot = tx._snapshot(preview, registry, after=True)
        resolved = tx._require_no_prior_intent(
            directory,
            f"rollover-{registry}.jsonl",
            schema=core._SCHEMA,
            verify_resolved_prior=lambda fd, filename, original: (
                _verify_prior_resolution(
                    api, snapshot, root, main, fd, filename, original
                )
            ),
        )
        started = _utc_us(tx._clock())
        if started < first[0][-1]["observed_at_us"]:
            raise ValueError("terminal observation clock regressed")

        def pull() -> tuple[Any, ...]:
            row = _object(
                api._request_json("GET", f"pulls/{pins['pr_number']}"), "terminal PR"
            )
            side = _object(row.get("head"), "terminal PR head")
            merged_at = _merge_time(row.get("merged_at"))
            if (
                side.get("ref") != branch
                or not first[0][-1]["observed_at_us"] <= merged_at
                or not timing.heartbeat_us <= merged_at
                or merged_at + 1_000_000 > timing.expires_us
                or merged_at + 1_000_000 > started
            ):
                raise ValueError(
                    "terminal PR branch or historical merge-time fence differs"
                )
            return (
                row.get("id"),
                row.get("node_id"),
                row.get("merged_at"),
                row.get("closed_at"),
                row.get("updated_at"),
                side.get("ref"),
                side.get("sha"),
            )

        def integration() -> tuple[tuple[Any, ...], str, tuple[str, ...], str]:
            api.begin_integration_observation()
            initial = pull()
            # A non-anchor reviewed merge must have the exact supplied first
            # parent; this reuses the real Git + exact PR/review/CI gate.
            if api._require_reviewed_merge(pins, previous=old.base_sha) != merged:
                raise ValueError("terminal normal merge differs")
            tree = _pinned_tree(
                api, source_repository, merged, parents=(old.base_sha, head)
            )
            if tree != manifest["conflict_review"]["candidate_tree"]:
                raise ValueError(
                    "terminal merged tree differs from rollover source review"
                )
            _pinned_tree(api, source_repository, main)
            ancestry = tuple(_main_first_parent_chain(api, base=merged, current=main))
            local = tuple(
                _git(
                    source_repository, "rev-list", "--first-parent", f"{merged}..{main}"
                )
                .decode("ascii")
                .split()
            ) + (merged,)
            if ancestry != local:
                raise ValueError("terminal remote/local first-parent ancestry differs")
            api._ci_run(
                integrated,
                head=merged,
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
            if pull() != initial:
                raise ValueError("terminal PR identity changed")
            return initial, tree, ancestry, api.finish_integration_observation()

        def material(
            pr_identity: tuple[Any, ...],
        ) -> tuple[
            dict[str, Any],
            list[dict[str, Any]],
            list[dict[str, Any]],
            str,
            str,
            list[Any],
            str,
            dict[str, str],
        ]:
            check_refs()
            inventory, names = tx._observe_visible_after(
                api,
                preview,
                registry,
                projection_published=True,
                expected_observed_main_sha=main,
            )
            affected, history = core._affected_history(
                api, preview, registry, after=True
            )
            affected[branch] = head
            if set(names) != set(affected):
                raise ValueError("terminal retained epoch roster differs")
            issue, comments = _stable_issue_comments(api, preview.after_projection)
            target = [row for row in comments if row[0] == preview.old_comment_id]
            if len(target) != 1 or target[0][1:3] != (
                preview.publisher_id,
                render_status_comment(old),
            ):
                raise ValueError("terminal current projection comment identity differs")
            prs = api.historical_prs(tuple(sorted(affected)))
            current = [
                row
                for row in prs
                if row["head_branch"] == old.lease_branch
                or row["base_branch"] == old.lease_branch
            ]
            if (
                len(current) != 1
                or current[0]["number"] != pins["pr_number"]
                or current[0]["head_sha"] != head
                or current[0]["head_branch"] != old.lease_branch
                or current[0]["base_branch"] != "main"
                or tuple(
                    current[0][key]
                    for key in (
                        "id",
                        "node_id",
                        "merged_at",
                        "closed_at",
                        "updated_at",
                        "head_branch",
                        "head_sha",
                    )
                )
                != pr_identity
            ):
                raise ValueError("terminal Task PR history differs")
            histories = core._validate_histories(
                api.workflow_histories(affected), affected
            )
            current_runs = next(
                row["runs"] for row in histories if row["branch"] == old.lease_branch
            )
            successes = {
                row["run_id"]
                for row in current_runs
                if row["attempts"][-1]["conclusion"] == "success"
            }
            if (
                not {pins[k] for k in ("fast_run_id", "full_run_id", "review_run_id")}
                <= successes
            ):
                raise ValueError("terminal required CI runs missing from Task history")
            check_refs()
            return (
                inventory,
                prs,
                histories,
                core._digest(asdict(history)),
                core._digest([issue, comments]),
                list(issue[:6]),
                core._digest(
                    [row for row in comments if row[0] != preview.old_comment_id]
                ),
                affected,
            )

        proof = integration()
        state = material(proof[0])
        if integration() != proof or material(proof[0]) != state:
            raise ValueError("terminal integration or material observation drifted")
        check_refs()
        tx._require_resolved_prior_unchanged(directory, resolved, schema=core._SCHEMA)
        if (
            tuple(sorted(os.listdir(directory))) != names
            or tx._directory_identity(os.fstat(directory)) != identity
            or tx._directory_identity(os.stat(journal_directory, follow_symlinks=False))
            != identity
            or tx._read_journal(directory, name, expected=intent, schema=core._SCHEMA)
            != first
            or _utc_us(tx._clock()) < started
        ):
            raise ValueError("terminal journal or clock changed during observation")
        proposed = replace(
            old,
            phase=TaskPhase.COMPLETE,
            condition=TaskCondition.HEALTHY,
            pr_id=str(pins["pr_number"]),
            stale_reason=None,
            blocking_reason=None,
        )
        # Deliberately not a RegistryTransitionPlan: current enrollment/history
        # must still reject direct planned -> complete without a terminal writer.
        return {
            "schema": "cooperative_terminal_task_observation_v2",
            "decision": "HOLD",
            "registry_oid": registry,
            "registry_root_oid": root,
            "rollover_before_oid": before,
            "rollover_verified_at_us": first[0][-1]["observed_at_us"],
            "registry_digest": snapshot.registry_digest,
            "main_sha": main,
            "merge_sha": merged,
            "merged_tree": proof[1],
            "main_first_parent_chain": list(proof[2]),
            "merged_at": proof[0][2],
            "integration_evidence_sha256": proof[3],
            "task_id": task_id,
            "epoch": epoch,
            "pr_number": pins["pr_number"],
            "merge_evidence": {**pins, "integrated_run_id": integrated},
            "rollover_journal_sha256": journal_digest,
            "rollover_evidence_sha256": evidence_digest,
            "registry_history_sha256": state[3],
            "inventory_sha256": core._digest(state[0]),
            "issue_roster_sha256": state[4],
            "issue_identity": state[5],
            "other_comments_sha256": state[6],
            "affected_refs": state[7],
            "historical_pr_sha256": core._digest(state[1]),
            "workflow_history_sha256": core._digest(state[2]),
            "previous_status": old.canonical_payload(),
            "proposed_status": proposed.canonical_payload(),
            "historical_lease_timing": timing.canonical_payload(),
            "comment_id": preview.old_comment_id,
            "registry_persisted": False,
            "projection_published": False,
            "terminal_dispatch_authorized": False,
            "worker_execution_authorized": False,
            "parent_acceptance_established": False,
            "historical_roster_complete": False,
            "cleanup_authorized": False,
            "retry_authorized": False,
        }
    finally:
        if locked_directory is None:
            os.close(directory)


def observe_terminal_task(
    token: str,
    *,
    task_id: str,
    epoch: int,
    expected_before_oid: str,
    expected_registry_oid: str,
    expected_registry_root_oid: str,
    expected_rollover_journal_sha256: str,
    expected_rollover_evidence_sha256: str,
    expected_main_sha: str,
    source_repository: Path,
    journal_directory: Path,
    merge_evidence: dict[str, Any],
) -> dict[str, Any]:
    """Read-only post-merge observation under the shared rollover directory lock."""
    return _observe_terminal_task(
        token,
        task_id=task_id,
        epoch=epoch,
        expected_before_oid=expected_before_oid,
        expected_registry_oid=expected_registry_oid,
        expected_registry_root_oid=expected_registry_root_oid,
        expected_rollover_journal_sha256=expected_rollover_journal_sha256,
        expected_rollover_evidence_sha256=expected_rollover_evidence_sha256,
        expected_main_sha=expected_main_sha,
        source_repository=source_repository,
        journal_directory=journal_directory,
        merge_evidence=merge_evidence,
    )


__all__ = ["observe_terminal_task"]
