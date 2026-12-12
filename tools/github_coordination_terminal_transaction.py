"""Owner-bound terminal CAS and projection; no lease renewal or Issue closure.

The production writer accepts only the exact fresh terminal witness and
reviewed runtime, under authenticated machine policy or a legacy comment.
Uncertain dispatch is never retried. Inspection is an independent read-only classification; separate
resolution records may accept an exact after image or dispatch a first
projection only when the original journal precedes any projection intent.
Refreshed semantic v4 repair uses the reviewed authenticated-owner policy,
without a new human approval comment. Original ACK and outcome readbacks
use their own read-only policy; legacy receipts remain unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

from tools import github_coordination_cooperative_rollover as core
from tools import github_coordination_rollover_transaction as tx
from tools.agent_repo.coordination.github_state import (
    TaskStatusRecord,
    render_status_comment,
)
from tools.agent_repo.coordination.leases import _utc_us
from tools.agent_repo.coordination.registry import CoordinatorRegistry
from tools.github_coordination_cooperative_bootstrap import (
    OWNER_ID,
    OWNER_LOGIN,
    REGISTRY_REF,
    REPOSITORY,
    REPOSITORY_NODE_ID,
)
from tools.github_coordination_cooperative_projection import (
    _open_journal_directory,
    _read_projection_journal,
)
from tools.github_coordination_cooperative_rollover_http import _WriterApi
from tools.github_coordination_lease_history import (
    _canonical,
    _message,
    _read_commit,
    _reject_duplicate_keys,
    observe_retained_lease_history,
)
from tools.github_coordination_ref_cas import _UPDATE_REF_MUTATION, _graphql_data
from tools.github_coordination_registry_snapshot import _ref_state
from tools.github_coordination_rollover_http import _agent_branch
from tools.github_coordination_terminal_history import (
    _FALSE_FIELDS,
    _OBSERVATION_FIELDS,
    TERMINAL_PREFIX,
    TerminalRegistryCandidate,
    _native_json,
    _reader,
    _verify_terminal_edge,
    inspect_terminal_registry_candidate,
    verify_terminal_registry_candidate,
)
from tools.github_coordination_terminal_observation import (
    _merge_time,
    _observe_refreshed_integration,
    _observe_terminal_task,
    _TerminalReadApi,
)
from tools.github_lease_reconciliation import _inspect_visible_registry, _object, _sha

_SCHEMA = "cooperative_terminal_task_intent_v1"
_MANIFEST = "cooperative_terminal_owner_evidence_v1"
_POLICY_INTENT_SCHEMA = "cooperative_terminal_task_intent_v2"
_POLICY_MANIFEST = "cooperative_terminal_task_policy_evidence_v2"
_TERMINAL_TASK_POLICY = "authenticated_owner_exact_terminal_task_v1"
_OWNER_STATEMENT = (
    "I authorize exactly this post-merge terminal Task reconciliation. "
    "I accept the registered Task's completion criteria, exact historical merge, "
    "fresh visible material reconciliation, reviewed terminal implementation and CI. "
    "I have quiesced other writers and accept the residual risk of unavailable "
    "nonessential history; no material conflict is waived. This does not authorize "
    "new leases, worker execution, parent Issue closure, deletion, economic execution, retry or rollback."
)
_NAME = re.compile(r"terminal-([0-9a-f]{40})\.jsonl")
_READBACK_NAME = re.compile(r"terminal-readback-([0-9a-f]{40})\.jsonl")
_REPAIR_READBACK_NAME = re.compile(r"terminal-repair-readback-([0-9a-f]{40})\.jsonl")
_READBACK_STAGES = ("READBACK-PREPARED", "READBACK-VERIFIED")
_ACK_STAGE = "PROJECTION-ACKNOWLEDGED"
_OUTCOME_STAGE = "PROJECTION-DISPATCH-INTENT"
_REPAIR_SOURCE_STAGES = ("REF-DISPATCH-INTENT", "REF-ACKNOWLEDGED", "REF-VERIFIED")
_REPAIR_STAGES = (
    "REPAIR-PREPARED",
    "REPAIR-DISPATCH-INTENT",
    "REPAIR-ACKNOWLEDGED",
    "REPAIR-VERIFIED",
)
_REPAIR_READBACK_STATEMENT = (
    "I authorize only a separate local observation of the exact terminal after "
    "image following an interrupted projection repair. I accept the original "
    "terminal and repair intents, the observed outcome and reviewed runtime; "
    "other writers remain quiescent. A missing ACK and write attribution are "
    "not established. This does not authorize any remote write, retry, rollback, "
    "new lease, worker execution, parent Issue closure or cleanup."
)
_REPAIR_STATEMENT = (
    "I authorize one new terminal projection PATCH only, for the exact "
    "observed Registry after image and original projection before image. "
    "The original journal precedes any projection dispatch intent. I accept "
    "the original terminal intent, current material and reviewed implementation; "
    "other writers remain quiescent. This does not establish a missing Registry "
    "acknowledgement or write attribution and does not authorize a Registry CAS, "
    "retry, rollback, new lease, worker execution, parent Issue closure or cleanup."
)
_FRESH_REPAIR_SCHEMA = "cooperative_terminal_projection_repair_authorization_v2"
_FRESH_READBACK_SCHEMA = "cooperative_terminal_repair_readback_authorization_v2"
_REBOUND_REPAIR_SCHEMA = "cooperative_terminal_projection_repair_authorization_v3"
_REBOUND_READBACK_SCHEMA = "cooperative_terminal_repair_readback_authorization_v3"
_AUTONOMOUS_REPAIR_SCHEMA = "cooperative_terminal_projection_repair_policy_v4"
_AUTONOMOUS_READBACK_SCHEMA = "cooperative_terminal_repair_readback_policy_v4"
_AUTONOMOUS_POLICY = "authenticated_owner_exact_reviewed_projection_only_v1"
_SEMANTIC_REPAIR_SCHEMAS = (_REBOUND_REPAIR_SCHEMA, _AUTONOMOUS_REPAIR_SCHEMA)
_REFRESHED_REPAIR_SCHEMAS = (_FRESH_REPAIR_SCHEMA, *_SEMANTIC_REPAIR_SCHEMAS)
_AUTONOMOUS_ACK_SCHEMA = "cooperative_terminal_ack_readback_policy_v2"
_AUTONOMOUS_OUTCOME_SCHEMA = "cooperative_terminal_observed_outcome_policy_v2"
_AUTONOMOUS_ORIGINAL_READBACK_POLICY = (
    "authenticated_owner_exact_terminal_readback_only_v1"
)
_AUTONOMOUS_ORIGINAL_READBACK_SCHEMAS = (
    _AUTONOMOUS_ACK_SCHEMA,
    _AUTONOMOUS_OUTCOME_SCHEMA,
)
_AUTONOMOUS_SCHEMAS = (
    _AUTONOMOUS_REPAIR_SCHEMA,
    _AUTONOMOUS_READBACK_SCHEMA,
    *_AUTONOMOUS_ORIGINAL_READBACK_SCHEMAS,
)
_FRESH_REPAIR_STATEMENT = (
    "I authorize exactly one first terminal projection PATCH under the newly "
    "bound visible inventory and current reviewed implementation. I accept "
    "the original terminal intent and preserved journals, exact Registry after "
    "image and original projection before image; other writers are quiescent. "
    "No material conflict is waived. This does not authorize a Registry CAS, "
    "retry, rollback, new lease, worker execution, parent Issue closure or cleanup."
)
_FRESH_READBACK_STATEMENT = (
    "I authorize only a separate local observation of the exact terminal after "
    "image following an interrupted refreshed repair. I accept the original "
    "terminal and repair journals, freshly bound material and current reviewed "
    "implementation; other writers remain quiescent. Missing ACK and write "
    "attribution are not established. This does not authorize remote writes, "
    "retry, rollback, new lease, worker execution, parent Issue closure or cleanup."
)
_REBOUND_EVIDENCE_STATEMENT = (
    " I retain the original raw historical integration digest as immutable "
    "evidence, not a claim of reconstructing its old HTTP response. I accept "
    "the separately revalidated exact Task PR, review/thread and CI attempt/job "
    "evidence bound by the new semantic digest. No substantive gate is waived."
)
_OUTCOME_STATEMENT = (
    "I authorize only a separate local record of the exact terminal after image "
    "following an uncertain projection dispatch. I accept the observed "
    "registry and projection outcome, the original intent and current reviewed "
    "implementation; other writers remain quiescent. No projection acknowledgement "
    "or write attribution is established. This does not authorize a remote write, "
    "retry, rollback, new lease, worker execution, parent Issue closure or cleanup."
)
_READBACK_STATEMENT = (
    "I authorize only a separate local readback record for the exact durable "
    "terminal projection acknowledgement. I accept the original terminal "
    "intent and current reviewed implementation; other writers remain "
    "quiescent. This does not authorize a remote write, retry, rollback, "
    "new lease, worker execution, parent Issue closure or cleanup."
)
_FLAGS = {
    "worker_execution_authorized": False,
    "parent_acceptance_established": False,
    "cleanup_authorized": False,
    "retry_authorized": False,
    "rollback_authorized": False,
    "authoritative_registry_established": False,
    "task_registry_complete": False,
    "external_writers_excluded": False,
    "server_comment_cas_verified": False,
    "server_clock_fence_verified": False,
}
_API = "https://api.github.com"
_REPO = f"{_API}/repos/{REPOSITORY}"


def _hash(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _witness(message: object) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = _message(message)
    if raw != message or not raw.startswith(TERMINAL_PREFIX):
        raise ValueError("terminal history message differs")
    try:
        value = json.loads(
            raw[len(TERMINAL_PREFIX) :], object_pairs_hook=_reject_duplicate_keys
        )
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("terminal witness JSON differs") from exc
    _native_json(value)
    w = core._mapping(
        value,
        {
            "schema",
            "before_oid",
            "before_registry_digest",
            "after_registry_digest",
            "observation_sha256",
            "observation",
        },
        "terminal witness",
    )
    obs = core._mapping(
        w["observation"], set(_OBSERVATION_FIELDS), "terminal observation"
    )
    if (
        w["schema"] != "coordinator_terminal_task_history_v1"
        or TERMINAL_PREFIX + _canonical(w) != raw
        or _hash(_canonical(obs).encode()) != w["observation_sha256"]
        or obs["schema"] != "cooperative_terminal_task_observation_v2"
        or obs["decision"] != "HOLD"
        or any(obs[key] is not False for key in _FALSE_FIELDS)
        or obs["registry_oid"] != w["before_oid"]
        or obs["registry_digest"] != w["before_registry_digest"]
    ):
        raise ValueError("terminal witness identity or authority differs")
    for k in ("before_registry_digest", "after_registry_digest", "observation_sha256"):
        core._digest_pin(w[k], k)
    _sha(w["before_oid"], "terminal predecessor")
    return w, obs


def _plan_observation(plan: TerminalRegistryCandidate) -> dict[str, Any]:
    if (
        type(plan) is not TerminalRegistryCandidate
        or type(plan.after_registry) is not CoordinatorRegistry
        or plan.production_dispatch_authorized is not False
        or plan.registry_persisted is not False
        or plan.cleanup_authorized is not False
    ):
        raise ValueError("terminal plan must be native and non-authorizing")
    w, obs = _witness(plan.history_message)
    if (
        w["before_oid"] != plan.before_oid
        or w["before_registry_digest"] != plan.before_registry_digest
        or w["after_registry_digest"] != plan.after_registry.digest()
        or obs["registry_root_oid"] != plan.registry_root_oid
        or w["observation_sha256"] != plan.observation_sha256
    ):
        raise ValueError("terminal plan differs from witness")
    return obs


def _manifest(
    message: str,
    candidate: str,
    implementation: dict[str, Any],
    *,
    autonomous: bool = False,
) -> dict[str, Any]:
    w, obs = _witness(message)
    _native_json(implementation)
    chain, _ = core._implementation_review_chain(implementation)
    main = _sha(obs["main_sha"], "terminal main")
    after = _sha(candidate, "terminal candidate")
    if chain[-1]["merge_sha"] != main or after == w["before_oid"]:
        raise ValueError("terminal implementation or candidate pin differs")
    issue = obs["issue_identity"]
    if (
        type(issue) is not list
        or len(issue) != 6
        or type(issue[1]) is not int
        or issue[1] < 1
    ):
        raise ValueError("terminal owner target Issue identity differs")
    if issue[1] == 1057:
        raise ValueError("terminal target cannot be the owner authorization Issue")
    return {
        "schema": _POLICY_MANIFEST if autonomous else _MANIFEST,
        "repository": REPOSITORY,
        "before_oid": w["before_oid"],
        "candidate_oid": after,
        "after_registry_digest": w["after_registry_digest"],
        "observation_sha256": w["observation_sha256"],
        "history_sha256": _hash(message.encode()),
        "task_id": obs["task_id"],
        "main_sha": main,
        "implementation": deepcopy(implementation),
        **(
            {"execution_policy": _TERMINAL_TASK_POLICY}
            if autonomous
            else {"owner_statement": _OWNER_STATEMENT}
        ),
    }


def _owner_body(manifest: dict[str, Any]) -> tuple[str, str]:
    if manifest.get("schema") != _MANIFEST:
        raise ValueError("terminal owner comment requires legacy manifest")
    raw = tx._canonical_record(manifest)
    digest = _hash(raw)
    body = (
        "<!-- cooperative-terminal-owner-authorization-v1 -->\n"
        + _OWNER_STATEMENT
        + "\n\nEvidence SHA256: "
        + digest
        + "\n\n```json\n"
        + raw.decode()
        + "\n```"
    )
    return body, digest


def render_terminal_owner_authorization(
    plan: TerminalRegistryCandidate,
    *,
    candidate_oid: str,
    implementation: dict[str, Any],
) -> tuple[str, str]:
    """Render exact proposed owner comment and evidence digest; no authorization."""
    _plan_observation(plan)
    return _owner_body(_manifest(plan.history_message, candidate_oid, implementation))


def terminal_task_policy_evidence_sha256(
    plan: TerminalRegistryCandidate,
    *,
    candidate_oid: str,
    implementation: dict[str, Any],
) -> str:
    """Pin the exact reviewed machine proposal without a human approval statement."""
    _plan_observation(plan)
    manifest = _manifest(
        plan.history_message, candidate_oid, implementation, autonomous=True
    )
    return _hash(tx._canonical_record(manifest))


def _ref_variables(obs: dict[str, Any], before: str, after: str) -> dict[str, Any]:
    affected = obs["affected_refs"]
    if (
        type(affected) is not dict
        or not 2 <= len(affected) <= 32
        or any(
            not _agent_branch(name) or not name.endswith("-" + OWNER_LOGIN)
            for name in affected
        )
    ):
        raise ValueError("terminal affected ref roster differs")
    old = _object(obs["previous_status"], "terminal status")
    if (
        old["owner"] != OWNER_LOGIN
        or affected.get(old["lease_branch"]) != old["head_sha"]
    ):
        raise ValueError("terminal current lease guard differs")
    main = _sha(obs["main_sha"], "terminal main")
    rows = [("refs/heads/main", main, main)]
    for branch, head in sorted(affected.items()):
        oid = _sha(head, "terminal guarded HEAD")
        rows.append(("refs/heads/" + branch, oid, oid))
    rows.append((REGISTRY_REF, before, after))
    return {
        "input": {
            "repositoryId": REPOSITORY_NODE_ID,
            "clientMutationId": f"coordination-terminal:{before}:{after}",
            "refUpdates": [
                {"name": name, "beforeOid": a, "afterOid": b, "force": False}
                for name, a, b in rows
            ],
        }
    }


def _intent(
    message: str,
    candidate: str,
    implementation: dict[str, Any],
    owner_comment_id: int | None,
) -> dict[str, Any]:
    _, obs = _witness(message)
    autonomous = owner_comment_id is None
    manifest = _manifest(message, candidate, implementation, autonomous=autonomous)
    if autonomous:
        digest = _hash(tx._canonical_record(manifest))
        body_digest = None
    else:
        body, digest = _owner_body(manifest)
        body_digest = _hash(body.encode())
    before, after = manifest["before_oid"], manifest["candidate_oid"]
    return {
        "schema": _POLICY_INTENT_SCHEMA if autonomous else _SCHEMA,
        "before_oid": before,
        "candidate_oid": after,
        "manifest": manifest,
        "evidence_sha256": digest,
        "owner_comment_id": (
            None
            if autonomous
            else core._positive(owner_comment_id, "terminal owner comment")
        ),
        "owner_body_sha256": body_digest,
        "history_message": message,
        "comment_id": core._positive(obs["comment_id"], "terminal projection comment"),
        "ref_update_variables": _ref_variables(obs, before, after),
    }


def _read_terminal_journal(
    directory: int, name: str, *, expected: dict[str, Any] | None = None
) -> tuple[list[dict[str, Any]], str]:
    match = _NAME.fullmatch(name)
    if match is None:
        raise ValueError("terminal journal filename differs")
    rows, digest = _read_projection_journal(directory, name, stages=tx._STAGES)
    intent = _object(rows[0].get("intent"), "terminal journal intent")
    _native_json(intent)
    manifest = _object(intent.get("manifest"), "terminal manifest")
    reconstructed = _intent(
        _message(intent.get("history_message")),
        _sha(intent.get("candidate_oid"), "terminal journal candidate"),
        _object(manifest.get("implementation"), "terminal journal implementation"),
        intent.get("owner_comment_id"),
    )
    if (
        intent["before_oid"] != match.group(1)
        or tx._canonical_record(reconstructed) != tx._canonical_record(intent)
        or (
            expected is not None
            and tx._canonical_record(expected) != tx._canonical_record(intent)
        )
    ):
        raise ValueError("terminal journal intent differs")
    _, obs = _witness(intent["history_message"])
    minimum = _merge_time(obs["merged_at"]) + 1_000_000
    for row in rows:
        when = row.get("observed_at_us")
        if (
            set(row) != {"stage", "intent", "observed_at_us"}
            or type(when) is not int
            or when < minimum
            or tx._canonical_record(row["intent"]) != tx._canonical_record(intent)
        ):
            raise ValueError("terminal journal stage or clock differs")
        minimum = when
    return rows, digest


def _terminal_readback_name(before: str) -> str:
    return f"terminal-readback-{_sha(before, 'terminal readback before')}.jsonl"


def _ack_manifest(
    *,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_evidence_sha256: str,
    expected_journal_sha256: str,
    expected_main_sha: str,
) -> dict[str, Any]:
    before = _sha(expected_before_oid, "terminal readback before")
    after = _sha(expected_candidate_oid, "terminal readback candidate")
    if before == after:
        raise ValueError("terminal readback candidate differs")
    return {
        "schema": "cooperative_terminal_ack_readback_authorization_v1",
        "repository": REPOSITORY,
        "before_oid": before,
        "candidate_oid": after,
        "original_terminal_evidence_sha256": core._digest_pin(
            expected_evidence_sha256, "terminal original owner evidence"
        ),
        "original_journal_sha256": core._digest_pin(
            expected_journal_sha256, "terminal original journal"
        ),
        "main_sha": _sha(expected_main_sha, "terminal readback main"),
        "owner_statement": _READBACK_STATEMENT,
    }


def _outcome_manifest(
    *,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_evidence_sha256: str,
    expected_journal_sha256: str,
    expected_main_sha: str,
) -> dict[str, Any]:
    return {
        **_ack_manifest(
            expected_before_oid=expected_before_oid,
            expected_candidate_oid=expected_candidate_oid,
            expected_evidence_sha256=expected_evidence_sha256,
            expected_journal_sha256=expected_journal_sha256,
            expected_main_sha=expected_main_sha,
        ),
        "schema": "cooperative_terminal_observed_outcome_authorization_v1",
        "original_journal_stage": _OUTCOME_STAGE,
        "observed_state": "AFTER_OBSERVED_UNATTRIBUTED",
        "owner_statement": _OUTCOME_STATEMENT,
    }


def _projection_repair_manifest(
    *,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_evidence_sha256: str,
    expected_journal_sha256: str,
    expected_main_sha: str,
    expected_journal_stage: str,
) -> dict[str, Any]:
    if (
        type(expected_journal_stage) is not str
        or expected_journal_stage not in _REPAIR_SOURCE_STAGES
    ):
        raise ValueError(
            "terminal repair requires a journal before projection dispatch"
        )
    return {
        **_ack_manifest(
            expected_before_oid=expected_before_oid,
            expected_candidate_oid=expected_candidate_oid,
            expected_evidence_sha256=expected_evidence_sha256,
            expected_journal_sha256=expected_journal_sha256,
            expected_main_sha=expected_main_sha,
        ),
        "schema": "cooperative_terminal_projection_repair_authorization_v1",
        "original_journal_stage": expected_journal_stage,
        "observed_state": "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD",
        "owner_statement": _REPAIR_STATEMENT,
    }


def render_terminal_projection_repair_authorization(
    *,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_evidence_sha256: str,
    expected_journal_sha256: str,
    expected_main_sha: str,
    expected_journal_stage: str,
) -> str:
    """Render the distinct one-PATCH recovery proposal; no authorization."""
    return _readback_body(
        _projection_repair_manifest(
            expected_before_oid=expected_before_oid,
            expected_candidate_oid=expected_candidate_oid,
            expected_evidence_sha256=expected_evidence_sha256,
            expected_journal_sha256=expected_journal_sha256,
            expected_main_sha=expected_main_sha,
            expected_journal_stage=expected_journal_stage,
        )
    )


def _fresh_repair_manifest(
    *,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_evidence_sha256: str,
    expected_journal_sha256: str,
    expected_main_sha: str,
    expected_journal_stage: str,
    historical_main_sha: str,
    fresh_inventory_sha256: str,
    preserved_journals_sha256: str,
    implementation: dict[str, Any],
    original_integration_evidence_sha256: str | None = None,
    refreshed_integration_evidence_sha256: str | None = None,
    autonomous: bool = False,
) -> dict[str, Any]:
    if (original_integration_evidence_sha256 is None) != (
        refreshed_integration_evidence_sha256 is None
    ):
        raise ValueError("refreshed integration digest pair required")
    rebound = original_integration_evidence_sha256 is not None
    if autonomous and not rebound:
        raise ValueError("autonomous repair requires semantic observation")
    base = _projection_repair_manifest(
        expected_before_oid=expected_before_oid,
        expected_candidate_oid=expected_candidate_oid,
        expected_evidence_sha256=expected_evidence_sha256,
        expected_journal_sha256=expected_journal_sha256,
        expected_main_sha=expected_main_sha,
        expected_journal_stage=expected_journal_stage,
    )
    _native_json(implementation)
    chain, _ = core._implementation_review_chain(implementation)
    if chain[-1]["merge_sha"] != base["main_sha"]:
        raise ValueError("refreshed repair implementation must end at current main")
    if autonomous:
        base.pop("owner_statement")
    return {
        **base,
        "schema": (
            _AUTONOMOUS_REPAIR_SCHEMA
            if autonomous
            else _REBOUND_REPAIR_SCHEMA
            if rebound
            else _FRESH_REPAIR_SCHEMA
        ),
        "historical_main_sha": _sha(historical_main_sha, "historical terminal main"),
        "fresh_inventory_sha256": core._digest_pin(
            fresh_inventory_sha256, "refreshed repair inventory"
        ),
        "preserved_journals_sha256": core._digest_pin(
            preserved_journals_sha256, "refreshed repair preserved journals"
        ),
        "implementation": deepcopy(implementation),
        **(
            {
                "original_integration_evidence_sha256": core._digest_pin(
                    original_integration_evidence_sha256,
                    "original historical integration",
                ),
                "refreshed_integration_evidence_sha256": core._digest_pin(
                    refreshed_integration_evidence_sha256,
                    "refreshed historical integration",
                ),
            }
            if rebound
            else {}
        ),
        **(
            {"execution_policy": _AUTONOMOUS_POLICY}
            if autonomous
            else {
                "owner_statement": (
                    _FRESH_REPAIR_STATEMENT + _REBOUND_EVIDENCE_STATEMENT
                    if rebound
                    else _FRESH_REPAIR_STATEMENT
                )
            }
        ),
    }


_FRESH_OBSERVATION_FIELDS = {
    "schema",
    "repository",
    "state",
    "before_oid",
    "candidate_oid",
    "journal_sha256",
    "journal_stage",
    "original_evidence_sha256",
    "original_owner_comment_id",
    "original_history_sha256",
    "historical_main_sha",
    "current_main_sha",
    "original_inventory_sha256",
    "fresh_inventory_sha256",
    "fresh_inventory",
    "preserved_journals_sha256",
    "original_inventory_matches",
    "affected_refs",
    "historical_pr_sha256",
    "workflow_history_sha256",
    "integration_evidence_sha256",
    "fresh_inventory_observed",
    "current_implementation_reviewed",
    "fresh_owner_acceptance_established",
    "current_material_reconciled",
    "terminal_dispatch_authorized",
    "remote_writes",
    "binding_sha256",
    *_FLAGS,
}
_FRESH_REPAIR_FIELDS = {
    "schema",
    "repository",
    "before_oid",
    "candidate_oid",
    "original_terminal_evidence_sha256",
    "original_journal_sha256",
    "main_sha",
    "owner_statement",
    "original_journal_stage",
    "observed_state",
    "historical_main_sha",
    "fresh_inventory_sha256",
    "preserved_journals_sha256",
    "implementation",
}


def _fresh_manifest_from_observation(
    observation: dict[str, Any],
    implementation: dict[str, Any],
    *,
    autonomous: bool = False,
) -> dict[str, Any]:
    _native_json(observation)
    rebound = (
        type(observation) is dict
        and observation.get("schema") == "terminal_repair_fresh_material_observation_v2"
    )
    if autonomous and not rebound:
        raise ValueError("autonomous repair requires semantic observation")
    core._mapping(
        observation,
        _FRESH_OBSERVATION_FIELDS
        | ({"refreshed_integration_evidence_sha256"} if rebound else set()),
        "refreshed repair observation",
    )
    if (
        observation.get("schema")
        not in (
            "terminal_repair_fresh_material_observation_v1",
            "terminal_repair_fresh_material_observation_v2",
        )
        or observation.get("repository") != REPOSITORY
        or observation.get("state") != "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
        or observation.get("fresh_inventory_observed") is not True
        or any(
            observation.get(key) is not False
            for key in (
                *tuple(_FLAGS),
                "current_implementation_reviewed",
                "fresh_owner_acceptance_established",
                "current_material_reconciled",
                "terminal_dispatch_authorized",
                "remote_writes",
            )
        )
        or type(observation.get("fresh_inventory")) is not dict
        or observation["fresh_inventory"].get("main_sha")
        != observation["current_main_sha"]
        or type(observation["original_inventory_matches"]) is not bool
        or core._digest(observation["fresh_inventory"])
        != observation.get("fresh_inventory_sha256")
        or core._digest(
            {
                key: value
                for key, value in observation.items()
                if key != "binding_sha256"
            }
        )
        != observation.get("binding_sha256")
    ):
        raise ValueError("refreshed repair observation differs")
    return _fresh_repair_manifest(
        expected_before_oid=observation["before_oid"],
        expected_candidate_oid=observation["candidate_oid"],
        expected_evidence_sha256=observation["original_evidence_sha256"],
        expected_journal_sha256=observation["journal_sha256"],
        expected_main_sha=observation["current_main_sha"],
        expected_journal_stage=observation["journal_stage"],
        historical_main_sha=observation["historical_main_sha"],
        fresh_inventory_sha256=observation["fresh_inventory_sha256"],
        preserved_journals_sha256=observation["preserved_journals_sha256"],
        implementation=implementation,
        autonomous=autonomous,
        **(
            {
                "original_integration_evidence_sha256": core._digest_pin(
                    observation["integration_evidence_sha256"],
                    "original integration evidence",
                ),
                "refreshed_integration_evidence_sha256": core._digest_pin(
                    observation["refreshed_integration_evidence_sha256"],
                    "refreshed integration evidence",
                ),
            }
            if rebound
            else {}
        ),
    )


def render_refreshed_terminal_projection_repair_authorization(
    observation: dict[str, Any], *, implementation: dict[str, Any]
) -> str:
    """Render a new owner proposal, never approval or dispatch authority."""
    return _readback_body(_fresh_manifest_from_observation(observation, implementation))


def _validated_fresh_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    _native_json(manifest)
    rebound = (
        type(manifest) is dict and manifest.get("schema") in _SEMANTIC_REPAIR_SCHEMAS
    )
    autonomous = (
        type(manifest) is dict and manifest.get("schema") == _AUTONOMOUS_REPAIR_SCHEMA
    )
    fields = (
        _FRESH_REPAIR_FIELDS - {"owner_statement"} | {"execution_policy"}
        if autonomous
        else _FRESH_REPAIR_FIELDS
    )
    core._mapping(
        manifest,
        fields
        | (
            {
                "original_integration_evidence_sha256",
                "refreshed_integration_evidence_sha256",
            }
            if rebound
            else set()
        ),
        "refreshed repair manifest",
    )
    expected = _fresh_repair_manifest(
        expected_before_oid=manifest["before_oid"],
        expected_candidate_oid=manifest["candidate_oid"],
        expected_evidence_sha256=manifest["original_terminal_evidence_sha256"],
        expected_journal_sha256=manifest["original_journal_sha256"],
        expected_main_sha=manifest["main_sha"],
        expected_journal_stage=manifest["original_journal_stage"],
        historical_main_sha=manifest["historical_main_sha"],
        fresh_inventory_sha256=manifest["fresh_inventory_sha256"],
        preserved_journals_sha256=manifest["preserved_journals_sha256"],
        implementation=manifest["implementation"],
        autonomous=autonomous,
        **(
            {
                "original_integration_evidence_sha256": core._digest_pin(
                    manifest["original_integration_evidence_sha256"],
                    "original integration evidence",
                ),
                "refreshed_integration_evidence_sha256": core._digest_pin(
                    manifest["refreshed_integration_evidence_sha256"],
                    "refreshed integration evidence",
                ),
            }
            if rebound
            else {}
        ),
    )
    if tx._canonical_record(expected) != tx._canonical_record(manifest):
        raise ValueError("refreshed repair authorization differs")
    return expected


def _fresh_manifest_from_original(
    original: tuple[list[dict[str, Any]], str],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    validated = _validated_fresh_manifest(manifest)
    old = _repair_manifest_from_original(original)
    if validated["historical_main_sha"] != old["main_sha"] or any(
        validated[key] != old[key]
        for key in (
            "before_oid",
            "candidate_oid",
            "original_terminal_evidence_sha256",
            "original_journal_sha256",
            "original_journal_stage",
            "observed_state",
        )
    ):
        raise ValueError("refreshed repair manifest differs from original journal")
    if validated["schema"] in _SEMANTIC_REPAIR_SCHEMAS:
        _, obs = _witness(original[0][0]["intent"]["history_message"])
        if (
            validated["original_integration_evidence_sha256"]
            != obs["integration_evidence_sha256"]
        ):
            raise ValueError("refreshed repair original integration digest differs")
    return validated


def _fresh_repair_readback_manifest(
    manifest: dict[str, Any],
    *,
    expected_repair_sha256: str,
    expected_repair_stage: str,
) -> dict[str, Any]:
    if (
        type(manifest) is not dict
        or manifest.get("schema") not in _REFRESHED_REPAIR_SCHEMAS
        or type(expected_repair_stage) is not str
        or expected_repair_stage not in _REPAIR_STAGES[1:3]
    ):
        raise ValueError("refreshed readback requires an interrupted refreshed repair")
    expected = _validated_fresh_manifest(manifest)
    autonomous = expected["schema"] == _AUTONOMOUS_REPAIR_SCHEMA
    rebound = expected["schema"] in _SEMANTIC_REPAIR_SCHEMAS
    return {
        **expected,
        "schema": (
            _AUTONOMOUS_READBACK_SCHEMA
            if autonomous
            else _REBOUND_READBACK_SCHEMA
            if rebound
            else _FRESH_READBACK_SCHEMA
        ),
        "repair_journal_sha256": core._digest_pin(
            expected_repair_sha256, "refreshed repair journal"
        ),
        "repair_journal_stage": expected_repair_stage,
        "observed_state": "AFTER_OBSERVED_UNATTRIBUTED",
        **(
            {}
            if autonomous
            else {
                "owner_statement": (
                    _FRESH_READBACK_STATEMENT + _REBOUND_EVIDENCE_STATEMENT
                    if rebound
                    else _FRESH_READBACK_STATEMENT
                )
            }
        ),
    }


def render_refreshed_terminal_repair_readback_authorization(
    manifest: dict[str, Any],
    *,
    expected_repair_sha256: str,
    expected_repair_stage: str,
) -> str:
    """Render a distinct local readback proposal for an interrupted v2 repair."""
    return _readback_body(
        _fresh_repair_readback_manifest(
            manifest,
            expected_repair_sha256=expected_repair_sha256,
            expected_repair_stage=expected_repair_stage,
        )
    )


def _repair_readback_name(before: str) -> str:
    return f"terminal-repair-readback-{_sha(before, 'terminal repair readback before')}.jsonl"


def _repair_readback_manifest(
    *,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_evidence_sha256: str,
    expected_journal_sha256: str,
    expected_main_sha: str,
    expected_journal_stage: str,
    expected_repair_sha256: str,
    expected_repair_stage: str,
) -> dict[str, Any]:
    if (
        type(expected_repair_stage) is not str
        or expected_repair_stage not in _REPAIR_STAGES[1:3]
    ):
        raise ValueError(
            "terminal repair readback requires an interrupted repair after dispatch intent"
        )
    return {
        **_projection_repair_manifest(
            expected_before_oid=expected_before_oid,
            expected_candidate_oid=expected_candidate_oid,
            expected_evidence_sha256=expected_evidence_sha256,
            expected_journal_sha256=expected_journal_sha256,
            expected_main_sha=expected_main_sha,
            expected_journal_stage=expected_journal_stage,
        ),
        "schema": "cooperative_terminal_repair_readback_authorization_v1",
        "repair_journal_sha256": core._digest_pin(
            expected_repair_sha256, "terminal repair journal"
        ),
        "repair_journal_stage": expected_repair_stage,
        "observed_state": "AFTER_OBSERVED_UNATTRIBUTED",
        "owner_statement": _REPAIR_READBACK_STATEMENT,
    }


def render_terminal_repair_readback_authorization(
    *,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_evidence_sha256: str,
    expected_journal_sha256: str,
    expected_main_sha: str,
    expected_journal_stage: str,
    expected_repair_sha256: str,
    expected_repair_stage: str,
) -> str:
    """Render a distinct local-only after-image authorization, not a grant."""
    return _readback_body(
        _repair_readback_manifest(
            expected_before_oid=expected_before_oid,
            expected_candidate_oid=expected_candidate_oid,
            expected_evidence_sha256=expected_evidence_sha256,
            expected_journal_sha256=expected_journal_sha256,
            expected_main_sha=expected_main_sha,
            expected_journal_stage=expected_journal_stage,
            expected_repair_sha256=expected_repair_sha256,
            expected_repair_stage=expected_repair_stage,
        )
    )


def _readback_body(manifest: dict[str, Any]) -> str:
    raw = tx._canonical_record(manifest)
    if manifest["schema"] == "cooperative_terminal_ack_readback_authorization_v1":
        marker, statement = (
            "cooperative-terminal-ack-readback-authorization-v1",
            _READBACK_STATEMENT,
        )
    elif manifest["schema"] == "cooperative_terminal_observed_outcome_authorization_v1":
        marker, statement = (
            "cooperative-terminal-observed-outcome-authorization-v1",
            _OUTCOME_STATEMENT,
        )
    elif (
        manifest["schema"] == "cooperative_terminal_projection_repair_authorization_v1"
    ):
        marker, statement = (
            "cooperative-terminal-projection-repair-authorization-v1",
            _REPAIR_STATEMENT,
        )
    elif manifest["schema"] == "cooperative_terminal_repair_readback_authorization_v1":
        marker, statement = (
            "cooperative-terminal-repair-readback-authorization-v1",
            _REPAIR_READBACK_STATEMENT,
        )
    elif manifest["schema"] == _FRESH_REPAIR_SCHEMA:
        marker, statement = (
            "cooperative-terminal-projection-repair-authorization-v2",
            _FRESH_REPAIR_STATEMENT,
        )
    elif manifest["schema"] == _FRESH_READBACK_SCHEMA:
        marker, statement = (
            "cooperative-terminal-repair-readback-authorization-v2",
            _FRESH_READBACK_STATEMENT,
        )
    elif manifest["schema"] == _REBOUND_REPAIR_SCHEMA:
        marker, statement = (
            "cooperative-terminal-projection-repair-authorization-v3",
            _FRESH_REPAIR_STATEMENT + _REBOUND_EVIDENCE_STATEMENT,
        )
    elif manifest["schema"] == _REBOUND_READBACK_SCHEMA:
        marker, statement = (
            "cooperative-terminal-repair-readback-authorization-v3",
            _FRESH_READBACK_STATEMENT + _REBOUND_EVIDENCE_STATEMENT,
        )
    else:
        raise ValueError("terminal readback authorization schema differs")
    return (
        f"<!-- {marker} -->\n"
        + statement
        + "\n\nEvidence SHA256: "
        + _hash(raw)
        + "\n\n"
        + raw.decode()
    )


def render_terminal_ack_readback_authorization(
    *,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_evidence_sha256: str,
    expected_journal_sha256: str,
    expected_main_sha: str,
) -> str:
    """Render proposed authorization for local ACK readback only, not a grant."""
    return _readback_body(
        _ack_manifest(
            expected_before_oid=expected_before_oid,
            expected_candidate_oid=expected_candidate_oid,
            expected_evidence_sha256=expected_evidence_sha256,
            expected_journal_sha256=expected_journal_sha256,
            expected_main_sha=expected_main_sha,
        )
    )


def render_terminal_observed_outcome_authorization(
    *,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_evidence_sha256: str,
    expected_journal_sha256: str,
    expected_main_sha: str,
) -> str:
    """Render a proposed outcome-only authorization, not an ACK or a grant."""
    return _readback_body(
        _outcome_manifest(
            expected_before_oid=expected_before_oid,
            expected_candidate_oid=expected_candidate_oid,
            expected_evidence_sha256=expected_evidence_sha256,
            expected_journal_sha256=expected_journal_sha256,
            expected_main_sha=expected_main_sha,
        )
    )


def _original_readback_policy_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Bind machine policy without inventing a human approval statement."""
    schema = {
        "cooperative_terminal_ack_readback_authorization_v1": _AUTONOMOUS_ACK_SCHEMA,
        "cooperative_terminal_observed_outcome_authorization_v1": _AUTONOMOUS_OUTCOME_SCHEMA,
    }[manifest["schema"]]
    return {
        **{key: value for key, value in manifest.items() if key != "owner_statement"},
        "schema": schema,
        "execution_policy": _AUTONOMOUS_ORIGINAL_READBACK_POLICY,
    }


def _readback_manifest_from_original(
    original: tuple[list[dict[str, Any]], str],
    *,
    observed_outcome: bool,
    autonomous: bool = False,
) -> dict[str, Any]:
    rows, digest = original
    expected_stage = _OUTCOME_STAGE if observed_outcome else _ACK_STAGE
    if rows[-1]["stage"] != expected_stage:
        if observed_outcome:
            raise ValueError(
                "outcome readback requires exact terminal projection dispatch intent"
            )
        raise ValueError("readback requires exact durable terminal projection ACK")
    intent = rows[0]["intent"]
    render = _outcome_manifest if observed_outcome else _ack_manifest
    manifest = render(
        expected_before_oid=intent["before_oid"],
        expected_candidate_oid=intent["candidate_oid"],
        expected_evidence_sha256=intent["evidence_sha256"],
        expected_journal_sha256=digest,
        expected_main_sha=intent["manifest"]["main_sha"],
    )
    return _original_readback_policy_manifest(manifest) if autonomous else manifest


def _ack_rollover(
    directory: int, intent: dict[str, Any], owner_comment_id: int | None
) -> tuple[list[dict[str, Any]], str, tuple[int, ...]]:
    _, obs = _witness(intent["history_message"])
    original = tx._read_journal(
        directory,
        f"rollover-{obs['rollover_before_oid']}.jsonl",
        expected=None,
        schema=core._SCHEMA,
    )
    old_owner = tx._cooperative_journal_owner_comment(
        original[0][0]["intent"]["owner_authorization"]
    )
    if (
        original[1] != obs["rollover_journal_sha256"]
        or original[0][-1]["stage"] != "VERIFIED"
        or (old_owner is not None and intent["owner_comment_id"] == old_owner)
        or (
            owner_comment_id is not None
            and owner_comment_id in (intent["owner_comment_id"], old_owner)
        )
    ):
        raise ValueError(
            "terminal ACK readback requires preserved rollover and distinct owner approval"
        )
    return original


def _readback_receipt(
    directory: int,
    original: tuple[list[dict[str, Any]], str],
    owner_comment_id: object,
    verified_at_us: object,
    *,
    autonomous: bool = False,
) -> dict[str, Any]:
    # Determine the receipt kind from the original immutable journal, never
    # from a caller-supplied flag or a potentially altered receipt.
    observed_outcome = original[0][-1]["stage"] == _OUTCOME_STAGE
    manifest = _readback_manifest_from_original(
        original,
        observed_outcome=observed_outcome,
        autonomous=autonomous,
    )
    comment = _recovery_comment(manifest, owner_comment_id)
    _ack_rollover(directory, original[0][0]["intent"], comment)
    when = core._positive(verified_at_us, "terminal ACK readback time")
    if when < original[0][-1]["observed_at_us"]:
        raise ValueError("terminal ACK readback clock regressed")
    return {
        **_FLAGS,
        "schema": (
            f"cooperative_terminal_observed_outcome_v{2 if autonomous else 1}"
            if observed_outcome
            else f"cooperative_terminal_ack_readback_v{2 if autonomous else 1}"
        ),
        **(
            {
                "owner_authorization_observed": False,
                "projection_ack_observed": not observed_outcome,
                "write_attribution_verified": False,
            }
            if autonomous
            else {}
        ),
        "terminal_ack_readback_verified": not observed_outcome,
        **(
            {
                "terminal_outcome_readback_verified": True,
                "write_attribution_verified": False,
                "projection_ack_observed": False,
            }
            if observed_outcome
            else {}
        ),
        "remote_writes": False,
        "original_journal_sha256": original[1],
        "manifest": manifest,
        "evidence_sha256": _hash(tx._canonical_record(manifest)),
        "owner_comment_id": comment,
        "verified_at_us": when,
    }


def _repair_manifest_from_original(
    original: tuple[list[dict[str, Any]], str],
) -> dict[str, Any]:
    rows, digest = original
    intent = rows[0]["intent"]
    return _projection_repair_manifest(
        expected_before_oid=intent["before_oid"],
        expected_candidate_oid=intent["candidate_oid"],
        expected_evidence_sha256=intent["evidence_sha256"],
        expected_journal_sha256=digest,
        expected_main_sha=intent["manifest"]["main_sha"],
        expected_journal_stage=rows[-1]["stage"],
    )


def _recovery_comment(manifest: dict[str, Any], value: object) -> int | None:
    if manifest["schema"] in _AUTONOMOUS_SCHEMAS:
        if value is not None:
            raise ValueError("autonomous recovery cannot claim a new owner comment")
        return None
    return core._positive(value, "terminal recovery owner comment")


def _repair_intent(
    directory: int,
    original: tuple[list[dict[str, Any]], str],
    owner_comment_id: object,
    *,
    refreshed_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest = (
        _repair_manifest_from_original(original)
        if refreshed_manifest is None
        else _fresh_manifest_from_original(original, refreshed_manifest)
    )
    comment = _recovery_comment(manifest, owner_comment_id)
    old = original[0][0]["intent"]
    _ack_rollover(directory, old, comment)
    return {
        "manifest": manifest,
        "evidence_sha256": _hash(tx._canonical_record(manifest)),
        "owner_comment_id": comment,
        "owner_body_sha256": (
            _hash(_readback_body(manifest).encode()) if comment is not None else None
        ),
        "comment_id": old["comment_id"],
    }


def _repair_stage_row(
    stage: str,
    intent: dict[str, Any],
    observed_at_us: int,
) -> dict[str, Any]:
    if stage not in _REPAIR_STAGES:
        raise ValueError("terminal repair stage differs")
    row = {"stage": stage, "intent": intent, "observed_at_us": observed_at_us}
    if stage in _REPAIR_STAGES[2:]:
        row["acknowledged_comment_id"] = intent["comment_id"]
    if stage == _REPAIR_STAGES[-1]:
        manifest = intent["manifest"]
        row["receipt"] = {
            **_FLAGS,
            "schema": (
                "cooperative_terminal_projection_repair_v4"
                if manifest["schema"] == _AUTONOMOUS_REPAIR_SCHEMA
                else "cooperative_terminal_projection_repair_v3"
                if manifest["schema"] == _REBOUND_REPAIR_SCHEMA
                else "cooperative_terminal_projection_repair_v2"
                if manifest["schema"] == _FRESH_REPAIR_SCHEMA
                else "cooperative_terminal_projection_repair_v1"
            ),
            **(
                {"owner_authorization_observed": False}
                if manifest["schema"] == _AUTONOMOUS_REPAIR_SCHEMA
                else {}
            ),
            "terminal_projection_repair_verified": True,
            "terminal_ack_readback_verified": False,
            "terminal_outcome_readback_verified": False,
            "projection_ack_observed": True,
            "original_ref_ack_observed": manifest["original_journal_stage"]
            != "REF-DISPATCH-INTENT",
            "registry_cas_dispatched": False,
            "write_attribution_verified": False,
            "remote_writes": True,
            "original_journal_sha256": manifest["original_journal_sha256"],
            **intent,
            "verified_at_us": observed_at_us,
        }
    return row


def _read_terminal_repair(
    directory: int,
    original: tuple[list[dict[str, Any]], str],
    *,
    require_verified: bool,
) -> tuple[list[dict[str, Any]], str]:
    name = _terminal_readback_name(original[0][0]["intent"]["before_oid"])
    rows, digest = _read_projection_journal(directory, name, stages=_REPAIR_STAGES)
    intent = _object(rows[0].get("intent"), "terminal repair intent")
    manifest = _object(intent.get("manifest"), "terminal repair manifest")
    expected = _repair_intent(
        directory,
        original,
        intent.get("owner_comment_id"),
        refreshed_manifest=manifest
        if manifest.get("schema") in _REFRESHED_REPAIR_SCHEMAS
        else None,
    )
    minimum = original[0][-1]["observed_at_us"]
    for row in rows:
        when = core._positive(
            row.get("observed_at_us"), "terminal repair observation time"
        )
        if when < minimum or tx._canonical_record(row) != tx._canonical_record(
            _repair_stage_row(row["stage"], expected, when)
        ):
            raise ValueError("terminal repair journal stage, receipt or clock differs")
        minimum = when
    if require_verified and rows[-1]["stage"] != _REPAIR_STAGES[-1]:
        raise ValueError("terminal repair is not durably verified")
    return rows, digest


def _repair_readback_manifest_from_journals(
    original: tuple[list[dict[str, Any]], str],
    repair: tuple[list[dict[str, Any]], str],
) -> dict[str, Any]:
    intent = original[0][0]["intent"]
    repair_manifest = repair[0][0]["intent"]["manifest"]
    if repair_manifest.get("schema") in _REFRESHED_REPAIR_SCHEMAS:
        return _fresh_repair_readback_manifest(
            _fresh_manifest_from_original(original, repair_manifest),
            expected_repair_sha256=repair[1],
            expected_repair_stage=repair[0][-1]["stage"],
        )
    return _repair_readback_manifest(
        expected_before_oid=intent["before_oid"],
        expected_candidate_oid=intent["candidate_oid"],
        expected_evidence_sha256=intent["evidence_sha256"],
        expected_journal_sha256=original[1],
        expected_main_sha=intent["manifest"]["main_sha"],
        expected_journal_stage=original[0][-1]["stage"],
        expected_repair_sha256=repair[1],
        expected_repair_stage=repair[0][-1]["stage"],
    )


def _repair_readback_receipt(
    directory: int,
    original: tuple[list[dict[str, Any]], str],
    repair: tuple[list[dict[str, Any]], str],
    owner_comment_id: object,
    verified_at_us: object,
) -> dict[str, Any]:
    manifest = _repair_readback_manifest_from_journals(original, repair)
    comment = _recovery_comment(manifest, owner_comment_id)
    if comment is not None and comment == repair[0][0]["intent"]["owner_comment_id"]:
        raise ValueError("terminal repair readback requires a distinct owner approval")
    _ack_rollover(directory, original[0][0]["intent"], comment)
    when = core._positive(verified_at_us, "terminal repair readback time")
    if when < repair[0][-1]["observed_at_us"]:
        raise ValueError("terminal repair readback clock regressed")
    return {
        **_FLAGS,
        "schema": (
            "cooperative_terminal_repair_readback_v4"
            if manifest["schema"] == _AUTONOMOUS_READBACK_SCHEMA
            else "cooperative_terminal_repair_readback_v3"
            if manifest["schema"] == _REBOUND_READBACK_SCHEMA
            else "cooperative_terminal_repair_readback_v2"
            if manifest["schema"] == _FRESH_READBACK_SCHEMA
            else "cooperative_terminal_repair_readback_v1"
        ),
        **(
            {"owner_authorization_observed": False}
            if manifest["schema"] == _AUTONOMOUS_READBACK_SCHEMA
            else {}
        ),
        "terminal_repair_readback_verified": True,
        "terminal_projection_repair_verified": False,
        "terminal_ack_readback_verified": False,
        "terminal_outcome_readback_verified": False,
        "projection_ack_observed": repair[0][-1]["stage"] == _REPAIR_STAGES[2],
        "original_ref_ack_observed": original[0][-1]["stage"] != "REF-DISPATCH-INTENT",
        "write_attribution_verified": False,
        "registry_cas_dispatched": False,
        "remote_writes": False,
        "original_journal_sha256": original[1],
        "manifest": manifest,
        "evidence_sha256": _hash(tx._canonical_record(manifest)),
        "owner_comment_id": comment,
        "verified_at_us": when,
    }


def _read_repair_readback(
    directory: int,
    original: tuple[list[dict[str, Any]], str],
    repair: tuple[list[dict[str, Any]], str],
) -> tuple[dict[str, Any], str]:
    name = _repair_readback_name(original[0][0]["intent"]["before_oid"])
    rows, digest = _read_projection_journal(directory, name, stages=_READBACK_STAGES)
    if len(rows) != len(_READBACK_STAGES):
        raise ValueError("terminal repair readback is not durably verified")
    first = core._mapping(
        rows[0], {"stage", "proposal"}, "terminal repair readback PREPARED"
    )
    last = core._mapping(
        rows[1], {"stage", "receipt"}, "terminal repair readback VERIFIED"
    )
    proposal = _object(first["proposal"], "terminal repair readback proposal")
    receipt = _object(last["receipt"], "terminal repair readback receipt")
    expected = _repair_readback_receipt(
        directory,
        original,
        repair,
        receipt.get("owner_comment_id"),
        receipt.get("verified_at_us"),
    )
    expected_proposal = _repair_readback_receipt(
        directory,
        original,
        repair,
        expected["owner_comment_id"],
        proposal.get("verified_at_us"),
    )
    if (
        expected["verified_at_us"] < expected_proposal["verified_at_us"]
        or tx._canonical_record(first)
        != tx._canonical_record(
            {"stage": "READBACK-PREPARED", "proposal": expected_proposal}
        )
        or tx._canonical_record(last)
        != tx._canonical_record({"stage": "READBACK-VERIFIED", "receipt": expected})
    ):
        raise ValueError("terminal repair readback receipt differs")
    return expected, digest


def _read_terminal_readback(
    directory: int, original: tuple[list[dict[str, Any]], str]
) -> tuple[dict[str, Any], str]:
    if original[0][-1]["stage"] in _REPAIR_SOURCE_STAGES:
        repair = _read_terminal_repair(directory, original, require_verified=False)
        before = original[0][0]["intent"]["before_oid"]
        if _repair_readback_name(before) in os.listdir(directory):
            return _read_repair_readback(directory, original, repair)
        if repair[0][-1]["stage"] != _REPAIR_STAGES[-1]:
            raise ValueError("terminal repair is not durably verified")
        return repair[0][-1]["receipt"], repair[1]
    intent = original[0][0]["intent"]
    name = _terminal_readback_name(intent["before_oid"])
    rows, digest = _read_projection_journal(directory, name, stages=_READBACK_STAGES)
    if len(rows) != len(_READBACK_STAGES):
        raise ValueError("terminal ACK readback is not durably verified")
    first = core._mapping(
        rows[0], {"stage", "proposal"}, "terminal ACK readback PREPARED row"
    )
    last = core._mapping(
        rows[1], {"stage", "receipt"}, "terminal ACK readback VERIFIED row"
    )
    proposal = _object(first["proposal"], "terminal ACK readback proposal")
    receipt = _object(last["receipt"], "terminal ACK readback receipt")
    autonomous = receipt.get("schema") in (
        "cooperative_terminal_ack_readback_v2",
        "cooperative_terminal_observed_outcome_v2",
    )
    expected = _readback_receipt(
        directory,
        original,
        receipt.get("owner_comment_id"),
        receipt.get("verified_at_us"),
        autonomous=autonomous,
    )
    expected_proposal = _readback_receipt(
        directory,
        original,
        expected["owner_comment_id"],
        proposal.get("verified_at_us"),
        autonomous=autonomous,
    )
    if (
        expected["verified_at_us"] < expected_proposal["verified_at_us"]
        or tx._canonical_record(first)
        != tx._canonical_record(
            {"stage": "READBACK-PREPARED", "proposal": expected_proposal}
        )
        or tx._canonical_record(last)
        != tx._canonical_record({"stage": "READBACK-VERIFIED", "receipt": expected})
    ):
        raise ValueError("terminal ACK readback receipt differs")
    return expected, digest


def _require_no_unresolved_terminal(
    directory: int,
    *,
    pending_readback: tuple[str, str] | None = None,
    pending_repair_readback: tuple[str, str, str] | None = None,
) -> None:
    """Only a validated paired readback discharges the corresponding local hold."""
    names = set(os.listdir(directory))
    for name in sorted(names):
        if not (name.startswith("terminal-") and name.endswith(".jsonl")):
            continue
        final = _REPAIR_READBACK_NAME.fullmatch(name)
        if final is not None:
            before = final.group(1)
            if (
                f"terminal-{before}.jsonl" not in names
                or _terminal_readback_name(before) not in names
            ):
                raise ValueError(
                    "terminal repair readback lacks exact original and repair journals"
                )
            continue
        readback = _READBACK_NAME.fullmatch(name)
        if readback is not None:
            if f"terminal-{readback.group(1)}.jsonl" not in names:
                raise ValueError("terminal readback lacks exact original journal")
            continue
        original = _read_terminal_journal(directory, name)
        rows, _ = original
        stage = rows[-1]["stage"]
        before = rows[0]["intent"]["before_oid"]
        receipt = _terminal_readback_name(before)
        final_name = _repair_readback_name(before)
        if final_name in names and (
            stage not in _REPAIR_SOURCE_STAGES or receipt not in names
        ):
            raise ValueError("terminal repair readback source journal differs")
        if receipt in names:
            # The exemption is available only to a fresh separately approved
            # readback of the exact interrupted repair bytes, never a writer.
            if (
                pending_repair_readback is not None
                and pending_repair_readback[0] == name
            ):
                repair = _read_terminal_repair(
                    directory, original, require_verified=False
                )
                repair_stage = repair[0][-1]["stage"]
                if (
                    final_name in names
                    or repair_stage not in _REPAIR_STAGES[1:3]
                    or pending_repair_readback != (name, repair[1], repair_stage)
                ):
                    raise ValueError("terminal repair readback pending journal differs")
            else:
                _read_terminal_readback(directory, original)
        elif stage != "VERIFIED":
            # Only the separately approved resolution path uses this exact
            # exemption under the exclusive lock; normal writers never do.
            if stage not in (
                _ACK_STAGE,
                _OUTCOME_STAGE,
                *_REPAIR_SOURCE_STAGES,
            ) or pending_readback != (
                name,
                stage,
            ):
                raise ValueError("unresolved terminal journal; inspect without retry")


def _preserved_files(
    directory: int, *, exclude: str
) -> dict[str, tuple[tuple[int, ...], str]]:
    """Bind the private journal directory's existing file identities and bytes."""
    result = {}
    for name in sorted(os.listdir(directory)):
        if name == exclude:
            continue
        fd = os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
        )
        try:
            info = os.fstat(fd)
            identity = tx._file_identity(info)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.getuid()
                or info.st_mode & 0o077
                or info.st_nlink != 1
                or info.st_size > tx._MAX_JOURNAL
            ):
                raise ValueError(
                    "terminal prior journal file is not private and bounded"
                )
            with os.fdopen(fd, "rb", closefd=False) as stream:
                raw = stream.read(tx._MAX_JOURNAL + 1)
            if (
                len(raw) != info.st_size
                or tx._file_identity(os.fstat(fd)) != identity
                or tx._file_identity(
                    os.stat(name, dir_fd=directory, follow_symlinks=False)
                )
                != identity
            ):
                raise ValueError("terminal prior journal file changed")
            result[name] = (identity, _hash(raw))
        finally:
            os.close(fd)
    return result


def _observation_pins(
    obs: dict[str, Any], source: Path, directory: Path
) -> dict[str, Any]:
    return dict(
        task_id=obs["task_id"],
        epoch=obs["epoch"],
        expected_before_oid=obs["rollover_before_oid"],
        expected_registry_oid=obs["registry_oid"],
        expected_registry_root_oid=obs["registry_root_oid"],
        expected_rollover_journal_sha256=obs["rollover_journal_sha256"],
        expected_rollover_evidence_sha256=obs["rollover_evidence_sha256"],
        expected_main_sha=obs["main_sha"],
        source_repository=source,
        journal_directory=directory,
        merge_evidence=obs["merge_evidence"],
    )


def _task_status(obs: dict[str, Any], *, after: bool) -> TaskStatusRecord:
    return TaskStatusRecord(**obs["proposed_status" if after else "previous_status"])


# Terminal dispatch has its own reviewed introduction. Do not make it
# re-prove every rollover implementation successor since a different writer
# was introduced. The prior VERIFIED rollover/owner manifest remains an
# independent required proof, and current runtime and CI pins still apply.
_TERMINAL_ANCHOR_PATHS = frozenset(
    {
        "tools/github_coordination_terminal_transaction.py",
        "tools/github_coordination_terminal_history.py",
        "tools/github_coordination_terminal_observation.py",
        "tools/github_coordination_lease_history.py",
        "tools/github_coordination_rollover_transaction.py",
        "tools/github_coordination_partial_reconciliation.py",
    }
)


class _TerminalDispatchApi(_WriterApi):
    """Fixed owner reader with two exact single-use mutation bodies."""

    def __init__(self, token: str, *, intent: dict[str, Any], source: Path):
        _, self._obs = _witness(intent["history_message"])
        self._terminal_intent = json.loads(tx._canonical_record(intent))
        self._terminal_owner = intent["owner_comment_id"]
        self._terminal_autonomous = intent["schema"] == _POLICY_INTENT_SCHEMA
        if tx._canonical_record(intent) != tx._canonical_record(
            _intent(
                intent["history_message"],
                intent["candidate_oid"],
                intent["manifest"]["implementation"],
                self._terminal_owner,
            )
        ):
            raise ValueError("terminal transport intent differs")
        self._terminal_body = (
            None if self._terminal_autonomous else _owner_body(intent["manifest"])[0]
        )
        self._terminal_policy_observed = False
        super().__init__(
            token,
            task_id=self._obs["task_id"],
            epoch=self._obs["epoch"] - 1,
            candidate_oid=intent["before_oid"],
            source_repository=source,
            owner_comment_id=self._terminal_owner,
            implementation=intent["manifest"]["implementation"],
            authorization_body=self._terminal_body,
            enabled=False,
        )
        self._terminal_ref_attempted = False
        self._terminal_ref_sent = False
        self._terminal_ref_ack = False
        self._terminal_projection_attempted = False
        self._terminal_projection_sent = False
        self._new_body = render_status_comment(_task_status(self._obs, after=True))

    def require_approval(self) -> None:
        if self._terminal_autonomous:
            # Policy acceptance is not evidence of a human approval comment.
            self._terminal_policy_observed = False
            self.identity()
            self._terminal_policy_observed = True
        else:
            assert self._terminal_owner is not None and self._terminal_body is not None
            self.require_owner_acceptance(self._terminal_owner, self._terminal_body)

    def _terminal_authorized(self) -> bool:
        return (
            self._terminal_policy_observed
            if self._terminal_autonomous
            else self._approval_observed
        )

    def _require_anchor_coverage(self, changed: set[str]) -> None:
        if not _TERMINAL_ANCHOR_PATHS <= changed:
            raise ValueError("implementation review did not cover the terminal writer")

    def require_terminal_implementation(self) -> None:
        manifest = self._terminal_intent["manifest"]
        self.require_reviewed_implementation(
            manifest["main_sha"], manifest["implementation"]
        )

    def material_main(self) -> str:
        return _sha(self._obs["main_sha"], "terminal material main")

    def require_refs(self, preview: Any, *, after: bool) -> None:
        intent = self._terminal_intent
        registry = intent["candidate_oid"] if after else intent["before_oid"]
        expected = replace(
            tx._expected_refs(preview, intent["before_oid"], after=True),
            registry=registry,
            main=self.material_main(),
        )
        if tx._read_refs(self, preview) != expected:
            raise ValueError("terminal exact ref fence differs")
        for branch, oid in sorted(self._obs["affected_refs"].items()):
            if _ref_state(self, "refs/heads/" + branch) != oid:
                raise ValueError("terminal retained ref fence differs")
        self.identity()

    def _exchange(self, method: str, url: str, body: dict[str, Any]) -> dict[str, Any]:
        if type(method) is not str or type(url) is not str or type(body) is not dict:
            raise ValueError("terminal HTTP scope requires native values")
        _native_json(body)
        intent = self._terminal_intent
        raw = tx._canonical_record(body)
        if len(raw) > 1024 * 1024:
            raise ValueError("terminal HTTP body exceeds bound")
        if (
            method == "POST"
            and url == f"{_API}/graphql"
            and self._terminal_ref_attempted
            and not self._terminal_ref_sent
            and self._terminal_authorized()
            and self._implementation_observed
            and raw
            == tx._canonical_record(
                {
                    "query": _UPDATE_REF_MUTATION,
                    "variables": intent["ref_update_variables"],
                }
            )
        ):
            self._terminal_ref_sent = True
            return self._send_scoped(method, url, raw)
        if (
            method == "PATCH"
            and url == f"{_REPO}/issues/comments/{intent['comment_id']}"
            and self._terminal_projection_attempted
            and not self._terminal_projection_sent
            and self._terminal_ref_ack
            and self._terminal_authorized()
            and self._implementation_observed
            and raw == tx._canonical_record({"body": self._new_body})
        ):
            self._terminal_projection_sent = True
            return self._send_scoped(method, url, raw)
        return super()._exchange(method, url, body)

    def dispatch_terminal_refs(self, preview: Any, check: Callable[[], None]) -> str:
        with self._lock:
            if (
                self._terminal_ref_attempted
                or not self._terminal_authorized()
                or not self._implementation_observed
            ):
                raise ValueError("terminal CAS not enabled")
            self.require_terminal_implementation()
            self.require_refs(preview, after=False)
            self.require_approval()
            check()
            self._terminal_ref_attempted = True
            variables = self._terminal_intent["ref_update_variables"]
            ack = _object(
                _graphql_data(
                    self._exchange(
                        "POST",
                        f"{_API}/graphql",
                        {"query": _UPDATE_REF_MUTATION, "variables": variables},
                    ),
                    "terminal CAS",
                ).get("updateRefs"),
                "terminal acknowledgement",
            )
            expected = variables["input"]["clientMutationId"]
            if (
                type(ack.get("clientMutationId")) is not str
                or ack["clientMutationId"] != expected
            ):
                raise ValueError("terminal CAS acknowledgement differs")
            self._terminal_ref_ack = True
            return str(expected)

    def dispatch_terminal_projection(
        self, preview: Any, check: Callable[[], None]
    ) -> int:
        with self._lock:
            if (
                self._terminal_projection_attempted
                or not self._terminal_ref_ack
                or not self._terminal_authorized()
                or not self._implementation_observed
            ):
                raise ValueError("terminal projection not enabled")
            self.require_terminal_implementation()
            self.require_refs(preview, after=True)
            self.require_approval()
            check()
            cid = self._terminal_intent["comment_id"]
            self._terminal_projection_attempted = True
            row = self._exchange(
                "PATCH", f"{_REPO}/issues/comments/{cid}", {"body": self._new_body}
            )
            user = _object(row.get("user"), "terminal projection publisher")
            if (
                core._positive(row.get("id"), "returned comment") != cid
                or core._positive(user.get("id"), "returned publisher") != OWNER_ID
                or row.get("issue_url")
                != f"{_REPO}/issues/{self._obs['issue_identity'][1]}"
                or row.get("body") != self._new_body
            ):
                raise ValueError("terminal projection acknowledgement differs")
            core._text(row.get("updated_at"), "terminal projection updated_at")
            return cid


def _material_state(
    token: str,
    api: _TerminalDispatchApi,
    preview: Any,
    plan: TerminalRegistryCandidate,
    *,
    candidate: str,
    source: Path,
    published: bool,
    registry_after: bool = True,
) -> None:
    if (
        type(registry_after) is not bool
        or type(published) is not bool
        or (published and not registry_after)
    ):
        raise ValueError("terminal material state differs")
    obs = api._obs
    refreshed = (
        api._refreshed_manifest if isinstance(api, _TerminalAckReadApi) else None
    )
    if refreshed is not None and not registry_after:
        raise ValueError("refreshed repair material cannot authorize a Registry CAS")
    main = api.material_main()
    expected_state = (
        "AFTER_OBSERVED_UNATTRIBUTED"
        if published
        else "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
        if registry_after
        else "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED"
    )
    observed_oid = candidate if registry_after else plan.before_oid

    def images() -> None:
        api.require_refs(preview, after=registry_after)
        result = inspect_terminal_registry_candidate(
            token,
            plan,
            candidate_oid=candidate,
            expected_main_sha=main,
            source_repository=source,
        )
        if result["state"] != expected_state:
            raise ValueError("terminal after projection or registry image differs")

    images()
    before = preview.after_registry
    after = plan.after_registry
    snapshot = replace(
        tx._snapshot(preview, plan.before_oid, after=True),
        ref_oid=observed_oid,
        registry=after if registry_after else before,
        registry_digest=(after if registry_after else before).digest(),
    )
    history = observe_retained_lease_history(
        api, snapshot=snapshot, expected_root_oid=plan.registry_root_oid
    )
    if not registry_after:
        from dataclasses import asdict

        if core._digest(asdict(history)) != obs["registry_history_sha256"]:
            raise ValueError("terminal before Registry history differs")
    retained = {}
    for epoch in history.retained:
        status = epoch.projection.status
        if status.lease_branch is None or status.owner != OWNER_LOGIN:
            raise ValueError("terminal retained history fence differs")
        retained[status.lease_branch] = _sha(status.head_sha, "terminal retained HEAD")
    status = _task_status(obs, after=False)
    if status.lease_branch is None:
        raise ValueError("terminal Task branch absent")
    affected = {**retained, status.lease_branch: _sha(status.head_sha, "terminal HEAD")}
    if affected != obs["affected_refs"]:
        raise ValueError("terminal affected history differs")
    inventory = api.inventory()
    fenced = set(affected)
    if refreshed is not None:
        _native_json(inventory)
        fenced.add(REGISTRY_REF.removeprefix("refs/heads/"))
        if inventory["main_sha"] != main:
            raise ValueError("refreshed material main differs from inventory")
    branch_tips = {row["name"]: row["sha"] for row in inventory["branches"]}
    if (
        len(branch_tips) != len(inventory["branches"])
        or branch_tips.get(REGISTRY_REF.removeprefix("refs/heads/")) != observed_oid
        or branch_tips.get("main") != main
        or any(branch_tips.get(name) != oid for name, oid in affected.items())
        or fenced.intersection(inventory["unfinished_workflow_branches"])
        or any(
            row["head_ref"] in fenced or row["base"] in fenced
            for row in inventory["pull_requests"]
        )
    ):
        raise ValueError("terminal after inventory has changed or active affected work")
    _inspect_visible_registry(
        after if published else before,
        inventory,
        branch_tips,
        publisher_id=OWNER_ID,
        retained_branches=retained,
    )
    normalized = deepcopy(inventory)
    for row in normalized["branches"]:
        if refreshed is None and row["name"] == REGISTRY_REF.removeprefix(
            "refs/heads/"
        ):
            row["sha"] = plan.before_oid
    for row in normalized["task_projections"]:
        if row["comment_id"] == obs["comment_id"]:
            row["status"] = obs["previous_status"]
    expected_inventory = (
        obs["inventory_sha256"]
        if refreshed is None
        else refreshed["fresh_inventory_sha256"]
    )
    if core._digest(normalized) != expected_inventory:
        raise ValueError("terminal after inventory differs beyond authorized change")
    if (
        core._digest(api.historical_prs(tuple(sorted(affected))))
        != obs["historical_pr_sha256"]
        or core._digest(
            core._validate_histories(api.workflow_histories(affected), affected)
        )
        != obs["workflow_history_sha256"]
    ):
        raise ValueError("terminal after PR or workflow history differs")

    # Recheck the actual gate responses, not merely the status of a run ID.
    if refreshed is not None and refreshed["schema"] in _SEMANTIC_REPAIR_SCHEMAS:
        if (
            refreshed["original_integration_evidence_sha256"]
            != obs["integration_evidence_sha256"]
            or _observe_refreshed_integration(
                token,
                observation=obs,
                before_oid=plan.before_oid,
                source_repository=source,
            )
            != refreshed["refreshed_integration_evidence_sha256"]
        ):
            raise ValueError("terminal refreshed integration evidence differs")
    else:
        reader = _TerminalReadApi(
            token,
            task_id=obs["task_id"],
            epoch=obs["epoch"] - 1,
            candidate_oid=plan.before_oid,
            source_repository=source,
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
        if (
            reader.finish_integration_observation()
            != obs["integration_evidence_sha256"]
        ):
            raise ValueError("terminal after integration evidence differs")
    api.require_approval()
    images()


def execute_cooperative_terminal_task(
    token: str,
    *,
    plan: TerminalRegistryCandidate,
    candidate_oid: str,
    implementation: dict[str, Any],
    expected_evidence_sha256: str,
    source_repository: Path,
    journal_directory: Path,
    owner_comment_id: int | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    """One exact terminal CAS/PATCH; omitted comment selects reviewed policy."""
    if apply is not True or type(source_repository) is not type(Path()):
        raise ValueError(
            "terminal transaction requires explicit apply and native source"
        )
    obs = _plan_observation(plan)
    intent = _intent(
        plan.history_message, candidate_oid, implementation, owner_comment_id
    )
    if (
        core._digest_pin(expected_evidence_sha256, "terminal evidence")
        != intent["evidence_sha256"]
    ):
        raise ValueError("terminal evidence digest differs")
    intent_bytes = tx._canonical_record(intent)
    name = f"terminal-{plan.before_oid}.jsonl"
    directory = _open_journal_directory(journal_directory, exclusive=True)
    try:
        if name in os.listdir(directory):
            raise FileExistsError("terminal journal exists; inspect without retry")
        _require_no_unresolved_terminal(directory)
        directory_info = tx._directory_identity(os.fstat(directory))
        preserved = _preserved_files(directory, exclude=name)
        original_name = f"rollover-{obs['rollover_before_oid']}.jsonl"
        original = tx._read_journal(
            directory, original_name, expected=None, schema=core._SCHEMA
        )
        old_owner = tx._cooperative_journal_owner_comment(
            original[0][0]["intent"]["owner_authorization"]
        )
        if (
            original[1] != obs["rollover_journal_sha256"]
            or original[0][-1]["stage"] != "VERIFIED"
            or (old_owner is not None and intent["owner_comment_id"] == old_owner)
        ):
            raise ValueError(
                "terminal requires preserved VERIFIED rollover and distinct owner approval"
            )
        api = _TerminalDispatchApi(token, intent=intent, source=source_repository)
        api.require_approval()
        verify_terminal_registry_candidate(api, plan, candidate_oid=candidate_oid)
        preview, _ = core._reconstruct_recovery_intent(
            api,
            original[0][0]["intent"],
            before=obs["rollover_before_oid"],
            candidate=plan.before_oid,
            digest=obs["rollover_evidence_sha256"],
        )
        api.require_terminal_implementation()
        fresh = _observe_terminal_task(
            token,
            **_observation_pins(obs, source_repository, journal_directory),
            locked_directory=directory,
        )
        if tx._canonical_record(fresh) != tx._canonical_record(obs):
            raise ValueError("fresh terminal observation differs from pinned witness")
        api.require_approval()

        minimum = _merge_time(obs["merged_at"]) + 1_000_000

        def clock() -> int:
            nonlocal minimum
            now = _utc_us(tx._clock())
            if type(now) is not int or now < minimum:
                raise ValueError("terminal observation clock regressed")
            minimum = now
            return now

        def check_prior() -> None:
            if (
                tx._canonical_record(intent) != intent_bytes
                or tx._directory_identity(os.fstat(directory)) != directory_info
                or tx._directory_identity(journal_directory.lstat()) != directory_info
                or _preserved_files(directory, exclude=name) != preserved
            ):
                raise ValueError("terminal prior journals or directory changed")

        def check_before() -> None:
            api.require_refs(preview, after=False)
            result = inspect_terminal_registry_candidate(
                token,
                plan,
                candidate_oid=candidate_oid,
                expected_main_sha=obs["main_sha"],
                source_repository=source_repository,
            )
            if result["state"] != "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED":
                raise ValueError("terminal before image differs")
            api.require_approval()
            check_prior()
            clock()

        check_before()
        if (
            sum(
                len(
                    tx._canonical_record(
                        {"stage": stage, "intent": intent, "observed_at_us": 10**19}
                    )
                )
                + 1
                for stage in tx._STAGES
            )
            > tx._MAX_JOURNAL
        ):
            raise ValueError("terminal intent exceeds durable journal bound")
        fd = os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory,
        )
        with os.fdopen(fd, "wb") as log:
            expected_rows: list[dict[str, Any]] = []

            def record(stage: str) -> None:
                when = clock()
                tx._record(log, stage, intent=intent, observed_at_us=when)
                expected_rows.append(
                    {"stage": stage, "intent": intent, "observed_at_us": when}
                )

            def check() -> None:
                check_prior()
                rows, _ = _read_terminal_journal(directory, name, expected=intent)
                if tx._file_identity(os.fstat(log.fileno())) != tx._file_identity(
                    os.stat(name, dir_fd=directory, follow_symlinks=False)
                ) or tx._canonical_record({"rows": rows}) != tx._canonical_record(
                    {"rows": expected_rows}
                ):
                    raise ValueError("terminal durable intent changed")
                clock()

            record("PREPARED")
            os.fsync(directory)
            check_before()
            check()
            record("REF-DISPATCH-INTENT")
            _material_state(
                token,
                api,
                preview,
                plan,
                candidate=candidate_oid,
                source=source_repository,
                published=False,
                registry_after=False,
            )
            check()
            try:
                api.dispatch_terminal_refs(preview, check)
                check()
                record("REF-ACKNOWLEDGED")
                _material_state(
                    token,
                    api,
                    preview,
                    plan,
                    candidate=candidate_oid,
                    source=source_repository,
                    published=False,
                )
                check()
                record("REF-VERIFIED")
                record("PROJECTION-DISPATCH-INTENT")
                _material_state(
                    token,
                    api,
                    preview,
                    plan,
                    candidate=candidate_oid,
                    source=source_repository,
                    published=False,
                )
                check()
                api.dispatch_terminal_projection(preview, check)
                check()
                record("PROJECTION-ACKNOWLEDGED")
                _material_state(
                    token,
                    api,
                    preview,
                    plan,
                    candidate=candidate_oid,
                    source=source_repository,
                    published=True,
                )
                check()
                record("VERIFIED")
                check()
            except Exception as exc:
                raise tx.RolloverReconciliationRequired(
                    "terminal dispatch or readback uncertain; inspect without retry"
                ) from exc
        return {
            "schema": (
                "cooperative_terminal_task_receipt_v2"
                if owner_comment_id is None
                else "cooperative_terminal_task_receipt_v1"
            ),
            **(
                {"execution_policy": _TERMINAL_TASK_POLICY}
                if owner_comment_id is None
                else {}
            ),
            "before_oid": plan.before_oid,
            "candidate_oid": candidate_oid,
            "task_id": obs["task_id"],
            "comment_id": intent["comment_id"],
            "registry_persisted": True,
            "projection_published": True,
            "owner_authorization_observed": owner_comment_id is not None,
            **_FLAGS,
        }
    finally:
        os.close(directory)


class _FreshRepairReviewApi(_WriterApi):
    """Read-only current-runtime gate for the separately reviewed repair route."""

    def _require_anchor_coverage(self, changed: set[str]) -> None:
        if (
            not {
                "tools/github_coordination_terminal_transaction.py",
                "tools/github_coordination_terminal_repair_refresh.py",
            }
            <= changed
        ):
            raise ValueError("implementation review did not cover refreshed repair")


class _TerminalAckReadApi(_TerminalDispatchApi):
    """Same exact material/review reader; terminal write routes are disabled."""

    def __init__(
        self,
        token: str,
        *,
        intent: dict[str, Any],
        source: Path,
        refreshed_manifest: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(token, intent=intent, source=source)
        self._refreshed_manifest = deepcopy(refreshed_manifest)
        self._fresh_review_api = None
        if refreshed_manifest is not None:
            self._fresh_review_api = _FreshRepairReviewApi(
                token,
                task_id=self._obs["task_id"],
                epoch=self._obs["epoch"] - 1,
                candidate_oid=intent["before_oid"],
                source_repository=source,
                implementation=refreshed_manifest["implementation"],
                enabled=False,
            )

    def material_main(self) -> str:
        if self._refreshed_manifest is None:
            return super().material_main()
        return _sha(self._refreshed_manifest["main_sha"], "refreshed repair main")

    def require_terminal_implementation(self) -> None:
        if self._refreshed_manifest is None:
            super().require_terminal_implementation()
            return
        # Historical writer review is still checked, but its old tools tree
        # is not used to claim the current runtime is reviewed.
        historical = self._terminal_intent["manifest"]
        chain, integrated = core._implementation_review_chain(
            historical["implementation"]
        )
        previous = None
        for row in chain:
            previous = self._require_reviewed_merge(row, previous=previous)
        if previous != historical["main_sha"]:
            raise ValueError("historical terminal review chain differs")
        self._ci_run(
            integrated,
            head=historical["main_sha"],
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
        assert self._fresh_review_api is not None
        self._fresh_review_api.require_reviewed_implementation(
            self.material_main(), self._refreshed_manifest["implementation"]
        )

    def _exchange(self, method: str, url: str, body: dict[str, Any]) -> dict[str, Any]:
        # Never use the terminal mutation dispatcher for a local readback.
        return _WriterApi._exchange(self, method, url, body)


class _TerminalProjectionRepairApi(_TerminalAckReadApi):
    """A separate one-shot exact projection path; ordinary exchange stays read-only."""

    def __init__(
        self,
        token: str,
        *,
        intent: dict[str, Any],
        source: Path,
        repair_intent: dict[str, Any],
        approval: _WriterApi | None,
    ) -> None:
        manifest = repair_intent["manifest"]
        super().__init__(
            token,
            intent=intent,
            source=source,
            refreshed_manifest=manifest
            if manifest["schema"] in _REFRESHED_REPAIR_SCHEMAS
            else None,
        )
        self._repair_intent = json.loads(tx._canonical_record(repair_intent))
        self._repair_approval = approval
        self._repair_attempted = False

    def require_repair_approval(self) -> None:
        intent = self._repair_intent
        if intent["manifest"]["schema"] == _AUTONOMOUS_REPAIR_SCHEMA:
            if (
                self._repair_approval is not None
                or intent["owner_comment_id"] is not None
            ):
                raise ValueError("autonomous repair policy differs")
            self.identity()
        else:
            if self._repair_approval is None:
                raise ValueError("legacy repair requires exact owner approval")
            self._repair_approval.require_owner_acceptance(
                intent["owner_comment_id"], _readback_body(intent["manifest"])
            )

    def dispatch_repair_projection(
        self, preview: Any, check: Callable[[], None]
    ) -> int:
        with self._lock:
            intent = self._repair_intent
            cid = self._terminal_intent["comment_id"]
            if (
                self._repair_attempted
                or intent["comment_id"] != cid
                or intent["manifest"]["original_journal_stage"]
                not in _REPAIR_SOURCE_STAGES
            ):
                raise ValueError("terminal repair projection not enabled")
            self.require_terminal_implementation()
            self.require_refs(preview, after=True)
            self.require_approval()
            self.require_repair_approval()
            check()
            self._repair_attempted = True
            # No general-purpose mutation route and no synthetic ref ACK.
            # The target and canonical body are derived from the exact old intent.
            row = self._send_scoped(
                "PATCH",
                f"{_REPO}/issues/comments/{cid}",
                tx._canonical_record({"body": self._new_body}),
            )
            user = _object(row.get("user"), "terminal repair projection publisher")
            if (
                core._positive(row.get("id"), "terminal repair returned comment") != cid
                or core._positive(user.get("id"), "terminal repair publisher")
                != OWNER_ID
                or row.get("issue_url")
                != f"{_REPO}/issues/{self._obs['issue_identity'][1]}"
                or row.get("body") != self._new_body
            ):
                raise ValueError("terminal repair projection acknowledgement differs")
            core._text(row.get("updated_at"), "terminal repair projection updated_at")
            return cid


def _execute_terminal_repair(
    token: str,
    api: _TerminalProjectionRepairApi,
    preview: Any,
    plan: TerminalRegistryCandidate,
    *,
    directory: int,
    name: str,
    original: tuple[list[dict[str, Any]], str],
    intent: dict[str, Any],
    source: Path,
    check_prior: Callable[[], None],
    clock: Callable[[], int],
) -> dict[str, Any]:
    candidate = intent["manifest"]["candidate_oid"]
    if (
        sum(
            len(tx._canonical_record(_repair_stage_row(stage, intent, 10**19))) + 1
            for stage in _REPAIR_STAGES
        )
        > tx._MAX_JOURNAL
    ):
        raise ValueError("terminal repair journal exceeds durable bound")
    fd = os.open(
        name,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
        0o600,
        dir_fd=directory,
    )
    with os.fdopen(fd, "wb") as log:
        expected_rows: list[dict[str, Any]] = []

        def record(stage: str) -> None:
            row = _repair_stage_row(stage, intent, clock())
            tx._record(
                log,
                stage,
                **{key: value for key, value in row.items() if key != "stage"},
            )
            expected_rows.append(row)

        def check() -> None:
            check_prior()
            rows, _ = _read_terminal_repair(directory, original, require_verified=False)
            if tx._file_identity(os.fstat(log.fileno())) != tx._file_identity(
                os.stat(name, dir_fd=directory, follow_symlinks=False)
            ) or tx._canonical_record({"rows": rows}) != tx._canonical_record(
                {"rows": expected_rows}
            ):
                raise ValueError("terminal repair durable intent changed")
            clock()

        def material(published: bool) -> None:
            _material_state(
                token,
                api,
                preview,
                plan,
                candidate=candidate,
                source=source,
                published=published,
            )
            api.require_repair_approval()

        def image(published: bool) -> None:
            observed = inspect_terminal_registry_candidate(
                token,
                plan,
                candidate_oid=candidate,
                expected_main_sha=intent["manifest"]["main_sha"],
                source_repository=source,
            )
            expected = (
                "AFTER_OBSERVED_UNATTRIBUTED"
                if published
                else "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
            )
            if observed["state"] != expected:
                raise ValueError("terminal repair exact projection image differs")
            check()

        try:
            record(_REPAIR_STAGES[0])
            os.fsync(directory)
            check()
            material(False)
            check()
            record(_REPAIR_STAGES[1])
            material(False)

            def dispatch_check() -> None:
                if api._refreshed_manifest is not None:
                    material(False)
                image(False)

            cid = api.dispatch_repair_projection(preview, dispatch_check)
            if cid != intent["comment_id"]:
                raise ValueError("terminal repair returned a different comment")
            check()
            record(_REPAIR_STAGES[2])
            material(True)
            api.require_terminal_implementation()
            api.require_approval()
            api.require_repair_approval()
            api.require_refs(preview, after=True)
            if api._refreshed_manifest is not None:
                material(True)
            image(True)
            record(_REPAIR_STAGES[3])
            check()
            return expected_rows[-1]["receipt"]
        except Exception as exc:
            raise tx.RolloverReconciliationRequired(
                "terminal projection repair uncertain; inspect without retry"
            ) from exc


def record_acknowledged_terminal_readback(
    token: str,
    *,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_evidence_sha256: str,
    expected_journal_sha256: str,
    expected_main_sha: str,
    source_repository: Path,
    journal_directory: Path,
    owner_comment_id: int | None = None,
    record: bool = False,
) -> dict[str, Any]:
    """Resolve a durable PATCH ACK; omitting the comment selects read-only policy."""
    manifest = _ack_manifest(
        expected_before_oid=expected_before_oid,
        expected_candidate_oid=expected_candidate_oid,
        expected_evidence_sha256=expected_evidence_sha256,
        expected_journal_sha256=expected_journal_sha256,
        expected_main_sha=expected_main_sha,
    )
    return _record_terminal_readback(
        token,
        manifest=(
            _original_readback_policy_manifest(manifest)
            if owner_comment_id is None
            else manifest
        ),
        owner_comment_id=owner_comment_id,
        source_repository=source_repository,
        journal_directory=journal_directory,
        record=record,
        observed_outcome=False,
    )


def record_observed_terminal_outcome(
    token: str,
    *,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_evidence_sha256: str,
    expected_journal_sha256: str,
    expected_main_sha: str,
    source_repository: Path,
    journal_directory: Path,
    owner_comment_id: int | None = None,
    record: bool = False,
) -> dict[str, Any]:
    """Accept an exact after image without inferring ACK or requiring a new comment."""
    manifest = _outcome_manifest(
        expected_before_oid=expected_before_oid,
        expected_candidate_oid=expected_candidate_oid,
        expected_evidence_sha256=expected_evidence_sha256,
        expected_journal_sha256=expected_journal_sha256,
        expected_main_sha=expected_main_sha,
    )
    return _record_terminal_readback(
        token,
        manifest=(
            _original_readback_policy_manifest(manifest)
            if owner_comment_id is None
            else manifest
        ),
        owner_comment_id=owner_comment_id,
        source_repository=source_repository,
        journal_directory=journal_directory,
        record=record,
        observed_outcome=True,
    )


def execute_terminal_projection_repair(
    token: str,
    *,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_evidence_sha256: str,
    expected_journal_sha256: str,
    expected_main_sha: str,
    expected_journal_stage: str,
    owner_comment_id: int,
    source_repository: Path,
    journal_directory: Path,
    apply: bool = False,
) -> dict[str, Any]:
    """One new exact projection PATCH before any original PATCH intent; no CAS."""
    if apply is not True:
        raise ValueError("terminal repair requires explicit owner apply=True")
    return _record_terminal_readback(
        token,
        manifest=_projection_repair_manifest(
            expected_before_oid=expected_before_oid,
            expected_candidate_oid=expected_candidate_oid,
            expected_evidence_sha256=expected_evidence_sha256,
            expected_journal_sha256=expected_journal_sha256,
            expected_main_sha=expected_main_sha,
            expected_journal_stage=expected_journal_stage,
        ),
        owner_comment_id=owner_comment_id,
        source_repository=source_repository,
        journal_directory=journal_directory,
        record=True,
        observed_outcome=False,
        repair=True,
    )


def record_terminal_repair_readback(
    token: str,
    *,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_evidence_sha256: str,
    expected_journal_sha256: str,
    expected_main_sha: str,
    expected_journal_stage: str,
    expected_repair_sha256: str,
    expected_repair_stage: str,
    owner_comment_id: int,
    source_repository: Path,
    journal_directory: Path,
    record: bool = False,
) -> dict[str, Any]:
    """Accept the exact after image of an interrupted repair; no remote writes."""
    return _record_terminal_readback(
        token,
        manifest=_repair_readback_manifest(
            expected_before_oid=expected_before_oid,
            expected_candidate_oid=expected_candidate_oid,
            expected_evidence_sha256=expected_evidence_sha256,
            expected_journal_sha256=expected_journal_sha256,
            expected_main_sha=expected_main_sha,
            expected_journal_stage=expected_journal_stage,
            expected_repair_sha256=expected_repair_sha256,
            expected_repair_stage=expected_repair_stage,
        ),
        owner_comment_id=owner_comment_id,
        source_repository=source_repository,
        journal_directory=journal_directory,
        record=record,
        observed_outcome=False,
        repair_readback=True,
    )


def execute_refreshed_terminal_projection_repair(
    token: str,
    *,
    observation: dict[str, Any],
    implementation: dict[str, Any],
    source_repository: Path,
    journal_directory: Path,
    owner_comment_id: int | None = None,
    apply: bool = False,
) -> dict[str, Any]:
    """One first projection PATCH; v4 needs no new comment or human confirmation.

    Explicit machine apply=True, authenticated owner identity, semantic evidence,
    exact reviewed runtime and all existing journal/material fences remain required.
    Passing a comment selects the legacy v2/v3 contract unchanged.
    """
    if apply is not True:
        raise ValueError("refreshed repair requires explicit apply=True")
    return _record_terminal_readback(
        token,
        manifest=_fresh_manifest_from_observation(
            observation, implementation, autonomous=owner_comment_id is None
        ),
        owner_comment_id=owner_comment_id,
        source_repository=source_repository,
        journal_directory=journal_directory,
        record=True,
        observed_outcome=False,
        repair=True,
    )


def record_refreshed_terminal_repair_readback(
    token: str,
    *,
    manifest: dict[str, Any],
    expected_repair_sha256: str,
    expected_repair_stage: str,
    source_repository: Path,
    journal_directory: Path,
    owner_comment_id: int | None = None,
    record: bool = False,
) -> dict[str, Any]:
    """Accept an interrupted refreshed repair's exact after image; no remote writes."""
    return _record_terminal_readback(
        token,
        manifest=_fresh_repair_readback_manifest(
            manifest,
            expected_repair_sha256=expected_repair_sha256,
            expected_repair_stage=expected_repair_stage,
        ),
        owner_comment_id=owner_comment_id,
        source_repository=source_repository,
        journal_directory=journal_directory,
        record=record,
        observed_outcome=False,
        repair_readback=True,
    )


def _record_terminal_readback(
    token: str,
    *,
    manifest: dict[str, Any],
    owner_comment_id: int | None,
    source_repository: Path,
    journal_directory: Path,
    record: bool,
    observed_outcome: bool,
    repair: bool = False,
    repair_readback: bool = False,
) -> dict[str, Any]:
    """Shared exact reviewed recovery context under an exclusive journal lock.

    Readbacks require the after image. The explicit repair mode requires the
    Registry-only image and an original stage before any projection intent.
    All modes retain the original terminal and rollover journals.
    """
    if record is not True or type(source_repository) is not type(Path()):
        raise ValueError(
            "terminal readback requires explicit local record and native source"
        )
    comment = _recovery_comment(manifest, owner_comment_id)
    before, candidate = manifest["before_oid"], manifest["candidate_oid"]
    name = f"terminal-{before}.jsonl"
    readback = (
        _repair_readback_name(before)
        if repair_readback
        else _terminal_readback_name(before)
    )
    directory = _open_journal_directory(journal_directory, exclusive=True)
    try:
        identity = tx._directory_identity(os.fstat(directory))
        if readback in os.listdir(directory):
            raise FileExistsError(
                "terminal ACK readback exists; inspect without overwrite"
            )
        preserved = _preserved_files(directory, exclude=readback)
        first = _read_terminal_journal(directory, name)
        repair_record = (
            _read_terminal_repair(directory, first, require_verified=False)
            if repair_readback
            else None
        )
        refreshed_manifest = (
            _fresh_manifest_from_original(first, manifest)
            if repair and manifest["schema"] in _REFRESHED_REPAIR_SCHEMAS
            else _fresh_manifest_from_original(
                first, repair_record[0][0]["intent"]["manifest"]
            )
            if repair_record is not None
            and repair_record[0][0]["intent"]["manifest"]["schema"]
            in _REFRESHED_REPAIR_SCHEMAS
            else None
        )
        expected_manifest = (
            _repair_readback_manifest_from_journals(first, repair_record)
            if repair_record is not None
            else refreshed_manifest
            if repair and refreshed_manifest is not None
            else _repair_manifest_from_original(first)
            if repair
            else _readback_manifest_from_original(
                first,
                observed_outcome=observed_outcome,
                autonomous=manifest["schema"] in _AUTONOMOUS_ORIGINAL_READBACK_SCHEMAS,
            )
        )
        if tx._canonical_record(expected_manifest) != tx._canonical_record(manifest):
            raise ValueError("terminal recovery pins differ from exact durable journal")
        if refreshed_manifest is not None:
            exclude = {
                name,
                _terminal_readback_name(before),
                _repair_readback_name(before),
            }
            if (
                core._digest(
                    {
                        key: value[1]
                        for key, value in preserved.items()
                        if key not in exclude
                    }
                )
                != refreshed_manifest["preserved_journals_sha256"]
            ):
                raise ValueError("refreshed repair preserved journal roster differs")
        intent = first[0][0]["intent"]
        original = _ack_rollover(directory, intent, comment)
        _, obs = _witness(intent["history_message"])
        approval = (
            _WriterApi(
                token,
                task_id=obs["task_id"],
                epoch=obs["epoch"] - 1,
                candidate_oid=before,
                source_repository=source_repository,
                owner_comment_id=comment,
                authorization_body=_readback_body(manifest),
                enabled=False,
            )
            if comment is not None
            else None
        )
        prior_repair_approval = None
        if repair_record is not None:
            prior_repair_intent = repair_record[0][0]["intent"]
            prior_comment = _recovery_comment(
                prior_repair_intent["manifest"], prior_repair_intent["owner_comment_id"]
            )
            if prior_comment is not None:
                if comment == prior_comment:
                    raise ValueError(
                        "terminal repair readback requires a distinct owner approval"
                    )
                prior_repair_approval = _WriterApi(
                    token,
                    task_id=obs["task_id"],
                    epoch=obs["epoch"] - 1,
                    candidate_oid=before,
                    source_repository=source_repository,
                    owner_comment_id=prior_comment,
                    authorization_body=_readback_body(prior_repair_intent["manifest"]),
                    enabled=False,
                )

        def require_recovery_approvals() -> None:
            if prior_repair_approval is not None:
                assert repair_record is not None
                prior = repair_record[0][0]["intent"]
                prior_repair_approval.require_owner_acceptance(
                    prior["owner_comment_id"], _readback_body(prior["manifest"])
                )
            if approval is not None:
                assert comment is not None
                approval.require_owner_acceptance(comment, _readback_body(manifest))
            else:
                # The policy is reviewed source, not a self-generated approval.
                # Never bypass authentication even though no new comment is needed.
                api.identity()

        repair_intent = (
            _repair_intent(
                directory, first, comment, refreshed_manifest=refreshed_manifest
            )
            if repair
            else None
        )
        api: _TerminalAckReadApi
        if repair_intent is not None:
            api = _TerminalProjectionRepairApi(
                token,
                intent=intent,
                source=source_repository,
                repair_intent=repair_intent,
                approval=approval,
            )
        else:
            api = _TerminalAckReadApi(
                token,
                intent=intent,
                source=source_repository,
                refreshed_manifest=refreshed_manifest,
            )
        api.require_approval()
        require_recovery_approvals()
        api.require_terminal_implementation()
        reader = _reader(api)
        old = _read_commit(api, reader, repository=REPOSITORY, oid=before)
        new = _read_commit(api, reader, repository=REPOSITORY, oid=candidate)
        plan = _verify_terminal_edge(
            api, old, new, expected_root_oid=obs["registry_root_oid"]
        )
        if tx._canonical_record(
            _intent(
                plan.history_message,
                candidate,
                intent["manifest"]["implementation"],
                intent["owner_comment_id"],
            )
        ) != tx._canonical_record(intent):
            raise ValueError("terminal ACK readback immutable intent differs")
        preview, _ = core._reconstruct_recovery_intent(
            api,
            original[0][0]["intent"],
            before=obs["rollover_before_oid"],
            candidate=before,
            digest=obs["rollover_evidence_sha256"],
        )

        from tools.github_coordination_partial_reconciliation import (
            _verify_prior_resolution,
        )

        snapshot = replace(
            tx._snapshot(preview, before, after=True),
            ref_oid=candidate,
            registry=plan.after_registry,
            registry_digest=plan.after_registry.digest(),
        )
        # Reuse the existing prior-rollover validator. The one exact ACK being
        # resolved is exempt only from its local journal blocker, not from
        # source/material/ref/owner checks. No normal writer uses this option.
        resolved = tx._require_no_prior_intent(
            directory,
            f"rollover-{candidate}.jsonl",
            schema=core._SCHEMA,
            verify_resolved_prior=lambda fd, filename, old_journal: (
                _verify_prior_resolution(
                    api,
                    snapshot,
                    plan.registry_root_oid,
                    manifest["main_sha"],
                    fd,
                    filename,
                    old_journal,
                )
            ),
            pending_terminal_readback=(name, first[0][-1]["stage"])
            if repair_record is None
            else None,
            pending_terminal_repair_readback=(
                (name, repair_record[1], repair_record[0][-1]["stage"])
                if repair_record is not None
                else None
            ),
        )
        minimum = (
            repair_record[0][-1]["observed_at_us"]
            if repair_record is not None
            else first[0][-1]["observed_at_us"]
        )

        def clock() -> int:
            nonlocal minimum
            now = _utc_us(tx._clock())
            if type(now) is not int or now < minimum:
                raise ValueError("terminal ACK readback clock regressed")
            minimum = now
            return now

        def check() -> None:
            if (
                tx._directory_identity(os.fstat(directory)) != identity
                or tx._directory_identity(journal_directory.lstat()) != identity
                or _preserved_files(directory, exclude=readback) != preserved
                or _read_terminal_journal(directory, name, expected=intent) != first
                or _ack_rollover(directory, intent, comment) != original
                or (
                    repair_record is not None
                    and _read_terminal_repair(directory, first, require_verified=False)
                    != repair_record
                )
            ):
                raise ValueError("terminal ACK readback journal or directory changed")
            tx._require_resolved_prior_unchanged(
                directory, resolved, schema=core._SCHEMA
            )
            clock()

        check()
        _material_state(
            token,
            api,
            preview,
            plan,
            candidate=candidate,
            source=source_repository,
            published=not repair,
        )
        require_recovery_approvals()
        check()
        if repair_intent is not None:
            assert isinstance(api, _TerminalProjectionRepairApi)
            return _execute_terminal_repair(
                token,
                api,
                preview,
                plan,
                directory=directory,
                name=readback,
                original=first,
                intent=repair_intent,
                source=source_repository,
                check_prior=check,
                clock=clock,
            )

        def receipt_at(when: int) -> dict[str, Any]:
            if repair_record is not None:
                return _repair_readback_receipt(
                    directory, first, repair_record, comment, when
                )
            return _readback_receipt(
                directory,
                first,
                comment,
                when,
                autonomous=manifest["schema"] in _AUTONOMOUS_ORIGINAL_READBACK_SCHEMAS,
            )

        def read_receipt() -> dict[str, Any]:
            if repair_record is not None:
                return _read_repair_readback(directory, first, repair_record)[0]
            return _read_terminal_readback(directory, first)[0]

        proposal = receipt_at(clock())
        fd = os.open(
            readback,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory,
        )
        with os.fdopen(fd, "wb") as log:
            tx._record(log, "READBACK-PREPARED", proposal=proposal)
            os.fsync(directory)
            # Check all material again after PREPARED, not just the
            # affected projection/ref image and review receipt.
            _material_state(
                token,
                api,
                preview,
                plan,
                candidate=candidate,
                source=source_repository,
                published=True,
            )
            api.require_terminal_implementation()
            api.require_approval()
            require_recovery_approvals()
            if refreshed_manifest is not None:
                _material_state(
                    token,
                    api,
                    preview,
                    plan,
                    candidate=candidate,
                    source=source_repository,
                    published=True,
                )
                require_recovery_approvals()
            image = inspect_terminal_registry_candidate(
                token,
                plan,
                candidate_oid=candidate,
                expected_main_sha=manifest["main_sha"],
                source_repository=source_repository,
            )
            if image["state"] != "AFTER_OBSERVED_UNATTRIBUTED":
                raise ValueError("terminal ACK readback after image differs")
            api.require_refs(preview, after=True)
            check()
            prepared, _ = _read_projection_journal(
                directory, readback, stages=_READBACK_STAGES
            )
            if tx._file_identity(os.fstat(log.fileno())) != tx._file_identity(
                os.stat(readback, dir_fd=directory, follow_symlinks=False)
            ) or tx._canonical_record({"rows": prepared}) != tx._canonical_record(
                {"rows": [{"stage": "READBACK-PREPARED", "proposal": proposal}]}
            ):
                raise ValueError("terminal ACK readback prepared record differs")
            # A completed record follows all material, approval and PREPARED
            # durability checks. An incomplete local record remains a blocker.
            receipt = receipt_at(clock())
            tx._record(log, "READBACK-VERIFIED", receipt=receipt)
            if tx._file_identity(os.fstat(log.fileno())) != tx._file_identity(
                os.stat(readback, dir_fd=directory, follow_symlinks=False)
            ) or tx._canonical_record(read_receipt()) != tx._canonical_record(receipt):
                raise ValueError("terminal ACK readback durable receipt differs")
        return receipt
    finally:
        os.close(directory)


def inspect_cooperative_terminal_task(
    token: str,
    *,
    expected_before_oid: str,
    expected_candidate_oid: str,
    expected_evidence_sha256: str,
    expected_main_sha: str,
    source_repository: Path,
    journal_directory: Path,
) -> dict[str, Any]:
    """Reconstruct exact immutable candidate from the durable journal, GET-only."""
    if type(source_repository) is not type(Path()):
        raise ValueError("terminal inspection requires native source repository")
    before_oid = _sha(expected_before_oid, "terminal before")
    candidate = _sha(expected_candidate_oid, "terminal candidate")
    digest = core._digest_pin(expected_evidence_sha256, "terminal owner evidence")
    name = f"terminal-{before_oid}.jsonl"
    directory = _open_journal_directory(journal_directory, exclusive=False)
    try:
        identity = tx._directory_identity(os.fstat(directory))
        preserved = _preserved_files(directory, exclude=name)
        first = _read_terminal_journal(directory, name)
        intent = first[0][0]["intent"]
        if intent["candidate_oid"] != candidate or intent["evidence_sha256"] != digest:
            raise ValueError("terminal inspection journal target differs")
        _, obs = _witness(intent["history_message"])
        api = _TerminalReadApi(
            token,
            task_id=obs["task_id"],
            epoch=obs["epoch"] - 1,
            candidate_oid=before_oid,
            source_repository=source_repository,
            implementation=obs["merge_evidence"],
        )
        api.identity()
        reader = _reader(api)
        before = _read_commit(api, reader, repository=REPOSITORY, oid=before_oid)
        after = _read_commit(api, reader, repository=REPOSITORY, oid=candidate)
        plan = _verify_terminal_edge(
            api, before, after, expected_root_oid=obs["registry_root_oid"]
        )
        if tx._canonical_record(
            _intent(
                plan.history_message,
                candidate,
                intent["manifest"]["implementation"],
                intent["owner_comment_id"],
            )
        ) != tx._canonical_record(intent):
            raise ValueError("terminal reconstructed intent differs")
        original_name = f"rollover-{obs['rollover_before_oid']}.jsonl"
        original = tx._read_journal(
            directory, original_name, expected=None, schema=core._SCHEMA
        )
        if (
            original[1] != obs["rollover_journal_sha256"]
            or original[0][-1]["stage"] != "VERIFIED"
        ):
            raise ValueError("terminal original rollover journal differs")
        core._reconstruct_recovery_intent(
            api,
            original[0][0]["intent"],
            before=obs["rollover_before_oid"],
            candidate=before_oid,
            digest=obs["rollover_evidence_sha256"],
        )
        result = inspect_terminal_registry_candidate(
            token,
            plan,
            candidate_oid=candidate,
            expected_main_sha=expected_main_sha,
            source_repository=source_repository,
        )
        stage = first[0][-1]["stage"]
        readback_name = _terminal_readback_name(before_oid)
        repair_stage = None
        readback = None
        if readback_name in os.listdir(directory):
            if stage in _REPAIR_SOURCE_STAGES:
                repair_rows, repair_digest = _read_terminal_repair(
                    directory, first, require_verified=False
                )
                repair_stage = repair_rows[-1]["stage"]
                if _repair_readback_name(before_oid) in os.listdir(directory):
                    readback = _read_repair_readback(
                        directory, first, (repair_rows, repair_digest)
                    )
                elif repair_stage == _REPAIR_STAGES[-1]:
                    readback = repair_rows[-1]["receipt"], repair_digest
            else:
                readback = _read_terminal_readback(directory, first)
        if (
            _repair_readback_name(before_oid) in os.listdir(directory)
            and repair_stage is None
        ):
            raise ValueError("terminal repair readback lacks original repair")
        states = {
            "PREPARED": {"BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED"},
            "REF-DISPATCH-INTENT": {
                "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED",
                "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD",
            },
            "REF-ACKNOWLEDGED": {"REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"},
            "REF-VERIFIED": {"REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"},
            "PROJECTION-DISPATCH-INTENT": {
                "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD",
                "AFTER_OBSERVED_UNATTRIBUTED",
            },
            "PROJECTION-ACKNOWLEDGED": {"AFTER_OBSERVED_UNATTRIBUTED"},
            "VERIFIED": {"AFTER_OBSERVED_UNATTRIBUTED"},
        }
        observed = result["state"]
        allowed = states[stage]
        if repair_stage is not None:
            allowed = {
                _REPAIR_STAGES[0]: {"REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"},
                _REPAIR_STAGES[1]: {
                    "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD",
                    "AFTER_OBSERVED_UNATTRIBUTED",
                },
                _REPAIR_STAGES[2]: {"AFTER_OBSERVED_UNATTRIBUTED"},
                _REPAIR_STAGES[3]: {"AFTER_OBSERVED_UNATTRIBUTED"},
            }[repair_stage]
        if observed not in allowed or (
            readback is not None and observed != "AFTER_OBSERVED_UNATTRIBUTED"
        ):
            result = {
                **result,
                "observed_image_state": observed,
                "state": "CONFLICTING_TERMINAL_JOURNAL_HOLD",
            }
        if (
            _read_terminal_journal(directory, name, expected=intent) != first
            or _preserved_files(directory, exclude=name) != preserved
            or tx._directory_identity(os.fstat(directory)) != identity
            or tx._directory_identity(journal_directory.lstat()) != identity
        ):
            raise ValueError("terminal inspection journal changed")
        return {
            **result,
            "schema": "cooperative_terminal_task_recovery_v1",
            "journal_stage": stage,
            "journal_sha256": first[1],
            "before_oid": before_oid,
            "candidate_oid": candidate,
            "proposal_reconstructed_from_journal": True,
            # The observed remote image and durable local resolution are
            # independent: an AFTER image alone never discharges a hold.
            # A recorded resolution with a contradictory image is also HOLD.
            "terminal_journal_resolution_pending": (
                result["state"] != "AFTER_OBSERVED_UNATTRIBUTED"
                or (stage != "VERIFIED" and readback is None)
            ),
            "terminal_ack_readback_recorded": (
                readback is not None and readback[0]["terminal_ack_readback_verified"]
            ),
            "terminal_outcome_readback_recorded": (
                readback is not None
                and readback[0].get("terminal_outcome_readback_verified") is True
            ),
            "terminal_projection_repair_journal_stage": repair_stage,
            "terminal_projection_repair_recorded": (
                readback is not None
                and readback[0].get("terminal_projection_repair_verified") is True
            ),
            "terminal_repair_readback_recorded": (
                readback is not None
                and readback[0].get("terminal_repair_readback_verified") is True
            ),
            **_FLAGS,
        }
    finally:
        os.close(directory)


__all__ = [
    "render_terminal_owner_authorization",
    "terminal_task_policy_evidence_sha256",
    "execute_cooperative_terminal_task",
    "inspect_cooperative_terminal_task",
    "render_terminal_ack_readback_authorization",
    "record_acknowledged_terminal_readback",
    "render_terminal_observed_outcome_authorization",
    "record_observed_terminal_outcome",
    "render_terminal_projection_repair_authorization",
    "execute_terminal_projection_repair",
    "render_terminal_repair_readback_authorization",
    "record_terminal_repair_readback",
    "render_refreshed_terminal_projection_repair_authorization",
    "execute_refreshed_terminal_projection_repair",
    "render_refreshed_terminal_repair_readback_authorization",
    "record_refreshed_terminal_repair_readback",
]
