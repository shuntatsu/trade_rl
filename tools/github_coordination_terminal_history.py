"""Immutable terminal candidate and history proof; no mutation or authority.

History proves the exact structural edge and immutable merge ancestry, not the
historical authenticity of CI, an owner comment or local journal. A separate
owner-authorized writer must freshly verify the full observation and candidate.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from tools.agent_repo.coordination.model import TaskCondition, TaskPhase
from tools.agent_repo.coordination.registry import REGISTRY_V2, CoordinatorRegistry
from tools.github_coordination_cooperative_bootstrap import (
    OWNER_LOGIN,
    REGISTRY_PATH,
    REGISTRY_REF,
    REPOSITORY,
)
from tools.github_coordination_lease_history import (
    _PREFIX,
    _canonical,
    _HistoryCommit,
    _message,
    _read_commit,
    _reject_duplicate_keys,
    _verify_rollover_edge,
)
from tools.github_coordination_registry_reader import (
    GitHubRegistryObjectReader,
    GitObjectReadApi,
)
from tools.github_lease_reconciliation import _main_first_parent_chain, _object, _sha

TERMINAL_PREFIX = "coordinator-terminal-task-v1:"
_DIGEST_FIELDS = frozenset(
    {
        "integration_evidence_sha256",
        "rollover_journal_sha256",
        "rollover_evidence_sha256",
        "registry_history_sha256",
        "inventory_sha256",
        "issue_roster_sha256",
        "other_comments_sha256",
        "historical_pr_sha256",
        "workflow_history_sha256",
    }
)
_FALSE_FIELDS = frozenset(
    {
        "registry_persisted",
        "projection_published",
        "terminal_dispatch_authorized",
        "worker_execution_authorized",
        "parent_acceptance_established",
        "historical_roster_complete",
        "cleanup_authorized",
        "retry_authorized",
    }
)
_OBSERVATION_FIELDS = (
    _DIGEST_FIELDS
    | _FALSE_FIELDS
    | {
        "schema",
        "decision",
        "registry_oid",
        "registry_root_oid",
        "rollover_before_oid",
        "rollover_verified_at_us",
        "registry_digest",
        "main_sha",
        "merge_sha",
        "merged_tree",
        "main_first_parent_chain",
        "merged_at",
        "task_id",
        "epoch",
        "pr_number",
        "merge_evidence",
        "previous_status",
        "proposed_status",
        "historical_lease_timing",
        "comment_id",
        "issue_identity",
        "affected_refs",
    }
)


@dataclass(frozen=True, slots=True)
class TerminalRegistryCandidate:
    before_oid: str
    before_registry_digest: str
    registry_root_oid: str
    after_registry: CoordinatorRegistry
    history_message: str
    observation_sha256: str
    production_dispatch_authorized: bool = field(default=False, init=False)
    registry_persisted: bool = field(default=False, init=False)
    cleanup_authorized: bool = field(default=False, init=False)


def _native_json(value: object, *, depth: int = 0) -> None:
    if depth > 16:
        raise ValueError("terminal observation JSON depth exceeds bound")
    if type(value) in (str, int, bool) or value is None:
        return
    if type(value) is list:
        for item in value:
            _native_json(item, depth=depth + 1)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _native_json(item, depth=depth + 1)
        return
    raise ValueError("terminal observation requires native JSON values")


def _exact_commit(api: GitObjectReadApi, oid: str) -> tuple[str, tuple[str, ...]]:
    row = _object(
        api._request_json("GET", f"git/commits/{oid}"), "terminal historical commit"
    )
    if _sha(row.get("sha"), "historical commit") != oid:
        raise ValueError("terminal historical commit identity differs")
    tree = _sha(
        _object(row.get("tree"), "historical tree").get("sha"), "historical tree"
    )
    parents = row.get("parents")
    if type(parents) is not list or len(parents) > 64:
        raise ValueError("terminal historical parents malformed")
    return tree, tuple(
        _sha(_object(parent, "historical parent").get("sha"), "historical parent")
        for parent in parents
    )


def _derive(
    api: GitObjectReadApi,
    before: _HistoryCommit,
    observation: object,
    *,
    expected_root_oid: str,
) -> TerminalRegistryCandidate:
    # Import at the boundary to avoid recursive history-reader initialization.
    from tools.github_coordination_cooperative_rollover import (
        _digest_pin,
        _implementation_review_chain,
        _positive,
    )
    from tools.github_coordination_terminal_observation import _merge_time

    _native_json(observation)
    if type(observation) is not dict or set(observation) != _OBSERVATION_FIELDS:
        raise ValueError("terminal observation fields differ")
    if (
        observation["schema"] != "cooperative_terminal_task_observation_v2"
        or observation["decision"] != "HOLD"
        or any(observation[k] is not False for k in _FALSE_FIELDS)
    ):
        raise ValueError("terminal observation cannot grant authority")
    if (
        before.registry.schema_version != REGISTRY_V2
        or before.registry.repository != REPOSITORY
        or not before.message.startswith(_PREFIX)
        or before.parent is None
        or observation["registry_oid"] != before.oid
        or observation["registry_digest"] != before.registry.digest()
        or observation["rollover_before_oid"] != before.parent
    ):
        raise ValueError("terminal observation predecessor differs")
    root = _sha(expected_root_oid, "terminal root")
    if _sha(observation["registry_root_oid"], "terminal observation root") != root:
        raise ValueError("terminal Registry root differs")
    for key in _DIGEST_FIELDS:
        _digest_pin(observation[key], key)
    epoch = _positive(observation["epoch"], "terminal epoch")
    pr = _positive(observation["pr_number"], "terminal PR")
    _positive(observation["comment_id"], "terminal comment")
    task = observation["task_id"]
    if type(task) is not str or not task:
        raise ValueError("terminal task ID differs")
    entries = [e for e in before.registry.entries if e.status.task_id == task]
    if len(entries) != 1:
        raise ValueError("terminal Task missing or ambiguous")
    old = entries[0]
    s, timing = old.status, old.lease_timing
    issue = observation["issue_identity"]
    if (
        type(issue) is not list
        or len(issue) != 6
        or type(issue[0]) is not int
        or issue[0] <= 0
        or type(issue[1]) is not int
        or issue[1] != old.issue_number
        or issue[2] != old.issue_node_id
        or issue[3] != f"https://api.github.com/repos/{old.repository}"
        or issue[4] != "open"
        or type(issue[5]) is not int
        or not 1 <= issue[5] <= 1000
    ):
        raise ValueError("terminal historical Issue identity differs")
    if (
        s.phase is not TaskPhase.PLANNED
        or s.condition is not TaskCondition.STALE
        or s.pr_id is not None
        or s.lease_epoch != epoch
        or epoch < 2
        or timing is None
        or _canonical(observation["previous_status"])
        != _canonical(s.canonical_payload())
        or _canonical(observation["historical_lease_timing"])
        != _canonical(timing.canonical_payload())
    ):
        raise ValueError("terminal historical Task fence differs")
    # Independently verify the immediately preceding single-Task rollover.
    prior = _read_commit(api, _reader(api), repository=REPOSITORY, oid=before.parent)
    old_entries = {entry.status.task_id: entry for entry in prior.registry.entries}
    new_entries = {entry.status.task_id: entry for entry in before.registry.entries}
    if (
        set(old_entries) != set(new_entries)
        or task not in old_entries
        or {name for name in new_entries if new_entries[name] != old_entries[name]}
        != {task}
    ):
        raise ValueError("terminal predecessor is not the exact single-Task rollover")
    _verify_rollover_edge(api, prior, before, old_entries[task], old)
    from tools.github_coordination_rollover_http import _agent_branch

    affected = observation["affected_refs"]
    prior_status = old_entries[task].status
    if (
        type(affected) is not dict
        or s.owner != OWNER_LOGIN
        or not 2 <= len(affected) <= 32
        or any(
            not _agent_branch(name) or not name.endswith("-" + OWNER_LOGIN)
            for name in affected
        )
        or affected.get(s.lease_branch) != s.head_sha
        or affected.get(prior_status.lease_branch) != prior_status.head_sha
    ):
        raise ValueError("terminal affected epoch refs differ")
    for oid in affected.values():
        _sha(oid, "terminal affected HEAD")
    # The verified journal timestamp is a pinned claim, not remote time proof.
    verified_at = observation["rollover_verified_at_us"]
    merged_at = _merge_time(observation["merged_at"])
    if (
        type(verified_at) is not int
        or not timing.heartbeat_us <= verified_at <= merged_at
        or merged_at + 1_000_000 > timing.expires_us
    ):
        raise ValueError("terminal historical merge time differs")
    chain, _ = _implementation_review_chain(observation["merge_evidence"])
    if (
        len(chain) != 1
        or chain[0]["pr_number"] != pr
        or chain[0]["pr_head_sha"] != s.head_sha
        or chain[0]["merge_sha"] != observation["merge_sha"]
    ):
        raise ValueError("terminal merge evidence differs")
    head = _sha(s.head_sha, "terminal historical HEAD")
    merge = _sha(observation["merge_sha"], "terminal historical merge")
    main = _sha(observation["main_sha"], "terminal historical main")
    tree = _sha(observation["merged_tree"], "terminal merged tree")
    head_tree, _ = _exact_commit(api, head)
    if head_tree != tree or _exact_commit(api, merge) != (tree, (s.base_sha, head)):
        raise ValueError("terminal normal merge tree or parent differs")
    if observation["main_first_parent_chain"] != _main_first_parent_chain(
        api, base=merge, current=main
    ):
        raise ValueError("terminal historical first-parent proof differs")
    proposed = replace(
        s,
        phase=TaskPhase.COMPLETE,
        condition=TaskCondition.HEALTHY,
        pr_id=str(pr),
        stale_reason=None,
        blocking_reason=None,
    )
    if _canonical(observation["proposed_status"]) != _canonical(
        proposed.canonical_payload()
    ):
        raise ValueError("terminal proposed status differs")
    after = replace(
        before.registry,
        entries=tuple(
            replace(old, status=proposed) if entry == old else entry
            for entry in before.registry.entries
        ),
    )
    obs_digest = hashlib.sha256(_canonical(observation).encode("utf-8")).hexdigest()
    message = _message(
        TERMINAL_PREFIX
        + _canonical(
            {
                "schema": "coordinator_terminal_task_history_v1",
                "before_oid": before.oid,
                "before_registry_digest": before.registry.digest(),
                "after_registry_digest": after.digest(),
                "observation_sha256": obs_digest,
                "observation": observation,
            }
        )
    )
    return TerminalRegistryCandidate(
        before.oid, before.registry.digest(), root, after, message, obs_digest
    )


def _verify_terminal_edge(
    api: GitObjectReadApi,
    before: _HistoryCommit,
    after: _HistoryCommit,
    *,
    expected_root_oid: str,
) -> TerminalRegistryCandidate:
    if after.parent != before.oid or not after.message.startswith(TERMINAL_PREFIX):
        raise ValueError("terminal history parent or witness differs")
    try:
        raw = json.loads(
            after.message[len(TERMINAL_PREFIX) :],
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("terminal witness JSON differs") from exc
    if type(raw) is not dict or set(raw) != {
        "schema",
        "before_oid",
        "before_registry_digest",
        "after_registry_digest",
        "observation_sha256",
        "observation",
    }:
        raise ValueError("terminal witness fields differ")
    derived = _derive(
        api, before, raw["observation"], expected_root_oid=expected_root_oid
    )
    if (
        derived.history_message != after.message
        or derived.after_registry != after.registry
    ):
        raise ValueError("terminal witness does not derive exact registry edge")
    return derived


def _reader(api: GitObjectReadApi) -> GitHubRegistryObjectReader:
    return GitHubRegistryObjectReader(
        api, expected_repository=REPOSITORY, registry_path=REGISTRY_PATH
    )


def prepare_terminal_registry_candidate(
    token: str, **observation_pins: Any
) -> TerminalRegistryCandidate:
    """Run the fresh owner-bound observer; derive bytes only, never stage them."""
    from tools.github_coordination_registry_snapshot import _ref_state
    from tools.github_coordination_terminal_observation import (
        _TerminalReadApi,
        observe_terminal_task,
    )

    result = observe_terminal_task(token, **observation_pins)
    api = _TerminalReadApi(
        token,
        task_id=result["task_id"],
        epoch=result["epoch"] - 1,
        candidate_oid=result["registry_oid"],
        source_repository=observation_pins["source_repository"],
        implementation=result["merge_evidence"],
    )
    api.identity()
    if (
        _ref_state(api, REGISTRY_REF) != result["registry_oid"]
        or _ref_state(api, "refs/heads/main") != result["main_sha"]
    ):
        raise ValueError("terminal candidate refs changed after observation")
    before = _read_commit(
        api, _reader(api), repository=REPOSITORY, oid=result["registry_oid"]
    )
    plan = _derive(
        api,
        before,
        result,
        expected_root_oid=observation_pins["expected_registry_root_oid"],
    )
    api.identity()
    if (
        _ref_state(api, REGISTRY_REF) != before.oid
        or _ref_state(api, "refs/heads/main") != result["main_sha"]
    ):
        raise ValueError("terminal candidate refs changed during derivation")
    return plan


def verify_terminal_registry_candidate(
    api: GitObjectReadApi, plan: TerminalRegistryCandidate, *, candidate_oid: str
) -> None:
    """Verify supplied immutable objects; not a trusted-owner write grant."""
    if (
        type(plan) is not TerminalRegistryCandidate
        or type(plan.after_registry) is not CoordinatorRegistry
        or plan.production_dispatch_authorized is not False
        or plan.registry_persisted is not False
        or plan.cleanup_authorized is not False
    ):
        raise ValueError("terminal candidate plan must remain non-authorizing")
    candidate = _sha(candidate_oid, "terminal candidate OID")
    if candidate == plan.before_oid:
        raise ValueError("terminal candidate must differ from predecessor")
    reader = _reader(api)
    before = _read_commit(
        api,
        reader,
        repository=REPOSITORY,
        oid=_sha(plan.before_oid, "terminal before OID"),
    )
    after = _read_commit(api, reader, repository=REPOSITORY, oid=candidate)
    derived = _verify_terminal_edge(
        api, before, after, expected_root_oid=plan.registry_root_oid
    )
    if derived != plan:
        raise ValueError("terminal candidate differs from exact plan")


__all__ = [
    "TerminalRegistryCandidate",
    "prepare_terminal_registry_candidate",
    "verify_terminal_registry_candidate",
]


def inspect_terminal_registry_candidate(
    token: str,
    plan: TerminalRegistryCandidate,
    *,
    candidate_oid: str,
    expected_main_sha: str,
    source_repository: Path,
) -> dict[str, Any]:
    """Classify exact registry/projection images before Issue closure; read only.

    A later first-parent main is permitted for inspection, never for dispatch.
    This is neither a fresh full material reconciliation nor write attribution.
    """
    from tools.agent_repo.coordination.github_state import render_status_comment
    from tools.github_coordination_cooperative_bootstrap import (
        OWNER_ID,
        REPOSITORY_ID,
        REPOSITORY_NODE_ID,
    )
    from tools.github_coordination_cooperative_rollover import _digest
    from tools.github_coordination_issue_projection import _stable_issue_comments
    from tools.github_coordination_lease_history import observe_retained_lease_history
    from tools.github_coordination_production_rollover_preview import _pinned_tree
    from tools.github_coordination_registry_snapshot import (
        _ref_state,
        observe_registry_snapshot,
    )
    from tools.github_coordination_rollover_source import _git
    from tools.github_coordination_terminal_observation import _TerminalReadApi

    if type(plan) is not TerminalRegistryCandidate or type(
        source_repository
    ) is not type(Path()):
        raise ValueError("terminal inspection requires native candidate and source")
    message = _message(plan.history_message)
    if not message.startswith(TERMINAL_PREFIX):
        raise ValueError("terminal inspection witness differs")
    try:
        witness = json.loads(
            message[len(TERMINAL_PREFIX) :], object_pairs_hook=_reject_duplicate_keys
        )
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("terminal inspection witness JSON differs") from exc
    obs = _object(
        _object(witness, "terminal witness").get("observation"), "terminal observation"
    )
    _native_json(obs)
    if (
        set(obs) != _OBSERVATION_FIELDS
        or type(obs["epoch"]) is not int
        or obs["epoch"] < 2
    ):
        raise ValueError("terminal inspection observation differs")
    before_oid = _sha(plan.before_oid, "terminal predecessor")
    candidate = _sha(candidate_oid, "terminal candidate")
    main = _sha(expected_main_sha, "inspection main")
    api = _TerminalReadApi(
        token,
        task_id=obs["task_id"],
        epoch=obs["epoch"] - 1,
        candidate_oid=before_oid,
        source_repository=source_repository,
        implementation=obs["merge_evidence"],
    )
    api.identity()
    verify_terminal_registry_candidate(api, plan, candidate_oid=candidate)
    before = _read_commit(api, _reader(api), repository=REPOSITORY, oid=before_oid)
    old = next(
        entry
        for entry in before.registry.entries
        if entry.status.task_id == obs["task_id"]
    )
    new = next(
        entry
        for entry in plan.after_registry.entries
        if entry.status.task_id == obs["task_id"]
    )
    head = _sha(old.status.head_sha, "terminal task HEAD")
    branch = old.status.lease_branch
    if branch is None:
        raise ValueError("terminal inspection missing lease branch")
    _pinned_tree(api, source_repository, main)
    historical_main = _sha(obs["main_sha"], "terminal historical main")
    ancestry = tuple(_main_first_parent_chain(api, base=historical_main, current=main))
    local = tuple(
        _git(
            source_repository,
            "rev-list",
            "--first-parent",
            f"{historical_main}..{main}",
        )
        .decode("ascii")
        .split()
    ) + (historical_main,)
    if ancestry != local:
        raise ValueError("terminal inspection main ancestry differs")

    def source() -> str:
        api.identity()
        if (
            _ref_state(api, "refs/heads/main") != main
            or _ref_state(api, "refs/heads/" + branch) != head
            or any(
                _ref_state(api, "refs/heads/" + name) != oid
                for name, oid in sorted(obs["affected_refs"].items())
            )
        ):
            raise ValueError("terminal inspection source refs differ")
        return _ref_state(api, REGISTRY_REF)

    observed = source()
    projection_state = "UNOBSERVED"
    if observed not in (before_oid, candidate):
        state = "CONFLICTING_REGISTRY_OID_OBSERVED"
    else:
        expected = before.registry if observed == before_oid else plan.after_registry
        snapshot = observe_registry_snapshot(
            api,
            expected_repository=REPOSITORY,
            ref_name=REGISTRY_REF,
            registry_path=REGISTRY_PATH,
            expected_repository_identity=(REPOSITORY_ID, REPOSITORY_NODE_ID),
        )
        if snapshot.ref_oid != observed or snapshot.registry != expected:
            raise ValueError("terminal inspection registry snapshot differs")
        history = observe_retained_lease_history(
            api, snapshot=snapshot, expected_root_oid=plan.registry_root_oid
        )
        retained = {
            epoch.projection.status.lease_branch: epoch.projection.status.head_sha
            for epoch in history.retained
        }
        if {**retained, branch: head} != obs["affected_refs"]:
            raise ValueError("terminal inspection retained epoch roster differs")
        first = _stable_issue_comments(api, old)
        issue, comments = first
        if (
            list(issue[:6]) != obs["issue_identity"]
            or _digest([row for row in comments if row[0] != obs["comment_id"]])
            != obs["other_comments_sha256"]
        ):
            raise ValueError(
                "terminal inspection other Issue comments or identity differ"
            )
        target = [row for row in comments if row[0] == obs["comment_id"]]
        if len(target) == 1 and target[0][1] == OWNER_ID:
            body = target[0][2]
            if (
                body == render_status_comment(old.status)
                and _digest([issue, comments]) == obs["issue_roster_sha256"]
            ):
                projection_state = "BEFORE"
            elif body == render_status_comment(new.status):
                projection_state = "AFTER"
            else:
                projection_state = "CONFLICTING"
        else:
            projection_state = "CONFLICTING"
        state = {
            (True, "BEFORE"): "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED",
            (False, "BEFORE"): "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD",
            (False, "AFTER"): "AFTER_OBSERVED_UNATTRIBUTED",
        }.get(
            (observed == before_oid, projection_state),
            "CONFLICTING_PROJECTION_OBSERVED",
        )
        if _stable_issue_comments(api, old) != first:
            raise ValueError("terminal inspection Issue projection changed")
    if source() != observed:
        raise ValueError("terminal inspection registry ref changed")
    return {
        "schema": "terminal_registry_inspection_v1",
        "state": state,
        "registry_oid": observed,
        "main_sha": main,
        "projection_state": projection_state,
        "terminal_dispatch_authorized": False,
        "retry_authorized": False,
        "write_attribution_verified": False,
        "cleanup_authorized": False,
        "parent_acceptance_established": False,
        "current_material_reconciled": False,
    }


__all__.append("inspect_terminal_registry_candidate")
