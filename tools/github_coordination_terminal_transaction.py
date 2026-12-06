"""Owner-bound terminal CAS and projection; no lease renewal or Issue closure.

The production writer accepts only the exact fresh terminal witness and
reviewed runtime, with a new owner comment. Uncertain dispatch is never
retried. Recovery is an independent read-only classification.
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
    _observe_terminal_task,
    _TerminalReadApi,
)
from tools.github_lease_reconciliation import _inspect_visible_registry, _object, _sha

_SCHEMA = "cooperative_terminal_task_intent_v1"
_MANIFEST = "cooperative_terminal_owner_evidence_v1"
_OWNER_STATEMENT = (
    "I authorize exactly this post-merge terminal Task reconciliation. "
    "I accept the registered Task's completion criteria, exact historical merge, "
    "fresh visible material reconciliation, reviewed terminal implementation and CI. "
    "I have quiesced other writers and accept the residual risk of unavailable "
    "nonessential history; no material conflict is waived. This does not authorize "
    "new leases, worker execution, parent Issue closure, deletion, economic execution, retry or rollback."
)
_NAME = re.compile(r"terminal-([0-9a-f]{40})\.jsonl")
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
    message: str, candidate: str, implementation: dict[str, Any]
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
        "schema": _MANIFEST,
        "repository": REPOSITORY,
        "before_oid": w["before_oid"],
        "candidate_oid": after,
        "after_registry_digest": w["after_registry_digest"],
        "observation_sha256": w["observation_sha256"],
        "history_sha256": _hash(message.encode()),
        "task_id": obs["task_id"],
        "main_sha": main,
        "implementation": deepcopy(implementation),
        "owner_statement": _OWNER_STATEMENT,
    }


def _owner_body(manifest: dict[str, Any]) -> tuple[str, str]:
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
    message: str, candidate: str, implementation: dict[str, Any], owner_comment_id: int
) -> dict[str, Any]:
    _, obs = _witness(message)
    manifest = _manifest(message, candidate, implementation)
    body, digest = _owner_body(manifest)
    before, after = manifest["before_oid"], manifest["candidate_oid"]
    return {
        "schema": _SCHEMA,
        "before_oid": before,
        "candidate_oid": after,
        "manifest": manifest,
        "evidence_sha256": digest,
        "owner_comment_id": core._positive(owner_comment_id, "terminal owner comment"),
        "owner_body_sha256": _hash(body.encode()),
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
        core._positive(
            intent.get("owner_comment_id"), "terminal journal owner comment"
        ),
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


def _require_no_unresolved_terminal(directory: int) -> None:
    """Shared rollover-directory guard; never infer that an intent is absent."""
    for name in sorted(os.listdir(directory)):
        if name.startswith("terminal-") and name.endswith(".jsonl"):
            rows, _ = _read_terminal_journal(directory, name)
            if rows[-1]["stage"] != "VERIFIED":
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
        self._terminal_body, _ = _owner_body(intent["manifest"])
        self._terminal_owner = intent["owner_comment_id"]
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
        self.require_owner_acceptance(self._terminal_owner, self._terminal_body)

    def _require_anchor_coverage(self, changed: set[str]) -> None:
        if not _TERMINAL_ANCHOR_PATHS <= changed:
            raise ValueError("implementation review did not cover the terminal writer")

    def require_terminal_implementation(self) -> None:
        manifest = self._terminal_intent["manifest"]
        self.require_reviewed_implementation(
            manifest["main_sha"], manifest["implementation"]
        )

    def require_refs(self, preview: Any, *, after: bool) -> None:
        intent = self._terminal_intent
        registry = intent["candidate_oid"] if after else intent["before_oid"]
        expected = replace(
            tx._expected_refs(preview, intent["before_oid"], after=True),
            registry=registry,
            main=self._obs["main_sha"],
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
            and self._approval_observed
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
            and self._approval_observed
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
                or not self._approval_observed
                or not self._implementation_observed
            ):
                raise ValueError("terminal CAS not enabled")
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
                or not self._approval_observed
                or not self._implementation_observed
            ):
                raise ValueError("terminal projection not enabled")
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
            expected_main_sha=obs["main_sha"],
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
    branch_tips = {row["name"]: row["sha"] for row in inventory["branches"]}
    if (
        len(branch_tips) != len(inventory["branches"])
        or branch_tips.get(REGISTRY_REF.removeprefix("refs/heads/")) != observed_oid
        or branch_tips.get("main") != obs["main_sha"]
        or any(branch_tips.get(name) != oid for name, oid in affected.items())
        or set(affected).intersection(inventory["unfinished_workflow_branches"])
        or any(
            row["head_ref"] in affected or row["base"] in affected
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
        if row["name"] == REGISTRY_REF.removeprefix("refs/heads/"):
            row["sha"] = plan.before_oid
    for row in normalized["task_projections"]:
        if row["comment_id"] == obs["comment_id"]:
            row["status"] = obs["previous_status"]
    if core._digest(normalized) != obs["inventory_sha256"]:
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
    if reader.finish_integration_observation() != obs["integration_evidence_sha256"]:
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
    owner_comment_id: int,
    source_repository: Path,
    journal_directory: Path,
    apply: bool = False,
) -> dict[str, Any]:
    """One approved terminal CAS and one projection PATCH; never replay an intent."""
    if apply is not True or type(source_repository) is not type(Path()):
        raise ValueError(
            "terminal transaction requires explicit owner apply and native source"
        )
    obs = _plan_observation(plan)
    intent = _intent(
        plan.history_message, candidate_oid, implementation, owner_comment_id
    )
    if (
        core._digest_pin(expected_evidence_sha256, "terminal owner evidence")
        != intent["evidence_sha256"]
    ):
        raise ValueError("terminal owner evidence digest differs")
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
        if (
            original[1] != obs["rollover_journal_sha256"]
            or original[0][-1]["stage"] != "VERIFIED"
            or intent["owner_comment_id"]
            == original[0][0]["intent"]["owner_authorization"]["owner_comment_id"]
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
            raise ValueError("fresh terminal observation differs from approved witness")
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
                api.require_terminal_implementation()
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
            "schema": "cooperative_terminal_task_receipt_v1",
            "before_oid": plan.before_oid,
            "candidate_oid": candidate_oid,
            "task_id": obs["task_id"],
            "comment_id": intent["comment_id"],
            "registry_persisted": True,
            "projection_published": True,
            "owner_authorization_observed": True,
            **_FLAGS,
        }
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
        if observed not in states[stage]:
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
            **_FLAGS,
        }
    finally:
        os.close(directory)


__all__ = [
    "render_terminal_owner_authorization",
    "execute_cooperative_terminal_task",
    "inspect_cooperative_terminal_task",
]
