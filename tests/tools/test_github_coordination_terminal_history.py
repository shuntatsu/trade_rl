"""Immutable terminal witnesses: native Git, existing production-shaped reader."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import replace

import pytest

from tests.tools.test_github_coordination_cooperative_rollover import env as env
from tests.tools.test_github_coordination_production_rollover_preview import TOKEN
from tests.tools.test_github_coordination_terminal_observation import (
    merged_task as merged_task,
)
from tools import github_coordination_rollover_transaction as tx
from tools.agent_repo.coordination.registry import plan_registry_transition
from tools.github_coordination_cooperative_bootstrap import REGISTRY_REF
from tools.github_coordination_lease_history import observe_retained_lease_history
from tools.github_coordination_terminal_history import (
    prepare_terminal_registry_candidate,
    verify_terminal_registry_candidate,
)
from tools.github_coordination_terminal_observation import _TerminalReadApi


def test_terminal_candidate_and_retained_history_with_negative_controls(merged_task):
    wire, _, pins, journal = merged_task
    before = wire.git("for-each-ref")
    raw = journal.read_bytes()
    plan = prepare_terminal_registry_candidate(TOKEN, **pins)
    assert plan.before_oid == wire.candidate
    assert plan.production_dispatch_authorized is False
    original = wire.plan.after_registry
    complete = plan.after_registry.entries[0]
    assert complete.status.phase.value == "complete"
    assert complete.lease_timing == wire.plan.after_projection.lease_timing
    assert complete.status.base_sha == wire.plan.after_projection.status.base_sha
    assert complete.status.head_sha == wire.plan.after_projection.status.head_sha
    with pytest.raises(ValueError, match="phase transition"):
        plan_registry_transition(
            original, complete, expected_before_digest=original.digest()
        )
    candidate = wire.registry_commit(
        plan.after_registry, wire.candidate, message=plan.history_message
    )
    api = _TerminalReadApi(
        TOKEN,
        task_id=pins["task_id"],
        epoch=1,
        candidate_oid=wire.candidate,
        source_repository=wire.root,
        implementation=pins["merge_evidence"],
    )
    verify_terminal_registry_candidate(api, plan, candidate_oid=candidate)
    for bad in (
        replace(plan, registry_root_oid=wire.registry_oid),
        replace(plan, observation_sha256="f" * 64),
    ):
        with pytest.raises(ValueError):
            verify_terminal_registry_candidate(api, bad, candidate_oid=candidate)
    assert wire.git("for-each-ref") == before and journal.read_bytes() == raw
    # Apply only to the disposable native Git fixture, not to any real remote.
    wire.git("update-ref", REGISTRY_REF, candidate, wire.candidate)
    wire.refs[REGISTRY_REF.removeprefix("refs/heads/")] = candidate
    snapshot = replace(
        tx._snapshot(wire.plan, wire.candidate, after=True),
        ref_oid=candidate,
        registry=plan.after_registry,
        registry_digest=plan.after_registry.digest(),
    )
    history = observe_retained_lease_history(
        api, snapshot=snapshot, expected_root_oid=wire.registry_root
    )
    assert history.commit_oids[-2:] == (wire.candidate, candidate)
    assert history.retained[0].projection == wire.plan.before_projection
    assert history.cleanup_authorized is False
    # Keep all positive-state evidence and independently falsify the immutable edge.
    prefix, encoded = plan.history_message.split(":", 1)
    witness = json.loads(encoded)
    for fault in (
        "missing",
        "malformed",
        "lease",
        "head",
        "time",
        "digest",
        "authority",
        "wrong_parent",
        "wrong_root",
        "wrong_predecessor",
        "reopen",
    ):
        bad = deepcopy(witness)
        registry = plan.after_registry
        parent = wire.candidate
        if fault == "lease":
            registry = replace(
                registry,
                entries=(
                    replace(
                        complete,
                        lease_timing=replace(
                            complete.lease_timing,
                            expires_us=complete.lease_timing.expires_us + 1,
                        ),
                    ),
                ),
            )
            bad["after_registry_digest"] = registry.digest()
        elif fault == "head":
            bad["observation"]["merge_evidence"]["pr_head_sha"] = wire.old
        elif fault == "time":
            bad["observation"]["rollover_verified_at_us"] = (
                complete.lease_timing.expires_us
            )
        elif fault == "digest":
            bad["before_registry_digest"] = "0" * 64
        elif fault == "authority":
            bad["observation"]["terminal_dispatch_authorized"] = True
        elif fault == "wrong_parent":
            parent = wire.registry_oid
        elif fault == "wrong_root":
            bad["observation"]["registry_root_oid"] = wire.registry_oid
        elif fault == "wrong_predecessor":
            bad["observation"]["rollover_before_oid"] = wire.registry_root
        elif fault == "reopen":
            parent = candidate
            registry = original
            bad["before_oid"] = parent
            bad["before_registry_digest"] = plan.after_registry.digest()
            bad["after_registry_digest"] = registry.digest()
        # Reseal the observation so an outer digest mismatch cannot be the
        # only reason a semantically invalid transition fails.
        bad["observation_sha256"] = hashlib.sha256(
            json.dumps(
                bad["observation"],
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode()
        ).hexdigest()
        message = (
            prefix
            + ":"
            + json.dumps(
                bad,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        if fault == "missing":
            message = "ordinary update"
        elif fault == "malformed":
            message += " "
        oid = wire.registry_commit(registry, parent, message=message)
        wire.git("update-ref", REGISTRY_REF, oid)
        wire.refs[REGISTRY_REF.removeprefix("refs/heads/")] = oid
        with pytest.raises(ValueError):
            observe_retained_lease_history(
                api,
                snapshot=replace(
                    snapshot,
                    ref_oid=oid,
                    registry=registry,
                    registry_digest=registry.digest(),
                ),
                expected_root_oid=wire.registry_root,
            )
    assert journal.read_bytes() == raw and [x[0] for x in wire.writes] == [
        "refs",
        "projection",
    ]


def test_terminal_candidate_observes_partial_and_conflicting_states(
    merged_task, monkeypatch
):
    from tools.agent_repo.coordination.github_state import render_status_comment
    from tools.github_coordination_terminal_history import (
        inspect_terminal_registry_candidate,
    )

    wire, _, pins, journal = merged_task
    plan = prepare_terminal_registry_candidate(TOKEN, **pins)
    candidate = wire.registry_commit(
        plan.after_registry, wire.candidate, message=plan.history_message
    )
    before = wire.candidate
    ref = REGISTRY_REF.removeprefix("refs/heads/")
    raw = journal.read_bytes()
    comment = deepcopy(wire.comment)

    def observe(expected):
        refs = wire.git("for-each-ref")
        row = deepcopy(wire.comment)
        result = inspect_terminal_registry_candidate(
            TOKEN,
            plan,
            candidate_oid=candidate,
            expected_main_sha=pins["expected_main_sha"],
            source_repository=wire.root,
        )
        assert result["state"] == expected
        assert (
            result["terminal_dispatch_authorized"]
            is result["retry_authorized"]
            is result["write_attribution_verified"]
            is False
        )
        assert (
            wire.git("for-each-ref") == refs
            and wire.comment == row
            and journal.read_bytes() == raw
        )

    observe("BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED")
    wire.git("update-ref", REGISTRY_REF, candidate, before)
    wire.refs[ref] = candidate
    observe("REGISTRY_AFTER_PROJECTION_BEFORE_HOLD")
    wire.comment["body"] = render_status_comment(plan.after_registry.entries[0].status)
    wire.comment["updated_at"] = "2026-12-01T13:00:00Z"
    wire.issue["updated_at"] = wire.comment["updated_at"]
    observe("AFTER_OBSERVED_UNATTRIBUTED")
    wire.git("update-ref", REGISTRY_REF, before, candidate)
    wire.refs[ref] = before
    observe("CONFLICTING_PROJECTION_OBSERVED")
    wire.git("update-ref", REGISTRY_REF, wire.registry_oid, before)
    wire.refs[ref] = wire.registry_oid
    observe("CONFLICTING_REGISTRY_OID_OBSERVED")
    wire.git("update-ref", REGISTRY_REF, before, wire.registry_oid)
    wire.refs[ref] = before
    wire.comment.update(comment)
    wire.issue["updated_at"] = comment["updated_at"]
    wire.comment["body"] += "unexpected"
    observe("CONFLICTING_PROJECTION_OBSERVED")
    wire.git("update-ref", REGISTRY_REF, candidate, before)
    wire.refs[ref] = candidate
    wire.comment["body"] = render_status_comment(plan.after_registry.entries[0].status)
    merged = pins["expected_main_sha"]
    tree = wire.oid("rev-parse", merged + "^{tree}")
    later = wire.commit(tree, "later main", merged)
    wire.git("update-ref", "refs/heads/main", later, merged)
    wire.main = wire.refs["main"] = later
    pins["expected_main_sha"] = later
    observe("AFTER_OBSERVED_UNATTRIBUTED")
    side = wire.commit(tree, "side parent only", wire.plan.new_packet.base_sha, later)
    wire.git("update-ref", "refs/heads/main", side, later)
    wire.main = wire.refs["main"] = side
    pins["expected_main_sha"] = side
    with pytest.raises(ValueError, match="first-parent"):
        inspect_terminal_registry_candidate(
            TOKEN,
            plan,
            candidate_oid=candidate,
            expected_main_sha=side,
            source_repository=wire.root,
        )
    wire.git("update-ref", "refs/heads/main", later, side)
    wire.main = wire.refs["main"] = later
    pins["expected_main_sha"] = later
    original_response = wire.response
    wire.issue["comments"] += 1
    extra = dict(wire.comment, id=wire.comment["id"] + 1000, body="unrelated comment")

    def added_comment(path, query):
        if path.endswith(f"/issues/{wire.issue['number']}/comments"):
            return (
                [deepcopy(wire.comment), deepcopy(extra)]
                if query["page"] == "1"
                else []
            )
        return original_response(path, query)

    monkeypatch.setattr(wire, "response", added_comment)
    before_refs = wire.git("for-each-ref")
    with pytest.raises(ValueError, match="other Issue comments or identity differ"):
        inspect_terminal_registry_candidate(
            TOKEN,
            plan,
            candidate_oid=candidate,
            expected_main_sha=later,
            source_repository=wire.root,
        )
    assert wire.git("for-each-ref") == before_refs and journal.read_bytes() == raw
    assert [x[0] for x in wire.writes] == ["refs", "projection"]
