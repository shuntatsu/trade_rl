"""Durable lease-clock invariants across the existing registry/CAS path."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import timedelta, timezone

import pytest

from tests.tools import test_github_coordination_disposable_e2e as disposable
from tests.tools import test_github_coordination_enrollment_transaction as tx
from tests.tools import test_github_lease_reconciliation_integration as expired
from tests.tools.test_github_coordination_enrollment_audit import (
    BRANCH,
    ISSUE,
    MAIN,
    NOW,
    REPO,
    FakeGitHub,
    audit,
    inputs,
)
from tools.agent_repo.coordination.enrollment import prepare_enrollment_projection
from tools.agent_repo.coordination.leases import heartbeat
from tools.agent_repo.coordination.model import TaskPhase
from tools.agent_repo.coordination.registry import (
    CoordinatorRegistry,
    parse_registry_bytes,
    plan_registry_transition,
)
from tools.github_coordination_disposable_e2e import prepare_disposable_registry_plan
from tools.github_coordination_ref_cas import ZERO_OID
from tools.github_lease_reconciliation import inspect_expired_lease_evidence

V2 = "coordinator_registry_v2"


def entry(lease=None, status=None, *, now=NOW, packet=None, bound=True):
    default_packet, default_lease, default_status = inputs()
    return prepare_enrollment_projection(
        packet or default_packet,
        lease or default_lease,
        status or default_status,
        repository=REPO,
        issue_number=ISSUE,
        issue_node_id="I_issue",
        current_main_sha=MAIN,
        observed_branch_sha=BRANCH,
        issue_is_open=True,
        now=now,
        bind_lease_timing=bound,
    )


def registry(*entries):
    return CoordinatorRegistry(REPO, entries, schema_version=V2)


def plan(before, candidate):
    return plan_registry_transition(
        before, candidate, expected_before_digest=before.digest()
    )


def encode(payload):
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()


def test_v2_persists_lease_lifetime_without_changing_legacy_bytes():
    _, lease, _ = inputs()
    later = heartbeat(lease, head_sha=BRANCH, observed_at=NOW)
    first = entry(lease)
    renewed = entry(later)
    assert first.status == renewed.status
    assert registry(first).digest() != registry(renewed).digest()
    payload = first.canonical_payload()
    assert payload["schema"] == "coordinator_enrollment_projection_v2"
    assert payload["lease_timing"] == {
        "heartbeat_us": 1795305300000000,
        "expires_us": 1795305900000000,
    }
    roundtrip = parse_registry_bytes(registry(first).canonical_bytes())
    assert roundtrip == registry(first)
    assert roundtrip.entries[0].lease_timing == first.lease_timing
    legacy1 = CoordinatorRegistry(REPO, (entry(lease, bound=False),))
    legacy2 = CoordinatorRegistry(REPO, (entry(later, bound=False),))
    assert legacy1.canonical_bytes() == legacy2.canonical_bytes()
    assert legacy1.canonical_payload()["schema"] == "coordinator_registry_v1"
    assert "lease_timing" not in legacy1.entries[0].canonical_payload()
    assert parse_registry_bytes(legacy1.canonical_bytes()) == legacy1


def test_v2_exact_utc_timing_is_offset_independent():
    _, lease, _ = inputs()
    tz = timezone(timedelta(hours=9))
    other = replace(
        lease,
        last_heartbeat_at=lease.last_heartbeat_at.astimezone(tz),
        expires_at=lease.expires_at.astimezone(tz),
    )
    assert (
        registry(entry(lease)).canonical_bytes()
        == registry(entry(other)).canonical_bytes()
    )


def test_v2_empty_registry_is_explicit_and_no_implicit_upgrade_or_downgrade():
    empty = registry()
    assert parse_registry_bytes(empty.canonical_bytes()) == empty
    assert empty.digest() != CoordinatorRegistry(REPO).digest()
    with pytest.raises(ValueError, match="schema|timing"):
        plan(empty, entry(bound=False))
    with pytest.raises(ValueError, match="schema|timing"):
        plan(CoordinatorRegistry(REPO), entry())
    with pytest.raises(ValueError, match="schema|timing"):
        CoordinatorRegistry(REPO, (entry(),))
    with pytest.raises(ValueError, match="schema|timing"):
        registry(entry(bound=False))


@pytest.mark.parametrize(
    "change",
    [
        {"heartbeat_us": True},
        {"expires_us": 1.0},
        {"heartbeat_us": 10**30},
        {"expires_us": 0},
        {"ttl_seconds": 600},
    ],
)
def test_v2_rejects_ambiguous_or_impossible_lease_clocks(change):
    payload = registry(entry()).canonical_payload()
    payload["entries"][0]["lease_timing"].update(change)
    with pytest.raises(ValueError):
        parse_registry_bytes(encode(payload))


def test_v2_cas_plans_same_epoch_renewal_and_rejects_stale_digest():
    _, lease, _ = inputs()
    before = registry(entry(lease))
    candidate = entry(heartbeat(lease, head_sha=BRANCH, observed_at=NOW))
    result = plan(before, candidate)
    assert result.operation == "update"
    assert result.after_registry.schema_version == V2
    assert result.after_registry.entries == (candidate,)
    assert result.after_digest != before.digest()
    assert result.cleanup_authorized is False
    with pytest.raises(ValueError, match="expected registry digest"):
        plan_registry_transition(
            result.after_registry, entry(lease), expected_before_digest=before.digest()
        )


@pytest.mark.parametrize("mutation", ["regress", "ttl", "gap", "new_epoch", "drop"])
def test_v2_rejects_invalid_renewal_or_epoch(mutation):
    _, lease, status = inputs()
    before = registry(entry(lease))
    if mutation == "regress":
        candidate = entry(
            replace(
                lease,
                last_heartbeat_at=lease.last_heartbeat_at - timedelta(seconds=1),
                expires_at=lease.expires_at - timedelta(seconds=1),
            )
        )
    elif mutation == "ttl":
        candidate = entry(
            replace(
                lease,
                ttl_seconds=1200,
                expires_at=lease.last_heartbeat_at + timedelta(seconds=1200),
            )
        )
    elif mutation == "gap":
        later = lease.expires_at
        candidate = entry(
            replace(
                lease,
                last_heartbeat_at=later,
                expires_at=later + timedelta(seconds=600),
            ),
            now=later,
        )
    elif mutation == "new_epoch":
        candidate = replace(
            entry(),
            status=replace(
                status,
                lease_epoch=2,
                lease_branch=status.lease_branch.replace("e0001-", "e0002-"),
            ),
        )
    else:
        candidate = entry(bound=False)
    with pytest.raises(ValueError, match="lease|timing|epoch|schema"):
        plan(before, candidate)


def test_v2_source_audit_rejects_backdated_renewal_after_durable_expiry():
    _, lease, status = inputs()
    before = registry(entry(lease))
    claimed = heartbeat(
        lease, head_sha=BRANCH, observed_at=lease.expires_at - timedelta(seconds=1)
    )
    # Caller can present a mathematically valid fresh lease even after the
    # stored lease expired. Source audit must use the persisted clock too.
    with pytest.raises(ValueError, match="stored lease.*expired"):
        audit(
            FakeGitHub(before),
            lease=claimed,
            status=replace(status, phase=TaskPhase.REVIEW),
            now=lease.expires_at,
        )


def test_v2_source_audit_binds_clock_and_accepts_live_renewal():
    _, lease, status = inputs()
    before = registry(entry(lease))
    renewal = heartbeat(lease, head_sha=BRANCH, observed_at=NOW)
    observation = audit(
        FakeGitHub(before),
        lease=renewal,
        status=replace(status, phase=TaskPhase.REVIEW),
    )
    assert observation.projection == entry(
        renewal, replace(status, phase=TaskPhase.REVIEW)
    )
    assert observation.plan.after_registry.schema_version == V2
    assert observation.enrollment_persisted is False
    assert observation.authoritative_registry_established is False


def test_v2_source_bound_transaction_roundtrip_and_expiry_fence():
    packet, lease, status = tx.packet_and_lease()
    prior = prepare_enrollment_projection(
        packet,
        lease,
        status,
        repository=tx.REPOSITORY,
        issue_number=tx.ISSUE,
        issue_node_id="I_issue",
        current_main_sha=tx.MAIN,
        observed_branch_sha=tx.BRANCH,
        issue_is_open=True,
        now=tx.NOW,
        bind_lease_timing=True,
    )
    before = CoordinatorRegistry(tx.REPOSITORY, (prior,), schema_version=V2)
    renewed = heartbeat(lease, head_sha=tx.BRANCH, observed_at=tx.NOW)
    candidate = prepare_enrollment_projection(
        packet,
        renewed,
        replace(status, phase=TaskPhase.REVIEW),
        repository=tx.REPOSITORY,
        issue_number=tx.ISSUE,
        issue_node_id="I_issue",
        current_main_sha=tx.MAIN,
        observed_branch_sha=tx.BRANCH,
        issue_is_open=True,
        now=tx.NOW,
        bind_lease_timing=True,
    )
    after = plan(before, candidate).after_registry
    g = tx.GraphQL()
    rest = tx.SourceRest(g, after)
    objects = tx.Objects(after)
    rest.before = before
    objects.before = before
    result = tx.run(g, rest, objects, lease=renewed, status=candidate.status)
    assert g.mutations == 1
    assert result["after_registry_digest"] == after.digest()
    assert result["source_readback_verified"] and result["registry_snapshot_verified"]
    assert result["authoritative_registry_established"] is False
    g = tx.GraphQL()
    rest = tx.SourceRest(g, after)
    objects = tx.Objects(after)
    rest.before = before
    objects.before = before
    with pytest.raises(ValueError, match="stored lease.*expired"):
        tx.run(
            g,
            rest,
            objects,
            lease=renewed,
            status=candidate.status,
            now=lease.expires_at,
        )
    assert g.mutations == 0


def test_v2_payload_bound_absent_ref_uses_explicit_schema():
    after = registry(entry())
    objects = disposable.FakeRegistryObjects(registry(), after)
    result = prepare_disposable_registry_plan(
        objects, repository=REPO, expected_oid=ZERO_OID, after_oid=disposable.B
    )
    assert result.before_digest == registry().digest()
    assert result.after_registry == after


def test_v2_expired_lease_hold_rejects_altered_supplied_clock():
    snap, lease, inventory = expired._actual_inputs()
    prior = snap.registry.entries[0]
    # Build the durable timing from the same lease even when the lease has expired.
    from tools.agent_repo.coordination.leases import LeaseTiming

    bound = replace(prior, lease_timing=LeaseTiming.from_lease(lease))
    reg = CoordinatorRegistry(snap.repository, (bound,), schema_version=V2)
    snap = replace(snap, registry=reg, registry_digest=reg.digest())
    args = dict(
        snapshot=snap,
        inventory=inventory,
        expected_main_sha=expired.BASE,
        attempts=[],
        artifacts=[],
        now=expired.NOW,
    )
    assert inspect_expired_lease_evidence(lease=lease, **args)["decision"] == "HOLD"
    forged = replace(
        lease,
        last_heartbeat_at=lease.last_heartbeat_at - timedelta(minutes=1),
        expires_at=lease.expires_at - timedelta(minutes=1),
    )
    with pytest.raises(ValueError, match="durable lease timing"):
        inspect_expired_lease_evidence(lease=forged, **args)


def test_v2_low_level_payload_cas_requires_explicit_current_time():
    from tools.github_coordination_ref_cas import compare_and_swap_registry_plan

    _, lease, _ = inputs()
    before = registry(entry(lease))
    candidate = entry(heartbeat(lease, head_sha=BRANCH, observed_at=NOW))
    transition = plan(before, candidate)
    objects = disposable.FakeRegistryObjects(before, transition.after_registry)
    api = disposable.ConcurrentGraphQL(oid=disposable.A)
    kwargs = dict(
        plan=transition,
        repository=REPO,
        ref_name=disposable.REF,
        expected_oid=disposable.A,
        after_oid=disposable.B,
        expected_coordinator_login=disposable.COORDINATOR,
        allow_unprotected_test_mutation=True,
    )
    with pytest.raises(ValueError, match="observation time"):
        compare_and_swap_registry_plan(api, objects, **kwargs)
    assert api.mutation_count == 0 and api.calls == []
    with pytest.raises(ValueError, match="stored lease.*expired"):
        compare_and_swap_registry_plan(
            api, objects, observed_at=lease.expires_at, **kwargs
        )
    assert api.mutation_count == 0 and api.calls == []
    result = compare_and_swap_registry_plan(api, objects, observed_at=NOW, **kwargs)
    assert result["after_registry_digest"] == transition.after_digest
    assert api.mutation_count == 1


def test_v2_generic_disposable_cas_checks_new_lease_clock_before_dispatch():
    from tools.github_coordination_disposable_e2e import execute_disposable_registry_cas

    _, lease, _ = inputs()
    after = registry(entry(lease))
    objects = disposable.FakeRegistryObjects(registry(), after)
    api = disposable.ConcurrentGraphQL(oid=None)
    kwargs = dict(
        repository=REPO,
        ref_name=disposable.REF,
        expected_oid=ZERO_OID,
        after_oid=disposable.B,
        expected_coordinator_login=disposable.COORDINATOR,
        allow_unprotected_test_mutation=True,
    )
    with pytest.raises(ValueError, match="candidate lease.*expired"):
        execute_disposable_registry_cas(
            api, objects, observed_at=lease.expires_at, **kwargs
        )
    assert api.mutation_count == 0 and api.calls == []
    result = execute_disposable_registry_cas(api, objects, observed_at=NOW, **kwargs)
    assert api.mutation_count == 1
    assert result["before_registry_digest"] == registry().digest()
    assert result["after_registry_digest"] == after.digest()


def test_v2_initial_epoch_requires_one():
    first = entry()
    bad = replace(
        first,
        status=replace(
            first.status,
            lease_epoch=2,
            lease_branch=first.status.lease_branch.replace("e0001-", "e0002-"),
        ),
    )
    with pytest.raises(ValueError, match="epoch 1"):
        plan(registry(), bad)


def test_v2_canonical_microseconds_reject_bool_and_preserve_half_open_window():
    from tools.agent_repo.coordination.leases import LeaseTiming

    _, lease, _ = inputs()
    clock = LeaseTiming.from_lease(lease)
    assert clock.is_current(lease.last_heartbeat_at)
    assert clock.is_current(lease.expires_at - timedelta(microseconds=1))
    assert not clock.is_current(lease.expires_at)
    assert not clock.is_current(lease.last_heartbeat_at - timedelta(microseconds=1))
    with pytest.raises(ValueError, match="UTC microseconds"):
        LeaseTiming(True, 10)
