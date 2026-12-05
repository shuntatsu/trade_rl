"""Authenticated-shaped GET-only recovery of a durable PATCH acknowledgement."""

from __future__ import annotations

import hashlib
import json
import os

import pytest

from tests.tools import test_github_coordination_partial_reconciliation as fixtures
from tests.tools.test_github_coordination_partial_reconciliation import (
    authorize,
    execute,
    inspect_repair,
    preview,
    prior_verifier,
)
from tests.tools.test_github_coordination_production_rollover_preview import TOKEN
from tools import github_coordination_cooperative_rollover as core
from tools import github_coordination_partial_reconciliation as repair
from tools import github_coordination_rollover_transaction as tx

partial = fixtures.partial


@pytest.fixture
def acknowledged(partial, monkeypatch):
    wire, directory, original = partial
    raw = authorize(wire, preview(wire, directory, original))
    original_observe = repair._observe_material

    def fail_after_ack(*args, **kwargs):
        if kwargs["published"]:
            raise RuntimeError("synthetic interruption during final material readback")
        return original_observe(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(repair, "_observe_material", fail_after_ack)
        with pytest.raises(tx.RolloverReconciliationRequired):
            execute(wire, directory, raw)
    path = directory / f"rollover-resolution-{wire.registry_oid}.jsonl"
    assert [r["stage"] for r in map(json.loads, path.read_bytes().splitlines())] == [
        "PREPARED",
        "DISPATCH-INTENT",
        "ACKNOWLEDGED",
    ]
    assert [kind for kind, _ in wire.writes] == ["refs", "projection"]
    assert inspect_repair(wire, directory, raw)["original_rollover_resolved"] is False
    return wire, directory, original, path, raw


def finalize(acknowledged, **overrides):
    wire, directory, _, path, raw = acknowledged
    params = dict(
        expected_before_oid=wire.registry_oid,
        expected_evidence_sha256=hashlib.sha256(raw).hexdigest(),
        expected_resolution_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        expected_current_main_sha=wire.main,
        source_repository=wire.root,
        implementation=wire.impl_pins,
        journal_directory=directory,
        record=True,
    )
    params.update(overrides)
    return repair.record_acknowledged_projection_readback(TOKEN, **params)


def test_acknowledged_readback_preserves_both_journals_and_admits_fresh_epoch(
    acknowledged,
):
    wire, directory, original, path, raw = acknowledged
    old_bytes, repair_bytes = original.read_bytes(), path.read_bytes()
    writes = list(wire.writes)
    old_main, main = wire.advance_reviewed_main()
    assert old_main != main
    refs = dict(wire.refs)
    receipt = finalize(acknowledged)
    assert receipt["original_rollover_resolved"] is True
    assert receipt["remote_writes"] is False
    assert receipt["retry_authorized"] is False
    assert receipt["worker_execution_authorized"] is False
    assert wire.refs == refs and wire.writes == writes
    assert original.read_bytes() == old_bytes and path.read_bytes() == repair_bytes
    receipt_path = directory / f"projection-readback-rollover-{wire.registry_oid}.jsonl"
    assert receipt_path.is_file()
    assert inspect_repair(wire, directory, raw)["original_rollover_resolved"] is True
    fd = tx._open_journal_directory(directory, exclusive=True)
    try:
        name = f"rollover-{wire.candidate}.jsonl"
        pins = tx._require_no_prior_intent(
            fd, name, schema=core._SCHEMA, verify_resolved_prior=prior_verifier(wire)
        )
        assert set(pins) == {original.name}
        tx._require_resolved_prior_unchanged(fd, pins, schema=core._SCHEMA)
        receipt_path.write_bytes(
            receipt_path.read_bytes().replace(
                b'"original_rollover_resolved":true',
                b'"original_rollover_resolved":false',
            )
        )
        with pytest.raises(ValueError):
            tx._require_resolved_prior_unchanged(fd, pins, schema=core._SCHEMA)
        with pytest.raises(ValueError):
            tx._require_no_prior_intent(
                fd,
                name,
                schema=core._SCHEMA,
                verify_resolved_prior=prior_verifier(wire),
            )
    finally:
        os.close(fd)
    with pytest.raises(FileExistsError):
        finalize(acknowledged)
    assert wire.writes == writes


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("wrong-digest", "exact acknowledged resolution digest"),
        ("before-image", "old projection roster no longer matches preview"),
        ("review-missing", "exact-head review is not approved"),
        ("foreign-approval", "owner acceptance"),
        ("no-ack", "exact acknowledged resolution digest"),
        ("active-new-ci", "unfinished affected workflow"),
        ("no-record", "explicit local record"),
    ],
)
def test_acknowledged_readback_refuses_incomplete_or_changed_state(
    acknowledged, fault, reason
):
    wire, directory, original, path, raw = acknowledged
    writes = list(wire.writes)
    overrides = {}
    if fault == "wrong-digest":
        overrides["expected_resolution_sha256"] = "1" * 64
    elif fault == "before-image":
        wire.comment["body"] = wire.plan.old_comment_body
    elif fault == "review-missing":
        wire.write_fault = fault
    elif fault == "foreign-approval":
        wire.write_fault = fault
    elif fault == "no-ack":
        path.write_bytes(b"\n".join(path.read_bytes().splitlines()[:-1]) + b"\n")
    elif fault == "active-new-ci":
        wire.terminal_new_ci = False
    elif fault == "no-record":
        overrides["record"] = False
    old = original.read_bytes()
    before = path.read_bytes()
    with pytest.raises(ValueError, match=reason):
        finalize(acknowledged, **overrides)
    assert wire.writes == writes
    assert original.read_bytes() == old and path.read_bytes() == before
    assert not list(directory.glob("projection-readback-rollover-*"))


def test_late_projection_drift_refuses_readback_record(acknowledged, monkeypatch):
    wire, directory, original, path, raw = acknowledged
    old = original.read_bytes()
    prior = path.read_bytes()
    observe = repair._ReconciliationApi.require_owner_acceptance
    calls = 0

    def drift(api, comment, body):
        nonlocal calls
        observe(api, comment, body)
        calls += 1
        if calls == 2:
            wire.comment["body"] = wire.plan.old_comment_body

    monkeypatch.setattr(repair._ReconciliationApi, "require_owner_acceptance", drift)
    with pytest.raises(
        ValueError, match="old projection roster no longer matches preview"
    ):
        finalize(acknowledged)
    assert calls == 2
    assert original.read_bytes() == old and path.read_bytes() == prior
    assert not list(directory.glob("projection-readback-rollover-*"))
    assert [kind for kind, _ in wire.writes] == ["refs", "projection"]
