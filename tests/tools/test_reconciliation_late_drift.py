"""Independent late observation drift tests on captured reconciliation writer."""

import json
from datetime import timedelta

import pytest

from tests.tools.test_github_coordination_partial_reconciliation import (
    ReconciliationWire,
    authorize,
    execute,
    preview,
)
from tests.tools.test_github_coordination_production_rollover_preview import NOW
from tools import github_coordination_partial_reconciliation as repair
from tools import github_coordination_rollover_transaction as tx


@pytest.fixture
def ready(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "tools.github_coordination_production_rollover_preview._clock", lambda: NOW
    )
    monkeypatch.setattr(tx, "_clock", lambda: NOW)
    wire = ReconciliationWire(tmp_path, monkeypatch)
    wire.setup_authorization()
    directory = tmp_path / "journal"
    directory.mkdir(mode=0o700)
    wire.write_fault = "revoked-after-cas"
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    wire.write_fault = None
    wire.terminal_new_ci = True
    monkeypatch.setattr(tx, "_clock", lambda: NOW + timedelta(hours=2))
    original = directory / f"rollover-{wire.registry_oid}.jsonl"
    raw = authorize(wire, preview(wire, directory, original))
    return wire, directory, original, raw


def _mutate(wire, body):
    wire.comment["body"] = body
    wire.comment["updated_at"] = "2026-12-01T12:00:02Z"
    wire.issue["updated_at"] = wire.comment["updated_at"]


def _stage(wire, directory):
    p = directory / f"rollover-resolution-{wire.registry_oid}.jsonl"
    return json.loads(p.read_bytes().splitlines()[-1])["stage"]


def test_material_final_projection_readback(ready, monkeypatch):
    wire, directory, original, raw = ready
    saved = original.read_bytes()
    old = repair._ReconciliationApi.require_expected_new_ci
    changed = []

    def drift(api, plan, **kwargs):
        old(api, plan, **kwargs)
        if wire.comment["body"] == wire.plan.new_comment_body:
            _mutate(wire, wire.plan.old_comment_body)
            changed.append(True)

    monkeypatch.setattr(repair._ReconciliationApi, "require_expected_new_ci", drift)
    with pytest.raises(tx.RolloverReconciliationRequired):
        execute(wire, directory, raw)
    assert changed and original.read_bytes() == saved
    assert _stage(wire, directory) == "ACKNOWLEDGED"


def test_final_owner_read_after_patch_must_recheck_projection(ready, monkeypatch):
    wire, directory, original, raw = ready
    saved = original.read_bytes()
    old = repair._ReconciliationApi.require_owner_acceptance
    post_patch = []

    def drift(api, comment, body):
        old(api, comment, body)
        if wire.comment["body"] == wire.plan.new_comment_body:
            post_patch.append(True)
            # Before material census the first approval is checked; the
            # second approval is the last remote read before durable success.
            if len(post_patch) == 2:
                _mutate(wire, wire.plan.old_comment_body)

    monkeypatch.setattr(repair._ReconciliationApi, "require_owner_acceptance", drift)
    with pytest.raises(tx.RolloverReconciliationRequired):
        execute(wire, directory, raw)
    assert len(post_patch) == 2 and original.read_bytes() == saved
    assert _stage(wire, directory) == "ACKNOWLEDGED"


def test_dispatch_owner_read_must_not_overwrite_changed_projection(ready, monkeypatch):
    wire, directory, original, raw = ready
    saved = original.read_bytes()
    old = repair._ReconciliationApi.require_owner_acceptance
    changed = []

    def drift(api, comment, body):
        old(api, comment, body)
        p = directory / f"rollover-resolution-{wire.registry_oid}.jsonl"
        if p.exists() and _stage(wire, directory) == "DISPATCH-INTENT" and not changed:
            _mutate(wire, wire.plan.old_comment_body + "\nexternal conflicting edit")
            changed.append(True)

    monkeypatch.setattr(repair._ReconciliationApi, "require_owner_acceptance", drift)
    with pytest.raises(tx.RolloverReconciliationRequired):
        execute(wire, directory, raw)
    assert changed and original.read_bytes() == saved
    assert [kind for kind, _ in wire.writes] == ["refs"]
    assert _stage(wire, directory) == "DISPATCH-INTENT"
