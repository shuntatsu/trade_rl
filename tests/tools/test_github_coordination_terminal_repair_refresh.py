"""Read-only fresh terminal recovery material over native Git and fixture HTTP."""

from __future__ import annotations

import hashlib
from copy import deepcopy

import pytest

from tests.tools.test_github_coordination_cooperative_rollover import env as env
from tests.tools.test_github_coordination_production_rollover_preview import TOKEN
from tests.tools.test_github_coordination_terminal_observation import (
    merged_task as merged_task,
)
from tests.tools.test_github_coordination_terminal_transaction import (
    _interrupt_before_terminal_projection,
)
from tests.tools.test_github_coordination_terminal_transaction import (
    terminal_tx as terminal_tx,
)
from tools import github_coordination_terminal_transaction as terminal
from tools.github_coordination_cooperative_bootstrap import REPOSITORY


def _pins(terminal_tx):
    wire, pins, args, _, _, journal, _ = terminal_tx
    return dict(
        expected_before_oid=args["plan"].before_oid,
        expected_candidate_oid=args["candidate_oid"],
        expected_evidence_sha256=args["expected_evidence_sha256"],
        expected_journal_sha256=hashlib.sha256(journal.read_bytes()).hexdigest(),
        expected_main_sha=pins["expected_main_sha"],
        source_repository=wire.root,
        journal_directory=journal.parent,
    )


def _observe(pins):
    from tools.github_coordination_terminal_repair_refresh import (
        observe_terminal_repair_refresh,
    )

    return observe_terminal_repair_refresh(TOKEN, **pins)


def _snapshot(terminal_tx):
    wire, _, _, sends, _, journal, _ = terminal_tx
    return (
        wire.git("for-each-ref"),
        deepcopy(wire.comment),
        tuple(sends),
        {p.name: p.read_bytes() for p in journal.parent.iterdir()},
    )


def test_fresh_material_binds_unrelated_new_pr_without_dispatch(
    terminal_tx, monkeypatch
):
    wire, _, _, _, _, _, _ = terminal_tx
    _interrupt_before_terminal_projection(terminal_tx, monkeypatch, "REF-ACKNOWLEDGED")
    pins = _pins(terminal_tx)
    baseline = _observe(pins)
    assert baseline["original_inventory_matches"] is True
    wire.git("update-ref", "refs/heads/fixture/unrelated", wire.main)
    wire.refs["fixture/unrelated"] = wire.main
    original = wire.response

    def response(path, query):
        if path == f"/repos/{REPOSITORY}/pulls" and query.get("state") == "open":
            return [
                {
                    "number": 9999,
                    "head": {
                        "sha": wire.main,
                        "ref": "fixture/unrelated",
                        "repo": wire.repo,
                    },
                    "base": {"sha": wire.main, "ref": "main", "repo": wire.repo},
                }
            ]
        return original(path, query)

    monkeypatch.setattr(wire, "response", response)
    frozen = _snapshot(terminal_tx)
    fresh = _observe(pins)
    assert fresh["original_inventory_matches"] is False
    assert [r["number"] for r in fresh["fresh_inventory"]["pull_requests"]] == [9999]
    assert (
        terminal.core._digest(fresh["fresh_inventory"])
        == fresh["fresh_inventory_sha256"]
    )
    assert (
        terminal.core._digest({k: v for k, v in fresh.items() if k != "binding_sha256"})
        == fresh["binding_sha256"]
    )
    assert fresh["fresh_inventory_sha256"] != baseline["fresh_inventory_sha256"]
    assert fresh["original_inventory_sha256"] == baseline["original_inventory_sha256"]
    assert fresh["journal_sha256"] == pins["expected_journal_sha256"]
    assert fresh["state"] == "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
    assert fresh["current_main_sha"] == pins["expected_main_sha"]
    assert fresh["terminal_dispatch_authorized"] is False
    assert fresh["current_material_reconciled"] is False
    assert fresh["remote_writes"] is False
    assert fresh["binding_sha256"] != baseline["binding_sha256"]
    assert _observe(pins) == fresh
    assert _snapshot(terminal_tx) == frozen


def test_fresh_material_observes_later_first_parent_main_only(terminal_tx, monkeypatch):
    wire, _, _, _, _, _, _ = terminal_tx
    _interrupt_before_terminal_projection(terminal_tx, monkeypatch, "REF-ACKNOWLEDGED")
    pins = _pins(terminal_tx)
    base = wire.main
    tree = wire.oid("rev-parse", base + "^{tree}")
    later = wire.commit(tree, "later main", base)
    wire.git("update-ref", "refs/heads/main", later, base)
    wire.main = wire.refs["main"] = later
    frozen = _snapshot(terminal_tx)
    with pytest.raises(ValueError):
        _observe(pins)
    result = _observe(pins | {"expected_main_sha": later})
    assert result["historical_main_sha"] == base
    assert result["current_main_sha"] == later
    assert result["original_inventory_matches"] is False
    assert result["current_implementation_reviewed"] is False
    assert result["terminal_dispatch_authorized"] is False
    assert _snapshot(terminal_tx) == frozen


@pytest.mark.parametrize(
    "fault",
    (
        "journal-pin",
        "unregistered-agent",
        "affected-pr",
        "projection",
        "old-approval",
        "old-review",
        "inventory-race",
    ),
)
def test_fresh_material_refuses_critical_drift(terminal_tx, monkeypatch, fault):
    wire, _, _, _, _, _, _ = terminal_tx
    _interrupt_before_terminal_projection(terminal_tx, monkeypatch, "REF-ACKNOWLEDGED")
    pins = _pins(terminal_tx)
    if fault == "journal-pin":
        pins["expected_journal_sha256"] = "f" * 64
    elif fault == "unregistered-agent":
        wire.refs["agent/fixture-unregistered/e0001-shuntatsu"] = wire.main
    elif fault == "affected-pr":
        original = wire.response

        def response(path, query):
            if path == f"/repos/{REPOSITORY}/pulls" and query.get("state") == "open":
                return [
                    {
                        "number": 99,
                        "head": {
                            "sha": wire.merge,
                            "ref": wire.new_branch,
                            "repo": wire.repo,
                        },
                        "base": {"sha": wire.main, "ref": "main", "repo": wire.repo},
                    }
                ]
            return original(path, query)

        monkeypatch.setattr(wire, "response", response)
    elif fault == "projection":
        wire.comment["body"] += " external edit"
    elif fault == "old-approval":
        wire.approval["body"] += " revoked"
    elif fault == "old-review":
        wire.block_review_pr = max(wire.successor_prs)
    else:
        original_inventory = terminal._TerminalAckReadApi.inventory
        count = 0

        def inventory(api):
            nonlocal count
            result = original_inventory(api)
            count += 1
            if count == 1:
                wire.refs["fixture/concurrent-ref"] = wire.main
            return result

        monkeypatch.setattr(terminal._TerminalAckReadApi, "inventory", inventory)
    frozen = _snapshot(terminal_tx)
    with pytest.raises(ValueError):
        _observe(pins)
    assert _snapshot(terminal_tx) == frozen


def test_fresh_material_refuses_original_projection_intent(terminal_tx, monkeypatch):
    wire, _, args, _, fault, _, _ = terminal_tx
    fault["kind"] = "projection_not_applied"
    with pytest.raises(terminal.tx.RolloverReconciliationRequired):
        terminal.execute_cooperative_terminal_task(TOKEN, **args)
    frozen = _snapshot(terminal_tx)
    with pytest.raises(ValueError, match="before projection dispatch"):
        _observe(_pins(terminal_tx))
    assert _snapshot(terminal_tx) == frozen
