"""Closed Task census over real Git and synthetic authenticated HTTPS."""

import hashlib
import json
import sys
import urllib.parse

import pytest

from tests.tools.test_github_coordination_production_rollover_preview import TOKEN
from tests.tools.test_github_coordination_terminal_repair_refresh import (
    _advance_reviewed_main,
    _observe,
    _pins,
    _snapshot,
)
from tests.tools.test_github_coordination_terminal_repair_refresh import (
    env as env,
)
from tests.tools.test_github_coordination_terminal_repair_refresh import (
    merged_task as merged_task,
)
from tests.tools.test_github_coordination_terminal_repair_refresh import (
    terminal_tx as terminal_tx,
)
from tests.tools.test_github_coordination_terminal_transaction import (
    _interrupt_before_terminal_projection,
)
from tools import github_coordination_completed_census as census
from tools import github_coordination_terminal_transaction as terminal


def test_completed_census_after_issue_close_and_later_main(terminal_tx, monkeypatch):
    wire, _, args, sends, _, journal, _ = terminal_tx
    _interrupt_before_terminal_projection(terminal_tx, monkeypatch, "REF-ACKNOWLEDGED")
    transport = wire.open
    requests = []

    def count(request, timeout):
        requests.append(request.get_method())
        return transport(request, timeout)

    monkeypatch.setattr(wire, "open", count)
    obs = _observe(_pins(terminal_tx) | {"refresh_integration_evidence": True})
    receipt = terminal.execute_refreshed_terminal_projection_repair(
        TOKEN,
        observation=obs,
        implementation=args["implementation"],
        source_repository=wire.root,
        journal_directory=journal.parent,
        apply=True,
    )
    assert receipt["terminal_projection_repair_verified"]
    repair_reads = sum(method == "GET" for method in requests)
    repair = journal.parent / terminal._terminal_readback_name(args["plan"].before_oid)
    wire.issue["state"] = "closed"
    wire.issue["updated_at"] = "2026-12-01T15:00:00Z"
    wire.issue["comments"] += 1
    post_close_response = wire.response

    def with_acceptance_note(path, query):
        value = post_close_response(path, query)
        if path.endswith(f"/issues/{wire.issue['number']}/comments"):
            return [
                *value,
                {
                    **wire.comment,
                    "id": 987654,
                    "body": "Final parent acceptance audit.",
                    "updated_at": wire.issue["updated_at"],
                },
            ]
        return value

    monkeypatch.setattr(wire, "response", with_acceptance_note)
    implementation = _advance_reviewed_main(wire, args["implementation"])
    current = dict(
        implementation["reviewed_successors"][-1],
        integrated_run_id=implementation["integrated_run_id"],
    )
    pins = dict(
        expected_before_oid=args["plan"].before_oid,
        expected_candidate_oid=args["candidate_oid"],
        expected_original_journal_sha256=hashlib.sha256(
            journal.read_bytes()
        ).hexdigest(),
        expected_repair_journal_sha256=hashlib.sha256(repair.read_bytes()).hexdigest(),
        expected_main_sha=wire.main,
        current_main_evidence=current,
        source_repository=wire.root,
        journal_directory=journal.parent,
    )
    frozen = _snapshot(terminal_tx)
    requests.clear()
    stages = []

    def read_only(request, timeout):
        if request.get_method() != "GET":
            assert request.get_method() == "POST"
            assert urllib.parse.urlsplit(request.full_url).path == "/graphql"
            assert json.loads(request.data)["query"].startswith("query ")
        return count(request, timeout)

    monkeypatch.setattr(wire, "open", read_only)
    result = census.observe_completed_terminal_census(
        TOKEN, **pins, progress=stages.append
    )
    audit_reads = sum(method == "GET" for method in requests)
    assert 0 < audit_reads < repair_reads
    assert stages == [
        "LOCAL_PINS",
        "REGISTRY_AND_HISTORY",
        "VISIBLE_INVENTORY",
        "HISTORICAL_TASK_REVIEW_AND_CI",
        "CURRENT_MAIN_REVIEW_AND_CI",
        "FINAL_READBACK",
    ]
    print(
        f"Synthetic completed census: {audit_reads} GETs; initial observation+repair: {repair_reads} GETs (different operations)"
    )
    assert result["schema"] == "completed_terminal_census_v1"
    assert result["visible_closed_task_count"] == 1
    assert result["current_main_review_verified"] is True
    assert result["historical_task_integration_verified"] is True
    assert result["terminal_journal_verified"] is True
    assert result["main_sha"] == wire.main
    assert result["registry_oid"] == args["candidate_oid"]
    assert (
        result["task_registry_complete"]
        is result["authoritative_registry_established"]
        is result["cleanup_authorized"]
        is result["remote_writes"]
        is result["production_dispatch_authorized"]
        is False
    )
    assert _snapshot(terminal_tx) == frozen
    assert sends == ["refs", "repair-projection"]

    # Invalid journal pins and current software pins cannot become a census.
    with pytest.raises(ValueError, match="journal pins"):
        census.observe_completed_terminal_census(
            TOKEN, **(pins | {"expected_repair_journal_sha256": "f" * 64})
        )
    with pytest.raises(ValueError, match="current main checkpoint"):
        census.observe_completed_terminal_census(
            TOKEN,
            **(
                pins
                | {
                    "current_main_evidence": current
                    | {"merge_sha": obs["current_main_sha"]}
                }
            ),
        )
    with monkeypatch.context() as patch:
        patch.setitem(wire.repo["permissions"], "admin", False)
        with pytest.raises(ValueError, match="identity or permissions"):
            census.observe_completed_terminal_census(TOKEN, **pins)
    with monkeypatch.context() as patch:
        patch.setitem(wire.issue, "state", "open")
        with pytest.raises(ValueError, match="closed Task"):
            census.observe_completed_terminal_census(TOKEN, **pins)
    with monkeypatch.context() as patch:
        patch.setitem(wire.comment, "body", wire.comment["body"] + "\nextra text")
        with pytest.raises(ValueError, match="canonical projection"):
            census.observe_completed_terminal_census(TOKEN, **pins)
    with monkeypatch.context() as patch:
        patch.setattr(wire, "block_review_pr", current["pr_number"])
        with pytest.raises(ValueError, match="exact-head review is not approved"):
            census.observe_completed_terminal_census(TOKEN, **pins)
    with monkeypatch.context() as patch:
        patch.setattr(wire, "fail_ci_run", current["integrated_run_id"])
        with pytest.raises(ValueError, match="CI is not successful"):
            census.observe_completed_terminal_census(TOKEN, **pins)
    with monkeypatch.context() as patch:
        patch.setitem(wire.refs, "main", args["implementation"]["merge_sha"])
        with pytest.raises(ValueError, match="source refs"):
            census.observe_completed_terminal_census(TOKEN, **pins)
    assert _snapshot(terminal_tx) == frozen


def test_completed_census_cli_is_read_only_and_checks_pin_fields(
    tmp_path, monkeypatch, capsys
):
    config = tmp_path / "pins.json"
    pins = dict(
        expected_before_oid="a" * 40,
        expected_candidate_oid="b" * 40,
        expected_original_journal_sha256="c" * 64,
        expected_repair_journal_sha256="d" * 64,
        expected_main_sha="e" * 40,
        current_main_evidence={},
    )
    config.write_text(json.dumps(pins))
    monkeypatch.setenv("GH_TOKEN", TOKEN)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "census",
            "--pins-json",
            str(config),
            "--source-repository",
            str(tmp_path),
            "--journal-directory",
            str(tmp_path),
        ],
    )
    calls = []

    def observer(token, *, source_repository, journal_directory, progress, **values):
        assert token == TOKEN and source_repository == journal_directory == tmp_path
        assert values == pins
        calls.append(True)
        progress("FINAL_READBACK")
        return {"remote_writes": False}

    monkeypatch.setattr(census, "observe_completed_terminal_census", observer)
    assert census.main() == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["remote_writes"] is False
    assert json.loads(captured.err)["stage"] == "FINAL_READBACK"
    assert TOKEN not in captured.out + captured.err
    config.write_text(json.dumps(pins | {"apply": True}))
    assert census.main() == 2 and len(calls) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out)["failed_stage"] == "CLI_PINS"
    assert json.loads(captured.out)["remote_writes"] is False
