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
                    "state": "open",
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


def _append_approval(wire, monkeypatch, body):
    path = f"/repos/{REPOSITORY}/issues/1057/comments"
    response = wire.response
    old_rows = response(path, {})
    new_id = max(row["id"] for row in old_rows) + 1
    approval = dict(deepcopy(old_rows[-1]), id=new_id, body=body)

    def with_approval(route, query):
        if route == path:
            return [*deepcopy(old_rows), deepcopy(approval)]
        if route == f"/repos/{REPOSITORY}/issues/comments/{new_id}":
            return deepcopy(approval)
        return response(route, query)

    monkeypatch.setattr(wire, "response", with_approval)
    wire.parent_issue["comments"] += 1
    return new_id, approval


def test_refreshed_repair_requires_distinct_exact_manifest_and_first_patch(
    terminal_tx, monkeypatch
):
    import json
    import os

    wire, _, args, sends, _, journal, _ = terminal_tx
    _interrupt_before_terminal_projection(terminal_tx, monkeypatch, "REF-ACKNOWLEDGED")
    wire.git("update-ref", "refs/heads/fixture/unrelated", wire.main)
    wire.refs["fixture/unrelated"] = wire.main
    observation = _observe(_pins(terminal_tx))
    assert observation["original_inventory_matches"] is False
    implementation = args["implementation"]
    for key, value in (
        ("fresh_inventory_sha256", "f" * 64),
        ("binding_sha256", "f" * 64),
        ("terminal_dispatch_authorized", True),
        ("current_main_sha", "f" * 40),
    ):
        invalid = observation | {key: value}
        with pytest.raises(ValueError):
            terminal.render_refreshed_terminal_projection_repair_authorization(
                invalid, implementation=implementation
            )
    invalid = dict(observation)
    invalid.pop("preserved_journals_sha256")
    with pytest.raises(ValueError, match="fields differ"):
        terminal.render_refreshed_terminal_projection_repair_authorization(
            invalid, implementation=implementation
        )
    body = terminal.render_refreshed_terminal_projection_repair_authorization(
        observation, implementation=implementation
    )
    cid, approval = _append_approval(wire, monkeypatch, body)
    recovery = dict(
        observation=observation,
        implementation=implementation,
        owner_comment_id=cid,
        source_repository=wire.root,
        journal_directory=journal.parent,
        apply=True,
    )
    frozen = _snapshot(terminal_tx)
    with pytest.raises(ValueError):
        terminal.execute_refreshed_terminal_projection_repair(
            TOKEN, **(recovery | {"apply": False})
        )
    saved = approval["body"]
    approval["body"] += " revoked"
    with pytest.raises(ValueError, match="owner acceptance"):
        terminal.execute_refreshed_terminal_projection_repair(TOKEN, **recovery)
    approval["body"] = saved
    assert _snapshot(terminal_tx) == frozen
    receipt = terminal.execute_refreshed_terminal_projection_repair(TOKEN, **recovery)
    assert receipt["schema"] == "cooperative_terminal_projection_repair_v2"
    assert receipt["terminal_projection_repair_verified"] is True
    assert receipt["projection_ack_observed"] is True
    assert receipt["registry_cas_dispatched"] is receipt["retry_authorized"] is False
    assert (
        receipt["manifest"]["fresh_inventory_sha256"]
        == observation["fresh_inventory_sha256"]
    )
    assert sends == ["refs", "repair-projection"]
    assert wire.git("for-each-ref") == frozen[0]
    assert all(
        (journal.parent / name).read_bytes() == raw for name, raw in frozen[3].items()
    )
    repair = journal.parent / terminal._terminal_readback_name(args["plan"].before_oid)
    rows = [json.loads(line) for line in repair.read_bytes().splitlines()]
    assert [r["stage"] for r in rows] == list(terminal._REPAIR_STAGES)
    assert rows[-1]["receipt"] == receipt
    directory = terminal._open_journal_directory(journal.parent, exclusive=True)
    try:
        terminal._require_no_unresolved_terminal(directory)
    finally:
        os.close(directory)
    with pytest.raises(FileExistsError):
        terminal.execute_refreshed_terminal_projection_repair(TOKEN, **recovery)
    assert sends == ["refs", "repair-projection"]


def _advance_reviewed_main(wire, implementation, *, runtime_drift=False):
    from tools.github_coordination_cooperative_bootstrap import OWNER_ID
    from tools.independent_research_review import _render_receipt

    base = wire.main
    tree = wire.oid("rev-parse", base + "^{tree}")
    if runtime_drift:
        path = "tools/github_coordination_terminal_repair_refresh.py"
        raw = wire.git("show", f"{base}:{path}") + b"\n# changed fixture runtime\n"
        oid = wire.oid("hash-object", "-w", "--stdin", raw=raw)
        wire.git("read-tree", base)
        wire.git("update-index", "--cacheinfo", f"100644,{oid},{path}")
        tree = wire.oid("write-tree")
    head = wire.commit(tree, "fresh repair runtime candidate", base)
    merged = wire.commit(tree, "fresh repair runtime merge", base, head)
    branch = "fixture/refreshed-repair-runtime"
    number = max(wire.successor_prs) + 1
    pr = deepcopy(wire.pr)
    pr.update(
        number=number,
        id=54321,
        node_id="PR_fresh_repair",
        merge_commit_sha=merged,
        head={"ref": branch, "sha": head, "repo": wire.repo},
        base={"ref": "main", "sha": base, "repo": wire.repo},
    )
    review = {
        "id": 99999,
        "user": {"id": OWNER_ID},
        "commit_id": head,
        "state": "COMMENTED",
        "body": _render_receipt(
            {
                "schema": "software_source_review_v2",
                "head_sha": head,
                "publisher_user_id": OWNER_ID,
                "scope": "software-only",
                "disposition": "APPROVED",
                "reviewer_model_id": "fixture-reviewer",
                "review_result": "PASS",
                "blocking_findings": 0,
                "report": "Exact isolated fixture review of the later normally merged software runtime only, not actual production authorization.",
            }
        ),
    }
    wire.successor_prs[number] = pr, [review]
    full = {f"Lean Core tests ({i}/8)" for i in range(8)} | {
        "Lean Core",
        "PPO Runtime",
        "Market Store PostgreSQL",
    }
    for rid, sha, ref, event, names in (
        (700, head, branch, "push", {"Fast Push"}),
        (701, head, branch, "pull_request", full | {"PR Software Verification"}),
        (
            702,
            head,
            branch,
            "pull_request_review",
            {"Generic Independent Research Review"},
        ),
        (
            703,
            merged,
            "main",
            "push",
            full | {"Fast Push", "Main Integrated Software Verification"},
        ),
    ):
        wire.impl_runs[rid] = wire.ci_run(rid, sha, ref, event), sorted(names)
    wire.git("update-ref", "refs/heads/main", merged, base)
    wire.main = wire.refs["main"] = merged
    result = deepcopy(implementation)
    result["reviewed_successors"].append(
        dict(
            pr_number=number,
            pr_head_sha=head,
            merge_sha=merged,
            fast_run_id=700,
            full_run_id=701,
            review_run_id=702,
        )
    )
    result["integrated_run_id"] = 703
    return result


@pytest.mark.parametrize(
    "mode",
    ("lost-ack", "durable-ack", "unapplied", "late-inventory-drift", "review-revoked"),
)
def test_refreshed_repair_later_main_interruptions(terminal_tx, monkeypatch, mode):
    import json
    import os

    wire, _, args, sends, fault, journal, _ = terminal_tx
    _interrupt_before_terminal_projection(terminal_tx, monkeypatch, "REF-ACKNOWLEDGED")
    implementation = _advance_reviewed_main(wire, args["implementation"])
    observation = _observe(_pins(terminal_tx) | {"expected_main_sha": wire.main})
    assert observation["current_main_sha"] != observation["historical_main_sha"]
    with pytest.raises(ValueError, match="end at current main"):
        terminal.render_refreshed_terminal_projection_repair_authorization(
            observation, implementation=args["implementation"]
        )
    body = terminal.render_refreshed_terminal_projection_repair_authorization(
        observation, implementation=implementation
    )
    cid, _ = _append_approval(wire, monkeypatch, body)
    recovery = dict(
        observation=observation,
        implementation=implementation,
        owner_comment_id=cid,
        source_repository=wire.root,
        journal_directory=journal.parent,
        apply=True,
    )
    frozen = _snapshot(terminal_tx)
    # No stale approval can absorb a fresh unrelated ref after observation.
    wire.refs["fixture/unapproved-drift"] = wire.main
    with pytest.raises(ValueError, match="inventory differs beyond authorized change"):
        terminal.execute_refreshed_terminal_projection_repair(TOKEN, **recovery)
    wire.refs.pop("fixture/unapproved-drift")
    assert _snapshot(terminal_tx) == frozen
    record = terminal.tx._record

    def drift(stream, stage, **fields):
        record(stream, stage, **fields)
        if mode == "late-inventory-drift" and stage == "REPAIR-DISPATCH-INTENT":
            wire.refs["fixture/concurrent-unrelated"] = wire.main
        if mode == "review-revoked" and stage == "REPAIR-DISPATCH-INTENT":
            wire.block_review_pr = max(wire.successor_prs)
        if mode == "durable-ack" and stage == "REPAIR-ACKNOWLEDGED":
            raise RuntimeError("fixture interrupted after durable repair ACK")

    fault["kind"] = {
        "lost-ack": "projection_ack_loss",
        "unapplied": "projection_not_applied",
        "late-inventory-drift": None,
        "review-revoked": None,
        "durable-ack": None,
    }[mode]
    with monkeypatch.context() as patch:
        patch.setattr(terminal.tx, "_record", drift)
        with pytest.raises(terminal.tx.RolloverReconciliationRequired):
            terminal.execute_refreshed_terminal_projection_repair(TOKEN, **recovery)
    fault["kind"] = None
    repair = journal.parent / terminal._terminal_readback_name(args["plan"].before_oid)
    raw = repair.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    assert [r["stage"] for r in rows] == list(
        terminal._REPAIR_STAGES[: 3 if mode == "durable-ack" else 2]
    )
    assert all(
        (journal.parent / name).read_bytes() == data for name, data in frozen[3].items()
    )
    assert wire.git("for-each-ref") == frozen[0]
    assert sends == (
        ["refs"]
        if mode in ("late-inventory-drift", "review-revoked")
        else ["refs", "repair-projection"]
    )

    def guard():
        directory = terminal._open_journal_directory(journal.parent, exclusive=True)
        try:
            terminal._require_no_unresolved_terminal(directory)
        finally:
            os.close(directory)

    with pytest.raises(ValueError, match="repair.*not durably verified"):
        guard()
    with pytest.raises(FileExistsError):
        terminal.execute_refreshed_terminal_projection_repair(TOKEN, **recovery)
    if mode in ("late-inventory-drift", "review-revoked"):
        assert wire.comment == frozen[1]
        assert sends == ["refs"]
        return
    manifest = rows[0]["intent"]["manifest"]
    pins = dict(
        manifest=manifest,
        expected_repair_sha256=hashlib.sha256(raw).hexdigest(),
        expected_repair_stage=rows[-1]["stage"],
    )
    readback_body = terminal.render_refreshed_terminal_repair_readback_authorization(
        **pins
    )
    rid, _ = _append_approval(wire, monkeypatch, readback_body)
    readback = dict(
        **pins,
        owner_comment_id=rid,
        source_repository=wire.root,
        journal_directory=journal.parent,
        record=True,
    )
    if mode == "unapplied":
        with pytest.raises(ValueError, match="projection or registry image differs"):
            terminal.record_refreshed_terminal_repair_readback(TOKEN, **readback)
        with pytest.raises(ValueError, match="repair.*not durably verified"):
            guard()
    else:
        receipt = terminal.record_refreshed_terminal_repair_readback(TOKEN, **readback)
        assert receipt["schema"] == "cooperative_terminal_repair_readback_v2"
        assert receipt["terminal_repair_readback_verified"] is True
        assert receipt["projection_ack_observed"] is (mode == "durable-ack")
        assert (
            receipt["remote_writes"] is receipt["write_attribution_verified"] is False
        )
        guard()
        observed = terminal.inspect_cooperative_terminal_task(
            TOKEN,
            expected_before_oid=args["plan"].before_oid,
            expected_candidate_oid=args["candidate_oid"],
            expected_evidence_sha256=args["expected_evidence_sha256"],
            expected_main_sha=wire.main,
            source_repository=wire.root,
            journal_directory=journal.parent,
        )
        assert observed["terminal_journal_resolution_pending"] is False
        assert observed["terminal_repair_readback_recorded"] is True
        path = journal.parent / terminal._repair_readback_name(args["plan"].before_oid)
        saved = path.read_bytes()
        tampered = [json.loads(line) for line in saved.splitlines()]
        tampered[-1]["receipt"]["projection_ack_observed"] = not receipt[
            "projection_ack_observed"
        ]
        path.write_bytes(
            b"".join(terminal.tx._canonical_record(row) + b"\n" for row in tampered)
        )
        with pytest.raises(ValueError):
            guard()
        path.write_bytes(saved)
        guard()
    assert repair.read_bytes() == raw
    assert wire.git("for-each-ref") == frozen[0]
    assert sends == ["refs", "repair-projection"]


def test_refreshed_repair_refuses_reviewed_but_different_runtime(
    terminal_tx, monkeypatch
):
    wire, _, args, _, _, journal, _ = terminal_tx
    _interrupt_before_terminal_projection(terminal_tx, monkeypatch, "REF-ACKNOWLEDGED")
    implementation = _advance_reviewed_main(
        wire, args["implementation"], runtime_drift=True
    )
    observation = _observe(_pins(terminal_tx) | {"expected_main_sha": wire.main})
    body = terminal.render_refreshed_terminal_projection_repair_authorization(
        observation, implementation=implementation
    )
    cid, _ = _append_approval(wire, monkeypatch, body)
    frozen = _snapshot(terminal_tx)
    with pytest.raises(ValueError, match="executed rollover source differs"):
        terminal.execute_refreshed_terminal_projection_repair(
            TOKEN,
            observation=observation,
            implementation=implementation,
            owner_comment_id=cid,
            source_repository=wire.root,
            journal_directory=journal.parent,
            apply=True,
        )
    assert _snapshot(terminal_tx) == frozen


@pytest.mark.parametrize("rebound", [False, True])
def test_refreshed_repair_scaled_inventory_conditional_capacity(
    terminal_tx, monkeypatch, rebound
):
    import io
    import json
    import urllib.error
    import urllib.parse
    import urllib.request
    from collections import Counter
    from email.message import Message

    from tests.tools.test_rollover_scaled_capacity import COUNTS, ScaledWire
    from tools import github_coordination_production_workflow_history as history

    wire, _, args, sends, _, journal, _ = terminal_tx
    _interrupt_before_terminal_projection(terminal_tx, monkeypatch, "REF-ACKNOWLEDGED")
    implementation = _advance_reviewed_main(wire, args["implementation"])
    if rebound:
        wire.repo.update(
            pushed_at="2026-12-08T05:43:51Z", size=41957, open_issues_count=2
        )
    # Only unrelated synthetic history grows after interruption. The original
    # Task Issue and exact old authorization remain unchanged.
    extra_issues = [
        {
            "id": n,
            "number": n,
            "node_id": f"I_refreshed_{n}",
            "state": "open" if i == 0 else "closed",
            "comments": count,
            "updated_at": "2026-12-01T11:00:00Z",
            "repository_url": wire.issue["repository_url"],
        }
        for i, (n, count) in enumerate(
            zip(range(10000, 10143), COUNTS[2:], strict=True)
        )
    ]
    extra_prs = [
        {
            "pull_request": {},
            "repository_url": wire.issue["repository_url"],
            "state": "closed",
            "number": 20000 + i,
            "comments": 1 + int(i < 716),
        }
        for i in range(1820 - len(COUNTS))
    ]
    entries = extra_issues + extra_prs
    static = [
        row
        for entry in entries
        for row in ScaledWire.synthetic_comments(
            wire, entry["number"], 0, entry["comments"]
        )
    ]
    response = wire.response
    parent = f"/repos/{REPOSITORY}/issues/1057/comments"
    parent_rows = response(parent, {})
    assert len(parent_rows) == wire.parent_issue["comments"]

    def scaled_response(path, query):
        suffix = path.removeprefix(f"/repos/{REPOSITORY}/")
        page = int(query.get("page", "1"))
        if suffix == "issues":
            rows = [wire.issue, wire.parent_issue] + entries
            if query.get("state") == "open":
                rows = [r for r in rows if r["state"] == "open"]
            return rows[(page - 1) * 100 : page * 100]
        if suffix == "issues/comments":
            rows = [wire.comment, *parent_rows, *static]
            return rows[(page - 1) * 100 : page * 100]
        return response(path, query)

    monkeypatch.setattr(wire, "response", scaled_response)
    original_builder = urllib.request.build_opener
    total, charged, not_modified = Counter(), Counter(), Counter()
    phase = "observe"

    class Server:
        def __init__(self, delegate):
            self.delegate = delegate

        def open(self, request, timeout):
            result = self.delegate.open(request, timeout)
            total[phase] += 1
            if urllib.parse.urlsplit(request.full_url).path == "/graphql":
                return result
            if request.get_method() == "GET":
                with result:
                    raw = result.read()
                etag = '"' + hashlib.sha256(raw).hexdigest() + '"'
                headers = Message()
                headers["ETag"] = etag
                if request.get_header("If-none-match") == etag:
                    not_modified[phase] += 1
                    raise urllib.error.HTTPError(
                        request.full_url, 304, "Not Modified", headers, io.BytesIO()
                    )
                result = io.BytesIO(raw)
                result.headers = headers
            charged[phase] += 1
            return result

    monkeypatch.setattr(
        urllib.request, "build_opener", lambda *h: Server(original_builder(*h))
    )
    with history.production_conditional_reads(TOKEN) as stats:
        observed = _observe(
            _pins(terminal_tx)
            | {"expected_main_sha": wire.main, "refresh_integration_evidence": rebound}
        )
        assert (
            observed["fresh_inventory"]["closed_issue_count"] == len(extra_issues) - 1
        )
        body = terminal.render_refreshed_terminal_projection_repair_authorization(
            observed, implementation=implementation
        )
        cid, approval = _append_approval(wire, monkeypatch, body)
        parent_rows.append(approval)
        phase = "execute"
        receipt = terminal.execute_refreshed_terminal_projection_repair(
            TOKEN,
            observation=observed,
            implementation=implementation,
            owner_comment_id=cid,
            source_repository=wire.root,
            journal_directory=journal.parent,
            apply=True,
        )
        assert stats.not_modified == sum(not_modified.values())
    assert receipt["terminal_projection_repair_verified"] is True
    assert receipt["schema"] == (
        "cooperative_terminal_projection_repair_v3"
        if rebound
        else "cooperative_terminal_projection_repair_v2"
    )
    assert sends == ["refs", "repair-projection"]
    assert all(not_modified[p] > 0 for p in ("observe", "execute"))
    assert sum(charged.values()) < 4500
    print(
        "REFRESHED_REPAIR_CAPACITY",
        json.dumps(
            {
                "visible_combined_rows": len(entries) + 2,
                "visible_comments": len(static) + len(parent_rows) + 1,
                "requests": total,
                "simulated_primary_rest_charges": charged,
                "server_304": not_modified,
            },
            sort_keys=True,
        ),
    )


@pytest.mark.parametrize("autonomous", [False, True])
@pytest.mark.parametrize("lost_ack", [False, True])
def test_refreshed_integration_rebind_after_repository_metadata_drift(
    terminal_tx, monkeypatch, lost_ack, autonomous
):
    import json
    import os

    wire, _, args, sends, fault, journal, _ = terminal_tx
    _interrupt_before_terminal_projection(terminal_tx, monkeypatch, "REF-ACKNOWLEDGED")
    pins = _pins(terminal_tx)
    wire.repo.update(pushed_at="2026-12-08T05:43:51Z", size=41957, open_issues_count=2)
    frozen = _snapshot(terminal_tx)
    with pytest.raises(ValueError, match="historical integration evidence differs"):
        _observe(pins)
    observation = _observe(pins | {"refresh_integration_evidence": True})
    assert observation["schema"] == "terminal_repair_fresh_material_observation_v2"
    _, original = terminal._witness(args["plan"].history_message)
    assert (
        observation["integration_evidence_sha256"]
        == original["integration_evidence_sha256"]
    )
    assert (
        observation["refreshed_integration_evidence_sha256"]
        != original["integration_evidence_sha256"]
    )
    assert _snapshot(terminal_tx) == frozen
    # Another unrelated push/repository-stat change is not a Task-gate change.
    wire.repo.update(pushed_at="2026-12-08T06:43:51Z", size=42000, open_issues_count=3)
    assert _observe(pins | {"refresh_integration_evidence": True}) == observation
    body = terminal.render_refreshed_terminal_projection_repair_authorization(
        observation, implementation=args["implementation"]
    )
    assert "cooperative-terminal-projection-repair-authorization-v3" in body
    approval = {}
    if not autonomous:
        cid, _ = _append_approval(wire, monkeypatch, body)
        approval = {"owner_comment_id": cid}
    recovery = dict(
        observation=observation,
        implementation=args["implementation"],
        **approval,
        source_repository=wire.root,
        journal_directory=journal.parent,
        apply=True,
    )
    frozen = _snapshot(terminal_tx)
    if autonomous:
        with pytest.raises(ValueError):
            terminal.execute_refreshed_terminal_projection_repair(
                TOKEN, **(recovery | {"apply": False})
            )
        assert _snapshot(terminal_tx) == frozen
        # The absence of a fresh comment never substitutes for authenticated
        # owner/repository permission. Refuse before creating a repair journal.
        with monkeypatch.context() as patch:
            patch.setitem(wire.repo["permissions"], "admin", False)
            with pytest.raises(
                ValueError,
                match="production history repository identity or permissions differ",
            ):
                terminal.execute_refreshed_terminal_projection_repair(TOKEN, **recovery)
        assert _snapshot(terminal_tx) == frozen
        with pytest.raises(ValueError, match="autonomous recovery cannot claim"):
            terminal._recovery_comment(
                {"schema": terminal._AUTONOMOUS_REPAIR_SCHEMA}, 1
            )
        with pytest.raises(ValueError, match="positive native integer"):
            terminal._recovery_comment(
                {"schema": terminal._REBOUND_REPAIR_SCHEMA}, None
            )
    # A different, still-valid review receipt is fresh material, not cosmetic.
    from tools.independent_research_review import _render_receipt

    review = wire.successor_prs[original["pr_number"]][1][0]
    old_review = review["body"]
    envelope = json.loads(
        old_review.split("independent-review-receipt\n", 1)[1].split("\n", 1)[0]
    )
    payload = envelope["payload"]
    payload["report"] += (
        " Material replacement of this previously bound software review."
    )
    review["body"] = _render_receipt(payload)
    with pytest.raises(ValueError, match="refreshed integration evidence differs"):
        terminal.execute_refreshed_terminal_projection_repair(TOKEN, **recovery)
    assert _snapshot(terminal_tx) == frozen
    review["body"] = old_review
    # Change an immutable job identity while every conclusion remains green.
    # The new semantic digest still detects that the accepted proof changed.
    response = wire.response

    def change_job(run_id):
        def changed_job(path, query):
            value = response(path, query)
            if (
                path.endswith(f"actions/runs/{run_id}/attempts/1/jobs")
                and value["jobs"]
            ):
                value = deepcopy(value)
                value["jobs"][0]["id"] += 5000000
            return value

        return changed_job

    for run_key, reason in (
        ("full_run_id", "terminal after PR or workflow history differs"),
        ("integrated_run_id", "refreshed integration evidence differs"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(
                wire, "response", change_job(original["merge_evidence"][run_key])
            )
            with pytest.raises(ValueError, match=reason):
                terminal.execute_refreshed_terminal_projection_repair(TOKEN, **recovery)
        assert _snapshot(terminal_tx) == frozen
    # A valid new authorization cannot substitute the old immutable digest.
    invalid = observation | {"integration_evidence_sha256": "f" * 64}
    invalid["binding_sha256"] = terminal.core._digest(
        {k: v for k, v in invalid.items() if k != "binding_sha256"}
    )
    with pytest.raises(ValueError, match="original integration digest differs"):
        terminal.execute_refreshed_terminal_projection_repair(
            TOKEN, **(recovery | {"observation": invalid})
        )
    assert _snapshot(terminal_tx) == frozen

    if lost_ack:
        fault["kind"] = "projection_ack_loss"
        with pytest.raises(terminal.tx.RolloverReconciliationRequired):
            terminal.execute_refreshed_terminal_projection_repair(TOKEN, **recovery)
        fault["kind"] = None
        repair = journal.parent / terminal._terminal_readback_name(
            args["plan"].before_oid
        )
        repair_raw = repair.read_bytes()
        rows = [json.loads(line) for line in repair_raw.splitlines()]
        assert [r["stage"] for r in rows] == list(terminal._REPAIR_STAGES[:2])
        readback = dict(
            manifest=rows[0]["intent"]["manifest"],
            expected_repair_sha256=hashlib.sha256(repair_raw).hexdigest(),
            expected_repair_stage=rows[-1]["stage"],
        )
        rb_approval = {}
        if not autonomous:
            rb_body = terminal.render_refreshed_terminal_repair_readback_authorization(
                **readback
            )
            assert "cooperative-terminal-repair-readback-authorization-v3" in rb_body
            rid, _ = _append_approval(wire, monkeypatch, rb_body)
            rb_approval = {"owner_comment_id": rid}
        receipt = terminal.record_refreshed_terminal_repair_readback(
            TOKEN,
            **readback,
            **rb_approval,
            source_repository=wire.root,
            journal_directory=journal.parent,
            record=True,
        )
        assert receipt["schema"] == (
            "cooperative_terminal_repair_readback_v4"
            if autonomous
            else "cooperative_terminal_repair_readback_v3"
        )
        assert receipt["terminal_repair_readback_verified"] is True
        assert receipt["remote_writes"] is receipt["projection_ack_observed"] is False
        assert repair.read_bytes() == repair_raw
    else:
        receipt = terminal.execute_refreshed_terminal_projection_repair(
            TOKEN, **recovery
        )
        assert receipt["schema"] == (
            "cooperative_terminal_projection_repair_v4"
            if autonomous
            else "cooperative_terminal_projection_repair_v3"
        )
        assert receipt["terminal_projection_repair_verified"] is True
    if autonomous:
        assert receipt["owner_comment_id"] is None
        assert receipt["manifest"]["execution_policy"] == terminal._AUTONOMOUS_POLICY
        assert "owner_statement" not in receipt["manifest"]
        assert not receipt["registry_cas_dispatched"]
        assert receipt["owner_authorization_observed"] is False
    assert (
        receipt["manifest"]["original_integration_evidence_sha256"]
        == original["integration_evidence_sha256"]
    )
    assert (
        receipt["manifest"]["refreshed_integration_evidence_sha256"]
        == observation["refreshed_integration_evidence_sha256"]
    )
    assert sends == ["refs", "repair-projection"]
    assert wire.git("for-each-ref") == frozen[0]
    assert all((journal.parent / n).read_bytes() == v for n, v in frozen[3].items())
    directory = terminal._open_journal_directory(journal.parent, exclusive=True)
    try:
        terminal._require_no_unresolved_terminal(directory)
    finally:
        os.close(directory)
    with pytest.raises(FileExistsError):
        terminal.execute_refreshed_terminal_projection_repair(TOKEN, **recovery)
    assert sends == ["refs", "repair-projection"]


def test_autonomous_repair_requires_semantic_observation_and_explicit_machine_mode(
    tmp_path,
):
    # No owner comment or interactive terminal is needed. Invalid or missing
    # observations must still fail before any journal or network work.
    kwargs = dict(
        observation={},
        implementation={},
        source_repository=tmp_path,
        journal_directory=tmp_path,
    )
    with pytest.raises(ValueError, match="explicit"):
        terminal.execute_refreshed_terminal_projection_repair(TOKEN, **kwargs)
    with pytest.raises(ValueError, match="semantic observation"):
        terminal.execute_refreshed_terminal_projection_repair(
            TOKEN, **kwargs, apply=True
        )
    assert not list(tmp_path.iterdir())


def test_autonomous_cli_uses_fresh_observation_without_prompt(
    tmp_path, monkeypatch, capsys
):
    import json

    from tools import github_coordination_terminal_repair_cli as cli

    implementation = tmp_path / "implementation.json"
    implementation.write_text('{"test":"pin"}')
    calls = []

    def observe(token, **kwargs):
        assert token == TOKEN
        assert kwargs["refresh_integration_evidence"] is True
        assert kwargs["expected_journal_sha256"] == "d" * 64
        calls.append("observe")
        return {"observation": "fresh"}

    def execute(token, **kwargs):
        assert token == TOKEN
        assert kwargs["observation"] == {"observation": "fresh"}
        assert kwargs["implementation"] == {"test": "pin"}
        assert kwargs["apply"] is True
        assert "owner_comment_id" not in kwargs
        calls.append("apply")
        return {"verified": True}

    monkeypatch.setenv("GH_TOKEN", TOKEN)
    monkeypatch.setattr(cli, "observe_terminal_repair_refresh", observe)
    monkeypatch.setattr(
        terminal, "execute_refreshed_terminal_projection_repair", execute
    )
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("unexpected prompt"))
    args = [
        "--before-oid",
        "a" * 40,
        "--candidate-oid",
        "b" * 40,
        "--evidence-sha256",
        "c" * 64,
        "--journal-sha256",
        "d" * 64,
        "--main-sha",
        "e" * 40,
        "--source-repository",
        str(tmp_path),
        "--journal-directory",
        str(tmp_path),
    ]
    assert cli.main([*args, "--observe"]) == 0
    assert calls == ["observe"]
    assert json.loads(capsys.readouterr().out) == {"observation": "fresh"}
    calls.clear()
    assert (
        cli.main([*args, "--apply", "--implementation-json", str(implementation)]) == 0
    )
    assert calls == ["observe", "apply"]
    assert json.loads(capsys.readouterr().out) == {"verified": True}
    calls.clear()

    def uncertain(token, **kwargs):
        calls.append("apply")
        raise terminal.tx.RolloverReconciliationRequired("sensitive response")

    monkeypatch.setattr(
        terminal, "execute_refreshed_terminal_projection_repair", uncertain
    )
    assert (
        cli.main([*args, "--apply", "--implementation-json", str(implementation)]) == 2
    )
    assert calls == ["observe", "apply"]
    report = json.loads(capsys.readouterr().out)
    assert report["retry_authorized"] is False and report["inspect_required"] is True
    assert "sensitive response" not in str(report)
    calls.clear()
    monkeypatch.delenv("GH_TOKEN")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    with pytest.raises(SystemExit) as error:
        cli.main([*args, "--observe"])
    assert error.value.code == 2 and calls == []


@pytest.mark.parametrize("persistent", [False, True])
def test_autonomous_repair_ci_get_recovers_only_bounded_transport_failure(
    terminal_tx, monkeypatch, persistent
):
    import urllib.error
    import urllib.parse
    from types import SimpleNamespace

    from tools import github_coordination_production_workflow_history as history

    wire, _, args, sends, _, journal, _ = terminal_tx
    _interrupt_before_terminal_projection(terminal_tx, monkeypatch, "REF-ACKNOWLEDGED")
    observation = _observe(_pins(terminal_tx) | {"refresh_integration_evidence": True})
    frozen = _snapshot(terminal_tx)
    endpoint = (
        f"/repos/{REPOSITORY}/actions/runs/{args['implementation']['fast_run_id']}"
    )
    original = wire.open
    attempts = []
    sleeps = []
    monkeypatch.setattr(history, "time", SimpleNamespace(sleep=sleeps.append))

    def open_request(request, timeout):
        if (
            request.get_method() == "GET"
            and urllib.parse.urlsplit(request.full_url).path == endpoint
        ):
            attempts.append(request.full_url)
            if len(attempts) == 1 or persistent:
                assert sends == ["refs"]
                raise urllib.error.URLError(TimeoutError("synthetic CI GET failure"))
        return original(request, timeout)

    monkeypatch.setattr(wire, "open", open_request)
    recovery = dict(
        observation=observation,
        implementation=args["implementation"],
        source_repository=wire.root,
        journal_directory=journal.parent,
        apply=True,
    )
    if persistent:
        with pytest.raises(RuntimeError, match="production history GET failed"):
            terminal.execute_refreshed_terminal_projection_repair(TOKEN, **recovery)
        assert len(attempts) == 2
        assert _snapshot(terminal_tx) == frozen
    else:
        receipt = terminal.execute_refreshed_terminal_projection_repair(
            TOKEN, **recovery
        )
        assert receipt["schema"] == "cooperative_terminal_projection_repair_v4"
        assert receipt["terminal_projection_repair_verified"] is True
        assert (
            receipt["owner_comment_id"] is None
            and receipt["registry_cas_dispatched"] is False
        )
        assert sends == ["refs", "repair-projection"]
        assert wire.git("for-each-ref") == frozen[0]
        assert all(
            (journal.parent / name).read_bytes() == value
            for name, value in frozen[3].items()
        )
    assert len(attempts) >= 2 and attempts[0] == attempts[1]
    assert sleeps == [2]
