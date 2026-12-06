"""Terminal transaction durability and recovery in a native Git fixture."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.parse
from copy import deepcopy

import pytest

from tests.tools.test_github_coordination_cooperative_rollover import env as env
from tests.tools.test_github_coordination_production_rollover_preview import TOKEN
from tests.tools.test_github_coordination_terminal_observation import (
    merged_task as merged_task,
)
from tools import github_coordination_rollover_transaction as tx
from tools.agent_repo.coordination.github_state import render_status_comment
from tools.github_coordination_cooperative_bootstrap import (
    REGISTRY_REF,
    REPOSITORY,
    REPOSITORY_NODE_ID,
)
from tools.github_coordination_terminal_history import (
    prepare_terminal_registry_candidate,
)
from tools.github_coordination_terminal_transaction import (
    execute_cooperative_terminal_task,
    inspect_cooperative_terminal_task,
    render_terminal_owner_authorization,
)


def build_terminal_tx(merged_task, monkeypatch):
    wire, _, pins, original_journal = merged_task
    plan = prepare_terminal_registry_candidate(TOKEN, **pins)
    candidate = wire.registry_commit(
        plan.after_registry, wire.candidate, message=plan.history_message
    )
    implementation = deepcopy(wire.impl_pins)
    implementation["reviewed_successors"] = [
        *implementation.get("reviewed_successors", []),
        {k: v for k, v in pins["merge_evidence"].items() if k != "integrated_run_id"},
    ]
    implementation["integrated_run_id"] = pins["merge_evidence"]["integrated_run_id"]
    body, digest = render_terminal_owner_authorization(
        plan, candidate_oid=candidate, implementation=implementation
    )
    # A newly posted authorization does not replace the historical owner row.
    if getattr(wire, "approvals", None) is not None:
        wire.approvals = [*wire.approvals, deepcopy(wire.approval)]
        if getattr(wire, "scaled", False):
            wire.parent_count += 1
        else:
            wire.parent_issue["comments"] += 1
    wire.approval_id += 1
    wire.approval = dict(wire.approval, id=wire.approval_id, body=body)
    directory = pins["journal_directory"]
    journal = directory / f"terminal-{plan.before_oid}.jsonl"
    args = dict(
        plan=plan,
        candidate_oid=candidate,
        implementation=implementation,
        expected_evidence_sha256=digest,
        owner_comment_id=wire.approval_id,
        source_repository=wire.root,
        journal_directory=directory,
        apply=True,
    )
    sends = []
    fault = {"kind": None}
    old_open = wire.open
    new_body = render_status_comment(plan.after_registry.entries[0].status)

    def open_request(request, timeout):
        url = urllib.parse.urlsplit(request.full_url)
        if request.get_method() == "POST" and url.path == "/graphql":
            payload = json.loads(request.data)
            variables = payload.get("variables", {}).get("input", {})
            mid = variables.get("clientMutationId", "")
            if mid.startswith("coordination-terminal:"):
                assert url.scheme == "https" and url.netloc == "api.github.com"
                assert (
                    timeout == 30
                    and request.get_header("Authorization") == "Bearer " + TOKEN
                )
                assert variables["repositoryId"] == REPOSITORY_NODE_ID
                expected = {
                    ("refs/heads/main", wire.main, wire.main),
                    *(
                        ("refs/heads/" + name, oid, oid)
                        for name, oid in wire.refs.items()
                        if name.startswith("agent/")
                    ),
                    (REGISTRY_REF, plan.before_oid, candidate),
                }
                rows = variables["refUpdates"]
                assert len(rows) == len(expected) and all(
                    r["force"] is False for r in rows
                )
                assert {
                    (r["name"], r["beforeOid"], r["afterOid"]) for r in rows
                } == expected
                assert (
                    json.loads(journal.read_bytes().splitlines()[-1])["stage"]
                    == "REF-DISPATCH-INTENT"
                )
                sends.append("refs")
                if fault["kind"] == "ref_reject":
                    return io.BytesIO(b'{"errors":[{"message":"conflict"}]}')
                commands = ["start"]
                for row in rows:
                    ref, before, after = (
                        row[k] for k in ("name", "beforeOid", "afterOid")
                    )
                    commands.append(
                        f"verify {ref} {before}"
                        if before == after
                        else f"update {ref} {after} {before}"
                    )
                wire.git(
                    "update-ref",
                    "--stdin",
                    raw=("\n".join(commands + ["prepare", "commit", ""])).encode(),
                )
                wire.refs[REGISTRY_REF.removeprefix("refs/heads/")] = candidate
                if fault["kind"] == "ref_ack_loss":
                    raise urllib.error.URLError("synthetic lost ack")
                return io.BytesIO(
                    json.dumps(
                        {"data": {"updateRefs": {"clientMutationId": mid}}}
                    ).encode()
                )
        if request.get_method() == "PATCH":
            assert (
                url.path == f"/repos/{REPOSITORY}/issues/comments/{wire.comment['id']}"
            )
            assert json.loads(request.data) == {"body": new_body}
            assert (
                json.loads(journal.read_bytes().splitlines()[-1])["stage"]
                == "PROJECTION-DISPATCH-INTENT"
            )
            sends.append("projection")
            wire.comment["body"] = new_body
            wire.comment["updated_at"] = "2026-12-01T14:00:00Z"
            wire.issue["updated_at"] = wire.comment["updated_at"]
            if fault["kind"] == "projection_ack_loss":
                raise urllib.error.URLError("synthetic lost ack")
            return io.BytesIO(json.dumps(wire.comment).encode())
        return old_open(request, timeout)

    monkeypatch.setattr(wire, "open", open_request)
    return wire, pins, args, sends, fault, journal, original_journal


@pytest.fixture
def terminal_tx(merged_task, monkeypatch):
    return build_terminal_tx(merged_task, monkeypatch)


@pytest.mark.parametrize(
    "kind,stage,state,expected_sends",
    [
        (None, "VERIFIED", "AFTER_OBSERVED_UNATTRIBUTED", ["refs", "projection"]),
        (
            "ref_reject",
            "REF-DISPATCH-INTENT",
            "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED",
            ["refs"],
        ),
        (
            "ref_ack_loss",
            "REF-DISPATCH-INTENT",
            "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD",
            ["refs"],
        ),
        (
            "projection_ack_loss",
            "PROJECTION-DISPATCH-INTENT",
            "AFTER_OBSERVED_UNATTRIBUTED",
            ["refs", "projection"],
        ),
    ],
    ids=["verified", "ref-reject", "ref-ack-loss", "projection-ack-loss"],
)
def test_terminal_transaction_and_get_only_recovery(
    terminal_tx, kind, stage, state, expected_sends
):
    wire, pins, args, sends, fault, journal, original = terminal_tx
    old = original.read_bytes()
    fault["kind"] = kind
    if kind is None:
        result = execute_cooperative_terminal_task(TOKEN, **args)
        assert result["registry_persisted"] is result["projection_published"] is True
        assert (
            result["worker_execution_authorized"]
            is result["parent_acceptance_established"]
            is False
        )
    else:
        with pytest.raises(tx.RolloverReconciliationRequired):
            execute_cooperative_terminal_task(TOKEN, **args)
    assert sends == expected_sends
    raw = journal.read_bytes()
    assert json.loads(raw.splitlines()[-1])["stage"] == stage
    refs = wire.git("for-each-ref")
    comment = deepcopy(wire.comment)
    observed = inspect_cooperative_terminal_task(
        TOKEN,
        expected_before_oid=args["plan"].before_oid,
        expected_candidate_oid=args["candidate_oid"],
        expected_evidence_sha256=args["expected_evidence_sha256"],
        expected_main_sha=pins["expected_main_sha"],
        source_repository=wire.root,
        journal_directory=journal.parent,
    )
    assert (
        observed["state"] == state
        and observed["journal_stage"] == stage
        and observed["retry_authorized"] is False
    )
    assert (
        refs == wire.git("for-each-ref")
        and comment == wire.comment
        and raw == journal.read_bytes()
        and old == original.read_bytes()
    )
    with pytest.raises((FileExistsError, ValueError)):
        execute_cooperative_terminal_task(TOKEN, **args)
    assert sends == expected_sends and raw == journal.read_bytes()


def test_terminal_refuses_unauthorized_or_changed_approval(terminal_tx):
    wire, _, args, sends, _, journal, original = terminal_tx
    old = original.read_bytes()
    for changes in (
        {"apply": False},
        {"expected_evidence_sha256": "f" * 64},
        {"owner_comment_id": wire.approval_id - 1},
    ):
        with pytest.raises((ValueError, RuntimeError)):
            execute_cooperative_terminal_task(TOKEN, **(args | changes))
    wire.approval["body"] += "changed"
    with pytest.raises(ValueError):
        execute_cooperative_terminal_task(TOKEN, **args)
    assert sends == [] and not journal.exists() and old == original.read_bytes()


def test_terminal_refuses_drift_after_durable_ref_intent(terminal_tx, monkeypatch):
    wire, pins, args, sends, _, journal, original = terminal_tx
    old = original.read_bytes()
    record = tx._record

    def changed(stream, stage, **fields):
        record(stream, stage, **fields)
        if stage == "REF-DISPATCH-INTENT":
            wire.block_review_pr = pins["merge_evidence"]["pr_number"]

    monkeypatch.setattr(tx, "_record", changed)
    with pytest.raises(ValueError, match="exact-head review"):
        execute_cooperative_terminal_task(TOKEN, **args)
    assert sends == [] and original.read_bytes() == old
    assert (
        json.loads(journal.read_bytes().splitlines()[-1])["stage"]
        == "REF-DISPATCH-INTENT"
    )
    # A different rollover must not pass the shared directory guard.
    import os

    directory = os.open(journal.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(ValueError, match="unresolved terminal journal"):
            tx._require_no_prior_intent(
                directory,
                "rollover-" + args["candidate_oid"] + ".jsonl",
                schema="cooperative_expired_rollover_intent_v1",
            )
    finally:
        os.close(directory)


def test_terminal_refuses_drift_after_durable_projection_intent(
    terminal_tx, monkeypatch
):
    wire, _, args, sends, _, journal, original = terminal_tx
    old = original.read_bytes()
    record = tx._record

    def changed(stream, stage, **fields):
        record(stream, stage, **fields)
        if stage == "PROJECTION-DISPATCH-INTENT":
            wire.approval["body"] += " revoked"

    monkeypatch.setattr(tx, "_record", changed)
    with pytest.raises(tx.RolloverReconciliationRequired):
        execute_cooperative_terminal_task(TOKEN, **args)
    assert sends == ["refs"] and original.read_bytes() == old
    assert (
        json.loads(journal.read_bytes().splitlines()[-1])["stage"]
        == "PROJECTION-DISPATCH-INTENT"
    )
    assert wire.comment["body"] == wire.plan.new_comment_body


def test_terminal_transport_rejects_unarmed_exact_mutations(terminal_tx):
    from tools.github_coordination_ref_cas import _UPDATE_REF_MUTATION
    from tools.github_coordination_terminal_transaction import (
        _intent,
        _TerminalDispatchApi,
    )

    wire, _, args, sends, _, journal, _ = terminal_tx
    intent = _intent(
        args["plan"].history_message,
        args["candidate_oid"],
        args["implementation"],
        args["owner_comment_id"],
    )
    api = _TerminalDispatchApi(TOKEN, intent=intent, source=wire.root)
    api.require_approval()
    api.require_terminal_implementation()
    with pytest.raises(ValueError):
        api._exchange(
            "POST",
            "https://api.github.com/graphql",
            {
                "query": _UPDATE_REF_MUTATION,
                "variables": intent["ref_update_variables"],
            },
        )
    with pytest.raises(ValueError):
        api._exchange(
            "PATCH",
            f"https://api.github.com/repos/{REPOSITORY}/issues/comments/{wire.comment['id']}",
            {
                "body": render_status_comment(
                    args["plan"].after_registry.entries[0].status
                )
            },
        )
    assert sends == [] and not journal.exists()


def test_terminal_capacity_with_server_revalidated_reads(merged_task, monkeypatch):
    """Scale visible inventory, never simulate authority or serve offline reads."""
    import hashlib
    import urllib.request
    from collections import Counter
    from email.message import Message

    from tests.tools.test_rollover_scaled_capacity import COUNTS, ScaledWire
    from tools import github_coordination_production_workflow_history as history

    wire, _, _, original = merged_task
    issue_number = wire.issue["number"]
    wire.issue["comments"] = COUNTS[0]
    wire.parent_issue["comments"] = COUNTS[1]
    extra_issues = [
        {
            "id": n,
            "number": n,
            "node_id": f"I_terminal_{n}",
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
            "state": "closed",
            "number": 20000 + i,
            "comments": 1 + int(i < 716),
        }
        for i in range(1820 - len(COUNTS))
    ]
    static = [
        row
        for entry in extra_issues + extra_prs
        for row in ScaledWire.synthetic_comments(
            wire, entry["number"], 0, entry["comments"]
        )
    ]
    base_response = wire.response

    def comments():
        parent_rows = [wire.approval] if wire.approval is not None else []
        return (
            [wire.comment]
            + ScaledWire.synthetic_comments(wire, issue_number, 1, COUNTS[0] - 1)
            + parent_rows
            + ScaledWire.synthetic_comments(
                wire, 1057, len(parent_rows), COUNTS[1] - len(parent_rows)
            )
            + static
        )

    def scaled_response(path, query):
        suffix = path.removeprefix(f"/repos/{REPOSITORY}/")
        page = int(query.get("page", "1"))
        if suffix == "issues":
            rows = [wire.issue, wire.parent_issue] + extra_issues + extra_prs
            if query.get("state") == "open":
                rows = [r for r in rows if r["state"] == "open"]
            return rows[(page - 1) * 100 : page * 100]
        if suffix == "issues/comments":
            return comments()[(page - 1) * 100 : page * 100]
        if (
            suffix == f"issues/{issue_number}/comments"
            or suffix == "issues/1057/comments"
        ):
            rows = [
                row
                for row in comments()
                if row["issue_url"].endswith("/" + suffix.split("/")[1])
            ]
            return rows[(page - 1) * 100 : page * 100]
        return base_response(path, query)

    monkeypatch.setattr(wire, "response", scaled_response)
    base_builder = urllib.request.build_opener
    total, charged, not_modified = Counter(), Counter(), Counter()
    stage = "prepare"

    class Server:
        def __init__(self, delegate):
            self.delegate = delegate

        def open(self, request, timeout):
            result = self.delegate.open(request, timeout)
            url = urllib.parse.urlsplit(request.full_url)
            total[stage] += 1
            if url.path == "/graphql":
                return result
            if request.get_method() == "GET":
                with result:
                    raw = result.read()
                etag = '"' + hashlib.sha256(raw).hexdigest() + '"'
                headers = Message()
                headers["ETag"] = etag
                if request.get_header("If-none-match") == etag:
                    not_modified[stage] += 1
                    raise urllib.error.HTTPError(
                        request.full_url, 304, "Not Modified", headers, io.BytesIO()
                    )
                result = io.BytesIO(raw)
                result.headers = headers
            charged[stage] += 1
            return result

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *handlers: Server(base_builder(*handlers)),
    )
    before = original.read_bytes()
    with history.production_conditional_reads(TOKEN) as stats:
        _, _, args, sends, _, journal, _ = build_terminal_tx(merged_task, monkeypatch)
        stage = "execute"
        result = execute_cooperative_terminal_task(TOKEN, **args)
        assert stats.not_modified == sum(not_modified.values())
    assert sends == ["refs", "projection"] and result["registry_persisted"] is True
    assert json.loads(journal.read_bytes().splitlines()[-1])["stage"] == "VERIFIED"
    assert original.read_bytes() == before
    assert all(not_modified[phase] > 0 for phase in ("prepare", "execute"))
    assert sum(charged.values()) < 4500
    print(
        "TERMINAL_CONDITIONAL_CAPACITY",
        json.dumps(
            {
                "requests": total,
                "simulated_primary_rest_charges": charged,
                "server_304": not_modified,
            },
            sort_keys=True,
        ),
    )
