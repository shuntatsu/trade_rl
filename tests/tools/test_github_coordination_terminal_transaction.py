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


def build_terminal_tx(merged_task, monkeypatch, *, autonomous=False):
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
    if autonomous:
        # Derive the expected policy manifest from the legacy render as an
        # independent test oracle, without posting any new approval.
        import hashlib

        manifest = json.loads(body.split("```json\n", 1)[1].split("\n```", 1)[0])
        manifest.pop("owner_statement")
        manifest["schema"] = "cooperative_terminal_task_policy_evidence_v2"
        manifest["execution_policy"] = "authenticated_owner_exact_terminal_task_v1"
        digest = hashlib.sha256(tx._canonical_record(manifest)).hexdigest()
    else:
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
        **({} if autonomous else {"owner_comment_id": wire.approval_id}),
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
            original_stage = json.loads(journal.read_bytes().splitlines()[-1])["stage"]
            repair = journal.parent / f"terminal-readback-{plan.before_oid}.jsonl"
            if repair.exists():
                assert original_stage in (
                    "REF-DISPATCH-INTENT",
                    "REF-ACKNOWLEDGED",
                    "REF-VERIFIED",
                )
                rows = [json.loads(line) for line in repair.read_bytes().splitlines()]
                assert [row["stage"] for row in rows] == [
                    "REPAIR-PREPARED",
                    "REPAIR-DISPATCH-INTENT",
                ]
                assert rows[0]["intent"] == rows[1]["intent"]
                assert (
                    rows[0]["intent"]["manifest"]["original_journal_stage"]
                    == original_stage
                )
                assert rows[0]["intent"]["comment_id"] == wire.comment["id"]
                sends.append("repair-projection")
            else:
                assert original_stage == "PROJECTION-DISPATCH-INTENT"
                sends.append("projection")
            if fault["kind"] == "projection_not_applied":
                raise urllib.error.URLError("synthetic failed projection response")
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
            "repository_url": wire.issue["repository_url"],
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


@pytest.mark.parametrize("drift", ["review", "thread", "ci"])
def test_terminal_writer_review_revoked_after_ref_intent_blocks_cas(
    terminal_tx, monkeypatch, drift
):
    wire, _, args, sends, _, journal, original = terminal_tx
    old_journal = original.read_bytes()
    old_refs = wire.git("for-each-ref")
    old_comment = deepcopy(wire.comment)
    record = tx._record

    def changed(stream, stage, **fields):
        record(stream, stage, **fields)
        if stage == "REF-DISPATCH-INTENT":
            # Revoke evidence for the writer anchor, not the Task PR.
            if drift == "review":
                wire.block_review_pr = wire.impl_pr
            elif drift == "thread":
                wire.block_thread_pr = wire.impl_pr
            else:
                wire.fail_ci_run = wire.impl_pins["full_run_id"]

    monkeypatch.setattr(tx, "_record", changed)
    with pytest.raises((ValueError, tx.RolloverReconciliationRequired)):
        execute_cooperative_terminal_task(TOKEN, **args)
    assert sends == []
    assert wire.git("for-each-ref") == old_refs
    assert wire.comment == old_comment
    assert original.read_bytes() == old_journal
    assert (
        json.loads(journal.read_bytes().splitlines()[-1])["stage"]
        == "REF-DISPATCH-INTENT"
    )


def test_terminal_writer_review_revoked_after_projection_material_blocks_patch(
    terminal_tx, monkeypatch
):
    from tools import github_coordination_terminal_transaction as terminal

    wire, _, args, sends, _, journal, original = terminal_tx
    old_journal = original.read_bytes()
    old_comment = deepcopy(wire.comment)
    material = terminal._material_state

    def changed(*pos, **kw):
        material(*pos, **kw)
        if (
            json.loads(journal.read_bytes().splitlines()[-1])["stage"]
            == "PROJECTION-DISPATCH-INTENT"
        ):
            wire.block_review_pr = wire.impl_pr

    monkeypatch.setattr(terminal, "_material_state", changed)
    with pytest.raises(tx.RolloverReconciliationRequired):
        execute_cooperative_terminal_task(TOKEN, **args)
    assert sends == ["refs"]
    assert wire.refs[REGISTRY_REF.removeprefix("refs/heads/")] == args["candidate_oid"]
    assert wire.comment == old_comment
    assert original.read_bytes() == old_journal
    assert (
        json.loads(journal.read_bytes().splitlines()[-1])["stage"]
        == "PROJECTION-DISPATCH-INTENT"
    )


def _interrupt_after_terminal_projection_ack(terminal_tx, monkeypatch):
    from tools import github_coordination_terminal_transaction as terminal

    wire, _, args, sends, _, journal, _ = terminal_tx
    material = terminal._material_state

    def interrupted(*pos, **kw):
        if kw["published"]:
            raise RuntimeError("fixture interruption after durable terminal PATCH ACK")
        return material(*pos, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(terminal, "_material_state", interrupted)
        with pytest.raises(tx.RolloverReconciliationRequired):
            execute_cooperative_terminal_task(TOKEN, **args)
    assert sends == ["refs", "projection"]
    assert (
        json.loads(journal.read_bytes().splitlines()[-1])["stage"]
        == "PROJECTION-ACKNOWLEDGED"
    )
    assert wire.refs[REGISTRY_REF.removeprefix("refs/heads/")] == args["candidate_oid"]


def _terminal_ack_readback_args(
    terminal_tx, monkeypatch, *, observed_outcome=False, repair_stage=None
):
    import hashlib

    from tools import github_coordination_terminal_transaction as terminal

    wire, pins, args, _, _, journal, _ = terminal_tx
    readback_pins = dict(
        expected_before_oid=args["plan"].before_oid,
        expected_candidate_oid=args["candidate_oid"],
        expected_evidence_sha256=args["expected_evidence_sha256"],
        expected_journal_sha256=hashlib.sha256(journal.read_bytes()).hexdigest(),
        expected_main_sha=pins["expected_main_sha"],
    )
    if repair_stage is not None:
        readback_pins["expected_journal_stage"] = repair_stage
        body = terminal.render_terminal_projection_repair_authorization(**readback_pins)
    else:
        render = (
            terminal.render_terminal_observed_outcome_authorization
            if observed_outcome
            else terminal.render_terminal_ack_readback_authorization
        )
        body = render(**readback_pins)
    old_approval = deepcopy(wire.approval)
    new_id = wire.approval_id + 1
    new_approval = dict(old_approval, id=new_id, body=body)
    if getattr(wire, "approvals", None) is not None:
        wire.approvals = [*wire.approvals, old_approval]
        if getattr(wire, "scaled", False):
            wire.parent_count += 1
        else:
            wire.parent_issue["comments"] += 1
        wire.approval_id = new_id
        wire.approval = new_approval
    else:
        response = wire.response

        def with_new_approval(path, query):
            suffix = path.removeprefix(f"/repos/{REPOSITORY}/")
            if suffix == "issues/1057/comments":
                return [deepcopy(old_approval), deepcopy(new_approval)]
            if suffix == f"issues/comments/{new_id}":
                return deepcopy(new_approval)
            return response(path, query)

        monkeypatch.setattr(wire, "response", with_new_approval)
        wire.parent_issue["comments"] += 1
    return dict(
        **readback_pins,
        owner_comment_id=new_id,
        source_repository=wire.root,
        journal_directory=journal.parent,
        **({"apply": True} if repair_stage is not None else {"record": True}),
    ), new_approval


def test_terminal_ack_readback_resolves_only_exact_durable_ack(
    terminal_tx, monkeypatch
):
    import os

    from tools import github_coordination_terminal_transaction as terminal

    wire, pins, args, sends, _, journal, original = terminal_tx
    _interrupt_after_terminal_projection_ack(terminal_tx, monkeypatch)
    before_files = {p.name: p.read_bytes() for p in journal.parent.iterdir()}
    refs = wire.git("for-each-ref")
    comment = deepcopy(wire.comment)

    def guard():
        directory = terminal._open_journal_directory(journal.parent, exclusive=True)
        try:
            terminal._require_no_unresolved_terminal(directory)
            tx._require_no_prior_intent(
                directory,
                f"rollover-{args['candidate_oid']}.jsonl",
                schema="cooperative_expired_rollover_intent_v1",
            )
        finally:
            os.close(directory)

    with pytest.raises(ValueError, match="unresolved terminal journal"):
        guard()
    recovery_args, approval = _terminal_ack_readback_args(terminal_tx, monkeypatch)
    for invalid in (
        {"record": False},
        {"expected_journal_sha256": "f" * 64},
        {"expected_main_sha": "a" * 40},
        {"owner_comment_id": args["owner_comment_id"]},
    ):
        with pytest.raises(ValueError):
            terminal.record_acknowledged_terminal_readback(
                TOKEN, **(recovery_args | invalid)
            )
    old_body = approval["body"]
    approval["body"] += " revoked"
    with pytest.raises(ValueError):
        terminal.record_acknowledged_terminal_readback(TOKEN, **recovery_args)
    approval["body"] = old_body
    assert {p.name: p.read_bytes() for p in journal.parent.iterdir()} == before_files
    with pytest.raises(ValueError, match="exact terminal projection dispatch intent"):
        terminal.record_observed_terminal_outcome(TOKEN, **recovery_args)
    receipt = terminal.record_acknowledged_terminal_readback(TOKEN, **recovery_args)
    assert receipt["terminal_ack_readback_verified"] is True
    assert receipt["remote_writes"] is receipt["retry_authorized"] is False
    assert (
        receipt["worker_execution_authorized"]
        is receipt["parent_acceptance_established"]
        is False
    )
    assert (
        receipt["original_journal_sha256"] == recovery_args["expected_journal_sha256"]
    )
    readback = journal.parent / f"terminal-readback-{args['plan'].before_oid}.jsonl"
    assert readback.is_file()
    assert {
        name: (journal.parent / name).read_bytes() for name in before_files
    } == before_files
    assert wire.git("for-each-ref") == refs and wire.comment == comment
    assert sends == ["refs", "projection"]
    guard()
    with pytest.raises(FileExistsError):
        terminal.record_acknowledged_terminal_readback(TOKEN, **recovery_args)
    with pytest.raises(FileExistsError):
        execute_cooperative_terminal_task(TOKEN, **args)
    observed = inspect_cooperative_terminal_task(
        TOKEN,
        expected_before_oid=args["plan"].before_oid,
        expected_candidate_oid=args["candidate_oid"],
        expected_evidence_sha256=args["expected_evidence_sha256"],
        expected_main_sha=pins["expected_main_sha"],
        source_repository=wire.root,
        journal_directory=journal.parent,
    )
    assert observed["journal_stage"] == "PROJECTION-ACKNOWLEDGED"
    assert observed["terminal_ack_readback_recorded"] is True
    assert observed["retry_authorized"] is False
    verified_bytes = readback.read_bytes()
    rows = [json.loads(line) for line in verified_bytes.splitlines()]
    assert [row["stage"] for row in rows] == ["READBACK-PREPARED", "READBACK-VERIFIED"]
    readback.write_bytes(tx._canonical_record(rows[0]) + b"\n")
    with pytest.raises(ValueError, match="not durably verified"):
        guard()
    assert rows[1]["receipt"]["verified_at_us"] >= rows[0]["proposal"]["verified_at_us"]
    rows[-1]["receipt"]["original_journal_sha256"] = "e" * 64
    readback.write_bytes(b"".join(tx._canonical_record(row) + b"\n" for row in rows))
    with pytest.raises(ValueError, match="receipt differs"):
        guard()
    readback.write_bytes(verified_bytes)
    guard()
    # An orphaned receipt is never a substitute for its original journal.
    moved = journal.with_suffix(".fixture-held")
    journal.rename(moved)
    try:
        with pytest.raises(ValueError, match="lacks exact original journal"):
            guard()
    finally:
        moved.rename(journal)
    guard()
    assert sends == ["refs", "projection"]
    assert original.read_bytes() == before_files[original.name]


def test_terminal_ack_loss_is_not_a_durable_ack_for_local_resolution(
    terminal_tx, monkeypatch
):
    from tools import github_coordination_terminal_transaction as terminal

    wire, _, args, sends, fault, journal, original = terminal_tx
    fault["kind"] = "projection_ack_loss"
    with pytest.raises(tx.RolloverReconciliationRequired):
        execute_cooperative_terminal_task(TOKEN, **args)
    assert (
        json.loads(journal.read_bytes().splitlines()[-1])["stage"]
        == "PROJECTION-DISPATCH-INTENT"
    )
    before_files = {p.name: p.read_bytes() for p in journal.parent.iterdir()}
    refs = wire.git("for-each-ref")
    comment = deepcopy(wire.comment)
    recovery_args, _ = _terminal_ack_readback_args(terminal_tx, monkeypatch)
    with pytest.raises(ValueError, match="exact durable terminal projection ACK"):
        terminal.record_acknowledged_terminal_readback(TOKEN, **recovery_args)
    assert {p.name: p.read_bytes() for p in journal.parent.iterdir()} == before_files
    assert wire.git("for-each-ref") == refs and wire.comment == comment
    assert sends == ["refs", "projection"]


@pytest.mark.parametrize(
    "local_fault", ["interrupted", "approval_revoked", "inventory_drift"]
)
def test_terminal_ack_readback_refuses_material_or_writer_review_drift(
    terminal_tx, monkeypatch, local_fault
):
    from tools import github_coordination_terminal_transaction as terminal

    wire, _, args, sends, _, journal, _ = terminal_tx
    _interrupt_after_terminal_projection_ack(terminal_tx, monkeypatch)
    before_files = {p.name: p.read_bytes() for p in journal.parent.iterdir()}
    refs = wire.git("for-each-ref")
    recovery_args, approval = _terminal_ack_readback_args(terminal_tx, monkeypatch)
    complete_comment = deepcopy(wire.comment)
    wire.block_review_pr = wire.impl_pr
    with pytest.raises(ValueError, match="exact-head review"):
        terminal.record_acknowledged_terminal_readback(TOKEN, **recovery_args)
    wire.block_review_pr = None
    wire.comment["body"] = wire.plan.new_comment_body
    with pytest.raises(ValueError):
        terminal.record_acknowledged_terminal_readback(TOKEN, **recovery_args)
    wire.comment = complete_comment
    assert {p.name: p.read_bytes() for p in journal.parent.iterdir()} == before_files
    assert wire.git("for-each-ref") == refs
    assert sends == ["refs", "projection"]

    import os

    original_record = tx._record

    def interrupted_local_record(stream, stage, **fields):
        original_record(stream, stage, **fields)
        if stage == "READBACK-PREPARED":
            if local_fault == "interrupted":
                raise RuntimeError("fixture local readback interrupted")
            if local_fault == "approval_revoked":
                approval["body"] += " revoked after durable PREPARED"
            else:
                # A new unrelated ref is a different material inventory.
                wire.refs["fixture/unrelated-after-readback-prepared"] = wire.main

    with monkeypatch.context() as patch:
        patch.setattr(tx, "_record", interrupted_local_record)
        error = RuntimeError if local_fault == "interrupted" else ValueError
        message = (
            "fixture local readback interrupted"
            if local_fault == "interrupted"
            else (
                "owner acceptance"
                if local_fault == "approval_revoked"
                else "inventory differs beyond authorized change"
            )
        )
        with pytest.raises(error, match=message):
            terminal.record_acknowledged_terminal_readback(TOKEN, **recovery_args)
    readback = journal.parent / f"terminal-readback-{args['plan'].before_oid}.jsonl"
    assert json.loads(readback.read_bytes())["stage"] == "READBACK-PREPARED"
    directory = terminal._open_journal_directory(journal.parent, exclusive=True)
    try:
        with pytest.raises(ValueError, match="not durably verified"):
            terminal._require_no_unresolved_terminal(directory)
    finally:
        os.close(directory)
    with pytest.raises(FileExistsError):
        terminal.record_acknowledged_terminal_readback(TOKEN, **recovery_args)
    assert {
        name: (journal.parent / name).read_bytes() for name in before_files
    } == before_files
    if local_fault == "inventory_drift":
        assert wire.refs.pop("fixture/unrelated-after-readback-prepared") == wire.main
    assert wire.git("for-each-ref") == refs and wire.comment == complete_comment
    assert sends == ["refs", "projection"]


@pytest.mark.parametrize("applied", [False, True])
def test_terminal_lost_projection_ack_observed_outcome_is_not_ack_or_replay(
    terminal_tx, monkeypatch, applied
):
    import os

    from tools import github_coordination_terminal_transaction as terminal

    wire, pins, args, sends, fault, journal, _ = terminal_tx
    fault["kind"] = "projection_ack_loss" if applied else "projection_not_applied"
    with pytest.raises(tx.RolloverReconciliationRequired):
        execute_cooperative_terminal_task(TOKEN, **args)
    assert (
        json.loads(journal.read_bytes().splitlines()[-1])["stage"]
        == "PROJECTION-DISPATCH-INTENT"
    )
    assert sends == ["refs", "projection"]
    before_files = {p.name: p.read_bytes() for p in journal.parent.iterdir()}
    refs = wire.git("for-each-ref")
    comment = deepcopy(wire.comment)
    recovery_args, approval = _terminal_ack_readback_args(
        terminal_tx, monkeypatch, observed_outcome=True
    )

    def guard():
        directory = terminal._open_journal_directory(journal.parent, exclusive=True)
        try:
            tx._require_no_prior_intent(
                directory,
                f"rollover-{args['candidate_oid']}.jsonl",
                schema="cooperative_expired_rollover_intent_v1",
            )
        finally:
            os.close(directory)

    def observe():
        return inspect_cooperative_terminal_task(
            TOKEN,
            expected_before_oid=args["plan"].before_oid,
            expected_candidate_oid=args["candidate_oid"],
            expected_evidence_sha256=args["expected_evidence_sha256"],
            expected_main_sha=pins["expected_main_sha"],
            source_repository=wire.root,
            journal_directory=journal.parent,
        )

    with pytest.raises(ValueError, match="unresolved terminal journal"):
        guard()
    assert observe()["state"] == (
        "AFTER_OBSERVED_UNATTRIBUTED"
        if applied
        else "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
    )
    readback = journal.parent / f"terminal-readback-{args['plan'].before_oid}.jsonl"
    with pytest.raises(ValueError, match="exact durable terminal projection ACK"):
        terminal.record_acknowledged_terminal_readback(TOKEN, **recovery_args)

    if not applied:
        with pytest.raises(ValueError, match="projection or registry image differs"):
            terminal.record_observed_terminal_outcome(TOKEN, **recovery_args)
        assert not readback.exists()
        with pytest.raises(ValueError, match="unresolved terminal journal"):
            guard()
    else:
        old_body = approval["body"]
        approval["body"] = terminal.render_terminal_ack_readback_authorization(
            **{
                key: value
                for key, value in recovery_args.items()
                if key.startswith("expected_")
            }
        )
        with pytest.raises(ValueError, match="owner acceptance"):
            terminal.record_observed_terminal_outcome(TOKEN, **recovery_args)
        approval["body"] = old_body
        assert not readback.exists()
        receipt = terminal.record_observed_terminal_outcome(TOKEN, **recovery_args)
        assert receipt["schema"] == "cooperative_terminal_observed_outcome_v1"
        assert receipt["terminal_outcome_readback_verified"] is True
        assert (
            receipt["terminal_ack_readback_verified"]
            is receipt["write_attribution_verified"]
            is receipt["projection_ack_observed"]
            is receipt["remote_writes"]
            is receipt["retry_authorized"]
            is receipt["parent_acceptance_established"]
            is False
        )
        assert (
            receipt["manifest"]["original_journal_stage"]
            == "PROJECTION-DISPATCH-INTENT"
        )
        assert receipt["manifest"]["observed_state"] == "AFTER_OBSERVED_UNATTRIBUTED"
        assert (
            receipt["original_journal_sha256"]
            == recovery_args["expected_journal_sha256"]
        )
        guard()
        observed = observe()
        assert observed["terminal_outcome_readback_recorded"] is True
        assert observed["terminal_ack_readback_recorded"] is False
        assert observed["journal_stage"] == "PROJECTION-DISPATCH-INTENT"
        assert observed["write_attribution_verified"] is False
        with pytest.raises(FileExistsError):
            terminal.record_observed_terminal_outcome(TOKEN, **recovery_args)
        with pytest.raises(FileExistsError):
            execute_cooperative_terminal_task(TOKEN, **args)
        # A later contradictory remote image cannot inherit this local proof.
        wire.comment["body"] = wire.plan.new_comment_body
        wire.comment["updated_at"] = "2026-12-01T13:00:00Z"
        # The exact former projection may also have a differing roster digest;
        # either way the inspection must not report an accepted after image.
        assert observe()["state"] == "CONFLICTING_TERMINAL_JOURNAL_HOLD"
        wire.comment = comment
        raw = readback.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        rows[-1]["receipt"]["terminal_ack_readback_verified"] = True
        readback.write_bytes(
            b"".join(tx._canonical_record(row) + b"\n" for row in rows)
        )
        with pytest.raises(ValueError, match="receipt differs"):
            guard()
        readback.write_bytes(raw)
        guard()
    assert {
        name: (journal.parent / name).read_bytes() for name in before_files
    } == before_files
    assert wire.git("for-each-ref") == refs and wire.comment == comment
    assert sends == ["refs", "projection"]


def _interrupt_before_terminal_projection(terminal_tx, monkeypatch, stage):
    wire, _, args, sends, fault, journal, _ = terminal_tx
    if stage == "REF-DISPATCH-INTENT":
        fault["kind"] = "ref_ack_loss"
        with pytest.raises(tx.RolloverReconciliationRequired):
            execute_cooperative_terminal_task(TOKEN, **args)
        fault["kind"] = None
    else:
        record = tx._record

        def interrupt(stream, current, **fields):
            record(stream, current, **fields)
            if current == stage:
                raise RuntimeError("fixture interruption before original PATCH")

        with monkeypatch.context() as patch:
            patch.setattr(tx, "_record", interrupt)
            with pytest.raises(tx.RolloverReconciliationRequired):
                execute_cooperative_terminal_task(TOKEN, **args)
    assert json.loads(journal.read_bytes().splitlines()[-1])["stage"] == stage
    assert sends == ["refs"]
    assert wire.refs[REGISTRY_REF.removeprefix("refs/heads/")] == args["candidate_oid"]
    assert wire.comment["body"] == wire.plan.new_comment_body


@pytest.mark.parametrize(
    "stage", ["REF-DISPATCH-INTENT", "REF-ACKNOWLEDGED", "REF-VERIFIED"]
)
def test_terminal_projection_repair_first_patch_only(terminal_tx, monkeypatch, stage):
    import os

    from tools import github_coordination_terminal_transaction as terminal

    wire, pins, args, sends, _, journal, _ = terminal_tx
    _interrupt_before_terminal_projection(terminal_tx, monkeypatch, stage)
    before_files = {p.name: p.read_bytes() for p in journal.parent.iterdir()}
    refs = wire.git("for-each-ref")
    previous_comment = deepcopy(wire.comment)
    repair_args, approval = _terminal_ack_readback_args(
        terminal_tx, monkeypatch, repair_stage=stage
    )

    def inspect():
        return inspect_cooperative_terminal_task(
            TOKEN,
            expected_before_oid=args["plan"].before_oid,
            expected_candidate_oid=args["candidate_oid"],
            expected_evidence_sha256=args["expected_evidence_sha256"],
            expected_main_sha=pins["expected_main_sha"],
            source_repository=wire.root,
            journal_directory=journal.parent,
        )

    def guard():
        directory = terminal._open_journal_directory(journal.parent, exclusive=True)
        try:
            tx._require_no_prior_intent(
                directory,
                f"rollover-{args['candidate_oid']}.jsonl",
                schema="cooperative_expired_rollover_intent_v1",
            )
        finally:
            os.close(directory)

    assert inspect()["state"] == "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
    with pytest.raises(ValueError, match="unresolved terminal journal"):
        guard()
    for overrides in (
        {"apply": False},
        {"expected_journal_sha256": "f" * 64},
        {"expected_journal_stage": "PROJECTION-DISPATCH-INTENT"},
        {"owner_comment_id": args["owner_comment_id"]},
    ):
        with pytest.raises(ValueError):
            terminal.execute_terminal_projection_repair(
                TOKEN, **(repair_args | overrides)
            )
    old_body = approval["body"]
    approval["body"] += " changed"
    with pytest.raises(ValueError, match="owner acceptance"):
        terminal.execute_terminal_projection_repair(TOKEN, **repair_args)
    approval["body"] = old_body
    assert wire.git("for-each-ref") == refs and wire.comment == previous_comment
    assert {p.name: p.read_bytes() for p in journal.parent.iterdir()} == before_files
    # An externally edited target comment cannot be overwritten.
    wire.comment["body"] += " external drift"
    with pytest.raises(ValueError, match="projection or registry image differs"):
        terminal.execute_terminal_projection_repair(TOKEN, **repair_args)
    wire.comment = deepcopy(previous_comment)
    assert {p.name: p.read_bytes() for p in journal.parent.iterdir()} == before_files
    assert wire.git("for-each-ref") == refs and sends == ["refs"]
    receipt = terminal.execute_terminal_projection_repair(TOKEN, **repair_args)
    assert receipt["write_attribution_verified"] is False
    assert receipt["terminal_projection_repair_verified"] is True
    assert receipt["projection_ack_observed"] is True
    assert receipt["original_ref_ack_observed"] is (stage != "REF-DISPATCH-INTENT")
    assert receipt["registry_cas_dispatched"] is receipt["retry_authorized"] is False
    assert (
        receipt["parent_acceptance_established"]
        is receipt["worker_execution_authorized"]
        is False
    )
    assert receipt["remote_writes"] is True
    assert sends == ["refs", "repair-projection"]
    assert wire.git("for-each-ref") == refs
    assert wire.comment["body"] == render_status_comment(
        args["plan"].after_registry.entries[0].status
    )
    assert {
        name: (journal.parent / name).read_bytes() for name in before_files
    } == before_files
    readback = journal.parent / f"terminal-readback-{args['plan'].before_oid}.jsonl"
    raw = readback.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    assert [row["stage"] for row in rows] == [
        "REPAIR-PREPARED",
        "REPAIR-DISPATCH-INTENT",
        "REPAIR-ACKNOWLEDGED",
        "REPAIR-VERIFIED",
    ]
    guard()
    observed = inspect()
    assert observed["state"] == "AFTER_OBSERVED_UNATTRIBUTED"
    assert observed["journal_stage"] == stage
    assert observed["terminal_projection_repair_recorded"] is True
    assert observed["terminal_journal_resolution_pending"] is False
    # A valid local repair record cannot establish the current exact image
    # when the remote projection subsequently contradicts the record.
    final_comment = deepcopy(wire.comment)
    wire.comment["body"] = previous_comment["body"]
    conflict = inspect()
    assert conflict["state"] == "CONFLICTING_TERMINAL_JOURNAL_HOLD"
    assert conflict["terminal_journal_resolution_pending"] is True
    assert conflict["retry_authorized"] is False
    wire.comment = final_comment
    assert inspect()["terminal_journal_resolution_pending"] is False
    assert (
        observed["terminal_ack_readback_recorded"]
        is observed["terminal_outcome_readback_recorded"]
        is False
    )
    with pytest.raises(FileExistsError):
        terminal.execute_terminal_projection_repair(TOKEN, **repair_args)
    with pytest.raises(FileExistsError):
        execute_cooperative_terminal_task(TOKEN, **args)
    rows[-1]["receipt"]["original_ref_ack_observed"] = not receipt[
        "original_ref_ack_observed"
    ]
    readback.write_bytes(b"".join(tx._canonical_record(row) + b"\n" for row in rows))
    with pytest.raises(ValueError, match="repair"):
        guard()
    readback.write_bytes(raw)
    guard()
    assert sends == ["refs", "repair-projection"]


@pytest.mark.parametrize("fault_kind", ["ref_reject", "projection_not_applied"])
def test_terminal_projection_repair_refuses_unapplied_registry_or_prior_patch_intent(
    terminal_tx, monkeypatch, fault_kind
):
    from tools import github_coordination_terminal_transaction as terminal

    wire, _, args, sends, fault, journal, _ = terminal_tx
    fault["kind"] = fault_kind
    with pytest.raises(tx.RolloverReconciliationRequired):
        execute_cooperative_terminal_task(TOKEN, **args)
    original_stage = json.loads(journal.read_bytes().splitlines()[-1])["stage"]
    assert original_stage == (
        "REF-DISPATCH-INTENT"
        if fault_kind == "ref_reject"
        else "PROJECTION-DISPATCH-INTENT"
    )
    before_files = {p.name: p.read_bytes() for p in journal.parent.iterdir()}
    refs = wire.git("for-each-ref")
    comment = deepcopy(wire.comment)
    writes = list(sends)
    repair_args, approval = _terminal_ack_readback_args(
        terminal_tx, monkeypatch, repair_stage="REF-DISPATCH-INTENT"
    )
    if fault_kind == "projection_not_applied":
        # Match the actual durable stage, journal digest and synthetic owner
        # body. A mismatched expected stage must not be the rejection oracle.
        forbidden = {**repair_args, "expected_journal_stage": original_stage}
        pins = {k: v for k, v in forbidden.items() if k.startswith("expected_")}
        with pytest.raises(ValueError, match="before projection dispatch"):
            terminal.render_terminal_projection_repair_authorization(**pins)
        valid_pins = {k: v for k, v in repair_args.items() if k.startswith("expected_")}
        manifest = terminal._projection_repair_manifest(**valid_pins)
        manifest["original_journal_stage"] = original_stage
        approval["body"] = terminal._readback_body(manifest)

        def forbidden_http(*args, **kwargs):
            raise AssertionError("forbidden prior PATCH stage reached HTTP")

        with monkeypatch.context() as patch:
            patch.setattr(wire, "open", forbidden_http)
            with pytest.raises(ValueError, match="before projection dispatch"):
                terminal.execute_terminal_projection_repair(TOKEN, **forbidden)
    else:
        # This request is bound to the actual eligible stage, but the
        # Registry CAS was rejected: the exact after image is absent.
        with pytest.raises(ValueError):
            terminal.execute_terminal_projection_repair(TOKEN, **repair_args)
    assert {p.name: p.read_bytes() for p in journal.parent.iterdir()} == before_files
    assert wire.git("for-each-ref") == refs and wire.comment == comment
    assert sends == writes


@pytest.mark.parametrize(
    "fault_kind",
    ["lost-ack", "revoked", "prepared", "ack-drift", "review", "thread", "ci"],
)
def test_terminal_projection_repair_uncertainty_retains_hold(
    terminal_tx, monkeypatch, fault_kind
):
    import os

    from tools import github_coordination_terminal_transaction as terminal

    wire, pins, args, sends, fault, journal, _ = terminal_tx
    _interrupt_before_terminal_projection(terminal_tx, monkeypatch, "REF-VERIFIED")
    before_files = {p.name: p.read_bytes() for p in journal.parent.iterdir()}
    refs = wire.git("for-each-ref")
    repair_args, approval = _terminal_ack_readback_args(
        terminal_tx, monkeypatch, repair_stage="REF-VERIFIED"
    )
    record = tx._record

    readback = journal.parent / f"terminal-readback-{args['plan'].before_oid}.jsonl"
    material = terminal._material_state

    def changed(stream, current, **fields):
        record(stream, current, **fields)
        if current == "REPAIR-DISPATCH-INTENT" and fault_kind == "revoked":
            approval["body"] += " revoked"
        if current == "REPAIR-PREPARED" and fault_kind == "prepared":
            raise RuntimeError("fixture stopped after durable repair PREPARED")
        if current == "REPAIR-ACKNOWLEDGED" and fault_kind == "ack-drift":
            wire.comment["body"] += " external edit after repair ACK"

    def changed_material(*pos, **kw):
        material(*pos, **kw)
        if (
            readback.exists()
            and json.loads(readback.read_bytes().splitlines()[-1])["stage"]
            == "REPAIR-DISPATCH-INTENT"
        ):
            if fault_kind == "review":
                wire.block_review_pr = wire.impl_pr
            elif fault_kind == "thread":
                wire.block_thread_pr = wire.impl_pr
            elif fault_kind == "ci":
                wire.fail_ci_run = wire.impl_pins["full_run_id"]

    if fault_kind == "lost-ack":
        fault["kind"] = "projection_ack_loss"
    with monkeypatch.context() as patch:
        patch.setattr(tx, "_record", changed)
        patch.setattr(terminal, "_material_state", changed_material)
        with pytest.raises(tx.RolloverReconciliationRequired) as caught:
            terminal.execute_terminal_projection_repair(TOKEN, **repair_args)
    if fault_kind in ("review", "thread", "ci", "revoked", "prepared", "ack-drift"):
        message = {
            "review": "exact-head review",
            "thread": "review threads",
            "ci": "CI",
            "revoked": "owner acceptance",
            "prepared": "fixture stopped after durable repair PREPARED",
            "ack-drift": "projection or registry image differs",
        }[fault_kind]
        assert message in str(caught.value.__cause__)
    repair_stage = {
        "prepared": "REPAIR-PREPARED",
        "ack-drift": "REPAIR-ACKNOWLEDGED",
    }.get(fault_kind, "REPAIR-DISPATCH-INTENT")
    assert json.loads(readback.read_bytes().splitlines()[-1])["stage"] == repair_stage
    assert sends == (
        ["refs", "repair-projection"]
        if fault_kind in ("lost-ack", "ack-drift")
        else ["refs"]
    )
    assert {
        name: (journal.parent / name).read_bytes() for name in before_files
    } == before_files
    assert wire.git("for-each-ref") == refs
    directory = terminal._open_journal_directory(journal.parent, exclusive=True)
    try:
        with pytest.raises(ValueError, match="repair.*not durably verified"):
            terminal._require_no_unresolved_terminal(directory)
    finally:
        os.close(directory)
    with pytest.raises(FileExistsError):
        terminal.execute_terminal_projection_repair(TOKEN, **repair_args)
    observed = inspect_cooperative_terminal_task(
        TOKEN,
        expected_before_oid=args["plan"].before_oid,
        expected_candidate_oid=args["candidate_oid"],
        expected_evidence_sha256=args["expected_evidence_sha256"],
        expected_main_sha=pins["expected_main_sha"],
        source_repository=wire.root,
        journal_directory=journal.parent,
    )
    expected_image = {
        "lost-ack": "AFTER_OBSERVED_UNATTRIBUTED",
        "ack-drift": "CONFLICTING_TERMINAL_JOURNAL_HOLD",
    }.get(fault_kind, "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD")
    assert observed["state"] == expected_image
    assert observed["terminal_projection_repair_recorded"] is False
    assert observed["terminal_repair_readback_recorded"] is False
    assert observed["terminal_projection_repair_journal_stage"] == repair_stage
    assert observed["terminal_journal_resolution_pending"] is True
    assert (
        observed["retry_authorized"] is observed["write_attribution_verified"] is False
    )
    with pytest.raises(FileExistsError):
        execute_cooperative_terminal_task(TOKEN, **args)
    assert {
        name: (journal.parent / name).read_bytes() for name in before_files
    } == before_files
    assert wire.git("for-each-ref") == refs


@pytest.mark.parametrize("mode", ["lost-ack", "durable-ack", "unapplied"])
def test_terminal_repair_after_image_readback_without_any_new_dispatch(
    terminal_tx, monkeypatch, mode
):
    import hashlib
    import os

    from tools import github_coordination_terminal_transaction as terminal

    wire, pins, args, sends, fault, journal, _ = terminal_tx
    _interrupt_before_terminal_projection(terminal_tx, monkeypatch, "REF-VERIFIED")
    repair_args, repair_approval = _terminal_ack_readback_args(
        terminal_tx, monkeypatch, repair_stage="REF-VERIFIED"
    )
    original_record = tx._record

    def interrupted(stream, stage, **fields):
        original_record(stream, stage, **fields)
        if mode == "durable-ack" and stage == "REPAIR-ACKNOWLEDGED":
            raise RuntimeError("fixture stopped after repair ACK")

    fault["kind"] = {
        "lost-ack": "projection_ack_loss",
        "durable-ack": None,
        "unapplied": "projection_not_applied",
    }[mode]
    with monkeypatch.context() as patch:
        patch.setattr(tx, "_record", interrupted)
        with pytest.raises(tx.RolloverReconciliationRequired):
            terminal.execute_terminal_projection_repair(TOKEN, **repair_args)
    fault["kind"] = None
    repair = journal.parent / f"terminal-readback-{args['plan'].before_oid}.jsonl"
    stage = json.loads(repair.read_bytes().splitlines()[-1])["stage"]
    assert stage == (
        "REPAIR-ACKNOWLEDGED" if mode == "durable-ack" else "REPAIR-DISPATCH-INTENT"
    )
    assert sends == ["refs", "repair-projection"]
    before = {p.name: p.read_bytes() for p in journal.parent.iterdir()}
    refs = wire.git("for-each-ref")
    comment = deepcopy(wire.comment)
    recovery_pins = {
        key: value for key, value in repair_args.items() if key.startswith("expected_")
    } | {
        "expected_repair_sha256": hashlib.sha256(repair.read_bytes()).hexdigest(),
        "expected_repair_stage": stage,
    }
    body = terminal.render_terminal_repair_readback_authorization(**recovery_pins)
    # Preserve both earlier owner rows. Append a third independent comment.
    path = f"/repos/{REPOSITORY}/issues/1057/comments"
    response = wire.response
    old_rows = response(path, {})
    new_id = max(row["id"] for row in old_rows) + 1
    approval = dict(deepcopy(repair_approval), id=new_id, body=body)

    def with_approval(route, query):
        if route == path:
            return [*deepcopy(old_rows), deepcopy(approval)]
        if route == f"/repos/{REPOSITORY}/issues/comments/{new_id}":
            return deepcopy(approval)
        return response(route, query)

    monkeypatch.setattr(wire, "response", with_approval)
    wire.parent_issue["comments"] += 1
    recovery = dict(
        **recovery_pins,
        owner_comment_id=new_id,
        source_repository=wire.root,
        journal_directory=journal.parent,
        record=True,
    )

    def guard():
        directory = terminal._open_journal_directory(journal.parent, exclusive=True)
        try:
            tx._require_no_prior_intent(
                directory,
                f"rollover-{args['candidate_oid']}.jsonl",
                schema="cooperative_expired_rollover_intent_v1",
            )
        finally:
            os.close(directory)

    with pytest.raises(ValueError, match="repair.*not durably verified"):
        guard()
    name = journal.parent / f"terminal-repair-readback-{args['plan'].before_oid}.jsonl"
    for invalid in (
        {"record": False},
        {"expected_repair_sha256": "f" * 64},
        {"owner_comment_id": repair_args["owner_comment_id"]},
        {"expected_repair_stage": "REPAIR-PREPARED"},
    ):
        with pytest.raises(ValueError):
            terminal.record_terminal_repair_readback(TOKEN, **(recovery | invalid))
    saved_repair_body = repair_approval["body"]
    repair_approval["body"] += " revoked"
    with pytest.raises(ValueError, match="owner acceptance"):
        terminal.record_terminal_repair_readback(TOKEN, **recovery)
    repair_approval["body"] = saved_repair_body
    saved_body = approval["body"]
    approval["body"] += " revoked"
    with pytest.raises(ValueError, match="owner acceptance"):
        terminal.record_terminal_repair_readback(TOKEN, **recovery)
    approval["body"] = saved_body
    assert not name.exists()
    if mode == "unapplied":
        with pytest.raises(ValueError, match="projection or registry image differs"):
            terminal.record_terminal_repair_readback(TOKEN, **recovery)
        assert not name.exists()
        with pytest.raises(ValueError, match="repair.*not durably verified"):
            guard()
    else:
        receipt = terminal.record_terminal_repair_readback(TOKEN, **recovery)
        assert receipt["terminal_repair_readback_verified"] is True
        assert receipt["projection_ack_observed"] is (mode == "durable-ack")
        assert (
            receipt["remote_writes"] is receipt["write_attribution_verified"] is False
        )
        assert (
            receipt["retry_authorized"]
            is receipt["parent_acceptance_established"]
            is False
        )
        assert (
            receipt["manifest"]["repair_journal_sha256"]
            == recovery_pins["expected_repair_sha256"]
        )
        assert name.is_file()
        guard()
        observed = inspect_cooperative_terminal_task(
            TOKEN,
            expected_before_oid=args["plan"].before_oid,
            expected_candidate_oid=args["candidate_oid"],
            expected_evidence_sha256=args["expected_evidence_sha256"],
            expected_main_sha=pins["expected_main_sha"],
            source_repository=wire.root,
            journal_directory=journal.parent,
        )
        assert observed["state"] == "AFTER_OBSERVED_UNATTRIBUTED"
        assert observed["terminal_repair_readback_recorded"] is True
        assert observed["terminal_journal_resolution_pending"] is False
        assert observed["terminal_projection_repair_recorded"] is False
        assert observed["terminal_projection_repair_journal_stage"] == stage
        assert observed["write_attribution_verified"] is False
        with pytest.raises(FileExistsError):
            terminal.record_terminal_repair_readback(TOKEN, **recovery)
        with pytest.raises(FileExistsError):
            terminal.execute_terminal_projection_repair(TOKEN, **repair_args)
        raw = name.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        rows[-1]["receipt"]["projection_ack_observed"] = not receipt[
            "projection_ack_observed"
        ]
        name.write_bytes(b"".join(tx._canonical_record(row) + b"\n" for row in rows))
        with pytest.raises(ValueError):
            guard()
        name.write_bytes(raw)
        guard()
        # A partial local receipt or missing/changed repair journal cannot
        # discharge the hold. The original bytes remain the test oracle.
        name.write_bytes(raw.splitlines(keepends=True)[0])
        with pytest.raises(ValueError, match="not durably verified"):
            guard()
        name.write_bytes(raw)
        original_repair = repair.read_bytes()
        repair_rows = [json.loads(line) for line in original_repair.splitlines()]
        repair_rows[-1]["observed_at_us"] += 1
        repair.write_bytes(
            b"".join(tx._canonical_record(row) + b"\n" for row in repair_rows)
        )
        with pytest.raises(ValueError):
            guard()
        repair.write_bytes(original_repair)
        held = repair.with_suffix(".fixture-held")
        repair.rename(held)
        try:
            with pytest.raises(ValueError, match="repair readback"):
                guard()
        finally:
            held.rename(repair)
        guard()
    assert {key: (journal.parent / key).read_bytes() for key in before} == before
    assert wire.git("for-each-ref") == refs and wire.comment == comment
    assert sends == ["refs", "repair-projection"]


@pytest.mark.parametrize("mode", ["ack", "lost-ack", "unapplied"])
def test_autonomous_original_terminal_readback(terminal_tx, monkeypatch, mode):
    import hashlib
    import os

    from tools import github_coordination_terminal_transaction as terminal

    wire, pins, args, sends, fault, journal, _ = terminal_tx
    if mode == "ack":
        _interrupt_after_terminal_projection_ack(terminal_tx, monkeypatch)
    else:
        fault["kind"] = (
            "projection_ack_loss" if mode == "lost-ack" else "projection_not_applied"
        )
        with pytest.raises(tx.RolloverReconciliationRequired):
            execute_cooperative_terminal_task(TOKEN, **args)
        fault["kind"] = None

    record = (
        terminal.record_acknowledged_terminal_readback
        if mode == "ack"
        else terminal.record_observed_terminal_outcome
    )
    other = (
        terminal.record_observed_terminal_outcome
        if mode == "ack"
        else terminal.record_acknowledged_terminal_readback
    )
    recovery = dict(
        expected_before_oid=args["plan"].before_oid,
        expected_candidate_oid=args["candidate_oid"],
        expected_evidence_sha256=args["expected_evidence_sha256"],
        expected_journal_sha256=hashlib.sha256(journal.read_bytes()).hexdigest(),
        expected_main_sha=pins["expected_main_sha"],
        source_repository=wire.root,
        journal_directory=journal.parent,
        record=True,
    )
    frozen = {p.name: p.read_bytes() for p in journal.parent.iterdir()}
    refs = wire.git("for-each-ref")
    comment = deepcopy(wire.comment)
    parent_comments = wire.parent_issue["comments"]
    for invalid in (
        {"record": False},
        {"expected_journal_sha256": "f" * 64},
        {"expected_main_sha": "a" * 40},
    ):
        with pytest.raises(ValueError):
            record(TOKEN, **(recovery | invalid))
    with pytest.raises(ValueError):
        other(TOKEN, **recovery)
    assert {p.name: p.read_bytes() for p in journal.parent.iterdir()} == frozen
    if mode == "unapplied":
        with pytest.raises(ValueError, match="projection or registry image differs"):
            record(TOKEN, **recovery)
        assert {p.name: p.read_bytes() for p in journal.parent.iterdir()} == frozen
    else:
        with monkeypatch.context() as patch:
            patch.setitem(wire.repo["permissions"], "push", False)
            with pytest.raises(ValueError, match="identity or permissions"):
                record(TOKEN, **recovery)
        assert {p.name: p.read_bytes() for p in journal.parent.iterdir()} == frozen
        receipt = record(TOKEN, **recovery)
        assert receipt["schema"] == (
            "cooperative_terminal_ack_readback_v2"
            if mode == "ack"
            else "cooperative_terminal_observed_outcome_v2"
        )
        assert receipt["owner_comment_id"] is None
        assert receipt["owner_authorization_observed"] is False
        assert (
            receipt["manifest"]["execution_policy"]
            == "authenticated_owner_exact_terminal_readback_only_v1"
        )
        assert "owner_statement" not in receipt["manifest"]
        assert receipt["terminal_ack_readback_verified"] is (mode == "ack")
        assert receipt["projection_ack_observed"] is (mode == "ack")
        assert receipt["write_attribution_verified"] is False
        assert receipt["remote_writes"] is receipt["retry_authorized"] is False
        directory = terminal._open_journal_directory(journal.parent, exclusive=True)
        try:
            terminal._require_no_unresolved_terminal(directory)
            path = journal.parent / terminal._terminal_readback_name(
                args["plan"].before_oid
            )
            raw = path.read_bytes()
            rows = [json.loads(line) for line in raw.splitlines()]
            assert [row["stage"] for row in rows] == list(terminal._READBACK_STAGES)
            assert rows[-1]["receipt"] == receipt
            rows[-1]["receipt"]["owner_authorization_observed"] = True
            path.write_bytes(
                b"".join(tx._canonical_record(row) + b"\n" for row in rows)
            )
            with pytest.raises(ValueError, match="receipt differs"):
                terminal._require_no_unresolved_terminal(directory)
            path.write_bytes(raw)
            terminal._require_no_unresolved_terminal(directory)
        finally:
            os.close(directory)
        observed = inspect_cooperative_terminal_task(
            TOKEN,
            **{
                k: v
                for k, v in recovery.items()
                if k not in ("record", "expected_journal_sha256")
            },
        )
        assert observed["terminal_journal_resolution_pending"] is False
        assert observed["terminal_ack_readback_recorded"] is (mode == "ack")
        assert observed["terminal_outcome_readback_recorded"] is (mode != "ack")
        with pytest.raises(FileExistsError):
            record(TOKEN, **recovery)
    assert all((journal.parent / n).read_bytes() == b for n, b in frozen.items())
    assert wire.git("for-each-ref") == refs
    assert wire.comment == comment
    assert wire.parent_issue["comments"] == parent_comments
    assert sends == ["refs", "projection"]


@pytest.mark.parametrize("mode", ["ack", "outcome"])
def test_autonomous_original_terminal_readback_cli(tmp_path, monkeypatch, capsys, mode):
    from tools import github_coordination_terminal_repair_cli as cli
    from tools import github_coordination_terminal_transaction as terminal

    before, candidate, evidence, main, digest = (
        "a" * 40,
        "b" * 40,
        "c" * 64,
        "d" * 40,
        "e" * 64,
    )
    token = TOKEN
    monkeypatch.setenv("GH_TOKEN", token)
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("unexpected prompt"))
    import os

    tmp_path.chmod(0o700)

    def journal(fd, name):
        assert os.fstat(fd).st_ino == tmp_path.stat().st_ino
        assert name == f"terminal-{before}.jsonl"
        return (
            [{"intent": {"candidate_oid": candidate, "evidence_sha256": evidence}}],
            digest,
        )

    monkeypatch.setattr(terminal, "_read_terminal_journal", journal)
    calls = []

    def record(value, **kwargs):
        assert value == token
        assert kwargs["record"] is True
        assert kwargs["expected_before_oid"] == before
        assert kwargs["expected_candidate_oid"] == candidate
        assert kwargs["expected_evidence_sha256"] == evidence
        assert kwargs["expected_journal_sha256"] == digest
        assert kwargs["expected_main_sha"] == main
        assert "owner_comment_id" not in kwargs
        calls.append(mode)
        return {"verified": True}

    name = (
        "record_acknowledged_terminal_readback"
        if mode == "ack"
        else "record_observed_terminal_outcome"
    )
    monkeypatch.setattr(terminal, name, record)
    args = [
        f"--record-terminal-{mode}",
        "--before-oid",
        before,
        "--candidate-oid",
        candidate,
        "--evidence-sha256",
        evidence,
        "--journal-sha256",
        digest,
        "--main-sha",
        main,
        "--source-repository",
        str(tmp_path),
        "--journal-directory",
        str(tmp_path),
    ]
    assert cli.main(args) == 0
    assert calls == [mode]
    assert json.loads(capsys.readouterr().out) == {"verified": True}
    bad = args.copy()
    bad[bad.index("--journal-sha256") + 1] = "f" * 64
    assert cli.main(bad) == 2
    assert calls == [mode]
    assert json.loads(capsys.readouterr().out)["retry_authorized"] is False
    with pytest.raises(SystemExit) as error:
        cli.main([*args, "--repair-stage", "REPAIR-ACKNOWLEDGED"])
    assert error.value.code == 2
    assert calls == [mode]


def test_autonomous_original_terminal_readback_revoked_review_after_prepare(
    terminal_tx, monkeypatch
):
    import hashlib
    import os

    from tools import github_coordination_terminal_transaction as terminal

    wire, pins, args, sends, _, journal, _ = terminal_tx
    _interrupt_after_terminal_projection_ack(terminal_tx, monkeypatch)
    recovery = dict(
        expected_before_oid=args["plan"].before_oid,
        expected_candidate_oid=args["candidate_oid"],
        expected_evidence_sha256=args["expected_evidence_sha256"],
        expected_journal_sha256=hashlib.sha256(journal.read_bytes()).hexdigest(),
        expected_main_sha=pins["expected_main_sha"],
        source_repository=wire.root,
        journal_directory=journal.parent,
        record=True,
    )
    original_files = {p.name: p.read_bytes() for p in journal.parent.iterdir()}
    refs = wire.git("for-each-ref")
    comment = deepcopy(wire.comment)
    parent_comments = wire.parent_issue["comments"]
    original_record = tx._record

    def revoke(stream, stage, **fields):
        original_record(stream, stage, **fields)
        if stage == "READBACK-PREPARED":
            wire.block_review_pr = wire.impl_pr

    with monkeypatch.context() as patch:
        patch.setattr(tx, "_record", revoke)
        with pytest.raises(ValueError, match="exact-head review"):
            terminal.record_acknowledged_terminal_readback(TOKEN, **recovery)
    readback = journal.parent / terminal._terminal_readback_name(
        args["plan"].before_oid
    )
    rows = [json.loads(line) for line in readback.read_bytes().splitlines()]
    assert [row["stage"] for row in rows] == ["READBACK-PREPARED"]
    directory = terminal._open_journal_directory(journal.parent, exclusive=True)
    try:
        with pytest.raises(ValueError, match="not durably verified"):
            terminal._require_no_unresolved_terminal(directory)
    finally:
        os.close(directory)
    wire.block_review_pr = None
    with pytest.raises(FileExistsError):
        terminal.record_acknowledged_terminal_readback(TOKEN, **recovery)
    assert all(
        (journal.parent / name).read_bytes() == raw
        for name, raw in original_files.items()
    )
    assert wire.git("for-each-ref") == refs
    assert wire.comment == comment
    assert wire.parent_issue["comments"] == parent_comments
    assert sends == ["refs", "projection"]


@pytest.fixture
def autonomous_terminal_tx(merged_task, monkeypatch):
    return build_terminal_tx(merged_task, monkeypatch, autonomous=True)


@pytest.mark.parametrize(
    "mode", ["verified", "ref-reject", "ref-ack-loss", "projection-ack-loss"]
)
def test_autonomous_terminal_task_policy(autonomous_terminal_tx, monkeypatch, mode):
    import hashlib
    import os

    from tools import github_coordination_terminal_transaction as terminal

    wire, pins, args, sends, fault, journal, original = autonomous_terminal_tx
    old = original.read_bytes()
    parent_comments = wire.parent_issue["comments"]
    before = wire.git("for-each-ref")
    comment = deepcopy(wire.comment)
    for changes in (
        {"apply": False},
        {"expected_evidence_sha256": "f" * 64},
    ):
        with pytest.raises(ValueError):
            execute_cooperative_terminal_task(TOKEN, **(args | changes))
    assert (
        terminal.terminal_task_policy_evidence_sha256(
            args["plan"],
            candidate_oid=args["candidate_oid"],
            implementation=args["implementation"],
        )
        == args["expected_evidence_sha256"]
    )
    with monkeypatch.context() as patch:
        patch.setitem(wire.repo["permissions"], "push", False)
        with pytest.raises(ValueError, match="identity or permissions"):
            execute_cooperative_terminal_task(TOKEN, **args)
    assert not journal.exists() and sends == []
    assert wire.git("for-each-ref") == before and wire.comment == comment

    if mode == "verified":
        from tools.github_coordination_ref_cas import _UPDATE_REF_MUTATION

        intent = terminal._intent(
            args["plan"].history_message,
            args["candidate_oid"],
            args["implementation"],
            None,
        )
        with pytest.raises(ValueError, match="transport intent differs"):
            terminal._TerminalDispatchApi(
                TOKEN,
                intent=intent | {"owner_comment_id": wire.approval_id},
                source=wire.root,
            )
        api = terminal._TerminalDispatchApi(TOKEN, intent=intent, source=wire.root)
        api.require_approval()
        api.require_terminal_implementation()
        assert api._approval_observed is False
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

        receipt = execute_cooperative_terminal_task(TOKEN, **args)
        assert receipt["schema"] == "cooperative_terminal_task_receipt_v2"
        assert receipt["owner_authorization_observed"] is False
        assert (
            receipt["execution_policy"] == "authenticated_owner_exact_terminal_task_v1"
        )
        assert receipt["registry_persisted"] is receipt["projection_published"] is True
        assert (
            receipt["worker_execution_authorized"]
            is receipt["parent_acceptance_established"]
            is False
        )
        stage = "VERIFIED"
    else:
        fault["kind"] = mode.replace("-", "_")
        with pytest.raises(tx.RolloverReconciliationRequired):
            execute_cooperative_terminal_task(TOKEN, **args)
        fault["kind"] = None
        stage = (
            "PROJECTION-DISPATCH-INTENT"
            if mode == "projection-ack-loss"
            else "REF-DISPATCH-INTENT"
        )
    raw = journal.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    assert rows[-1]["stage"] == stage
    intent = rows[0]["intent"]
    assert intent["schema"] == "cooperative_terminal_task_intent_v2"
    assert intent["owner_comment_id"] is intent["owner_body_sha256"] is None
    assert "owner_statement" not in intent["manifest"]
    assert (
        intent["manifest"]["execution_policy"]
        == "authenticated_owner_exact_terminal_task_v1"
    )
    assert sends == (
        ["refs", "projection"]
        if mode in ("verified", "projection-ack-loss")
        else ["refs"]
    )
    inspect = dict(
        expected_before_oid=args["plan"].before_oid,
        expected_candidate_oid=args["candidate_oid"],
        expected_evidence_sha256=args["expected_evidence_sha256"],
        expected_main_sha=pins["expected_main_sha"],
        source_repository=wire.root,
        journal_directory=journal.parent,
    )
    observed = inspect_cooperative_terminal_task(TOKEN, **inspect)
    assert observed["journal_stage"] == stage
    assert observed["retry_authorized"] is False
    assert observed["terminal_journal_resolution_pending"] is (mode != "verified")
    if mode == "ref-ack-loss":
        from tools.github_coordination_terminal_repair_refresh import (
            observe_terminal_repair_refresh,
        )

        observation = observe_terminal_repair_refresh(
            TOKEN,
            **inspect,
            expected_journal_sha256=hashlib.sha256(raw).hexdigest(),
            refresh_integration_evidence=True,
        )
        assert observation["original_owner_comment_id"] is None
        repaired = terminal.execute_refreshed_terminal_projection_repair(
            TOKEN,
            observation=observation,
            implementation=args["implementation"],
            source_repository=wire.root,
            journal_directory=journal.parent,
            apply=True,
        )
        assert repaired["terminal_projection_repair_verified"] is True
        assert repaired["registry_cas_dispatched"] is False
        assert sends == ["refs", "repair-projection"]
    elif mode == "projection-ack-loss":
        recovered = terminal.record_observed_terminal_outcome(
            TOKEN,
            **inspect,
            expected_journal_sha256=hashlib.sha256(raw).hexdigest(),
            record=True,
        )
        assert recovered["terminal_outcome_readback_verified"] is True
        assert recovered["projection_ack_observed"] is False
        assert recovered["remote_writes"] is False
        assert sends == ["refs", "projection"]
    directory = terminal._open_journal_directory(journal.parent, exclusive=True)
    try:
        if mode == "ref-reject":
            with pytest.raises(ValueError, match="unresolved terminal journal"):
                terminal._require_no_unresolved_terminal(directory)
        else:
            terminal._require_no_unresolved_terminal(directory)
    finally:
        os.close(directory)
    with pytest.raises(FileExistsError):
        execute_cooperative_terminal_task(TOKEN, **args)
    assert journal.read_bytes() == raw and original.read_bytes() == old
    assert wire.parent_issue["comments"] == parent_comments


@pytest.mark.parametrize("stage", ["REF-DISPATCH-INTENT", "PROJECTION-DISPATCH-INTENT"])
def test_autonomous_terminal_task_policy_refuses_revoked_review(
    autonomous_terminal_tx, monkeypatch, stage
):
    from tools import github_coordination_terminal_transaction as terminal

    wire, _, args, sends, _, journal, original = autonomous_terminal_tx
    old = original.read_bytes()
    parent_comments = wire.parent_issue["comments"]
    old_comment = deepcopy(wire.comment)
    record = tx._record

    def revoke(stream, current, **fields):
        record(stream, current, **fields)
        if current == stage:
            wire.block_review_pr = wire.impl_pr

    with monkeypatch.context() as patch:
        patch.setattr(tx, "_record", revoke)
        with pytest.raises((ValueError, tx.RolloverReconciliationRequired)):
            execute_cooperative_terminal_task(TOKEN, **args)
    assert sends == ([] if stage == "REF-DISPATCH-INTENT" else ["refs"])
    assert wire.comment == old_comment
    assert original.read_bytes() == old
    assert wire.parent_issue["comments"] == parent_comments
    assert json.loads(journal.read_bytes().splitlines()[-1])["stage"] == stage
    with pytest.raises(FileExistsError):
        execute_cooperative_terminal_task(TOKEN, **args)
    assert (
        terminal._POLICY_INTENT_SCHEMA
        == json.loads(journal.read_bytes().splitlines()[0])["intent"]["schema"]
    )
