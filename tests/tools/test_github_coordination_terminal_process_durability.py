"""Native POSIX process-death acceptance for terminal repair readback.

The real journal, directory lock and Git objects survive an isolated child
SIGKILL. HTTPS remains the existing synthetic fixture, not a live GitHub test.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import signal
import urllib.parse
from copy import deepcopy

import pytest

from tests.tools.test_github_coordination_cooperative_rollover import env as env
from tests.tools.test_github_coordination_production_rollover_preview import TOKEN
from tests.tools.test_github_coordination_terminal_observation import (
    merged_task as merged_task,
)
from tests.tools.test_github_coordination_terminal_transaction import (
    _interrupt_before_terminal_projection,
    _terminal_ack_readback_args,
)
from tests.tools.test_github_coordination_terminal_transaction import (
    terminal_tx as terminal_tx,
)
from tools import github_coordination_rollover_transaction as tx
from tools import github_coordination_terminal_transaction as terminal
from tools.github_coordination_cooperative_bootstrap import REPOSITORY


@pytest.mark.parametrize("cut", ["READBACK-PREPARED", "READBACK-VERIFIED"])
def test_terminal_repair_readback_native_sigkill(terminal_tx, monkeypatch, cut):
    """Prove no new dispatch and local HOLD/complete distinctions after death."""
    import os

    wire, pins, args, sends, fault, journal, _ = terminal_tx
    _interrupt_before_terminal_projection(terminal_tx, monkeypatch, "REF-VERIFIED")
    repair_args, repair_approval = _terminal_ack_readback_args(
        terminal_tx, monkeypatch, repair_stage="REF-VERIFIED"
    )
    fault["kind"] = "projection_ack_loss"
    with pytest.raises(tx.RolloverReconciliationRequired):
        terminal.execute_terminal_projection_repair(TOKEN, **repair_args)
    fault["kind"] = None
    assert sends == ["refs", "repair-projection"]

    before = {p.name: p.read_bytes() for p in journal.parent.iterdir()}
    refs = wire.git("for-each-ref")
    comment = deepcopy(wire.comment)
    predecessor = args["plan"].before_oid
    repair = journal.parent / f"terminal-readback-{predecessor}.jsonl"
    final = journal.parent / f"terminal-repair-readback-{predecessor}.jsonl"
    assert (
        json.loads(repair.read_bytes().splitlines()[-1])["stage"]
        == "REPAIR-DISPATCH-INTENT"
    )
    recovery_pins = {
        key: value for key, value in repair_args.items() if key.startswith("expected_")
    } | {
        "expected_repair_sha256": hashlib.sha256(repair.read_bytes()).hexdigest(),
        "expected_repair_stage": "REPAIR-DISPATCH-INTENT",
    }
    body = terminal.render_terminal_repair_readback_authorization(**recovery_pins)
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

    ctx = multiprocessing.get_context("fork")
    incoming, outgoing = ctx.Pipe(duplex=False)
    attempted_mutations = ctx.Value("i", 0)
    old_open = wire.open

    def read_only_open(request, timeout):
        method = request.get_method()
        path = urllib.parse.urlsplit(request.full_url).path
        query = (
            json.loads(request.data).get("query", "").lstrip()
            if method == "POST" and path == "/graphql"
            else ""
        )
        if method != "GET" and not (
            method == "POST" and path == "/graphql" and query.startswith("query ")
        ):
            with attempted_mutations.get_lock():
                attempted_mutations.value += 1
            raise AssertionError("readback attempted a remote mutation")
        return old_open(request, timeout)

    monkeypatch.setattr(wire, "open", read_only_open)
    original_record = tx._record
    original_material = terminal._material_state

    def child():
        incoming.close()

        def stop_at_boundary():
            outgoing.send(("durable-boundary", cut))
            while True:
                signal.pause()

        def record(stream, stage, **fields):
            original_record(stream, stage, **fields)
            if cut == "READBACK-VERIFIED" and stage == cut:
                # The production writer has flushed and fsynced the file.
                stop_at_boundary()

        def material(*pos, **kw):
            if cut == "READBACK-PREPARED" and final.exists():
                assert json.loads(final.read_bytes())["stage"] == cut
                # This call follows the production directory fsync.
                stop_at_boundary()
            return original_material(*pos, **kw)

        tx._record = record
        terminal._material_state = material
        try:
            terminal.record_terminal_repair_readback(TOKEN, **recovery)
        except BaseException as exc:
            outgoing.send(("error", repr(exc)))
            raise
        else:
            outgoing.send(("unexpected-return", ""))

    proc = ctx.Process(target=child)
    proc.start()
    outgoing.close()
    try:
        assert incoming.poll(90), "child did not reach durable boundary"
        assert incoming.recv() == ("durable-boundary", cut)
        assert proc.is_alive()
        assert attempted_mutations.value == 0
        # A second cooperative process cannot enter while the child owns
        # the exclusive lock. Acquire the same real native directory lock.
        with pytest.raises(BlockingIOError):
            terminal._open_journal_directory(journal.parent, exclusive=True)
        proc.kill()
        proc.join(15)
        assert proc.exitcode == -signal.SIGKILL
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join()
        incoming.close()

    assert attempted_mutations.value == 0
    assert {key: (journal.parent / key).read_bytes() for key in before} == before
    assert wire.git("for-each-ref") == refs and wire.comment == comment
    assert sends == ["refs", "repair-projection"]
    rows = [json.loads(line) for line in final.read_bytes().splitlines()]
    expected = ["READBACK-PREPARED"]
    if cut == "READBACK-VERIFIED":
        expected.append("READBACK-VERIFIED")
    assert [row["stage"] for row in rows] == expected

    # A fresh lock acquired after actual process death must classify the
    # persisted bytes, not rely on return values from the killed process.
    directory = terminal._open_journal_directory(journal.parent, exclusive=True)
    try:
        if cut == "READBACK-PREPARED":
            with pytest.raises(ValueError, match="not durably verified"):
                terminal._require_no_unresolved_terminal(directory)
        else:
            terminal._require_no_unresolved_terminal(directory)
            tx._require_no_prior_intent(
                directory,
                f"rollover-{args['candidate_oid']}.jsonl",
                schema="cooperative_expired_rollover_intent_v1",
            )
    finally:
        os.close(directory)
    with pytest.raises(FileExistsError):
        terminal.record_terminal_repair_readback(TOKEN, **recovery)
    with pytest.raises(FileExistsError):
        terminal.execute_terminal_projection_repair(TOKEN, **repair_args)
    with pytest.raises(FileExistsError):
        terminal.execute_cooperative_terminal_task(TOKEN, **args)

    inspect_args = dict(
        expected_before_oid=predecessor,
        expected_candidate_oid=args["candidate_oid"],
        expected_evidence_sha256=args["expected_evidence_sha256"],
        expected_main_sha=pins["expected_main_sha"],
        source_repository=wire.root,
        journal_directory=journal.parent,
    )
    if cut == "READBACK-PREPARED":
        with pytest.raises(ValueError, match="not durably verified"):
            terminal.inspect_cooperative_terminal_task(TOKEN, **inspect_args)
    else:
        report = terminal.inspect_cooperative_terminal_task(TOKEN, **inspect_args)
        assert report["state"] == "AFTER_OBSERVED_UNATTRIBUTED"
        assert report["terminal_repair_readback_recorded"] is True
        assert report["terminal_journal_resolution_pending"] is False
        assert report["terminal_projection_repair_recorded"] is False
        assert (
            report["retry_authorized"] is report["write_attribution_verified"] is False
        )
    assert attempted_mutations.value == 0
    assert {key: (journal.parent / key).read_bytes() for key in before} == before
