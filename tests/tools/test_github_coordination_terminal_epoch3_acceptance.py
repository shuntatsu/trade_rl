"""Terminal acceptance after real native-Git epoch-3/ACK-readback sequence.

Every synthetic response is from the existing production-shaped wire; all
registry transitions and ref updates execute in native Git. No real remote
or authentication is simulated as production evidence.
"""

import hashlib
import io
import json
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from copy import deepcopy
from email.message import Message

import pytest

from tests.tools import test_rollover_scaled_capacity as scaled
from tests.tools.test_github_coordination_cooperative_rollover import env as env
from tests.tools.test_github_coordination_production_rollover_preview import TOKEN
from tests.tools.test_github_coordination_terminal_observation import finish_task_merge
from tests.tools.test_github_coordination_terminal_observation import (
    merged_task as merged_task,
)
from tests.tools.test_github_coordination_terminal_transaction import (
    _interrupt_after_terminal_projection_ack,
    _interrupt_before_terminal_projection,
    _terminal_ack_readback_args,
    build_terminal_tx,
)
from tools.github_coordination_cooperative_bootstrap import REGISTRY_REF
from tools.github_coordination_production_workflow_history import (
    production_conditional_reads,
)
from tools.github_coordination_terminal_transaction import (
    execute_cooperative_terminal_task,
    execute_terminal_projection_repair,
    inspect_cooperative_terminal_task,
    record_acknowledged_terminal_readback,
    record_observed_terminal_outcome,
    record_terminal_repair_readback,
    render_terminal_repair_readback_authorization,
)


@pytest.mark.parametrize(
    "terminal_mode",
    ["normal", "durable-ack", "lost-ack", "registry-only", "repair-lost-ack"],
)
def test_epoch3_terminal_after_ack_readback_and_new_owner_comment(
    tmp_path, monkeypatch, terminal_mode
):
    instances = []
    original = scaled.ScaledWire

    class CaptureWire(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            instances.append(self)

    monkeypatch.setattr(scaled, "ScaledWire", CaptureWire)
    with production_conditional_reads(TOKEN):
        scaled.test_epoch3_capacity_at_observed_roster(
            tmp_path, monkeypatch, True, archive_prepared=True
        )
    assert len(instances) == 1
    wire = instances[0]
    directory = tmp_path / "journal"
    original_files = {p.name: p.read_bytes() for p in directory.iterdir()}
    assert len(original_files) == 5
    assert (
        sum(name.startswith("abandoned-prepared-rollover-") for name in original_files)
        == 1
    )
    assert any(
        name.startswith("projection-readback-rollover-") for name in original_files
    )
    original_refs = {
        name: oid for name, oid in wire.refs.items() if name.startswith("agent/")
    }
    assert len(original_refs) == 3
    merged_task = finish_task_merge(wire, directory, monkeypatch)
    base_builder = urllib.request.build_opener
    total, charged, not_modified = Counter(), Counter(), Counter()

    class Server:
        def __init__(self, delegate):
            self.delegate = delegate

        def open(self, request, timeout):
            result = self.delegate.open(request, timeout)
            stage = wire.stage
            total[stage] += 1
            if urllib.parse.urlsplit(request.full_url).path == "/graphql":
                return result
            if request.get_method() == "GET":
                with result:
                    raw = result.read()
                tag = '"' + hashlib.sha256(raw).hexdigest() + '"'
                headers = Message()
                headers["ETag"] = tag
                if request.get_header("If-none-match") == tag:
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
    wire.stage = "terminal_prepare"
    with production_conditional_reads(TOKEN) as stats:
        terminal_tx = build_terminal_tx(merged_task, monkeypatch)
        _, pins, args, sends, fault, journal, _ = terminal_tx
        wire.stage = "terminal_execute"
        if terminal_mode == "durable-ack":
            _interrupt_after_terminal_projection_ack(terminal_tx, monkeypatch)
        elif terminal_mode == "lost-ack":
            from tools import github_coordination_rollover_transaction as tx

            fault["kind"] = "projection_ack_loss"
            with pytest.raises(tx.RolloverReconciliationRequired):
                execute_cooperative_terminal_task(TOKEN, **args)
        elif terminal_mode in ("registry-only", "repair-lost-ack"):
            # The actual CAS takes effect, but the response is lost before
            # any projection intent can be recorded.
            _interrupt_before_terminal_projection(
                terminal_tx, monkeypatch, "REF-DISPATCH-INTENT"
            )
        else:
            result = execute_cooperative_terminal_task(TOKEN, **args)
        assert stats.not_modified == sum(not_modified.values())
    assert sum(charged.values()) < 4500
    assert all(
        not_modified[phase] > 0 for phase in ("terminal_prepare", "terminal_execute")
    )
    print(
        "TERMINAL_EPOCH3_CAPACITY",
        json.dumps(
            {
                "requests": total,
                "server_304": not_modified,
                "simulated_primary_rest_charges": charged,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    repair_lost_ack = terminal_mode == "repair-lost-ack"
    registry_only = terminal_mode in ("registry-only", "repair-lost-ack")
    assert sends == (["refs"] if registry_only else ["refs", "projection"])
    if terminal_mode != "normal":
        # Each resolution requires its own owner decision and conditional-read
        # session. Registry-only repair may send a first PATCH, never a CAS.
        original_terminal = journal.read_bytes()
        before_recovery = wire.git("for-each-ref")
        old_charged = sum(charged.values())
        wire.stage = "terminal_ack_readback"
        lost_ack = terminal_mode == "lost-ack"
        recovery_args, _ = _terminal_ack_readback_args(
            terminal_tx,
            monkeypatch,
            observed_outcome=lost_ack,
            repair_stage="REF-DISPATCH-INTENT" if registry_only else None,
        )
        recover = (
            execute_terminal_projection_repair
            if registry_only
            else record_observed_terminal_outcome
            if lost_ack
            else record_acknowledged_terminal_readback
        )
        with production_conditional_reads(TOKEN):
            if repair_lost_ack:
                from tools import github_coordination_rollover_transaction as tx

                fault["kind"] = "projection_ack_loss"
                with pytest.raises(tx.RolloverReconciliationRequired):
                    recover(TOKEN, **recovery_args)
                fault["kind"] = None
            else:
                result = recover(TOKEN, **recovery_args)
        if repair_lost_ack:
            repair = (
                journal.parent / f"terminal-readback-{args['plan'].before_oid}.jsonl"
            )
            repair_bytes = repair.read_bytes()
            repair_rows = [json.loads(line) for line in repair_bytes.splitlines()]
            assert repair_rows[-1]["stage"] == "REPAIR-DISPATCH-INTENT"
            assert sends == ["refs", "repair-projection"]
            assert sum(charged.values()) - old_charged < 4500
            old_charged = sum(charged.values())
            preserved = {p.name: p.read_bytes() for p in directory.iterdir()}
            readback_pins = {
                key: value
                for key, value in recovery_args.items()
                if key.startswith("expected_")
            } | {
                "expected_repair_sha256": hashlib.sha256(repair_bytes).hexdigest(),
                "expected_repair_stage": "REPAIR-DISPATCH-INTENT",
            }
            body = render_terminal_repair_readback_authorization(**readback_pins)
            wire.approvals = [*wire.approvals, deepcopy(wire.approval)]
            wire.parent_count += 1
            wire.approval_id += 1
            wire.approval = dict(wire.approval, id=wire.approval_id, body=body)
            wire.stage = "terminal_repair_readback"
            with production_conditional_reads(TOKEN):
                result = record_terminal_repair_readback(
                    TOKEN,
                    **readback_pins,
                    owner_comment_id=wire.approval_id,
                    source_repository=wire.root,
                    journal_directory=directory,
                    record=True,
                )
            assert result["terminal_repair_readback_verified"] is True
            assert result["projection_ack_observed"] is False
            assert result["registry_cas_dispatched"] is False
            assert result["write_attribution_verified"] is False
            assert not_modified["terminal_repair_readback"] > 0
            assert all(
                (directory / name).read_bytes() == raw
                for name, raw in preserved.items()
            )
            print(
                "TERMINAL_REPAIR_FINAL_READBACK_CAPACITY",
                json.dumps(
                    {
                        "requests": total["terminal_repair_readback"],
                        "server_304": not_modified["terminal_repair_readback"],
                        "simulated_primary_rest_charges": charged[
                            "terminal_repair_readback"
                        ],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        assert result["terminal_ack_readback_verified"] is (
            terminal_mode == "durable-ack"
        )
        if registry_only and not repair_lost_ack:
            assert result["terminal_projection_repair_verified"] is True
            assert result["registry_cas_dispatched"] is False
            assert result["original_ref_ack_observed"] is False
            assert result["projection_ack_observed"] is True
            assert result["write_attribution_verified"] is False
        if lost_ack:
            assert result["terminal_outcome_readback_verified"] is True
            assert (
                result["projection_ack_observed"]
                is result["write_attribution_verified"]
                is False
            )
        assert result["remote_writes"] is (registry_only and not repair_lost_ack)
        assert sum(charged.values()) - old_charged < 4500
        assert not_modified["terminal_ack_readback"] > 0
        print(
            "TERMINAL_ACK_READBACK_CAPACITY",
            json.dumps(
                {
                    "requests": total["terminal_ack_readback"],
                    "simulated_primary_rest_charges": charged["terminal_ack_readback"],
                    "server_304": not_modified["terminal_ack_readback"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        assert wire.git("for-each-ref") == before_recovery
        assert journal.read_bytes() == original_terminal
        assert sends == ["refs", "repair-projection" if registry_only else "projection"]
        assert (
            journal.parent / f"terminal-readback-{args['plan'].before_oid}.jsonl"
        ).is_file()
    else:
        assert result["registry_persisted"] is result["projection_published"] is True
    assert (
        result["parent_acceptance_established"]
        is result["worker_execution_authorized"]
        is False
    )
    assert wire.oid("rev-parse", REGISTRY_REF) == args["candidate_oid"]
    assert all(
        wire.oid("rev-parse", "refs/heads/" + name) == oid
        for name, oid in original_refs.items()
    )
    assert all(
        (directory / name).read_bytes() == raw for name, raw in original_files.items()
    )
    expected_stage = {
        "normal": "VERIFIED",
        "durable-ack": "PROJECTION-ACKNOWLEDGED",
        "lost-ack": "PROJECTION-DISPATCH-INTENT",
        "registry-only": "REF-DISPATCH-INTENT",
        "repair-lost-ack": "REF-DISPATCH-INTENT",
    }[terminal_mode]
    assert json.loads(journal.read_bytes().splitlines()[-1])["stage"] == expected_stage
    before = wire.git("for-each-ref")
    raw = journal.read_bytes()
    result = inspect_cooperative_terminal_task(
        TOKEN,
        expected_before_oid=args["plan"].before_oid,
        expected_candidate_oid=args["candidate_oid"],
        expected_evidence_sha256=args["expected_evidence_sha256"],
        expected_main_sha=pins["expected_main_sha"],
        source_repository=wire.root,
        journal_directory=directory,
    )
    assert (
        result["journal_stage"] == expected_stage
        and result["state"] == "AFTER_OBSERVED_UNATTRIBUTED"
    )
    assert result["terminal_ack_readback_recorded"] is (terminal_mode == "durable-ack")
    assert result["terminal_outcome_readback_recorded"] is (terminal_mode == "lost-ack")
    assert result["terminal_projection_repair_recorded"] is (
        registry_only and not repair_lost_ack
    )
    assert result["terminal_repair_readback_recorded"] is repair_lost_ack
    assert result["terminal_journal_resolution_pending"] is False
    assert result["retry_authorized"] is False
    assert wire.git("for-each-ref") == before and journal.read_bytes() == raw
    assert sends == ["refs", "repair-projection" if registry_only else "projection"]


def test_terminal_implementation_has_own_native_review_anchor(merged_task):
    from copy import deepcopy
    from pathlib import Path

    from tools.github_coordination_cooperative_bootstrap import OWNER_ID
    from tools.github_coordination_cooperative_rollover_http import _WriterApi
    from tools.github_coordination_terminal_history import (
        prepare_terminal_registry_candidate,
    )
    from tools.github_coordination_terminal_transaction import (
        _TERMINAL_ANCHOR_PATHS,
        _intent,
        _TerminalDispatchApi,
        render_terminal_owner_authorization,
    )
    from tools.independent_research_review import _render_receipt

    wire, _, pins, _ = merged_task
    # The historical Task merge is already complete. Introduce the terminal
    # writer at a different actual native Git anchor, without rewriting that
    # historical source or requiring a fresh worker lease.
    runtime = Path(__file__).resolve().parents[2]
    files = {
        p.relative_to(runtime).as_posix(): p.read_bytes()
        for p in (runtime / "tools").rglob("*.py")
    }
    files.update({"task.py": b"task change\n", "main.py": b"main change\n"})
    before_files = dict(files)
    for name in _TERMINAL_ANCHOR_PATHS:
        before_files[name] += b"\n# preceding fixture source\n"
    old_main = wire.main
    base = wire.commit(
        wire.recursive_tree(before_files), "pre-terminal implementation", old_main
    )
    tree = wire.recursive_tree(files)
    head = wire.commit(tree, "terminal implementation reviewed source", base)
    merge = wire.commit(tree, "terminal implementation normal merge", base, head)
    assert (
        set(wire.git("diff", "--name-only", base, merge).decode().splitlines())
        == _TERMINAL_ANCHOR_PATHS
    )
    wire.git("update-ref", "refs/heads/main", merge, old_main)
    wire.main = wire.refs["main"] = merge
    number = max([wire.impl_pr, *wire.successor_prs]) + 1
    branch = "fix/fixture-terminal-introduction"
    row = deepcopy(wire.pr)
    row.update(
        number=number,
        id=13000 + number,
        node_id="PR_terminal_introduction",
        merge_commit_sha=merge,
        head={"ref": branch, "sha": head, "repo": wire.repo},
        base={"ref": "main", "sha": base, "repo": wire.repo},
    )
    review = {
        "id": 19999,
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
                "report": "Synthetic separate terminal introduction review; no real review or production permission.",
            }
        ),
    }
    wire.successor_prs[number] = row, [review]
    full = {f"Lean Core tests ({i}/8)" for i in range(8)} | {
        "Lean Core",
        "PPO Runtime",
        "Market Store PostgreSQL",
    }
    for rid, oid, ref, event, names in (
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
            merge,
            "main",
            "push",
            full | {"Fast Push", "Main Integrated Software Verification"},
        ),
    ):
        wire.impl_runs[rid] = wire.ci_run(rid, oid, ref, event), sorted(names)
    implementation = dict(
        pr_number=number,
        pr_head_sha=head,
        merge_sha=merge,
        fast_run_id=700,
        full_run_id=701,
        review_run_id=702,
        integrated_run_id=703,
    )
    plan = prepare_terminal_registry_candidate(
        TOKEN, **(pins | {"expected_main_sha": merge})
    )
    candidate = wire.registry_commit(
        plan.after_registry, wire.candidate, message=plan.history_message
    )
    body, _ = render_terminal_owner_authorization(
        plan, candidate_oid=candidate, implementation=implementation
    )
    wire.approval_id += 1
    wire.approval = dict(wire.approval, id=wire.approval_id, body=body)
    intent = _intent(plan.history_message, candidate, implementation, wire.approval_id)
    api = _TerminalDispatchApi(TOKEN, intent=intent, source=wire.root)
    api.require_approval()
    api.require_terminal_implementation()
    assert api._implementation_observed
    for name in _TERMINAL_ANCHOR_PATHS:
        with pytest.raises(ValueError, match="did not cover the terminal writer"):
            api._require_anchor_coverage(set(_TERMINAL_ANCHOR_PATHS) - {name})
    rollover = _WriterApi(
        TOKEN,
        task_id=pins["task_id"],
        epoch=1,
        candidate_oid=wire.candidate,
        source_repository=wire.root,
        implementation=implementation,
    )
    with pytest.raises(ValueError, match="did not cover the production writer"):
        rollover.require_reviewed_implementation(merge, implementation)
    assert rollover._implementation_observed is False
    assert [x[0] for x in wire.writes] == ["refs", "projection"]
