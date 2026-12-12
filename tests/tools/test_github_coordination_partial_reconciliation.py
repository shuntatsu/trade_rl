"""Native Git + production-shaped HTTP tests; no real remote mutations."""

from __future__ import annotations

import hashlib
import os
from copy import deepcopy
from datetime import timedelta

import pytest

from tests.tools.test_github_coordination_cooperative_rollover import WriterWire
from tests.tools.test_github_coordination_production_rollover_preview import (
    BRANCH,
    NOW,
    TASK,
    TOKEN,
)
from tools import github_coordination_cooperative_rollover as core
from tools import github_coordination_rollover_transaction as tx
from tools.github_coordination_cooperative_bootstrap import (
    OWNER_ID,
    REGISTRY_REF,
    REPOSITORY,
)
from tools.github_coordination_cooperative_rollover_http import _WriterApi
from tools.independent_research_review import _render_receipt


class ReconciliationWire(WriterWire):
    old_approval = None
    terminal_new_ci = False

    def new_ci_row(self):
        row = super().new_ci_row()
        if row is not None and self.terminal_new_ci:
            row.update(status="completed", conclusion="success")
        return row

    def response(self, path, query):
        s = path.removeprefix(f"/repos/{REPOSITORY}").lstrip("/")
        if s == "issues/1057/comments" and self.old_approval is not None:
            return [self.old_approval, self.approval]
        row = self.new_ci_row()
        if row is not None and self.terminal_new_ci:
            if s == "actions/runs/333":
                return row
            for number in range(1, row["run_attempt"] + 1):
                if s == f"actions/runs/333/attempts/{number}":
                    return {**row, "run_attempt": number}
                if s == f"actions/runs/333/attempts/{number}/jobs":
                    job = {
                        "id": 333332 + number,
                        "run_id": 333,
                        "run_attempt": number,
                        "head_branch": self.new_branch,
                        "head_sha": self.merge,
                        "name": "Fast Push",
                        "status": "completed",
                        "conclusion": "success",
                    }
                    return {"total_count": 1, "jobs": [job]}
            if s == "actions/runs/333/artifacts":
                return {"total_count": 0, "artifacts": []}
        return super().response(path, query)

    def advance_reviewed_main(self):
        base = self.main
        tree = self.oid("rev-parse", base + "^{tree}")
        head = self.commit(tree, "reviewed repair source", base)
        merge = self.commit(tree, "normal repair merge", base, head)
        number = self.impl_pr + 1
        branch = "feat/fixture-repair-review"
        pr = deepcopy(self.pr)
        pr.update(
            number=number,
            id=self.pr["id"] + 1,
            node_id="PR_fixture_repair",
            merge_commit_sha=merge,
            head={"ref": branch, "sha": head, "repo": self.repo},
            base={"ref": "main", "sha": base, "repo": self.repo},
        )
        review = {
            "id": 9910,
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
                    "report": "Synthetic exact source review for isolated native Git repair fixture only; no actual remote approval or review is represented.",
                }
            ),
        }
        self.successor_prs[number] = (pr, [review])
        full = {f"Lean Core tests ({i}/8)" for i in range(8)} | {
            "Lean Core",
            "PPO Runtime",
            "Market Store PostgreSQL",
        }
        for rid, event, names in (
            (450, "push", {"Fast Push"}),
            (451, "pull_request", full | {"PR Software Verification"}),
            (452, "pull_request_review", {"Generic Independent Research Review"}),
        ):
            self.impl_runs[rid] = (self.ci_run(rid, head, branch, event), sorted(names))
        self.impl_runs[453] = (
            self.ci_run(453, merge, "main", "push"),
            sorted(full | {"Fast Push", "Main Integrated Software Verification"}),
        )
        self.impl_pins = {
            **self.impl_pins,
            "integrated_run_id": 453,
            "reviewed_successors": [
                {
                    "pr_number": number,
                    "pr_head_sha": head,
                    "merge_sha": merge,
                    "fast_run_id": 450,
                    "full_run_id": 451,
                    "review_run_id": 452,
                }
            ],
        }
        self.git("update-ref", "refs/heads/main", merge, base)
        self.main = self.refs["main"] = merge
        return base, merge


@pytest.fixture
def partial(tmp_path, monkeypatch):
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
    return wire, directory, original


def preview(wire, directory, original, **options):
    from tools import github_coordination_partial_reconciliation as repair

    return repair.observe_partial_reconciliation_binding(
        TOKEN,
        task_id=TASK,
        epoch=1,
        expected_before_oid=wire.registry_oid,
        expected_candidate_oid=wire.candidate,
        expected_evidence_sha256=wire.evidence_digest,
        expected_journal_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
        expected_current_main_sha=wire.main,
        source_repository=wire.root,
        implementation=wire.impl_pins,
        journal_directory=directory,
        **options,
    )


def authorize(wire, result):
    from tools import github_coordination_partial_reconciliation as repair

    raw = tx._canonical_record(result["manifest"])
    wire.old_approval = wire.approval.copy()
    wire.approval_id += 1
    wire.approval = dict(
        wire.old_approval,
        id=wire.approval_id,
        body=repair.render_reconciliation_authorization(raw),
    )
    wire.parent_issue["comments"] = 2
    return raw


def execute(wire, directory, raw, **overrides):
    from tools import github_coordination_partial_reconciliation as repair

    params = dict(
        source_repository=wire.root,
        evidence_bytes=raw,
        expected_evidence_sha256=hashlib.sha256(raw).hexdigest(),
        owner_comment_id=wire.approval_id,
        journal_directory=directory,
        apply=True,
    )
    params.update(overrides)
    return repair.execute_partial_projection_reconciliation(TOKEN, **params)


def test_expired_projection_repair_only_and_durable_receipt(partial):
    wire, directory, original = partial
    before = original.read_bytes()
    old_main, current_main = wire.advance_reviewed_main()
    assert old_main != current_main
    assert wire.plan.new_packet.base_sha == old_main
    refs = dict(wire.refs)
    result = preview(wire, directory, original)
    assert result["manifest"]["pins"]["main_sha"] == current_main
    assert result["decision"] == "HOLD"
    assert result["worker_execution_authorized"] is False
    assert result["manifest"]["binding"]["new_ci_run_count"] == 1
    assert [kind for kind, _ in wire.writes] == ["refs"]
    raw = authorize(wire, result)
    receipt = execute(wire, directory, raw)
    assert receipt["projection_published"] is True
    assert receipt["original_rollover_resolved"] is True
    assert receipt["worker_execution_authorized"] is False
    assert receipt["lease_reassignment_authorized"] is False
    assert receipt["retry_authorized"] is False
    assert receipt["cleanup_authorized"] is False
    assert wire.comment["body"] == wire.plan.new_comment_body
    assert [kind for kind, _ in wire.writes] == ["refs", "projection"]
    assert wire.refs == refs
    assert wire.oid("rev-parse", REGISTRY_REF) == wire.candidate
    assert wire.oid("rev-parse", "refs/heads/" + BRANCH) == wire.old
    assert original.read_bytes() == before
    resolution = directory / f"rollover-resolution-{wire.registry_oid}.jsonl"
    assert resolution.is_file()
    assert b'"stage":"VERIFIED"' in resolution.read_bytes()
    readback = inspect_repair(wire, directory, raw)
    assert readback["original_rollover_resolved"] is True
    assert readback["journal_stage"] == "VERIFIED"
    assert readback["state"] == "AFTER_OBSERVED_UNATTRIBUTED"
    assert readback["retry_authorized"] is False
    # The original ACK-only journal remains non-replayable. Only a separately
    # verified receipt on the actual retained Registry history discharges it.
    fd = tx._open_journal_directory(directory, exclusive=True)
    try:
        name = f"rollover-{wire.candidate}.jsonl"
        with pytest.raises(ValueError, match="unresolved earlier"):
            tx._require_no_prior_intent(fd, name, schema=core._SCHEMA)
        pins = tx._require_no_prior_intent(
            fd, name, schema=core._SCHEMA, verify_resolved_prior=prior_verifier(wire)
        )
        assert set(pins) == {original.name}
        tx._require_resolved_prior_unchanged(fd, pins, schema=core._SCHEMA)
        with pytest.raises(FileExistsError):
            tx._require_no_prior_intent(
                fd,
                original.name,
                schema=core._SCHEMA,
                verify_resolved_prior=prior_verifier(wire),
            )
        # A change after initial admission must stop before a new dispatch.
        saved = resolution.read_bytes()
        resolution.write_bytes(
            saved.replace(
                b'"projection_published":true', b'"projection_published":false'
            )
        )
        with pytest.raises(ValueError, match="changed"):
            tx._require_resolved_prior_unchanged(fd, pins, schema=core._SCHEMA)
        with pytest.raises(ValueError, match="receipt differs"):
            tx._require_no_prior_intent(
                fd,
                name,
                schema=core._SCHEMA,
                verify_resolved_prior=prior_verifier(wire),
            )
        resolution.write_bytes(saved)
    finally:
        os.close(fd)
    with pytest.raises(FileExistsError):
        execute(wire, directory, raw)
    assert [kind for kind, _ in wire.writes] == ["refs", "projection"]


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("foreign-approval", "owner acceptance"),
        ("wrong-digest", "evidence digest"),
        ("changed-approval", "owner acceptance"),
    ],
)
def test_repair_refuses_unapproved_mutation(partial, fault, reason):
    wire, directory, original = partial
    before = original.read_bytes()
    result = preview(wire, directory, original)
    raw = authorize(wire, result)
    overrides = {}
    if fault == "wrong-digest":
        overrides["expected_evidence_sha256"] = "1" * 64
    else:
        wire.write_fault = fault
    with pytest.raises(ValueError, match=reason):
        execute(wire, directory, raw, **overrides)
    assert original.read_bytes() == before
    assert [kind for kind, _ in wire.writes] == ["refs"]
    assert not list(directory.glob("rollover-resolution-*"))


def test_repair_ack_loss_never_resends(partial):
    wire, directory, original = partial
    before = original.read_bytes()
    result = preview(wire, directory, original)
    raw = authorize(wire, result)
    wire.write_fault = "projection-ack-loss"
    with pytest.raises(tx.RolloverReconciliationRequired):
        execute(wire, directory, raw)
    assert original.read_bytes() == before
    assert [kind for kind, _ in wire.writes] == ["refs", "projection"]
    resolution = directory / f"rollover-resolution-{wire.registry_oid}.jsonl"
    assert b'"stage":"DISPATCH-INTENT"' in resolution.read_bytes()
    assert b'"stage":"VERIFIED"' not in resolution.read_bytes()
    readback = inspect_repair(wire, directory, raw)
    assert readback["state"] == "AFTER_OBSERVED_UNATTRIBUTED"
    assert readback["journal_stage"] == "DISPATCH-INTENT"
    assert readback["original_rollover_resolved"] is False
    assert readback["retry_authorized"] is False
    fd = tx._open_journal_directory(directory, exclusive=True)
    try:
        with pytest.raises(ValueError, match="unresolved earlier"):
            tx._require_no_prior_intent(
                fd,
                f"rollover-{wire.candidate}.jsonl",
                schema=core._SCHEMA,
                verify_resolved_prior=prior_verifier(wire),
            )
    finally:
        os.close(fd)
    with pytest.raises(FileExistsError):
        execute(wire, directory, raw)
    assert [kind for kind, _ in wire.writes] == ["refs", "projection"]


def inspect_repair(wire, directory, raw):
    from tools import github_coordination_partial_reconciliation as repair

    return repair.inspect_partial_projection_reconciliation(
        TOKEN,
        expected_before_oid=wire.registry_oid,
        expected_evidence_sha256=hashlib.sha256(raw).hexdigest(),
        expected_current_main_sha=wire.main,
        journal_directory=directory,
    )


def prior_verifier(wire):
    from tools import github_coordination_partial_reconciliation as repair

    api = _WriterApi(TOKEN, task_id=TASK, epoch=1, candidate_oid=wire.candidate)
    return lambda fd, filename, first: repair._verify_prior_resolution(
        api,
        tx._snapshot(wire.plan, wire.candidate, after=True),
        wire.registry_root,
        wire.main,
        fd,
        filename,
        first,
    )


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("active-new-ci", "unfinished affected workflow"),
        ("new-ci-rerun", "new epoch CI was rerun"),
        ("prior-new-pr", "successor has unexpected PR history"),
        ("review-missing", "exact-head review is not approved"),
        ("unresolved-thread", "unresolved or incomplete review threads"),
    ],
)
def test_material_or_review_conflict_refuses_repair_preview(partial, fault, reason):
    wire, directory, original = partial
    saved = original.read_bytes()
    if fault == "active-new-ci":
        wire.terminal_new_ci = False
    else:
        wire.write_fault = fault
    with pytest.raises(ValueError, match=reason):
        preview(wire, directory, original)
    assert original.read_bytes() == saved
    assert not list(directory.glob("rollover-resolution-*"))
    assert [kind for kind, _ in wire.writes] == ["refs"]


def test_material_change_after_owner_approval_blocks_patch(partial):
    wire, directory, original = partial
    saved = original.read_bytes()
    result = preview(wire, directory, original)
    raw = authorize(wire, result)
    wire.new_ci = False
    with pytest.raises(ValueError, match="fresh material evidence differs"):
        execute(wire, directory, raw)
    assert original.read_bytes() == saved
    assert [kind for kind, _ in wire.writes] == ["refs"]
    assert not list(directory.glob("rollover-resolution-*"))


def test_orphan_resolution_does_not_allow_new_transaction(partial):
    wire, directory, original = partial
    orphan = directory / f"rollover-resolution-{'1' * 40}.jsonl"
    orphan.write_text("not an original receipt")
    fd = tx._open_journal_directory(directory, exclusive=True)
    try:
        with pytest.raises(ValueError):
            tx._require_no_prior_intent(
                fd,
                f"rollover-{wire.candidate}.jsonl",
                schema=core._SCHEMA,
                verify_resolved_prior=prior_verifier(wire),
            )
    finally:
        os.close(fd)
    assert [kind for kind, _ in wire.writes] == ["refs"]


def test_fresh_review_revocation_before_dispatch_blocks_patch(partial, monkeypatch):
    from tools import github_coordination_partial_reconciliation as repair

    wire, directory, original = partial
    saved = original.read_bytes()
    result = preview(wire, directory, original)
    raw = authorize(wire, result)
    original_observe = repair._observe_material
    reads = 0

    def revoked_after_observation(*args, **kwargs):
        nonlocal reads
        material = original_observe(*args, **kwargs)
        reads += 1
        if reads == 2:
            wire.block_review_pr = wire.impl_pr
        return material

    monkeypatch.setattr(repair, "_observe_material", revoked_after_observation)
    with pytest.raises(tx.RolloverReconciliationRequired) as caught:
        execute(wire, directory, raw)
    assert "exact-head review is not approved" in str(caught.value.__cause__)
    assert reads == 2
    assert original.read_bytes() == saved
    assert [kind for kind, _ in wire.writes] == ["refs"]
    resolution = directory / f"rollover-resolution-{wire.registry_oid}.jsonl"
    assert b'"stage":"PREPARED"' in resolution.read_bytes()
    assert b'"stage":"DISPATCH-INTENT"' not in resolution.read_bytes()
    assert inspect_repair(wire, directory, raw)["original_rollover_resolved"] is False
    with pytest.raises(FileExistsError):
        execute(wire, directory, raw)


def test_repair_transport_cannot_replay_ref_or_unarmed_patch(partial):
    from tools import github_coordination_partial_reconciliation as repair

    wire, directory, original = partial
    result = preview(wire, directory, original)
    manifest = result["manifest"]
    api = repair._ReconciliationApi(
        TOKEN, manifest["pins"], wire.root, manifest["implementation"]
    )
    with pytest.raises(ValueError, match="ref dispatch not enabled"):
        api.dispatch_refs(wire.plan, wire.candidate)
    with pytest.raises(ValueError, match="exact acknowledged ref transaction"):
        api.dispatch_projection(wire.plan)
    with pytest.raises(ValueError, match="HTTP scope differs"):
        api._exchange(
            "PATCH",
            f"{repair._REPO_URL}/issues/comments/{wire.plan.old_comment_id}",
            {"body": wire.plan.new_comment_body},
        )
    with pytest.raises(ValueError, match="not owner-authorized"):
        api.dispatch_reconciliation(wire.plan, lambda: None)
    assert [kind for kind, _ in wire.writes] == ["refs"]


def test_repair_requires_distinct_owner_comment_and_explicit_apply(partial):
    from tools import github_coordination_partial_reconciliation as repair

    wire, directory, original = partial
    before = original.read_bytes()
    result = preview(wire, directory, original)
    raw = tx._canonical_record(result["manifest"])
    # Replacing the historical authorization text cannot authorize a new repair.
    wire.approval["body"] = repair.render_reconciliation_authorization(raw)
    with pytest.raises(ValueError, match="explicit owner apply"):
        execute(wire, directory, raw, apply=False)
    with pytest.raises(ValueError, match="distinct fresh owner approval"):
        execute(wire, directory, raw)
    assert original.read_bytes() == before
    assert not list(directory.glob("rollover-resolution-*"))
    assert [kind for kind, _ in wire.writes] == ["refs"]


@pytest.fixture(params=["legacy", "policy"])
def policy_partial(request, tmp_path, monkeypatch):
    """Real journal stages in the native Git / synthetic HTTP fixture."""
    from tests.tools.test_github_coordination_cooperative_rollover import (
        _autonomous_evidence,
    )

    monkeypatch.setattr(
        "tools.github_coordination_production_rollover_preview._clock", lambda: NOW
    )
    monkeypatch.setattr(tx, "_clock", lambda: NOW)
    wire = ReconciliationWire(tmp_path, monkeypatch)
    wire.setup_authorization()
    directory = tmp_path / "journal"
    directory.mkdir(mode=0o700)
    if request.param == "legacy":
        wire.write_fault = "revoked-after-cas"
        with pytest.raises(tx.RolloverReconciliationRequired):
            wire.execute(directory)
        wire.write_fault = None
    else:
        _, pins = _autonomous_evidence(wire)
        wire.evidence_digest = pins["expected_evidence_sha256"]
        wire.approval = None
        wire.parent_issue["comments"] = 0
        record = tx._record

        def interrupt(stream, stage, **fields):
            record(stream, stage, **fields)
            if stage == "REF-ACKNOWLEDGED":
                raise RuntimeError("fixture interruption after CAS ACK")

        with monkeypatch.context() as patch:
            patch.setattr(tx, "_record", interrupt)
            with pytest.raises(tx.RolloverReconciliationRequired):
                wire.execute(directory, **pins)
    wire.terminal_new_ci = True
    monkeypatch.setattr(tx, "_clock", lambda: NOW + timedelta(hours=2))
    original = directory / f"rollover-{wire.registry_oid}.jsonl"
    return wire, directory, original


@pytest.mark.parametrize("interrupt", [False, True])
def test_autonomous_partial_reconciliation_and_readback(
    policy_partial, monkeypatch, interrupt
):
    import json

    from tests.tools.test_rollover_acknowledged_readback import finalize
    from tools import github_coordination_partial_reconciliation as repair

    wire, directory, original = policy_partial
    old = original.read_bytes()
    wire.advance_reviewed_main()
    refs = wire.git("for-each-ref")
    parent_comments = wire.parent_issue["comments"]
    approval = deepcopy(wire.approval)
    result = preview(wire, directory, original, autonomous=True)
    manifest = result["manifest"]
    assert (
        manifest["schema"] == "cooperative_partial_projection_reconciliation_policy_v2"
    )
    assert (
        manifest["execution_policy"]
        == "authenticated_owner_exact_partial_projection_only_v1"
    )
    assert "owner_statement" not in manifest
    assert result["decision"] == "HOLD"
    raw = tx._canonical_record(manifest)
    assert hashlib.sha256(raw).hexdigest() == result["manifest_sha256"]
    assert not list(directory.glob("rollover-resolution-*"))
    with pytest.raises(ValueError):
        execute(wire, directory, raw, owner_comment_id=wire.approval_id)
    with pytest.raises(ValueError):
        execute(wire, directory, raw, owner_comment_id=None, apply=False)
    with monkeypatch.context() as patch:
        patch.setitem(wire.repo["permissions"], "push", False)
        with pytest.raises(ValueError):
            execute(wire, directory, raw, owner_comment_id=None)
    assert not list(directory.glob("rollover-resolution-*"))
    assert [k for k, _ in wire.writes] == ["refs"]
    assert wire.git("for-each-ref") == refs

    params = dict(
        source_repository=wire.root,
        evidence_bytes=raw,
        expected_evidence_sha256=result["manifest_sha256"],
        journal_directory=directory,
        apply=True,
    )
    path = directory / f"rollover-resolution-{wire.registry_oid}.jsonl"
    if interrupt:
        observe = repair._observe_material

        def after_ack(*args, **kwargs):
            if kwargs["published"]:
                raise RuntimeError("fixture interruption after PATCH ACK")
            return observe(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(repair, "_observe_material", after_ack)
            with pytest.raises(tx.RolloverReconciliationRequired):
                repair.execute_partial_projection_reconciliation(TOKEN, **params)
        assert (
            inspect_repair(wire, directory, raw)["original_rollover_resolved"] is False
        )
        saved = path.read_bytes()
        assert json.loads(saved.splitlines()[-1])["stage"] == "ACKNOWLEDGED"
        recovered = finalize((wire, directory, original, path, raw))
        assert recovered["schema"] == "cooperative_acknowledged_projection_readback_v2"
        assert recovered["remote_writes"] is False
        assert path.read_bytes() == saved
    else:
        recovered = repair.execute_partial_projection_reconciliation(TOKEN, **params)
        assert recovered["schema"] == "cooperative_partial_projection_resolution_v2"
    assert recovered["owner_comment_id"] is None
    assert recovered["owner_authorization_observed"] is False
    assert recovered["execution_policy"] == manifest["execution_policy"]
    assert recovered["original_rollover_resolved"] is True
    assert (
        recovered["retry_authorized"]
        is recovered["worker_execution_authorized"]
        is False
    )
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert rows[0]["owner_comment_id"] is rows[0]["owner_body_sha256"] is None
    assert inspect_repair(wire, directory, raw)["original_rollover_resolved"] is True
    fd = tx._open_journal_directory(directory, exclusive=True)
    try:
        new_name = f"rollover-{wire.candidate}.jsonl"
        verified = tx._require_no_prior_intent(
            fd,
            new_name,
            schema=core._SCHEMA,
            verify_resolved_prior=prior_verifier(wire),
        )
        assert set(verified) == {original.name}
        tx._require_resolved_prior_unchanged(fd, verified, schema=core._SCHEMA)
    finally:
        os.close(fd)
    with pytest.raises(FileExistsError):
        repair.execute_partial_projection_reconciliation(TOKEN, **params)
    assert original.read_bytes() == old
    assert wire.git("for-each-ref") == refs
    assert wire.comment["body"] == wire.plan.new_comment_body
    assert wire.parent_issue["comments"] == parent_comments
    assert wire.approval == approval
    assert [kind for kind, _ in wire.writes] == ["refs", "projection"]


@pytest.mark.parametrize("fault", ["review", "closed-policy", "lost-ack"])
def test_autonomous_partial_reconciliation_stops_without_replay(
    partial, monkeypatch, fault
):
    import json

    from tests.tools.test_rollover_acknowledged_readback import finalize

    wire, directory, original = partial
    saved = original.read_bytes()
    raw = tx._canonical_record(
        preview(wire, directory, original, autonomous=True)["manifest"]
    )
    old = deepcopy(wire.comment)
    refs = wire.git("for-each-ref")
    record = tx._record

    def drift(stream, stage, **fields):
        record(stream, stage, **fields)
        if stage == "DISPATCH-INTENT":
            if fault == "review":
                wire.block_review_pr = wire.impl_pr
            elif fault == "closed-policy":
                wire.parent_issue["state"] = "closed"

    with monkeypatch.context() as patch:
        patch.setattr(tx, "_record", drift)
        if fault == "lost-ack":
            wire.write_fault = "projection-ack-loss"
        with pytest.raises(tx.RolloverReconciliationRequired):
            execute(wire, directory, raw, owner_comment_id=None)
    wire.write_fault = None
    wire.block_review_pr = None
    wire.parent_issue["state"] = "open"
    path = directory / f"rollover-resolution-{wire.registry_oid}.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert rows[-1]["stage"] == "DISPATCH-INTENT"
    assert [k for k, _ in wire.writes] == (
        ["refs", "projection"] if fault == "lost-ack" else ["refs"]
    )
    if fault == "lost-ack":
        assert wire.comment["body"] == wire.plan.new_comment_body
    else:
        assert wire.comment == old
    with pytest.raises(ValueError, match="exact acknowledged resolution digest"):
        finalize((wire, directory, original, path, raw))
    assert not list(directory.glob("projection-readback-rollover-*"))
    assert inspect_repair(wire, directory, raw)["original_rollover_resolved"] is False
    with pytest.raises(FileExistsError):
        execute(wire, directory, raw, owner_comment_id=None)
    assert original.read_bytes() == saved and wire.git("for-each-ref") == refs
