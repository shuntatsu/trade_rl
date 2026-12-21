"""Offline capacity oracle using production-shaped simulated HTTP only."""

import hashlib
import json
import re
from collections import Counter
from copy import deepcopy
from datetime import timedelta

import pytest

from tests.tools.test_github_coordination_partial_reconciliation import (
    authorize,
    execute,
    inspect_repair,
    preview,
)
from tests.tools.test_github_coordination_production_rollover_preview import (
    BRANCH,
    ISSUE,
    NOW,
    TASK,
    TOKEN,
)
from tests.tools.test_next_epoch_independent import TwoEpochWire
from tools import github_coordination_cooperative_rollover as core
from tools import github_coordination_partial_reconciliation as repair
from tools import github_coordination_rollover_transaction as tx
from tools.agent_repo.coordination.leases import lease_branch_name
from tools.github_coordination_cooperative_bootstrap import (
    OWNER_ID,
    OWNER_LOGIN,
    REGISTRY_REF,
    REPOSITORY,
)
from tools.independent_research_review import _render_receipt

# Synthetic cardinalities: 145 Issues, 4374 comments, 175 comment pages,
# 1820 combined Issue/PR rows. No historical private content.
COUNTS = [141, 664, 151, 251, 251, 351, 351, 451, 851] + [7] * 96 + [6] * 40
assert len(COUNTS) == 145 and sum(COUNTS) == 4374


class ScaledWire(TwoEpochWire):
    scaled = False
    stage = "fixture"

    def __init__(self, *args, **kwargs):
        self.counts = Counter()
        super().__init__(*args, **kwargs)
        rows = {
            "issues": [
                {"number": n, "comments": c, "state": "open" if i < 3 else "closed"}
                for i, (n, c) in enumerate(
                    zip([1717, 1057] + list(range(10000, 10143)), COUNTS, strict=True)
                )
            ],
            "max_combined_number": 1820,
        }
        self.issue_counts = rows["issues"]
        self.target_count = next(
            x["comments"] for x in self.issue_counts if x["number"] == 1717
        )
        self.parent_count = next(
            x["comments"] for x in self.issue_counts if x["number"] == 1057
        )
        self.other_rows = []
        for idx, x in enumerate(
            y for y in self.issue_counts if y["number"] not in (1717, 1057)
        ):
            number = 10000 + idx
            self.other_rows.append(
                dict(
                    id=number,
                    number=number,
                    node_id=f"I_fixture_{number}",
                    state=x["state"],
                    comments=x["comments"],
                    updated_at="2026-12-01T11:00:00Z",
                    repository_url=self.issue["repository_url"],
                )
            )
        self.pr_rows = [
            {
                "pull_request": {},
                "repository_url": self.issue["repository_url"],
                "state": "closed",
                "number": 20000 + i,
                "comments": 1 + int(i < 716),
            }
            for i in range(rows["max_combined_number"] - len(self.issue_counts))
        ]
        self.issue["comments"] = self.target_count
        assert sum(r["comments"] for r in self.pr_rows) == 2391
        self.static_comments = [
            row
            for entry in self.other_rows + self.pr_rows
            for row in self.synthetic_comments(entry["number"], 0, entry["comments"])
        ]
        # Build a real 28-commit first-parent history before the initial
        # reviewed implementation anchor. No change to the runtime source.
        old_main = self.main
        candidate_tree = self.oid("rev-parse", self.merge + "^{tree}")
        runtime_tree = self.oid("rev-parse", old_main + "^{tree}")
        base = self.pr["base"]["sha"]
        tree = self.oid("rev-parse", base + "^{tree}")
        for i in range(25):
            base = self.commit(tree, f"synthetic history {i}", base)
        head = self.commit(runtime_tree, "reviewed implementation", base)
        merged = self.commit(runtime_tree, "normal implementation merge", base, head)
        self.git("update-ref", "refs/heads/main", merged, old_main)
        self.main = self.refs["main"] = merged
        self.impl_head = head
        self.impl_pins.update(pr_head_sha=head, merge_sha=merged)
        self.pr["head"]["sha"] = head
        self.pr["base"]["sha"] = base
        self.pr["merge_commit_sha"] = merged
        self.reviews[0]["commit_id"] = head
        self.reviews[0]["body"] = _render_receipt(
            {
                "schema": "software_source_review_v2",
                "head_sha": head,
                "publisher_user_id": OWNER_ID,
                "scope": "software-only",
                "disposition": "APPROVED",
                "reviewer_model_id": "fixture-reviewer",
                "review_result": "PASS",
                "blocking_findings": 0,
                "report": "Synthetic exact source review for isolated native Git capacity fixture only; no actual GitHub approval or production authority.",
            }
        )
        for rid in (200, 201, 202, 203):
            self.impl_runs[rid][0]["head_sha"] = merged if rid == 203 else head
        self.merge = self.commit(
            candidate_tree, "synthetic epoch2 candidate", self.old, merged
        )

    def open(self, request, timeout):
        self.counts[self.stage] += 1
        return super().open(request, timeout)

    def synthetic_comments(self, issue, offset, count):
        return [
            dict(
                id=10000000 + issue * 1000 + i,
                user={"id": OWNER_ID},
                issue_url=f"https://api.github.com/repos/{REPOSITORY}/issues/{issue}",
                body=f"Synthetic cardinality row {i}",
                updated_at="2026-12-01T11:00:00Z",
            )
            for i in range(offset, offset + count)
        ]

    def response(self, path, query):
        suffix = path.removeprefix(f"/repos/{REPOSITORY}").lstrip("/")
        page = int(query.get("page", "1"))
        if self.scaled:
            # Scale historical noise, retain all actual fixture approval rows.
            self.parent_issue["comments"] = self.parent_count + 2
        if self.scaled and suffix == "issues/comments":
            assert set(query) == {"sort", "direction", "per_page", "page"}
            assert query["sort"] == "created" and query["direction"] == "asc"
            active = super().response(f"/repos/{REPOSITORY}/issues/1057/comments", {})
            rows = (
                [self.comment]
                + self.synthetic_comments(ISSUE, 1, self.target_count - 1)
                + active
                + self.synthetic_comments(
                    1057, len(active), self.parent_issue["comments"] - len(active)
                )
                + self.static_comments
            )
            return rows[(page - 1) * 100 : page * 100]
        if suffix == "issues":
            rows = [self.issue, self.parent_issue]
            if self.scaled:
                rows += self.other_rows + self.pr_rows
            if query.get("state") == "open":
                rows = [r for r in rows if r["state"] == "open"]
            return rows[(page - 1) * 100 : page * 100]
        if suffix == f"issues/{ISSUE}/comments":
            rows = [self.comment] + self.synthetic_comments(
                ISSUE, 1, self.target_count - 1
            )
            return rows[(page - 1) * 100 : page * 100]
        if self.scaled and suffix == "issues/1057/comments":
            active = super().response(path, query)
            rows = active + self.synthetic_comments(
                1057, len(active), self.parent_issue["comments"] - len(active)
            )
            return rows[(page - 1) * 100 : page * 100]
        m = re.fullmatch(r"issues/(1[0-9]{4})/comments", suffix)
        if self.scaled and m:
            n = int(m.group(1))
            row = next(r for r in self.other_rows if r["number"] == n)
            return self.synthetic_comments(
                n,
                (page - 1) * 100,
                max(0, min(100, row["comments"] - (page - 1) * 100)),
            )
        return super().response(path, query)


@pytest.mark.parametrize("recover_ack", [False, True])
def test_epoch3_capacity_at_observed_roster(
    tmp_path, monkeypatch, recover_ack, *, archive_prepared=False
):
    monkeypatch.setattr(
        "tools.github_coordination_production_rollover_preview._clock", lambda: NOW
    )
    monkeypatch.setattr(tx, "_clock", lambda: NOW)
    wire = ScaledWire(tmp_path, monkeypatch)
    wire.setup_authorization()
    assert len(wire.plan.main_first_parent_chain) == 28
    directory = tmp_path / "journal"
    directory.mkdir(mode=0o700)
    wire.write_fault = "revoked-after-cas"
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    wire.write_fault = None
    wire.terminal_new_ci = True
    later = NOW + timedelta(hours=2)
    monkeypatch.setattr(tx, "_clock", lambda: later)
    monkeypatch.setattr(
        "tools.github_coordination_production_rollover_preview._clock", lambda: later
    )
    original = directory / f"rollover-{wire.registry_oid}.jsonl"
    original_bytes = original.read_bytes()
    old_main, current_main = wire.advance_reviewed_main()
    assert old_main != current_main
    raw = authorize(wire, preview(wire, directory, original))
    resolution = directory / f"rollover-resolution-{wire.registry_oid}.jsonl"
    readback = directory / f"projection-readback-rollover-{wire.registry_oid}.jsonl"
    if recover_ack:
        actual_observe = repair._observe_material

        def interrupted(*args, **kwargs):
            if kwargs["published"]:
                raise RuntimeError("synthetic final readback interruption")
            return actual_observe(*args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(repair, "_observe_material", interrupted)
            with pytest.raises(tx.RolloverReconciliationRequired):
                execute(wire, directory, raw)
        assert (
            json.loads(resolution.read_bytes().splitlines()[-1])["stage"]
            == "ACKNOWLEDGED"
        )
        receipt = repair.record_acknowledged_projection_readback(
            TOKEN,
            expected_before_oid=wire.registry_oid,
            expected_evidence_sha256=hashlib.sha256(raw).hexdigest(),
            expected_resolution_sha256=hashlib.sha256(
                resolution.read_bytes()
            ).hexdigest(),
            expected_current_main_sha=wire.main,
            source_repository=wire.root,
            implementation=wire.impl_pins,
            journal_directory=directory,
            record=True,
        )
        readback_bytes = readback.read_bytes()
    else:
        receipt = execute(wire, directory, raw)
        readback_bytes = None
    assert receipt["original_rollover_resolved"] is True
    assert inspect_repair(wire, directory, raw)["original_rollover_resolved"] is True
    resolution_bytes = resolution.read_bytes()
    e1 = wire.old
    e2 = wire.merge
    registry2 = wire.candidate
    prior_plan = wire.plan
    wire.approvals = [deepcopy(wire.old_approval), deepcopy(wire.approval)]
    wire.second = True
    wire.packet = prior_plan.new_packet
    wire.entry = prior_plan.after_projection
    wire.registry = prior_plan.after_registry
    wire.registry_oid = registry2
    wire.epoch = 2
    wire.branch = wire.new_branch
    wire.old = e2
    wire.new_branch = lease_branch_name(TASK, 3, OWNER_LOGIN)
    wire.runs[wire.branch] = (333, e2)
    wire.new_ci = False
    wire.terminal_new_ci = False
    tree = wire.oid("rev-parse", e2 + "^{tree}")
    wire.merge = wire.commit(tree, "fresh epoch 3 candidate", e2, current_main)
    # Reuse the genuine source-conserved plan generator, current reviewed CI,
    # owner evidence rendering and native Registry witness generator.
    wire.approval_id += 1
    wire.scaled = True
    wire.stage = "epoch3_prepare"
    wire.setup_authorization()
    assert wire.plan.before_projection == prior_plan.after_projection
    assert wire.plan.after_projection.status.lease_epoch == 3
    assert wire.plan.new_packet.task_revision == 3
    assert wire.plan.new_packet.base_sha == current_main
    before = wire.git("for-each-ref")
    current_comment = dict(wire.comment)
    # A VERIFIED repair record is not sufficient if the actual projection
    # is subsequently reverted to the first epoch.
    wire.comment["body"] = prior_plan.old_comment_body
    with pytest.raises(ValueError):
        wire.execute(directory)
    assert wire.git("for-each-ref") == before
    assert not (directory / f"rollover-{registry2}.jsonl").exists()
    wire.comment = current_comment
    if archive_prepared:
        # Match the real five-journal topology: one prospective epoch-3
        # PREPARED-only interruption, content-addressed archival, then a
        # distinct proposal and owner approval. Native Git and the existing
        # synthetic HTTPS wire only; no production journal is accessed.
        import os

        wire.stage = "epoch3_abandoned_prepare"
        attempted = directory / f"rollover-{registry2}.jsonl"
        abandoned_candidate = wire.candidate
        old_approval = deepcopy(wire.approval)
        prior_writes = deepcopy(wire.writes)
        original_record = tx._record

        def interrupted_after_prepared(stream, stage, **fields):
            original_record(stream, stage, **fields)
            if stage == "PREPARED":
                fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
                raise RuntimeError("fixture interruption after durable PREPARED")

        with monkeypatch.context() as m:
            m.setattr(tx, "_record", interrupted_after_prepared)
            with pytest.raises(
                RuntimeError, match="fixture interruption after durable PREPARED"
            ):
                wire.execute(directory)
        old_bytes = attempted.read_bytes()
        assert [json.loads(row)["stage"] for row in old_bytes.splitlines()] == [
            "PREPARED"
        ]
        assert wire.writes == prior_writes
        assert wire.git("for-each-ref") == before
        assert wire.comment == current_comment
        archived = core.archive_prepared_cooperative_rollover(
            TOKEN,
            task_id=TASK,
            epoch=wire.epoch,
            expected_before_oid=registry2,
            expected_candidate_oid=abandoned_candidate,
            expected_evidence_sha256=wire.evidence_digest,
            expected_journal_sha256=hashlib.sha256(old_bytes).hexdigest(),
            expected_current_main_sha=wire.main,
            source_repository=wire.root,
            implementation=wire.impl_pins,
            journal_directory=directory,
            record=True,
        )
        archive_path = directory / archived["archive_name"]
        assert archived["remote_writes"] is False
        assert archive_path.read_bytes() == old_bytes and not attempted.exists()
        with pytest.raises(ValueError, match="abandoned PREPARED proposal"):
            wire.execute(directory)
        assert wire.writes == prior_writes
        assert wire.git("for-each-ref") == before
        assert wire.comment == current_comment
        # Fresh lease timing creates a different immutable registry candidate.
        # Preserve all prior owner comments; do not replace an old approval.
        later += timedelta(seconds=1)
        monkeypatch.setattr(tx, "_clock", lambda: later)
        monkeypatch.setattr(
            "tools.github_coordination_production_rollover_preview._clock",
            lambda: later,
        )
        wire.approvals = [*wire.approvals, old_approval]
        wire.parent_count += 1
        wire.approval_id += 1
        wire.stage = "epoch3_prepare_after_archive"
        wire.setup_authorization()
        assert wire.candidate != abandoned_candidate
        assert wire.approval["id"] != old_approval["id"]
        assert wire.plan.after_projection.status.lease_epoch == 3
        assert wire.git("for-each-ref") == before
        assert archive_path.read_bytes() == old_bytes
    wire.stage = "epoch3_execute"
    try:
        result = wire.execute(directory)
    finally:
        print("REQUEST_COUNTS", json.dumps(dict(wire.counts), sort_keys=True))
        path = directory / f"rollover-{registry2}.jsonl"
        print(
            "NEW_JOURNAL_STAGES",
            [json.loads(line)["stage"] for line in path.read_bytes().splitlines()]
            if path.exists()
            else [],
        )
    assert wire.counts["epoch3_execute"] < 4500
    assert result["registry_persisted"] is result["projection_published"] is True
    assert result["worker_execution_authorized"] is False
    assert wire.oid("rev-parse", "refs/heads/" + BRANCH) == e1
    assert wire.oid("rev-parse", "refs/heads/" + wire.branch) == e2
    assert wire.oid("rev-parse", "refs/heads/" + wire.new_branch) == wire.merge
    assert wire.oid("rev-parse", REGISTRY_REF) == wire.candidate
    assert wire.comment["body"] == wire.plan.new_comment_body
    assert original.read_bytes() == original_bytes
    assert resolution.read_bytes() == resolution_bytes
    if readback_bytes is not None:
        assert readback.read_bytes() == readback_bytes
    new_journal = directory / f"rollover-{registry2}.jsonl"
    assert json.loads(new_journal.read_bytes().splitlines()[-1])["stage"] == "VERIFIED"
    if archive_prepared:
        assert archive_path.read_bytes() == old_bytes
        assert (
            json.loads(new_journal.read_bytes().splitlines()[0])["intent"][
                "candidate_oid"
            ]
            != abandoned_candidate
        )
    assert [x[0] for x in wire.writes] == ["refs", "projection", "refs", "projection"]
