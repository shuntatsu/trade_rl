"""Independent full epoch-3 transition after repairing expired epoch-2."""

from __future__ import annotations

import io
import json
import urllib.parse
from copy import deepcopy
from datetime import timedelta

import pytest

from tests.tools.test_github_coordination_partial_reconciliation import (
    ReconciliationWire,
    authorize,
    execute,
    inspect_repair,
    preview,
)
from tests.tools.test_github_coordination_production_rollover_preview import (
    BRANCH,
    NOW,
    TASK,
    TOKEN,
)
from tools import github_coordination_cooperative_rollover_http as http
from tools import github_coordination_rollover_transaction as tx
from tools.agent_repo.coordination.leases import lease_branch_name
from tools.github_coordination_cooperative_bootstrap import (
    OWNER_LOGIN,
    REGISTRY_REF,
    REPOSITORY,
    REPOSITORY_NODE_ID,
)


class TwoEpochWire(ReconciliationWire):
    second = False
    approvals = None

    def response(self, path, query):
        suffix = path.removeprefix(f"/repos/{REPOSITORY}").lstrip("/")
        if self.second and self.approvals is not None:
            if suffix == "issues/1057/comments":
                return (
                    [*self.approvals, self.approval]
                    if self.approval["id"] not in {p["id"] for p in self.approvals}
                    else self.approvals
                )
            if suffix.startswith("issues/comments/"):
                cid = int(suffix.rsplit("/", 1)[-1])
                for row in [*self.approvals, self.approval]:
                    if row["id"] == cid:
                        return row
        value = super().response(path, query)
        # Run timestamps are independent of later Issue PATCHes.
        if self.second and type(value) is dict:
            rows = value.get("workflow_runs", [value])
            for row in rows:
                if row.get("head_branch") in self.runs and "updated_at" in row:
                    row["updated_at"] = "2026-12-01T11:00:00Z"
        return value

    def open(self, request, timeout):
        if not self.second or request.get_method() != "POST":
            return super().open(request, timeout)
        body = json.loads(request.data)
        doc, variables = body["query"], body["variables"]
        if doc not in (http._READ_REFS, http._UPDATE_REF_MUTATION):
            return super().open(request, timeout)
        assert (
            timeout == 30 and request.get_header("Authorization") == "Bearer " + TOKEN
        )
        u = urllib.parse.urlsplit(request.full_url)
        assert (u.scheme, u.netloc, u.path, u.query, u.fragment) == (
            "https",
            "api.github.com",
            "/graphql",
            "",
            "",
        )
        if doc == http._READ_REFS:
            assert variables == {
                "owner": OWNER_LOGIN,
                "name": "trade_rl",
                "registry": REGISTRY_REF,
                "old": "refs/heads/" + self.branch,
                "new": "refs/heads/" + self.new_branch,
            }
            repo = dict(
                id=REPOSITORY_NODE_ID,
                nameWithOwner=REPOSITORY,
                isPrivate=False,
                registry=self.ref(REGISTRY_REF.removeprefix("refs/heads/")),
                main=self.ref("main"),
                old=self.ref(self.branch),
                new=self.ref(self.new_branch),
            )
            return io.BytesIO(
                json.dumps(
                    {
                        "data": {
                            "viewer": {
                                "login": OWNER_LOGIN,
                                "id": self.owner["node_id"],
                            },
                            "repository": repo,
                        }
                    }
                ).encode()
            )
        req = variables["input"]
        assert req["repositoryId"] == REPOSITORY_NODE_ID
        rows = req["refUpdates"]
        # Independently check and apply the native Git transaction.
        assert [(r["name"], r["beforeOid"], r["afterOid"]) for r in rows] == [
            ("refs/heads/main", self.main, self.main),
            ("refs/heads/" + self.branch, self.old, self.old),
            ("refs/heads/" + self.new_branch, "0" * 40, self.merge),
            (REGISTRY_REF, self.registry_oid, self.candidate),
        ]
        assert all(r["force"] is False for r in rows)
        commands = ["start"]
        for row in rows:
            ref, before, after = row["name"], row["beforeOid"], row["afterOid"]
            if before == after:
                commands.append(f"verify {ref} {before}")
            elif before == "0" * 40:
                commands.append(f"create {ref} {after}")
            else:
                commands.append(f"update {ref} {after} {before}")
        self.git(
            "update-ref",
            "--stdin",
            raw=("\n".join(commands + ["prepare", "commit", ""])).encode(),
        )
        self.refs[self.new_branch] = self.merge
        self.refs[REGISTRY_REF.removeprefix("refs/heads/")] = self.candidate
        self.writes.append(("refs", deepcopy(variables)))
        return io.BytesIO(
            json.dumps(
                {"data": {"updateRefs": {"clientMutationId": req["clientMutationId"]}}}
            ).encode()
        )

    def set_evidence(self, evidence):
        super().set_evidence(evidence)
        if self.second:
            self.parent_issue["comments"] = len(self.approvals) + 1


def test_repair_then_fresh_epoch_three_native_git(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "tools.github_coordination_production_rollover_preview._clock", lambda: NOW
    )
    monkeypatch.setattr(tx, "_clock", lambda: NOW)
    wire = TwoEpochWire(tmp_path, monkeypatch)
    wire.setup_authorization()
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
    receipt = execute(wire, directory, raw)
    assert receipt["original_rollover_resolved"] is True
    assert inspect_repair(wire, directory, raw)["original_rollover_resolved"] is True
    resolution = directory / f"rollover-resolution-{wire.registry_oid}.jsonl"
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
    result = wire.execute(directory)
    assert result["registry_persisted"] is result["projection_published"] is True
    assert result["worker_execution_authorized"] is False
    assert wire.oid("rev-parse", "refs/heads/" + BRANCH) == e1
    assert wire.oid("rev-parse", "refs/heads/" + wire.branch) == e2
    assert wire.oid("rev-parse", "refs/heads/" + wire.new_branch) == wire.merge
    assert wire.oid("rev-parse", REGISTRY_REF) == wire.candidate
    assert wire.comment["body"] == wire.plan.new_comment_body
    assert original.read_bytes() == original_bytes
    assert resolution.read_bytes() == resolution_bytes
    new_journal = directory / f"rollover-{registry2}.jsonl"
    assert json.loads(new_journal.read_bytes().splitlines()[-1])["stage"] == "VERIFIED"
    assert [x[0] for x in wire.writes] == ["refs", "projection", "refs", "projection"]
