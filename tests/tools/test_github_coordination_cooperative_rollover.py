"""Production-shaped HTTP simulation with real local Git transactions.

No production credential, network or remote ref mutation occurs in these tests.
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.error
import urllib.parse
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

from tests.tools.test_github_coordination_production_rollover_preview import (
    BRANCH,
    ISSUE,
    NOW,
    TASK,
    TOKEN,
    Wire,
)
from tools import github_coordination_cooperative_rollover as core
from tools import github_coordination_cooperative_rollover_http as http
from tools import github_coordination_rollover_transaction as tx
from tools.agent_repo.coordination.leases import lease_branch_name
from tools.github_coordination_cooperative_bootstrap import (
    OWNER_ID,
    OWNER_LOGIN,
    REGISTRY_REF,
    REPOSITORY,
    REPOSITORY_NODE_ID,
)
from tools.github_coordination_lease_history import render_rollover_history_message
from tools.independent_research_review import _render_receipt


class WriterWire(Wire):
    def __init__(self, tmp_path, monkeypatch, *, new_ci=True, refresh_steps=0):
        super().__init__(tmp_path, monkeypatch)
        self.new_ci = new_ci
        self.new_ci_reads = 0
        self.write_fault = None
        self.approval = None
        self.writes = []
        self.new_branch = lease_branch_name(TASK, 2, OWNER_LOGIN)
        # Exact reviewed source is genuinely present in the fixture main tree.
        initial_main = self.main
        runtime = Path(__file__).resolve().parents[2]
        files = {
            p.relative_to(runtime).as_posix(): p.read_bytes()
            for p in (runtime / "tools").rglob("*.py")
        }
        files.update({"task.py": b"base\n", "main.py": b"main change\n"})
        anchor_files = dict(files)
        if refresh_steps:
            anchor_files["tools/ci_test_shard.py"] += (
                b"\n# prior reviewed fixture runtime\n"
            )
        tree = self.recursive_tree(anchor_files)
        self.impl_head = self.commit(tree, "implementation source", initial_main)
        self.main = self.commit(
            tree, "normal implementation merge", initial_main, self.impl_head
        )
        self.git("update-ref", "refs/heads/main", self.main, initial_main)
        self.refs["main"] = self.main
        files["task.py"] = b"task change\n"
        self.merge = self.commit(
            self.recursive_tree(files), "M1 candidate", self.old, self.main
        )
        self.impl_branch = "feat/fixture-writer"
        self.impl_pr = 2001
        self.impl_pins = dict(
            pr_number=self.impl_pr,
            pr_head_sha=self.impl_head,
            merge_sha=self.main,
            fast_run_id=200,
            full_run_id=201,
            review_run_id=202,
            integrated_run_id=203,
        )
        self.parent_issue = {
            "id": 105700,
            "number": 1057,
            "node_id": "I_owner_authority",
            "state": "open",
            "repository_url": f"https://api.github.com/repos/{REPOSITORY}",
            "updated_at": "2026-12-01T11:00:00Z",
            "comments": 0,
        }
        self.approval_id = 999
        self.repo["private"] = False
        self.pr = {
            "number": self.impl_pr,
            "id": 12345,
            "node_id": "PR_writer",
            "state": "closed",
            "merged": True,
            "draft": False,
            "merge_commit_sha": self.main,
            "user": {"id": OWNER_ID},
            "head": {"ref": self.impl_branch, "sha": self.impl_head, "repo": self.repo},
            "base": {"ref": "main", "sha": initial_main, "repo": self.repo},
        }
        self.reviews = [
            {
                "id": 9876,
                "user": {"id": OWNER_ID},
                "commit_id": self.impl_head,
                "state": "COMMENTED",
                "body": _render_receipt(
                    {
                        "schema": "software_source_review_v2",
                        "head_sha": self.impl_head,
                        "publisher_user_id": OWNER_ID,
                        "scope": "software-only",
                        "disposition": "APPROVED",
                        "reviewer_model_id": "fixture-reviewer",
                        "review_result": "PASS",
                        "blocking_findings": 0,
                        "report": "Synthetic exact source review receipt for isolated native Git transaction fixture only. "
                        "No actual production review or remote approval is represented.",
                    }
                ),
            }
        ]
        self.impl_runs = {}
        shards = {f"Lean Core tests ({i}/8)" for i in range(8)}
        full = shards | {"Lean Core", "PPO Runtime", "Market Store PostgreSQL"}
        for rid, head, branch, event, names in (
            (200, self.impl_head, self.impl_branch, "push", {"Fast Push"}),
            (
                201,
                self.impl_head,
                self.impl_branch,
                "pull_request",
                full | {"PR Software Verification"},
            ),
            (
                202,
                self.impl_head,
                self.impl_branch,
                "pull_request_review",
                {"Generic Independent Research Review"},
            ),
            (
                203,
                self.main,
                "main",
                "push",
                full | {"Fast Push", "Main Integrated Software Verification"},
            ),
        ):
            self.impl_runs[rid] = (self.ci_run(rid, head, branch, event), sorted(names))
        self.successor_prs = {}
        self.block_review_pr = None
        self.block_thread_pr = None
        self.fail_ci_run = None
        self.implementation_reads = []
        # Native Git main history, not a fabricated compare response. Each
        # successor is a new normally merged exact PR. The first changes a
        # Python helper relative to the anchor; later ones change a tools
        # non-Python leaf as well. The final runtime Python files are exact.
        successor_pins = []
        for i in range(refresh_steps):
            base = self.main
            number = self.impl_pr + i + 1
            branch = f"feat/fixture-reviewed-runtime-{i + 1}"
            files["task.py"] = b"base\n"
            files["tools/fixture-runtime-checkpoint.txt"] = f"step {i + 1}\n".encode()
            tree = self.recursive_tree(files)
            head = self.commit(tree, "reviewed successor source", base)
            merge = self.commit(tree, "normal successor merge", base, head)
            row = deepcopy(self.pr)
            row.update(
                number=number,
                id=self.pr["id"] + i + 1,
                node_id=f"PR_successor_{i + 1}",
                merge_commit_sha=merge,
                head={"ref": branch, "sha": head, "repo": self.repo},
                base={"ref": "main", "sha": base, "repo": self.repo},
            )
            reviews = [
                {
                    "id": 9900 + i,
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
                            "report": "Synthetic exact source review receipt for an isolated native Git successor transaction fixture only. No actual production review or remote approval is represented.",
                        }
                    ),
                }
            ]
            self.successor_prs[number] = (row, reviews)
            fast, full_id, review_id = (300 + i * 3 + j for j in range(3))
            for rid, event, names in (
                (fast, "push", {"Fast Push"}),
                (full_id, "pull_request", full | {"PR Software Verification"}),
                (
                    review_id,
                    "pull_request_review",
                    {"Generic Independent Research Review"},
                ),
            ):
                self.impl_runs[rid] = (
                    self.ci_run(rid, head, branch, event),
                    sorted(names),
                )
            successor_pins.append(
                dict(
                    pr_number=number,
                    pr_head_sha=head,
                    merge_sha=merge,
                    fast_run_id=fast,
                    full_run_id=full_id,
                    review_run_id=review_id,
                )
            )
            self.git("update-ref", "refs/heads/main", merge, base)
            self.main = self.refs["main"] = merge
        if successor_pins:
            self.impl_pins["reviewed_successors"] = successor_pins
            self.impl_runs[203] = (
                self.ci_run(203, self.main, "main", "push"),
                sorted(full | {"Fast Push", "Main Integrated Software Verification"}),
            )
            files["task.py"] = b"task change\n"
            self.merge = self.commit(
                self.recursive_tree(files),
                "M1 refreshed candidate",
                self.old,
                self.main,
            )

    def recursive_tree(self, files):
        root = {}
        for path, raw in files.items():
            node = root
            parts = path.split("/")
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = raw

        def make(node):
            rows = []
            for name, value in sorted(node.items()):
                if type(value) is dict:
                    rows.append(f"040000 tree {make(value)}\t{name}\n")
                else:
                    rows.append(
                        f"100644 blob {self.oid('hash-object', '-w', '--stdin', raw=value)}\t{name}\n"
                    )
            return self.oid("mktree", raw="".join(rows).encode())

        return make(root)

    def ci_run(self, rid, head, branch, event, status="completed"):
        return dict(
            id=rid,
            run_attempt=1,
            head_sha=head,
            head_branch=branch,
            event=event,
            status=status,
            conclusion="success" if status == "completed" else None,
            workflow_id=http._CI_ID,
            name="CI",
            path=http._CI_PATH,
            repository=self.repo,
            head_repository=self.repo,
            updated_at="2026-12-01T11:00:00Z",
        )

    def ref(self, name):
        if name not in self.refs:
            return None
        return {"target": {"__typename": "Commit", "oid": self.refs[name]}}

    def open(self, request, timeout):
        if request.get_method() == "GET":
            return super().open(request, timeout)
        assert (
            timeout == 30 and request.get_header("Authorization") == "Bearer " + TOKEN
        )
        u = urllib.parse.urlsplit(request.full_url)
        assert (u.scheme, u.netloc, u.fragment) == ("https", "api.github.com", "")
        body = json.loads(request.data)
        if request.get_method() == "POST":
            assert u.path == "/graphql"
            doc, variables = body["query"], body["variables"]
            if doc == http._READ_REFS:
                assert variables == {
                    "owner": OWNER_LOGIN,
                    "name": "trade_rl",
                    "registry": REGISTRY_REF,
                    "old": "refs/heads/" + BRANCH,
                    "new": "refs/heads/" + self.new_branch,
                }
                repo = dict(
                    id=REPOSITORY_NODE_ID,
                    nameWithOwner=REPOSITORY,
                    isPrivate=False,
                    registry=self.ref(REGISTRY_REF.removeprefix("refs/heads/")),
                    main=self.ref("main"),
                    old=self.ref(BRANCH),
                    new=self.ref(self.new_branch),
                )
                if self.write_fault == "graphql-stale":
                    repo["main"] = self.ref(BRANCH)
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
            if doc == http._READ_REVIEW_THREADS:
                number = variables["number"]
                assert variables == {"number": number}
                assert number == self.impl_pr or number in self.successor_prs
                self.implementation_reads.append(("threads", number))
                return io.BytesIO(
                    json.dumps(
                        {
                            "data": {
                                "repository": {
                                    "id": REPOSITORY_NODE_ID,
                                    "pullRequest": {
                                        "number": number,
                                        "reviewThreads": {
                                            "nodes": [
                                                {
                                                    "isResolved": self.write_fault
                                                    != "unresolved-thread"
                                                    and number != self.block_thread_pr
                                                }
                                            ],
                                            "pageInfo": {"hasNextPage": False},
                                        },
                                    },
                                }
                            }
                        }
                    ).encode()
                )
            assert doc == http._UPDATE_REF_MUTATION
            self.writes.append(("refs", deepcopy(variables)))
            req = variables["input"]
            assert req["repositoryId"] == REPOSITORY_NODE_ID
            rows = req["refUpdates"]
            assert [(r["name"], r["beforeOid"], r["afterOid"]) for r in rows] == [
                ("refs/heads/main", self.main, self.main),
                ("refs/heads/" + BRANCH, self.old, self.old),
                ("refs/heads/" + self.new_branch, "0" * 40, self.merge),
                (REGISTRY_REF, self.registry_oid, self.candidate),
            ]
            assert all(r["force"] is False for r in rows)
            if self.write_fault == "ref-reject":
                return io.BytesIO(b'{"errors":[{"message":"conflict"}]}')
            commands = ["start"]
            for r in rows:
                ref, before, after = r["name"], r["beforeOid"], r["afterOid"]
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
            if self.write_fault == "ref-ack-loss":
                raise urllib.error.URLError("synthetic response loss")
            return io.BytesIO(
                json.dumps(
                    {
                        "data": {
                            "updateRefs": {"clientMutationId": req["clientMutationId"]}
                        }
                    }
                ).encode()
            )
        assert request.get_method() == "PATCH"
        assert u.path == f"/repos/{REPOSITORY}/issues/comments/{self.comment['id']}"
        assert body == {"body": self.plan.new_comment_body}
        self.writes.append(("projection", deepcopy(body)))
        self.comment["body"] = body["body"]
        self.comment["updated_at"] = "2026-12-01T12:00:01Z"
        self.issue["updated_at"] = self.comment["updated_at"]
        if self.write_fault == "projection-ack-loss":
            raise urllib.error.URLError("synthetic response loss")
        result = dict(
            self.comment,
            issue_url=f"https://api.github.com/repos/{REPOSITORY}/issues/{ISSUE}",
        )
        return io.BytesIO(json.dumps(result).encode())

    def stable_workflow_response(self, path, query):
        # The inherited preview fixture uses the Issue timestamp for its
        # synthetic run timestamp. Real Issue PATCH does not modify workflow
        # updated_at. Keep those independent in this transaction fixture.
        result = super().response(path, query)
        rows = result.get("workflow_runs", [result]) if type(result) is dict else []
        for row in rows:
            if (
                type(row) is dict
                and row.get("head_branch") == BRANCH
                and "updated_at" in row
            ):
                row["updated_at"] = (
                    "2026-12-01T11:00:01Z"
                    if self.write_fault == "old-history-drift"
                    and self.new_branch in self.refs
                    else "2026-12-01T11:00:00Z"
                )
        return result

    def response(self, path, query):
        prefix = f"/repos/{REPOSITORY}"
        s = path.removeprefix(prefix).lstrip("/")
        if s == "issues":
            return [self.issue, self.parent_issue]
        if s == "issues/1057":
            return self.parent_issue
        if s == "issues/1057/comments":
            return [] if self.approval is None else [self.approval]
        if s == f"issues/comments/{self.approval_id}":
            result = deepcopy(self.approval)
            if self.write_fault == "foreign-approval":
                result["user"]["id"] += 1
            if self.write_fault == "changed-approval" or (
                self.write_fault == "revoked-after-cas" and self.new_branch in self.refs
            ):
                result["body"] += "changed"
            return result
        if (
            s == "pulls"
            and query.get("state") == "all"
            and self.write_fault == "prior-new-pr"
        ):
            if query.get("head") == f"{OWNER_LOGIN}:{self.new_branch}":
                row = deepcopy(self.pr)
                row["head"]["ref"] = self.new_branch
                row["head"]["sha"] = self.merge
                row["updated_at"] = "2026-12-01T12:00:00Z"
                row["closed_at"] = row["updated_at"]
                row["merged_at"] = None
                return [row]
        for number, (pr, reviews) in {
            self.impl_pr: (self.pr, self.reviews),
            **self.successor_prs,
        }.items():
            if s == f"pulls/{number}":
                self.implementation_reads.append(("pr", number))
                return pr
            if s == f"pulls/{number}/reviews":
                self.implementation_reads.append(("reviews", number))
                return (
                    []
                    if self.write_fault == "review-missing"
                    or number == self.block_review_pr
                    else reviews
                )
        if s.startswith("actions/runs/"):
            parts = s.split("/")
            rid = int(parts[2])
            if rid in self.impl_runs:
                run, names = self.impl_runs[rid]
                if len(parts) == 3:
                    if rid == self.fail_ci_run:
                        return dict(run, conclusion="failure")
                    return dict(
                        run,
                        **(
                            {"head_sha": self.old}
                            if self.write_fault == "wrong-ci-head"
                            else {}
                        ),
                    )
                assert parts[3:] == ["attempts", "1", "jobs"]
                rows = [
                    dict(
                        id=rid * 100 + i + 1,
                        run_id=rid,
                        run_attempt=1,
                        head_branch=run["head_branch"],
                        head_sha=run["head_sha"],
                        name=name,
                        status="completed",
                        conclusion="success",
                    )
                    for i, name in enumerate(names)
                ]
                if self.write_fault == "missing-ci-job":
                    rows = rows[:-1]
                return {
                    "total_count": len(rows),
                    "jobs": rows if query["page"] == "1" else [],
                }
        if s == "actions/runs":
            if query.get("branch") == self.new_branch:
                if self.new_branch in self.refs:
                    self.new_ci_reads += 1
                row = self.new_ci_row()
                rows = [] if row is None else [row]
                return {"total_count": len(rows), "workflow_runs": rows}
            result = self.stable_workflow_response(path, query)
            if self.new_branch in self.refs and "branch" not in query:
                row = self.new_ci_row()
                if row is not None and query.get("status") in (None, row["status"]):
                    result["workflow_runs"].append(row)
                    result["total_count"] += 1
            return result
        return self.stable_workflow_response(path, query)

    def new_ci_row(self):
        # Filtered and unfiltered listings report the same simulated run
        # identity and status, including injected changes between reads.
        if not (
            (self.new_branch in self.refs and self.new_ci)
            or self.write_fault == "prior-new-ci"
        ):
            return None
        if self.new_ci_reads > 2 and self.write_fault == "lost-new-ci":
            return None
        status = "in_progress"
        if self.write_fault == "new-ci-completion-mutates" or (
            self.write_fault == "new-ci-completes" and self.new_ci_reads >= 2
        ):
            status = "completed"
        row = self.ci_run(333, self.merge, self.new_branch, "push", status=status)
        if self.write_fault == "unexpected-new-ci":
            row["path"] = ".github/workflows/other.yml"
        if self.write_fault == "new-ci-rerun":
            row["run_attempt"] = 2
        if self.new_ci_reads > 2 and self.write_fault == "replacement-new-ci":
            row["id"] = 334
        if self.new_ci_reads > 2 and self.write_fault == "new-ci-completion-mutates":
            row["conclusion"] = "failure"
        return row

    def setup_authorization(self):
        self.plan = self.preview().preview
        self.candidate = self.registry_commit(
            self.plan.after_registry,
            self.registry_oid,
            message=render_rollover_history_message(self.plan),
        )
        binding = core.observe_cooperative_rollover_binding(
            TOKEN,
            self.plan,
            candidate_oid=self.candidate,
            source_repository=self.root,
            resolutions={},
        )
        assert (
            binding["decision"] == "HOLD"
            and binding["lease_reassignment_authorized"] is False
        )
        self.archive = {}
        records = []
        for scope in sorted(core._ARCHIVE_SCOPES):
            raw = ("synthetic independent historical source for " + scope).encode()
            digest = hashlib.sha256(raw).hexdigest()
            self.archive[digest] = raw
            records.append(
                dict(
                    scope=scope,
                    reference="fixture:" + scope,
                    sha256=digest,
                    resolution="fixture reconciled",
                )
            )
        review = b"synthetic fixture independent conflict review"
        review_digest = hashlib.sha256(review).hexdigest()
        self.archive[review_digest] = review
        self.evidence = {
            "schema": core._EVIDENCE_SCHEMA,
            "binding": binding["binding"],
            "archive": records,
            "conflict_review": dict(
                candidate_head_sha=self.merge,
                candidate_tree=self.oid("rev-parse", self.merge + "^{tree}"),
                reviewer="fixture-independent-reviewer",
                reference="fixture:conflict",
                sha256=review_digest,
                result="PASS",
                blocking_findings=0,
            ),
            "implementation": self.impl_pins,
            "unresolved": [],
            "owner_statement": core._OWNER_STATEMENT,
        }
        self.set_evidence(self.evidence)

    def set_evidence(self, evidence):
        self.raw_evidence = tx._canonical_record(evidence)
        self.evidence_digest = hashlib.sha256(self.raw_evidence).hexdigest()
        self.approval = dict(
            id=self.approval_id,
            user=self.owner,
            body=core.render_owner_rollover_authorization(
                self.plan, self.candidate, self.evidence_digest
            ),
            issue_url=f"https://api.github.com/repos/{REPOSITORY}/issues/1057",
            created_at="2026-12-01T12:00:00Z",
            updated_at="2026-12-01T12:00:00Z",
        )
        self.parent_issue["comments"] = 1

    def execute(self, directory, **overrides):
        params = dict(
            candidate_oid=self.candidate,
            source_repository=self.root,
            resolutions={},
            evidence_bytes=self.raw_evidence,
            evidence_files=self.archive,
            expected_evidence_sha256=self.evidence_digest,
            owner_comment_id=self.approval_id,
            journal_directory=directory,
            apply=True,
        )
        params.update(overrides)
        return core.execute_cooperative_rollover(TOKEN, self.plan, **params)

    def recover(self, directory):
        return core.recover_cooperative_rollover(
            TOKEN,
            task_id=TASK,
            epoch=1,
            expected_before_oid=self.registry_oid,
            expected_candidate_oid=self.candidate,
            expected_evidence_sha256=self.evidence_digest,
            journal_directory=directory,
        )


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "tools.github_coordination_production_rollover_preview._clock", lambda: NOW
    )
    monkeypatch.setattr(tx, "_clock", lambda: NOW)
    wire = WriterWire(tmp_path, monkeypatch)
    wire.setup_authorization()
    directory = tmp_path / "journal"
    directory.mkdir(mode=0o700)
    return wire, directory


def test_production_shaped_wire_native_transaction_and_recovery(env, monkeypatch):
    wire, directory = env
    result = wire.execute(directory)
    assert result["registry_persisted"] is result["projection_published"] is True
    assert result["owner_authorization_observed"] is True
    assert result["historical_roster_machine_verified"] is False
    assert result["worker_execution_authorized"] is False
    assert [x[0] for x in wire.writes] == ["refs", "projection"]
    assert wire.oid("rev-parse", "refs/heads/" + BRANCH) == wire.old
    assert wire.oid("rev-parse", "refs/heads/" + wire.new_branch) == wire.merge
    assert wire.oid("rev-parse", REGISTRY_REF) == wire.candidate
    assert wire.comment["body"] == wire.plan.new_comment_body
    original = (directory / f"rollover-{wire.registry_oid}.jsonl").read_bytes()
    monkeypatch.setattr(tx, "_clock", lambda: NOW + timedelta(hours=2))
    recovered = wire.recover(directory)
    assert (
        recovered["state"] == "AFTER_OBSERVED_UNATTRIBUTED"
        and recovered["journal_stage"] == "VERIFIED"
    )
    assert recovered["retry_authorized"] is False
    assert (directory / f"rollover-{wire.registry_oid}.jsonl").read_bytes() == original
    with pytest.raises(FileExistsError):
        wire.execute(directory)
    assert len(wire.writes) == 2


@pytest.mark.parametrize(
    "fault,stage,state,writes",
    [
        (
            "ref-reject",
            "REF-DISPATCH-INTENT",
            "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED",
            ["refs"],
        ),
        (
            "ref-ack-loss",
            "REF-DISPATCH-INTENT",
            "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD",
            ["refs"],
        ),
        (
            "projection-ack-loss",
            "PROJECTION-DISPATCH-INTENT",
            "AFTER_OBSERVED_UNATTRIBUTED",
            ["refs", "projection"],
        ),
        (
            "unexpected-new-ci",
            "REF-ACKNOWLEDGED",
            "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD",
            ["refs"],
        ),
        (
            "new-ci-rerun",
            "REF-ACKNOWLEDGED",
            "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD",
            ["refs"],
        ),
        (
            "old-history-drift",
            "REF-ACKNOWLEDGED",
            "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD",
            ["refs"],
        ),
    ],
)
def test_uncertain_or_unexpected_remote_result_stops(env, fault, stage, state, writes):
    wire, directory = env
    wire.write_fault = fault
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    recovered = wire.recover(directory)
    assert recovered["journal_stage"] == stage and recovered["state"] == state
    assert recovered["retry_authorized"] is False
    assert [x[0] for x in wire.writes] == writes
    with pytest.raises(FileExistsError):
        wire.execute(directory)
    assert [x[0] for x in wire.writes] == writes


@pytest.mark.parametrize(
    "fault",
    [
        "foreign-approval",
        "changed-approval",
        "review-missing",
        "unresolved-thread",
        "wrong-ci-head",
        "missing-ci-job",
        "graphql-stale",
        "prior-new-ci",
        "prior-new-pr",
    ],
)
def test_bad_owner_review_ci_or_ref_prevents_any_mutation(env, fault):
    wire, directory = env
    wire.write_fault = fault
    with pytest.raises(ValueError):
        wire.execute(directory)
    assert wire.writes == [] and not list(directory.iterdir())
    assert wire.oid("rev-parse", REGISTRY_REF) == wire.registry_oid


@pytest.mark.parametrize(
    "problem",
    [
        "unresolved",
        "archive-missing",
        "wrong-archive-bytes",
        "wrong-binding",
        "wrong-review-head",
        "wrong-review-tree",
        "apply-off",
    ],
)
def test_missing_or_stale_owner_evidence_is_not_a_grant(env, problem):
    wire, directory = env
    evidence = deepcopy(wire.evidence)
    kwargs = {}
    if problem == "unresolved":
        evidence["unresolved"] = ["missing run"]
    elif problem == "archive-missing":
        kwargs["evidence_files"] = {}
    elif problem == "wrong-archive-bytes":
        files = dict(wire.archive)
        files[next(iter(files))] = b"tampered"
        kwargs["evidence_files"] = files
    elif problem == "wrong-binding":
        evidence["binding"]["workflow_history_sha256"] = "9" * 64
    elif problem == "wrong-review-head":
        evidence["conflict_review"]["candidate_head_sha"] = "9" * 40
    elif problem == "wrong-review-tree":
        evidence["conflict_review"]["candidate_tree"] = "9" * 40
    else:
        kwargs["apply"] = False
    wire.set_evidence(evidence)
    with pytest.raises(ValueError):
        wire.execute(directory, **kwargs)
    assert wire.writes == [] and not list(directory.iterdir())


def test_transport_low_level_mutations_require_exact_armed_intent(env):
    wire, _ = env
    api = http._WriterApi(TOKEN, task_id=TASK, epoch=1, candidate_oid=wire.candidate)
    with pytest.raises(ValueError):
        api._exchange(
            "POST",
            f"{http._API}/graphql",
            {"query": http._UPDATE_REF_MUTATION, "variables": {}},
        )
    with pytest.raises(ValueError):
        api._exchange(
            "PATCH", f"{http._REPO_URL}/issues/comments/101", {"body": "foreign"}
        )
    with pytest.raises(ValueError):
        api._request_json("PATCH", "issues/comments/101")
    assert not wire.writes


def test_recovery_rejects_evidence_tamper_even_with_consistent_journal_rows(env):
    wire, directory = env
    wire.write_fault = "ref-reject"
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    path = directory / f"rollover-{wire.registry_oid}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["intent"]["owner_authorization"]["evidence_manifest"]["archive"][0][
            "resolution"
        ] += " altered"
    path.write_bytes(b"".join(tx._canonical_record(row) + b"\n" for row in rows))
    with pytest.raises(ValueError, match="evidence manifest"):
        wire.recover(directory)
    assert [x[0] for x in wire.writes] == ["refs"]


def test_runtime_dependency_source_drift_is_refused(env, tmp_path):
    wire, _ = env
    runtime = tmp_path / "runtime-copy"
    import shutil

    shutil.copytree(Path(__file__).resolve().parents[2] / "tools", runtime / "tools")
    http._require_runtime_sources(wire.root, wire.main, runtime)
    target = runtime / "tools" / "github_coordination_ref_cas.py"
    target.write_bytes(target.read_bytes() + b"\n# drift")
    with pytest.raises(ValueError, match="executed rollover source differs"):
        http._require_runtime_sources(wire.root, wire.main, runtime)


@pytest.mark.parametrize("fault", ["lost-new-ci", "replacement-new-ci"])
def test_new_ci_identity_cannot_disappear_or_change_between_stages(env, fault):
    wire, directory = env
    wire.write_fault = fault
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    # Both faults arise after the initial post-CAS check, but before PATCH.
    assert [x[0] for x in wire.writes] == ["refs"]
    result = wire.recover(directory)
    assert result["journal_stage"] == "PROJECTION-DISPATCH-INTENT"
    assert result["state"] == "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
    assert result["retry_authorized"] is False


def test_production_rollover_without_new_ci_is_not_a_missing_run_error(env):
    wire, directory = env
    wire.new_ci = False
    result = wire.execute(directory)
    assert result["registry_persisted"] is result["projection_published"] is True
    assert result["worker_execution_authorized"] is False
    assert [x[0] for x in wire.writes] == ["refs", "projection"]
    assert wire.recover(directory)["journal_stage"] == "VERIFIED"


def test_production_recovery_classifies_conflicting_refs_without_mutation(env):
    wire, directory = env
    wire.write_fault = "ref-ack-loss"
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    wire.git("update-ref", "refs/heads/" + wire.new_branch, wire.old, wire.merge)
    wire.refs[wire.new_branch] = wire.old
    path = directory / f"rollover-{wire.registry_oid}.jsonl"
    original = path.read_bytes()
    result = wire.recover(directory)
    assert result["state"] == "CONFLICTING_REFS_HOLD"
    assert result["observed_new_branch_oid"] == wire.old
    assert result["journal_stage"] == "REF-DISPATCH-INTENT"
    assert result["retry_authorized"] is False
    assert path.read_bytes() == original
    assert wire.comment["body"] == wire.plan.old_comment_body
    assert [x[0] for x in wire.writes] == ["refs"]


def test_owner_revocation_after_cas_blocks_projection(env):
    wire, directory = env
    wire.write_fault = "revoked-after-cas"
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    result = wire.recover(directory)
    assert result["state"] == "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
    assert result["journal_stage"] == "REF-ACKNOWLEDGED"
    assert wire.comment["body"] == wire.plan.old_comment_body
    assert result["retry_authorized"] is False
    assert [x[0] for x in wire.writes] == ["refs"]


def test_expired_prospective_lease_refuses_execution_and_binding(env, monkeypatch):
    wire, directory = env
    timing = wire.plan.after_projection.lease_timing
    expired = tx._EPOCH + timedelta(microseconds=timing.expires_us)
    monkeypatch.setattr(tx, "_clock", lambda: expired)
    with pytest.raises(ValueError, match="expired"):
        wire.execute(directory)
    assert not list(directory.iterdir())
    assert wire.oid("rev-parse", REGISTRY_REF) == wire.registry_oid
    # The immutable observation timestamp reproduces the plan, but cannot
    # justify a new authorization binding after its prospective lease expires.
    with pytest.raises(ValueError, match="expired"):
        core.observe_cooperative_rollover_binding(
            TOKEN,
            wire.plan,
            candidate_oid=wire.candidate,
            source_repository=wire.root,
            resolutions={},
        )
    assert wire.writes == []


def test_prospective_lease_expires_after_refs_before_projection(env, monkeypatch):
    wire, directory = env
    timing = wire.plan.after_projection.lease_timing
    expired = tx._EPOCH + timedelta(microseconds=timing.expires_us)
    monkeypatch.setattr(tx, "_clock", lambda: expired if wire.writes else NOW)
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    result = wire.recover(directory)
    assert result["state"] == "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
    assert result["journal_stage"] == "REF-DISPATCH-INTENT"
    assert result["retry_authorized"] is False
    assert wire.comment["body"] == wire.plan.old_comment_body
    assert [x[0] for x in wire.writes] == ["refs"]


@pytest.mark.parametrize("index", [0, 1, 5])
def test_non_native_issue_identity_rejected_before_binding_and_approval(env, index):
    wire, directory = env
    identity = list(wire.plan.issue_identity)
    identity[index] = float(identity[index])
    changed = replace(wire.plan, issue_identity=tuple(identity))
    assert changed == wire.plan
    with pytest.raises(ValueError, match="native"):
        core.observe_cooperative_rollover_binding(
            TOKEN,
            changed,
            candidate_oid=wire.candidate,
            source_repository=wire.root,
            resolutions={},
        )
    with pytest.raises(ValueError, match="native"):
        core.render_owner_rollover_authorization(
            changed, wire.candidate, wire.evidence_digest
        )
    wire.plan = changed
    with pytest.raises(ValueError, match="native"):
        wire.execute(directory)
    assert not wire.writes and not list(directory.iterdir())


def test_float_issue_identity_cannot_dispatch_even_if_synthetic_approval_matches(env):
    wire, directory = env
    changed = replace(
        wire.plan,
        issue_identity=(
            float(wire.plan.issue_identity[0]),
            *wire.plan.issue_identity[1:],
        ),
    )
    assert changed == wire.plan
    # Deliberately build the malformed matching approval without using the
    # rejecting public binding/approval helpers. The public executor itself
    # must refuse this independently of those earlier checks.
    old_intent = tx._transaction_intent(wire.plan, wire.candidate, schema=core._SCHEMA)
    old_digest = core._digest(old_intent)
    old_evidence_digest = wire.evidence_digest
    old_intent["issue_identity"][0] = float(old_intent["issue_identity"][0])
    new_digest = core._digest(old_intent)
    evidence = deepcopy(wire.evidence)
    evidence["binding"]["intent_sha256"] = new_digest
    wire.raw_evidence = tx._canonical_record(evidence)
    wire.evidence_digest = hashlib.sha256(wire.raw_evidence).hexdigest()
    wire.approval["body"] = (
        wire.approval["body"]
        .replace(old_digest, new_digest)
        .replace(old_evidence_digest, wire.evidence_digest)
    )
    wire.plan = changed
    with pytest.raises(ValueError, match="native"):
        wire.execute(directory)
    assert not wire.writes
    assert not list(directory.iterdir())


@pytest.mark.parametrize("dispatch", ["dispatch_refs", "dispatch_projection"])
def test_clock_regression_between_journal_and_transport_prevents_dispatch(
    env, monkeypatch, dispatch
):
    wire, directory = env
    current = NOW + timedelta(seconds=30)
    monkeypatch.setattr(tx, "_clock", lambda: current)
    original = getattr(http._WriterApi, dispatch)

    def regressing_call(self, *args, **kwargs):
        nonlocal current
        if dispatch == "dispatch_projection":
            # A later high-water mark has already been observed by the journal
            # after the ref CAS; a value above heartbeat can still be regressed.
            current = NOW + timedelta(seconds=40)
        else:
            current = NOW + timedelta(seconds=10)
        return original(self, *args, **kwargs)

    if dispatch == "dispatch_projection":
        original_refs = http._WriterApi.dispatch_refs

        def advance_after_refs(self, *args, **kwargs):
            nonlocal current
            result = original_refs(self, *args, **kwargs)
            current = NOW + timedelta(seconds=60)
            return result

        monkeypatch.setattr(http._WriterApi, "dispatch_refs", advance_after_refs)
    monkeypatch.setattr(http._WriterApi, dispatch, regressing_call)
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    expected = [] if dispatch == "dispatch_refs" else ["refs"]
    assert [x[0] for x in wire.writes] == expected
    result = wire.recover(directory)
    assert result["journal_stage"] == (
        "REF-DISPATCH-INTENT"
        if dispatch == "dispatch_refs"
        else "PROJECTION-DISPATCH-INTENT"
    )
    assert result["retry_authorized"] is False
    assert wire.comment["body"] == wire.plan.old_comment_body


def test_recovery_rejects_type_alias_in_redundant_implementation_pins(env):
    wire, directory = env
    wire.write_fault = "ref-reject"
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    path = directory / f"rollover-{wire.registry_oid}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        pin = row["intent"]["owner_authorization"]["implementation"]
        pin["pr_number"] = float(pin["pr_number"])
    path.write_bytes(b"".join(tx._canonical_record(row) + b"\n" for row in rows))
    with pytest.raises(ValueError, match="evidence manifest"):
        wire.recover(directory)
    assert [x[0] for x in wire.writes] == ["refs"]


def test_recovery_acknowledged_refs_reverted_to_before_is_conflict(env):
    wire, directory = env
    wire.write_fault = "revoked-after-cas"
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    # Simulate an independent external writer in the isolated repository.
    wire.git("update-ref", REGISTRY_REF, wire.registry_oid, wire.candidate)
    wire.git("update-ref", "-d", "refs/heads/" + wire.new_branch, wire.merge)
    wire.refs[REGISTRY_REF.removeprefix("refs/heads/")] = wire.registry_oid
    del wire.refs[wire.new_branch]
    path = directory / f"rollover-{wire.registry_oid}.jsonl"
    original = path.read_bytes()
    result = wire.recover(directory)
    assert result["journal_stage"] == "REF-ACKNOWLEDGED"
    assert result["state"] == "CONFLICTING_REFS_HOLD"
    assert result["retry_authorized"] is False
    assert path.read_bytes() == original
    assert [x[0] for x in wire.writes] == ["refs"]


def test_later_runtime_change_requires_new_reviewed_source_pin(env):
    wire, _ = env
    runtime = Path(__file__).resolve().parents[2]
    http._require_reviewed_runtime_sources(wire.root, wire.main, wire.main, runtime)
    files = {
        p.relative_to(runtime).as_posix(): p.read_bytes()
        for p in (runtime / "tools").rglob("*.py")
    }
    files.update({"task.py": b"base\n", "main.py": b"main change\n"})
    files["tools/github_work_inventory.py"] += b"\n# later helper change\n"
    later = wire.commit(wire.recursive_tree(files), "later helper change", wire.main)
    with pytest.raises(ValueError, match="exact reviewed merge"):
        http._require_reviewed_runtime_sources(wire.root, later, wire.main, runtime)


def test_new_ci_may_complete_normally_between_observations(env):
    wire, directory = env
    wire.write_fault = "new-ci-completes"
    result = wire.execute(directory)
    assert result["projection_published"] is True
    assert [x[0] for x in wire.writes] == ["refs", "projection"]
    assert wire.recover(directory)["journal_stage"] == "VERIFIED"


def test_observed_completed_ci_cannot_change_conclusion(env):
    wire, directory = env
    wire.write_fault = "new-ci-completion-mutates"
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    assert [x[0] for x in wire.writes] == ["refs"]
    result = wire.recover(directory)
    assert result["state"] == "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
    assert result["journal_stage"] == "PROJECTION-DISPATCH-INTENT"
    assert result["retry_authorized"] is False


@pytest.fixture
def refreshed_env(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "tools.github_coordination_production_rollover_preview._clock", lambda: NOW
    )
    monkeypatch.setattr(tx, "_clock", lambda: NOW)
    wire = WriterWire(tmp_path, monkeypatch, refresh_steps=2)
    wire.setup_authorization()
    directory = tmp_path / "journal"
    directory.mkdir(mode=0o700)
    return wire, directory


def test_reviewed_runtime_chain_executes_only_with_all_exact_successors(refreshed_env):
    wire, directory = refreshed_env
    result = wire.execute(directory)
    assert result["registry_persisted"] is result["projection_published"] is True
    assert result["worker_execution_authorized"] is False
    assert [x[0] for x in wire.writes] == ["refs", "projection"]
    for number in (wire.impl_pr, *wire.successor_prs):
        for kind in ("pr", "reviews", "threads"):
            assert (kind, number) in wire.implementation_reads
    rows = [
        json.loads(line)
        for line in (directory / f"rollover-{wire.registry_oid}.jsonl")
        .read_bytes()
        .splitlines()
    ]
    assert rows[-1]["stage"] == "VERIFIED"
    assert rows[0]["intent"]["owner_authorization"]["implementation"] == wire.impl_pins
    assert wire.recover(directory)["retry_authorized"] is False


@pytest.mark.parametrize(
    "fault,match",
    [
        ("omit-middle", "not contiguous"),
        ("omit-final", "does not end at main"),
        ("reverse", "does not end at main"),
        ("foreign-merge", "does not end at main"),
        ("wrong-middle-merge", "PR exact normal merge differs"),
        ("missing-review", "exact-head review is not approved"),
        ("unresolved-thread", "unresolved or incomplete review threads"),
        ("failed-ci", "exact CI is not successful"),
        ("stale-integrated-ci", "CI source or workflow identity differs"),
        ("duplicate-run", "CI identities must be distinct"),
        ("non-native-id", "positive native integer"),
        ("empty-chain", "successor roster differs"),
        ("extra-field", "checkpoint fields differ"),
        ("overbound", "successor roster differs"),
        ("legacy-only", "runtime tools or CI differ from the exact reviewed merge"),
        ("unrelated-anchor", "review did not cover the production writer"),
    ],
)
def test_reviewed_runtime_chain_refuses_invalid_or_incomplete_evidence(
    refreshed_env, fault, match
):
    wire, directory = refreshed_env
    evidence = deepcopy(wire.evidence)
    impl = evidence["implementation"]
    steps = impl["reviewed_successors"]
    if fault == "omit-middle":
        del steps[0]
    elif fault == "omit-final":
        steps.pop()
    elif fault == "reverse":
        steps.reverse()
    elif fault == "foreign-merge":
        steps[-1]["merge_sha"] = wire.old
    elif fault == "wrong-middle-merge":
        steps[0]["merge_sha"] = wire.old
    elif fault == "missing-review":
        wire.block_review_pr = steps[0]["pr_number"]
    elif fault == "unresolved-thread":
        wire.block_thread_pr = steps[-1]["pr_number"]
    elif fault == "failed-ci":
        wire.fail_ci_run = steps[-1]["full_run_id"]
    elif fault == "stale-integrated-ci":
        wire.impl_runs[impl["integrated_run_id"]][0]["head_sha"] = impl["merge_sha"]
    elif fault == "duplicate-run":
        steps[-1]["fast_run_id"] = impl["fast_run_id"]
    elif fault == "non-native-id":
        steps[0]["pr_number"] = float(steps[0]["pr_number"])
    elif fault == "empty-chain":
        steps.clear()
    elif fault == "extra-field":
        steps[0]["unreviewed"] = True
    elif fault == "legacy-only":
        del impl["reviewed_successors"]
    elif fault == "unrelated-anchor":
        evidence["implementation"] = {
            **steps[-1],
            "integrated_run_id": impl["integrated_run_id"],
        }
    else:
        assert fault == "overbound"
        steps.extend(deepcopy(steps[0]) for _ in range(8))
    # Synthetic authorization for the altered exact manifest, not a real
    # owner approval. Failure must occur even when its digest matches.
    wire.set_evidence(evidence)
    with pytest.raises(ValueError, match=match):
        wire.execute(directory)
    assert wire.writes == []
    assert not list(directory.iterdir())
    assert wire.oid("rev-parse", REGISTRY_REF) == wire.registry_oid


def test_reviewed_successor_head_must_contain_actual_merge_first_parent(refreshed_env):
    wire, directory = refreshed_env
    implementation = deepcopy(wire.impl_pins)
    pins = implementation["reviewed_successors"][0]
    pr, _ = wire.successor_prs[pins["pr_number"]]
    anchor = implementation["merge_sha"]
    tree = wire.oid("rev-parse", pins["pr_head_sha"] + "^{tree}")
    # Native Git can make a merge with the right tree but a reviewed second
    # parent which does not contain the actual first parent.
    head = wire.commit(tree, "stale reviewed source", wire.old)
    merge = wire.commit(tree, "unreviewed merge resolution", anchor, head)
    pins.update(pr_head_sha=head, merge_sha=merge)
    pr["head"]["sha"] = head
    pr["merge_commit_sha"] = merge
    api = http._WriterApi(
        TOKEN,
        task_id=TASK,
        epoch=1,
        source_repository=wire.root,
        implementation=implementation,
    )
    with pytest.raises(ValueError, match="local Git source proof"):
        api._require_reviewed_merge(pins, previous=anchor)
    assert not api._implementation_observed
    assert not wire.writes and not list(directory.iterdir())


def test_reviewed_chain_route_scope_and_immutable_evidence_pins(
    refreshed_env, monkeypatch
):
    wire, directory = refreshed_env
    implementation = deepcopy(wire.impl_pins)
    api = http._WriterApi(
        TOKEN,
        task_id=TASK,
        epoch=1,
        source_repository=wire.root,
        implementation=implementation,
    )
    for pins in (implementation, *implementation["reviewed_successors"]):
        assert api._allowed(f"pulls/{pins['pr_number']}", None)
        assert api._allowed(
            f"pulls/{pins['pr_number']}/reviews", {"per_page": "100", "page": "1"}
        )
        assert api._allowed(f"actions/runs/{pins['full_run_id']}", None)
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError("unapproved transport reached")

    monkeypatch.setattr(urllib.request, "build_opener", forbidden)
    with pytest.raises(ValueError, match="outside scope"):
        api._request_json(
            "GET", "pulls/99999/reviews", query={"per_page": "100", "page": "1"}
        )
    with pytest.raises(ValueError, match="outside scope"):
        api._request_json(
            "GET",
            f"pulls/{implementation['pr_number']}/reviews",
            query={"per_page": "100", "page": "12"},
        )
    with pytest.raises(ValueError, match="outside scope"):
        api._request_json("GET", "actions/runs/99999")
    with pytest.raises(ValueError, match="scope differs"):
        api._graphql(http._READ_REVIEW_THREADS, {"number": 99999})
    implementation["reviewed_successors"][0]["review_run_id"] = 99999
    with pytest.raises(ValueError, match="approval pins differ"):
        api.require_reviewed_implementation(wire.main, implementation)
    assert not calls and not wire.writes and not list(directory.iterdir())
    assert not api._implementation_observed


@pytest.mark.parametrize("retained_count", [0, 1])
def test_optional_historical_archives_do_not_block_current_task_rollover(
    env, retained_count
):
    wire, directory = env
    evidence = deepcopy(wire.evidence)
    # The currently visible Task/registry/ref/PR/workflow evidence and the
    # source review are mandatory. Global deleted/expired history is not.
    evidence["archive"] = evidence["archive"][:retained_count]
    required = {evidence["conflict_review"]["sha256"]} | {
        row["sha256"] for row in evidence["archive"]
    }
    files = {k: v for k, v in wire.archive.items() if k in required}
    wire.set_evidence(evidence)
    result = wire.execute(directory, evidence_files=files)
    assert result["registry_persisted"] is True
    assert result["projection_published"] is True
    assert result["historical_roster_machine_verified"] is False
    assert result["cleanup_authorized"] is False
    assert result["worker_execution_authorized"] is False
    assert [x[0] for x in wire.writes] == ["refs", "projection"]
    assert wire.oid("rev-parse", "refs/heads/" + BRANCH) == wire.old
    recovered = wire.recover(directory)
    assert recovered["state"] == "AFTER_OBSERVED_UNATTRIBUTED"
    assert recovered["retry_authorized"] is False


def test_bounded_manifest_cannot_waive_material_conflict_or_review_bytes(env):
    wire, directory = env
    evidence = deepcopy(wire.evidence)
    evidence["archive"] = []
    review = evidence["conflict_review"]["sha256"]
    files = {review: wire.archive[review]}
    evidence["unresolved"] = ["current Task contract mismatch"]
    wire.set_evidence(evidence)
    with pytest.raises(ValueError, match="unresolved material evidence"):
        wire.execute(directory, evidence_files=files)
    evidence["unresolved"] = []
    wire.set_evidence(evidence)
    with pytest.raises(ValueError, match="exact archive and review evidence files"):
        wire.execute(directory, evidence_files={})
    assert wire.writes == []
    assert not list(directory.iterdir())


def test_legacy_full_archive_manifest_is_recovery_only(env):
    wire, directory = env
    evidence = deepcopy(wire.evidence)
    evidence["schema"] = core._LEGACY_EVIDENCE_SCHEMA
    evidence["owner_statement"] = core._LEGACY_OWNER_STATEMENT
    wire.set_evidence(evidence)
    with pytest.raises(ValueError, match="statement differs"):
        wire.execute(directory)
    assert wire.writes == []
    assert not list(directory.iterdir())
    decoded, digests = core._decode_manifest(
        wire.raw_evidence,
        preview=wire.plan,
        candidate_oid=wire.candidate,
        allow_legacy=True,
    )
    assert decoded == evidence and digests == set(wire.archive)
    legacy_body = core._render_owner_rollover_authorization(
        wire.plan,
        wire.candidate,
        wire.evidence_digest,
        schema=core._LEGACY_EVIDENCE_SCHEMA,
    )
    assert legacy_body.startswith(
        "<!-- cooperative-rollover-owner-authorization-v1 -->\n"
    )
    assert core._LEGACY_OWNER_STATEMENT in legacy_body
    evidence["archive"] = []
    with pytest.raises(ValueError, match="historical archive roster"):
        core._decode_manifest(
            tx._canonical_record(evidence),
            preview=wire.plan,
            candidate_oid=wire.candidate,
            allow_legacy=True,
        )


def test_recovery_of_legacy_full_archive_journal_keeps_original_approval_hash(env):
    wire, directory = env
    wire.write_fault = "ref-ack-loss"
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    path = directory / f"rollover-{wire.registry_oid}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    # Reconstruct the former manifest/body pair in an isolated synthetic
    # journal, including the exact old v1 approval marker and statement.
    evidence = deepcopy(wire.evidence)
    evidence["schema"] = core._LEGACY_EVIDENCE_SCHEMA
    evidence["owner_statement"] = core._LEGACY_OWNER_STATEMENT
    legacy_digest = hashlib.sha256(tx._canonical_record(evidence)).hexdigest()
    old_body = core._render_owner_rollover_authorization(
        wire.plan, wire.candidate, legacy_digest, schema=core._LEGACY_EVIDENCE_SCHEMA
    )
    for row in rows:
        auth = row["intent"]["owner_authorization"]
        auth["evidence_manifest"] = evidence
        auth["evidence_sha256"] = legacy_digest
        auth["owner_body_sha256"] = hashlib.sha256(old_body.encode()).hexdigest()
    raw = b"".join(tx._canonical_record(row) + b"\n" for row in rows)
    path.write_bytes(raw)
    result = core.recover_cooperative_rollover(
        TOKEN,
        task_id=TASK,
        epoch=1,
        expected_before_oid=wire.registry_oid,
        expected_candidate_oid=wire.candidate,
        expected_evidence_sha256=legacy_digest,
        journal_directory=directory,
    )
    assert result["state"] == "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
    assert result["journal_stage"] == "REF-DISPATCH-INTENT"
    assert result["retry_authorized"] is False
    assert path.read_bytes() == raw
    assert [x[0] for x in wire.writes] == ["refs"]


def _partial_reconciliation_observation(wire, directory, main, **overrides):
    path = directory / f"rollover-{wire.registry_oid}.jsonl"
    params = dict(
        task_id=TASK,
        epoch=1,
        expected_before_oid=wire.registry_oid,
        expected_candidate_oid=wire.candidate,
        expected_evidence_sha256=wire.evidence_digest,
        expected_journal_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        expected_current_main_sha=main,
        journal_directory=directory,
    )
    params.update(overrides)
    return core.observe_partial_cooperative_rollover(TOKEN, **params)


def _advance_fixture_main(wire, *, first_parent=True):
    original = wire.main
    tree = wire.oid("rev-parse", original + "^{tree}")
    head = wire.commit(tree, "reconciliation source", original)
    parents = (original, head) if first_parent else (wire.base, original)
    main = wire.commit(tree, "later merge", *parents)
    wire.git("update-ref", "refs/heads/main", main, original)
    wire.main = wire.refs["main"] = main
    return original, main


def test_partial_reconciliation_observes_later_main_without_rewriting_intent(
    env, monkeypatch
):
    wire, directory = env
    wire.write_fault = "revoked-after-cas"
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    path = directory / f"rollover-{wire.registry_oid}.jsonl"
    original = path.read_bytes()
    monkeypatch.setattr(tx, "_clock", lambda: NOW + timedelta(hours=2))
    old_main, main = _advance_fixture_main(wire)
    assert wire.recover(directory)["state"] == "CONFLICTING_REFS_HOLD"
    result = _partial_reconciliation_observation(wire, directory, main)
    assert result["schema"] == "cooperative_partial_rollover_observation_v1"
    assert result["state"] == "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
    assert result["journal_stage"] == "REF-ACKNOWLEDGED"
    assert result["proposal_main_sha"] == old_main
    assert result["observed_main_sha"] == main
    assert result["journal_sha256"] == hashlib.sha256(original).hexdigest()
    assert result["proposal_reconstructed_from_journal"] is True
    for key in (
        "retry_authorized",
        "rollback_authorized",
        "cleanup_authorized",
        "worker_execution_authorized",
        "authoritative_registry_established",
        "task_registry_complete",
        "lease_reassignment_authorized",
        "write_attribution_verified",
        "server_clock_fence_verified",
        "server_comment_cas_verified",
    ):
        assert result[key] is False
    assert path.read_bytes() == original
    assert wire.comment["body"] == wire.plan.old_comment_body
    assert [kind for kind, _ in wire.writes] == ["refs"]
    assert wire.oid("rev-parse", REGISTRY_REF) == wire.candidate


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("journal-pin", "journal"),
        ("main-pin", "ref"),
        ("second-parent-only", "first-parent"),
        ("registry-drift", "ref"),
        ("new-tip-drift", "ref"),
        ("comment-drift", "comment|roster"),
        ("already-projected", "partial"),
        ("unexpired", "expired"),
        ("no-ack", "journal"),
    ],
)
def test_partial_reconciliation_refuses_conflicts_without_mutation(
    env, monkeypatch, fault, reason
):
    wire, directory = env
    wire.write_fault = "ref-ack-loss" if fault == "no-ack" else "revoked-after-cas"
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    path = directory / f"rollover-{wire.registry_oid}.jsonl"
    original = path.read_bytes()
    if fault != "unexpired":
        monkeypatch.setattr(tx, "_clock", lambda: NOW + timedelta(hours=2))
    old_main, main = _advance_fixture_main(
        wire, first_parent=fault != "second-parent-only"
    )
    overrides = {}
    if fault == "journal-pin":
        overrides["expected_journal_sha256"] = "1" * 64
    elif fault == "main-pin":
        main = old_main
    elif fault == "registry-drift":
        wire.git("update-ref", REGISTRY_REF, wire.registry_oid, wire.candidate)
        wire.refs[REGISTRY_REF.removeprefix("refs/heads/")] = wire.registry_oid
    elif fault == "new-tip-drift":
        wire.git("update-ref", "refs/heads/" + wire.new_branch, wire.old, wire.merge)
        wire.refs[wire.new_branch] = wire.old
    elif fault == "comment-drift":
        wire.comment["body"] += "unexpected edit"
    elif fault == "already-projected":
        wire.comment["body"] = wire.plan.new_comment_body
        wire.comment["updated_at"] = "2026-12-01T12:00:01Z"
        wire.issue["updated_at"] = wire.comment["updated_at"]
    with pytest.raises(ValueError, match=reason):
        _partial_reconciliation_observation(wire, directory, main, **overrides)
    assert path.read_bytes() == original
    assert [kind for kind, _ in wire.writes] == ["refs"]


def test_partial_reconciliation_same_main_is_still_non_authorizing(env, monkeypatch):
    wire, directory = env
    wire.write_fault = "revoked-after-cas"
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    original = (directory / f"rollover-{wire.registry_oid}.jsonl").read_bytes()
    monkeypatch.setattr(tx, "_clock", lambda: NOW + timedelta(hours=2))
    result = _partial_reconciliation_observation(wire, directory, wire.main)
    assert result["state"] == "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
    assert result["observed_main_sha"] == result["proposal_main_sha"] == wire.main
    assert result["material_activity_reconciled"] is False
    assert result["expired_at_owner_clock"] is True
    assert result["worker_execution_authorized"] is False
    assert result["retry_authorized"] is False
    assert (directory / f"rollover-{wire.registry_oid}.jsonl").read_bytes() == original
    assert [kind for kind, _ in wire.writes] == ["refs"]


def test_partial_reconciliation_rejects_clock_regression(env, monkeypatch):
    wire, directory = env
    wire.write_fault = "revoked-after-cas"
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    path = directory / f"rollover-{wire.registry_oid}.jsonl"
    original = path.read_bytes()
    _, main = _advance_fixture_main(wire)
    times = iter([NOW + timedelta(hours=3), NOW + timedelta(hours=2)])
    monkeypatch.setattr(tx, "_clock", lambda: next(times))
    with pytest.raises(ValueError, match="clock regressed"):
        _partial_reconciliation_observation(wire, directory, main)
    assert path.read_bytes() == original
    assert [kind for kind, _ in wire.writes] == ["refs"]


def test_partial_reconciliation_rejects_existing_projection_dispatch_intent(
    env, monkeypatch
):
    wire, directory = env
    wire.write_fault = "projection-ack-loss"
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    path = directory / f"rollover-{wire.registry_oid}.jsonl"
    original = path.read_bytes()
    monkeypatch.setattr(tx, "_clock", lambda: NOW + timedelta(hours=2))
    _, main = _advance_fixture_main(wire)
    with pytest.raises(ValueError, match="journal digest or stage"):
        _partial_reconciliation_observation(wire, directory, main)
    assert path.read_bytes() == original
    assert [kind for kind, _ in wire.writes] == ["refs", "projection"]


def test_partial_reconciliation_rejects_main_drift_during_final_readback(
    env, monkeypatch
):
    wire, directory = env
    wire.write_fault = "revoked-after-cas"
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    path = directory / f"rollover-{wire.registry_oid}.jsonl"
    original = path.read_bytes()
    monkeypatch.setattr(tx, "_clock", lambda: NOW + timedelta(hours=2))
    _, main = _advance_fixture_main(wire)
    original_read = http._WriterApi.observe_refs
    reads = 0

    def changed_read(api, preview):
        nonlocal reads
        reads += 1
        if reads == 2:
            _advance_fixture_main(wire)
        return original_read(api, preview)

    monkeypatch.setattr(http._WriterApi, "observe_refs", changed_read)
    with pytest.raises(ValueError, match="recovery observation changed"):
        _partial_reconciliation_observation(wire, directory, main)
    assert reads == 2
    assert path.read_bytes() == original
    assert wire.comment["body"] == wire.plan.old_comment_body
    assert [kind for kind, _ in wire.writes] == ["refs"]


def test_reviewed_merge_ignores_nonmaterial_nested_metadata_between_reads(
    env, monkeypatch
):
    wire, directory = env
    api = http._WriterApi(
        TOKEN,
        task_id=TASK,
        epoch=1,
        source_repository=wire.root,
        implementation=wire.impl_pins,
    )
    original = wire.response
    reads = 0

    def response(path, query):
        nonlocal reads
        row = original(path, query)
        if path.endswith(f"/pulls/{wire.impl_pr}"):
            reads += 1
            row = deepcopy(row)
            for side in ("base", "head"):
                row[side]["repo"].update(
                    pushed_at=f"2026-12-13T00:00:{reads:02d}Z",
                    size=1000 + reads,
                    open_issues_count=reads,
                    stargazers_count=reads,
                    subscribers_count=reads,
                )
                row[side]["user"] = {"id": OWNER_ID, "followers": reads}
        return row

    monkeypatch.setattr(wire, "response", response)
    assert api._require_reviewed_merge(wire.impl_pins, previous=None) == wire.main
    assert reads == 2
    assert not wire.writes and not list(directory.iterdir())


@pytest.mark.parametrize(
    "field",
    [
        "id",
        "node_id",
        "author",
        "head_ref",
        "base_sha",
        "repository_id",
        "repository_node",
        "repository_name",
        "head_sha",
        "base_ref",
        "merge_sha",
        "merged",
        "draft",
        "state",
    ],
)
def test_reviewed_merge_still_refuses_material_drift_between_reads(
    env, monkeypatch, field
):
    wire, directory = env
    api = http._WriterApi(
        TOKEN,
        task_id=TASK,
        epoch=1,
        source_repository=wire.root,
        implementation=wire.impl_pins,
    )
    original = wire.response
    reads = 0

    def response(path, query):
        nonlocal reads
        row = original(path, query)
        if path.endswith(f"/pulls/{wire.impl_pr}"):
            reads += 1
            row = deepcopy(row)
            if reads == 2:
                target, key, value = {
                    "id": (row, "id", row["id"] + 1),
                    "node_id": (row, "node_id", "PR_other"),
                    "author": (row["user"], "id", OWNER_ID + 1),
                    "head_ref": (row["head"], "ref", "fix/other"),
                    "base_sha": (row["base"], "sha", wire.old),
                    "repository_id": (row["head"]["repo"], "id", wire.repo["id"] + 1),
                    "repository_node": (row["base"]["repo"], "node_id", "R_other"),
                    "repository_name": (
                        row["head"]["repo"],
                        "full_name",
                        "other/project",
                    ),
                    "head_sha": (row["head"], "sha", wire.old),
                    "base_ref": (row["base"], "ref", "other"),
                    "merge_sha": (row, "merge_commit_sha", wire.old),
                    "merged": (row, "merged", False),
                    "draft": (row, "draft", True),
                    "state": (row, "state", "open"),
                }[field]
                assert target[key] != value
                target[key] = value
        return row

    monkeypatch.setattr(wire, "response", response)
    with pytest.raises(ValueError):
        api._require_reviewed_merge(wire.impl_pins, previous=None)
    assert reads == 2


def _autonomous_evidence(wire):
    evidence = deepcopy(wire.evidence)
    evidence.pop("owner_statement")
    evidence["schema"] = "cooperative_rollover_policy_evidence_v3"
    evidence["execution_policy"] = "authenticated_owner_exact_expired_rollover_v1"
    raw = tx._canonical_record(evidence)
    return evidence, dict(
        evidence_bytes=raw,
        expected_evidence_sha256=hashlib.sha256(raw).hexdigest(),
        owner_comment_id=None,
    )


@pytest.mark.parametrize(
    "mode,state,stage,writes",
    [
        ("verified", "AFTER_OBSERVED_UNATTRIBUTED", "VERIFIED", ["refs", "projection"]),
        (
            "ref-reject",
            "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED",
            "REF-DISPATCH-INTENT",
            ["refs"],
        ),
        (
            "ref-ack-loss",
            "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD",
            "REF-DISPATCH-INTENT",
            ["refs"],
        ),
        (
            "projection-ack-loss",
            "AFTER_OBSERVED_UNATTRIBUTED",
            "PROJECTION-DISPATCH-INTENT",
            ["refs", "projection"],
        ),
    ],
)
def test_autonomous_rollover_policy(env, monkeypatch, mode, state, stage, writes):
    wire, directory = env
    evidence, pins = _autonomous_evidence(wire)
    wire.approval = None
    wire.parent_issue["comments"] = 0
    before = wire.git("for-each-ref")
    old_comment = deepcopy(wire.comment)
    for changes in (
        {"apply": False},
        {"owner_comment_id": wire.approval_id},
        {"evidence_files": {}},
        {"expected_evidence_sha256": "f" * 64},
    ):
        with pytest.raises(ValueError):
            wire.execute(directory, **(pins | changes))
    # A legacy statement cannot be repurposed as a machine authorization.
    with pytest.raises(ValueError):
        wire.execute(directory, owner_comment_id=None)
    with monkeypatch.context() as patch:
        patch.setitem(wire.repo["permissions"], "push", False)
        with pytest.raises(ValueError, match="identity or permissions"):
            wire.execute(directory, **pins)
    assert not list(directory.iterdir()) and not wire.writes
    assert wire.git("for-each-ref") == before and wire.comment == old_comment
    if mode == "verified":
        receipt = wire.execute(directory, **pins)
        assert receipt["schema"] == "cooperative_expired_rollover_observation_v2"
        assert receipt["owner_authorization_observed"] is False
        assert (
            receipt["execution_policy"]
            == "authenticated_owner_exact_expired_rollover_v1"
        )
        assert receipt["registry_persisted"] is receipt["projection_published"] is True
        assert receipt["worker_execution_authorized"] is False
    else:
        wire.write_fault = mode
        with pytest.raises(tx.RolloverReconciliationRequired):
            wire.execute(directory, **pins)
        wire.write_fault = None
    path = directory / f"rollover-{wire.registry_oid}.jsonl"
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    assert rows[-1]["stage"] == stage
    auth = rows[0]["intent"]["owner_authorization"]
    assert auth["owner_comment_id"] is auth["owner_body_sha256"] is None
    assert auth["evidence_manifest"] == evidence
    assert "owner_statement" not in auth["evidence_manifest"]
    assert [x[0] for x in wire.writes] == writes
    observed = core.recover_cooperative_rollover(
        TOKEN,
        task_id=TASK,
        epoch=1,
        expected_before_oid=wire.registry_oid,
        expected_candidate_oid=wire.candidate,
        expected_evidence_sha256=pins["expected_evidence_sha256"],
        journal_directory=directory,
    )
    assert observed["state"] == state and observed["journal_stage"] == stage
    assert observed["retry_authorized"] is False
    with pytest.raises(FileExistsError):
        wire.execute(directory, **pins)
    assert path.read_bytes() == raw and [x[0] for x in wire.writes] == writes
    assert wire.approval is None and wire.parent_issue["comments"] == 0
    # A later terminal transaction must be able to consume the genuine v3
    # rollover journal, without inventing a historical approval ID.
    if mode == "verified":
        from tests.tools.test_github_coordination_terminal_observation import (
            finish_task_merge,
        )
        from tests.tools.test_github_coordination_terminal_transaction import (
            build_terminal_tx,
        )
        from tools import github_coordination_terminal_transaction as terminal

        wire.evidence_digest = pins["expected_evidence_sha256"]
        wire.new_ci = False
        merged = finish_task_merge(wire, directory, monkeypatch)
        _, _, args, sends, _, journal, _ = build_terminal_tx(
            merged, monkeypatch, autonomous=True
        )
        outcome = terminal.execute_cooperative_terminal_task(TOKEN, **args)
        assert outcome["registry_persisted"] is outcome["projection_published"] is True
        assert outcome["owner_authorization_observed"] is False
        assert sends == ["refs", "projection"]
        assert path.read_bytes() == raw
        assert wire.parent_issue["comments"] == 0
        assert json.loads(journal.read_bytes().splitlines()[-1])["stage"] == "VERIFIED"


@pytest.mark.parametrize("stage", ["REF-DISPATCH-INTENT", "PROJECTION-DISPATCH-INTENT"])
def test_autonomous_rollover_review_revocation(env, monkeypatch, stage):
    wire, directory = env
    _, pins = _autonomous_evidence(wire)
    wire.approval = None
    wire.parent_issue["comments"] = 0
    old = deepcopy(wire.comment)
    record = tx._record

    def revoke(stream, current, **fields):
        record(stream, current, **fields)
        if current == stage:
            wire.block_review_pr = wire.impl_pr

    monkeypatch.setattr(tx, "_record", revoke)
    with pytest.raises((ValueError, tx.RolloverReconciliationRequired)):
        wire.execute(directory, **pins)
    path = directory / f"rollover-{wire.registry_oid}.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert rows[-1]["stage"] == stage
    assert [x[0] for x in wire.writes] == (
        [] if stage == "REF-DISPATCH-INTENT" else ["refs"]
    )
    assert wire.comment == old and wire.approval is None
    with pytest.raises(FileExistsError):
        wire.execute(directory, **pins)


@pytest.mark.parametrize(
    "fault", ["unresolved", "wrong-policy", "mixed-statement", "wrong-review-tree"]
)
def test_autonomous_rollover_refuses_material_or_policy_drift(env, fault):
    wire, directory = env
    evidence, pins = _autonomous_evidence(wire)
    wire.approval = None
    wire.parent_issue["comments"] = 0
    if fault == "unresolved":
        evidence["unresolved"] = ["conflicting Task activity"]
    elif fault == "wrong-policy":
        evidence["execution_policy"] = "not-the-reviewed-policy"
    elif fault == "mixed-statement":
        evidence["owner_statement"] = core._OWNER_STATEMENT
    else:
        evidence["conflict_review"]["candidate_tree"] = "f" * 40
    raw = tx._canonical_record(evidence)
    with pytest.raises(ValueError):
        wire.execute(
            directory,
            **(
                pins
                | {
                    "evidence_bytes": raw,
                    "expected_evidence_sha256": hashlib.sha256(raw).hexdigest(),
                }
            ),
        )
    assert not wire.writes and not list(directory.iterdir())


def test_autonomous_rollover_journal_rejects_mixed_authorization(env):
    import os

    wire, directory = env
    _, pins = _autonomous_evidence(wire)
    wire.approval = None
    wire.parent_issue["comments"] = 0
    wire.write_fault = "ref-ack-loss"
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory, **pins)
    name = f"rollover-{wire.registry_oid}.jsonl"
    path = directory / name
    raw = path.read_bytes()
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        assert (
            tx._read_journal(fd, name, expected=None, schema=core._SCHEMA)[0][-1][
                "stage"
            ]
            == "REF-DISPATCH-INTENT"
        )
        for field, value in (
            ("owner_comment_id", wire.approval_id),
            ("owner_body_sha256", "a" * 64),
            ("evidence_sha256", "f" * 64),
        ):
            rows = [json.loads(line) for line in raw.splitlines()]
            for row in rows:
                row["intent"]["owner_authorization"][field] = value
            path.write_bytes(
                b"".join(tx._canonical_record(row) + b"\n" for row in rows)
            )
            with pytest.raises(ValueError, match="policy journal authorization"):
                tx._read_journal(fd, name, expected=None, schema=core._SCHEMA)
    finally:
        path.write_bytes(raw)
        os.close(fd)
    assert [x[0] for x in wire.writes] == ["refs"]
