"""Durable test-only transaction: native Git refs and simulated Issue transport."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from tests.tools.test_github_coordination_expired_rollover import NativeGitRollover
from tools import github_coordination_rollover_transaction as target

DISPOSABLE = "shuntatsu/rollover-coordination-disposable"


class NativeTransport:
    def __init__(self, git):
        self.git = git
        self.dispatches = []
        self.fail = None
        self.on_inventory = None

    def _request_json(self, method, suffix, *, query=None):
        return self.git.api._request_json(method, suffix, query=query)

    def require_identity(self, preview):
        assert preview.repository == self.git.plan.repository

    def observe_refs(self, preview):
        def read(ref):
            try:
                return self.git.oid("rev-parse", "--verify", ref)
            except self.git.subprocess.CalledProcessError:
                return None

        return target.RolloverRefs(
            registry=read(self.git.registry_ref),
            main=read("refs/heads/main"),
            old=read(self.git.old_ref),
            new=read(self.git.new_ref),
        )

    def inventory(self):
        value = deepcopy(self.git.inputs["inventory"])
        value["branches"] = [
            {"name": ref.removeprefix("refs/heads/"), "sha": oid}
            for oid, ref in (
                line.split() for line in self.git.oid("show-ref").splitlines()
            )
        ]
        from tools.agent_repo.coordination.github_state import parse_status_comment

        for row in value["task_projections"]:
            if (
                row["status"]["task_id"]
                == self.git.plan.before_projection.status.task_id
            ):
                row["status"] = parse_status_comment(
                    self.git.api.comment["body"]
                ).canonical_payload()
        # The completed Task's branch was retired before this transaction.
        if self.on_inventory is not None:
            self.on_inventory(value)
        return value

    def require_no_visible_runs(self, branches):
        if self.fail == "runs":
            raise ValueError("visible workflow history not empty")

    def dispatch_refs(self, preview, candidate_oid):
        self.dispatches.append("refs")
        if self.fail == "ref-before":
            raise OSError("injected transport loss before ref write")
        variables = target.rollover_ref_update_variables(preview, candidate_oid)
        assert len(variables["input"]["refUpdates"]) == 4
        lines = ["start"]
        for row in variables["input"]["refUpdates"]:
            if row["beforeOid"] == row["afterOid"]:
                lines.append(f"verify {row['name']} {row['beforeOid']}")
            elif row["beforeOid"] == "0" * 40:
                lines.append(f"create {row['name']} {row['afterOid']}")
            else:
                lines.append(
                    f"update {row['name']} {row['afterOid']} {row['beforeOid']}"
                )
            assert row["force"] is False
        lines.extend(["prepare", "commit", ""])
        self.git.git("update-ref", "--stdin", raw="\n".join(lines).encode())
        if self.fail == "ref-after":
            raise OSError("injected lost ref acknowledgement")
        if self.fail == "ref-bad-ack":
            return "wrong acknowledgement"
        if self.fail == "ref-new-pr":

            def add_pr(value):
                value["pull_requests"] = [
                    {
                        "number": 1,
                        "head_ref": preview.after_projection.status.lease_branch,
                        "head_sha": preview.candidate_head_sha,
                        "base": "main",
                        "base_sha": preview.new_packet.base_sha,
                    }
                ]
                value["open_pr_count"] = 1

            self.on_inventory = add_pr
        if self.fail == "ref-foreign-projection":

            def change_projection(value):
                other = next(
                    row
                    for row in value["task_projections"]
                    if row["status"]["task_id"]
                    != preview.before_projection.status.task_id
                )
                other["status"]["checkpoint"] = "changed"

            self.on_inventory = change_projection
        if self.fail == "ref-new-workflow":
            self.on_inventory = lambda value: value.update(
                unfinished_workflow_branches=[
                    preview.after_projection.status.lease_branch
                ]
            )
        if self.fail == "ref-drift":
            self.git.git("update-ref", self.git.old_ref, self.git.merge)
        return variables["input"]["clientMutationId"]

    def dispatch_projection(self, preview):
        self.dispatches.append("projection")
        if self.fail == "comment-before":
            raise OSError("injected loss before comment write")
        self.git.publish_comment()
        if self.fail == "comment-after":
            raise OSError("injected lost comment acknowledgement")
        if self.fail == "comment-bad-ack":
            return preview.old_comment_id + 1
        return preview.old_comment_id


def fixture(tmp_path, monkeypatch, repository=DISPOSABLE):
    git = NativeGitRollover(tmp_path, repository=repository, history=True)
    # Use the actual all-ref inventory, not the synthetic fixture's unrelated
    # placeholder provenance ref, when preparing the persisted proposal.
    api = NativeTransport(git)
    directory = tmp_path / "journal"
    directory.mkdir(mode=0o700)
    now = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(
        microseconds=git.plan.observed_at_us
    )
    monkeypatch.setattr(target, "_clock", lambda: now)
    return git, api, directory


def execute(git, api, directory, **kwargs):
    return target.execute_disposable_rollover(
        git.plan,
        candidate_oid=git.after,
        api=api,
        journal_directory=directory,
        allow_disposable_mutation=kwargs.pop("allow", True),
        **kwargs,
    )


def inspect(git, api, directory):
    return target.inspect_disposable_rollover(
        git.plan,
        candidate_oid=git.after,
        api=api,
        journal_directory=directory,
    )


def journal(git, directory):
    return directory / f"rollover-{git.before}.jsonl"


def test_native_transaction_ref_and_issue_exactly_once(tmp_path, monkeypatch):
    git, api, directory = fixture(tmp_path, monkeypatch)
    result = execute(git, api, directory)
    assert result["registry_persisted"] is True
    assert result["projection_published"] is True
    assert result["lease_reassignment_authorized"] is False
    assert result["cleanup_authorized"] is False
    assert result["disposable_test_only"] is True
    assert api.dispatches == ["refs", "projection"]
    assert git.oid("rev-parse", git.old_ref) == git.old_head
    assert git.oid("rev-parse", git.registry_ref) == git.after
    assert git.oid("rev-parse", git.new_ref) == git.merge
    assert git.api.comment["body"] == git.plan.new_comment_body
    rows = [
        json.loads(line) for line in journal(git, directory).read_text().splitlines()
    ]
    assert [row["stage"] for row in rows] == list(target._STAGES)
    observation = inspect(git, api, directory)
    assert observation["state"] == "AFTER_OBSERVED_UNATTRIBUTED"
    assert observation["journal_stage"] == "VERIFIED"
    assert observation["retry_authorized"] is False
    with pytest.raises((ValueError, FileExistsError)):
        execute(git, api, directory)
    assert api.dispatches == ["refs", "projection"]


@pytest.mark.parametrize(
    "failure,stage,state,dispatches",
    [
        (
            "ref-before",
            "REF-DISPATCH-INTENT",
            "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED",
            ["refs"],
        ),
        (
            "ref-after",
            "REF-DISPATCH-INTENT",
            "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD",
            ["refs"],
        ),
        (
            "ref-bad-ack",
            "REF-DISPATCH-INTENT",
            "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD",
            ["refs"],
        ),
        (
            "comment-before",
            "PROJECTION-DISPATCH-INTENT",
            "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD",
            ["refs", "projection"],
        ),
        (
            "comment-after",
            "PROJECTION-DISPATCH-INTENT",
            "AFTER_OBSERVED_UNATTRIBUTED",
            ["refs", "projection"],
        ),
        (
            "comment-bad-ack",
            "PROJECTION-DISPATCH-INTENT",
            "AFTER_OBSERVED_UNATTRIBUTED",
            ["refs", "projection"],
        ),
    ],
)
def test_uncertain_outcomes_are_never_resent(
    tmp_path, monkeypatch, failure, stage, state, dispatches
):
    git, api, directory = fixture(tmp_path, monkeypatch)
    api.fail = failure
    with pytest.raises(target.RolloverReconciliationRequired):
        execute(git, api, directory)
    original = journal(git, directory).read_bytes()
    observed = inspect(git, api, directory)
    assert observed["journal_stage"] == stage
    assert observed["state"] == state
    assert observed["retry_authorized"] is False
    assert observed["rollback_authorized"] is False
    assert journal(git, directory).read_bytes() == original
    with pytest.raises((ValueError, FileExistsError)):
        execute(git, api, directory)
    assert api.dispatches == dispatches


@pytest.mark.parametrize(
    "problem",
    [
        "apply-off",
        "production",
        "runs",
        "old-drift",
        "new-present",
        "expired",
        "malformed-preview",
    ],
)
def test_pre_dispatch_refusal(tmp_path, monkeypatch, problem):
    git, api, directory = fixture(
        tmp_path,
        monkeypatch,
        repository="shuntatsu/trade_rl" if problem == "production" else DISPOSABLE,
    )
    if problem == "runs":
        api.fail = "runs"
    elif problem == "old-drift":
        git.git("update-ref", git.old_ref, git.merge)
    elif problem == "new-present":
        git.stage_branch()
    elif problem == "expired":
        now = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(
            microseconds=git.plan.after_projection.lease_timing.expires_us
        )
        monkeypatch.setattr(target, "_clock", lambda: now)
    elif problem == "malformed-preview":
        git.plan = replace(git.plan, expected_registry_root_oid=None)
    with pytest.raises((ValueError, FileExistsError)):
        execute(git, api, directory, allow=problem != "apply-off")
    assert api.dispatches == []
    assert git.oid("rev-parse", git.registry_ref) == git.before


@pytest.mark.parametrize(
    "problem",
    [
        "truncated",
        "changed-intent",
        "symlink",
        "hardlink",
        "insecure-mode",
        "forged-stage",
    ],
)
def test_recovery_rejects_untrusted_journal(tmp_path, monkeypatch, problem):
    git, api, directory = fixture(tmp_path, monkeypatch)
    api.fail = "ref-before"
    with pytest.raises(target.RolloverReconciliationRequired):
        execute(git, api, directory)
    p = journal(git, directory)
    data = p.read_bytes()
    if problem == "truncated":
        p.write_bytes(data[:-1])
    elif problem == "changed-intent":
        p.write_bytes(data.replace(git.before.encode(), git.after.encode(), 1))
    elif problem == "symlink":
        other = directory / "other"
        p.rename(other)
        p.symlink_to(other)
    elif problem == "hardlink":
        import os

        os.link(p, directory / "other")
    elif problem == "insecure-mode":
        p.chmod(0o644)
    elif problem == "forged-stage":
        rows = data.splitlines(keepends=True)
        p.write_bytes(rows[0] + rows[1].replace(b"REF-DISPATCH-INTENT", b"VERIFIED"))
    with pytest.raises((ValueError, OSError)):
        inspect(git, api, directory)
    assert api.dispatches == ["refs"]


def test_recovery_reconstructs_from_journal_after_lease_expires(tmp_path, monkeypatch):
    git, api, directory = fixture(tmp_path, monkeypatch)
    api.fail = "comment-after"
    with pytest.raises(target.RolloverReconciliationRequired):
        execute(git, api, directory)
    now = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(
        microseconds=git.plan.after_projection.lease_timing.expires_us
    )
    monkeypatch.setattr(target, "_clock", lambda: now)
    original = journal(git, directory).read_bytes()
    report = target.recover_disposable_rollover(
        expected_before_oid=git.before,
        expected_candidate_oid=git.after,
        api=api,
        journal_directory=directory,
    )
    assert report["proposal_reconstructed_from_journal"] is True
    assert report["state"] == "AFTER_OBSERVED_UNATTRIBUTED"
    assert report["journal_stage"] == "PROJECTION-DISPATCH-INTENT"
    assert report["retry_authorized"] is False
    assert journal(git, directory).read_bytes() == original
    assert api.dispatches == ["refs", "projection"]


def test_recovery_rejects_wrong_candidate_without_dispatch(tmp_path, monkeypatch):
    git, api, directory = fixture(tmp_path, monkeypatch)
    api.fail = "ref-before"
    with pytest.raises(target.RolloverReconciliationRequired):
        execute(git, api, directory)
    with pytest.raises(ValueError, match="target differs"):
        target.recover_disposable_rollover(
            expected_before_oid=git.before,
            expected_candidate_oid=git.main,
            api=api,
            journal_directory=directory,
        )
    assert api.dispatches == ["refs"]


@pytest.mark.parametrize(
    "failure", ["ref-new-pr", "ref-foreign-projection", "ref-new-workflow"]
)
def test_after_ref_mutation_conflicts_prevent_issue_patch(
    tmp_path, monkeypatch, failure
):
    git, api, directory = fixture(tmp_path, monkeypatch)
    api.fail = failure
    with pytest.raises(target.RolloverReconciliationRequired):
        execute(git, api, directory)
    assert api.dispatches == ["refs"]
    assert git.oid("rev-parse", git.registry_ref) == git.after
    assert git.api.comment["body"] == git.plan.old_comment_body
    rows = [
        json.loads(line) for line in journal(git, directory).read_text().splitlines()
    ]
    assert rows[-1]["stage"] == "REF-ACKNOWLEDGED"


def test_disposable_recovery_rejects_integer_shaped_float_identity_in_journal(
    tmp_path, monkeypatch
):
    git, api, directory = fixture(tmp_path, monkeypatch)
    api.fail = "ref-before"
    with pytest.raises(target.RolloverReconciliationRequired):
        execute(git, api, directory)
    p = journal(git, directory)
    rows = [json.loads(line) for line in p.read_text().splitlines()]
    for row in rows:
        ident = row["intent"]["issue_identity"]
        ident[0] = float(ident[0])
    p.write_bytes(b"".join(target._canonical_record(row) + b"\n" for row in rows))
    with pytest.raises(ValueError, match="native"):
        target.recover_disposable_rollover(
            expected_before_oid=git.before,
            expected_candidate_oid=git.after,
            api=api,
            journal_directory=directory,
        )
    assert api.dispatches == ["refs"]
    assert git.oid("rev-parse", git.registry_ref) == git.before


@pytest.mark.parametrize(
    "problem", ["wrong-schema", "wrong-before", "wrong-candidate", "reserved-flags"]
)
def test_internal_journal_rejects_wrong_intent_before_creating_file(
    tmp_path, monkeypatch, problem
):
    git, api, directory = fixture(tmp_path, monkeypatch)
    intent = target._intent(git.plan, git.after)
    flags = dict(target._FLAGS)
    if problem == "wrong-schema":
        intent["schema"] = "wrong"
    elif problem == "wrong-before":
        intent["before_oid"] = git.after
    elif problem == "wrong-candidate":
        intent["candidate_oid"] = git.before
    else:
        flags["registry_persisted"] = True

    def forbidden(*args):
        pytest.fail("invalid journal should not reach preflight")

    with pytest.raises(ValueError, match="journal"):
        target._execute_journaled_rollover(
            git.plan,
            git.after,
            api=api,
            journal_directory=directory,
            intent=intent,
            require_before=forbidden,
            require_after=forbidden,
            schema="disposable_expired_rollover_intent_v1",
            receipt_schema="test",
            flags=flags,
        )
    assert not list(directory.iterdir())
    assert api.dispatches == []
