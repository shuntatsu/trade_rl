"""Journaled rollover: real disposable Git ref transactions and Issue test double."""

from __future__ import annotations

import subprocess
from dataclasses import replace

import pytest

from tests.tools.test_github_coordination_expired_rollover import NativeGitRollover
from tools.github_coordination_ref_cas import ZERO_OID, CASMutationUnconfirmed
from tools.github_coordination_rollover_dispatch import (
    _execute,
    _inspect,
    _request,
    _validate_target,
)

DISPOSABLE = "shuntatsu/rollover-coordination-disposable"


class NativeDispatch:
    def __init__(self, native):
        self.native = native
        self.ref_calls = 0
        self.comment_calls = 0
        self.fail = None
        self.drift = None

    def _request_json(self, method, suffix, *, query=None):
        return self.native.api._request_json(method, suffix, query=query)

    def identity(self):
        return None

    def ref_oid(self, ref):
        try:
            return self.native.oid("show-ref", "--verify", "--hash", ref)
        except subprocess.CalledProcessError:
            return ZERO_OID

    def cas(self, request):
        self.ref_calls += 1
        n = self.native
        if self.drift == "old":
            n.git("update-ref", n.old_ref, n.main, n.old_head)
        elif self.drift == "main":
            n.git("update-ref", "refs/heads/main", n.old_head, n.main)
        elif self.drift == "new":
            n.stage_branch()
        elif self.drift == "registry":
            n.git("update-ref", n.registry_ref, n.after, n.before)
        if self.fail == "before":
            raise OSError("transport lost before application")
        lines = ["start"]
        for row in request["input"]["refUpdates"]:
            ref, before, after = row["name"], row["beforeOid"], row["afterOid"]
            assert row["force"] is False
            if before == after:
                lines.append(f"verify {ref} {before}")
            elif before == ZERO_OID:
                lines.append(f"create {ref} {after}")
            else:
                lines.append(f"update {ref} {after} {before}")
        n.git(
            "update-ref",
            "--stdin",
            raw=("\n".join(lines + ["prepare", "commit", ""])).encode(),
        )
        if self.fail == "after-refs":
            raise OSError("lost ref acknowledgement")
        return request["input"]["clientMutationId"]

    def publish(self, comment_id, body):
        self.comment_calls += 1
        if self.fail == "before-comment":
            raise OSError("lost comment request")
        assert comment_id == self.native.plan.old_comment_id
        assert body == self.native.plan.new_comment_body
        self.native.publish_comment()
        if self.fail == "after-comment":
            raise OSError("lost comment acknowledgement")
        return comment_id


def fixture(tmp_path):
    native = NativeGitRollover(tmp_path, repository=DISPOSABLE)
    api = NativeDispatch(native)
    journal = tmp_path / "journal"
    journal.mkdir(mode=0o700)
    args = dict(
        preview=native.plan,
        candidate_oid=native.after,
        local_repository=native.repo,
        resolutions={},
        journal_directory=journal,
        api=api,
    )
    return native, api, args


def run(args, clock=None):
    return _execute(**args, clock=clock or (lambda: args["preview"].observed_at_us))


def test_exact_request_and_native_atomic_cas(tmp_path):
    n, api, args = fixture(tmp_path)
    request = _request(n.plan, n.after)
    rows = request["input"]["refUpdates"]
    assert request["input"]["repositoryId"] == n.plan.repository_node_id
    assert {r["name"]: (r["beforeOid"], r["afterOid"], r["force"]) for r in rows} == {
        "refs/heads/main": (n.main, n.main, False),
        n.old_ref: (n.old_head, n.old_head, False),
        n.registry_ref: (n.before, n.after, False),
        n.new_ref: (ZERO_OID, n.merge, False),
    }
    receipt = run(args)
    assert receipt["registry_readback_verified"] is True
    assert receipt["projection_readback_verified"] is True
    assert receipt["lease_reassignment_authorized"] is False
    assert api.ref_calls == api.comment_calls == 1
    assert n.oid("rev-parse", n.old_ref) == n.old_head
    assert n.oid("rev-parse", n.new_ref) == n.merge
    assert n.oid("rev-parse", n.registry_ref) == n.after
    assert _inspect(**args)["state"] == "AFTER_OBSERVED_UNATTRIBUTED"
    with pytest.raises(FileExistsError):
        run(args)
    assert api.ref_calls == api.comment_calls == 1


@pytest.mark.parametrize(
    "failure,state,calls",
    [
        ("before", "BEFORE_OBSERVED_NOT_PROOF_UNAPPLIED", (1, 0)),
        ("after-refs", "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD", (1, 0)),
        ("before-comment", "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD", (1, 1)),
        ("after-comment", "AFTER_OBSERVED_UNATTRIBUTED", (1, 1)),
    ],
)
def test_lost_acknowledgement_never_retries(tmp_path, failure, state, calls):
    n, api, args = fixture(tmp_path)
    api.fail = failure
    with pytest.raises(CASMutationUnconfirmed):
        run(args)
    assert (api.ref_calls, api.comment_calls) == calls
    report = _inspect(**args)
    assert report["state"] == state
    assert report["retry_authorized"] is False
    with pytest.raises(FileExistsError):
        run(args)
    assert (api.ref_calls, api.comment_calls) == calls


@pytest.mark.parametrize("drift", ["old", "main", "new", "registry"])
def test_native_atomic_conflict_has_no_partial_transaction(tmp_path, drift):
    n, api, args = fixture(tmp_path)
    api.drift = drift
    with pytest.raises(CASMutationUnconfirmed):
        run(args)
    assert api.ref_calls == 1 and api.comment_calls == 0
    if drift != "registry":
        assert api.ref_oid(n.registry_ref) == n.before
    if drift != "new":
        assert api.ref_oid(n.new_ref) == ZERO_OID
    assert n.api.comment["body"] == n.plan.old_comment_body


def test_expired_or_regressing_clock_refuses_before_write(tmp_path):
    n, api, args = fixture(tmp_path)
    t = n.plan.after_projection.lease_timing
    for bad in (t.expires_us, t.heartbeat_us - 1, True):
        with pytest.raises(ValueError):
            run(args, clock=lambda: bad)
    assert api.ref_calls == api.comment_calls == 0
    assert not list(args["journal_directory"].iterdir())


def test_tampered_journal_and_uncertain_state_refuse_replay(tmp_path):
    n, api, args = fixture(tmp_path)
    api.fail = "after-refs"
    with pytest.raises(CASMutationUnconfirmed):
        run(args)
    f = next(args["journal_directory"].iterdir())
    raw = f.read_bytes()
    f.write_bytes(raw.replace(b"REF-DISPATCH", b"REF-ACK"))
    with pytest.raises(ValueError):
        _inspect(**args)
    with pytest.raises(FileExistsError):
        run(args)
    assert api.ref_calls == 1 and api.comment_calls == 0


def test_public_production_and_missing_opt_in_refuse_before_io(tmp_path):
    n, _, args = fixture(tmp_path)
    p = replace(n.plan, repository="shuntatsu/trade_rl")
    with pytest.raises(ValueError, match="production"):
        _validate_target(p, n.after, expected_login="shuntatsu", apply=True)
    with pytest.raises(ValueError, match="opt-in"):
        _validate_target(n.plan, n.after, expected_login="shuntatsu", apply=False)


def test_real_process_exit_after_native_refs_requires_inspection(tmp_path):
    import multiprocessing
    import os

    n, api, args = fixture(tmp_path)
    original = api.cas

    def exit_after(request):
        original(request)
        os._exit(71)

    api.cas = exit_after
    ctx = multiprocessing.get_context("fork")
    proc = ctx.Process(target=run, args=(args,))
    proc.start()
    proc.join(20)
    if proc.is_alive():
        proc.kill()
        proc.join()
        pytest.fail("isolated process did not exit")
    assert proc.exitcode == 71
    assert api.ref_oid(n.registry_ref) == n.after
    assert api.ref_oid(n.new_ref) == n.merge
    assert n.api.comment["body"] == n.plan.old_comment_body
    report = _inspect(**args)
    assert report["journal_stage"] == "REF-DISPATCH"
    assert report["state"] == "REGISTRY_AFTER_PROJECTION_BEFORE_HOLD"
    assert report["retry_authorized"] is False


def test_expiry_between_ref_ack_and_projection_refuses_patch(tmp_path):
    from tools.github_coordination_ref_cas import CASReadbackFailed

    n, api, args = fixture(tmp_path)
    timing = n.plan.after_projection.lease_timing

    def clock():
        return timing.expires_us if api.ref_calls else timing.heartbeat_us

    with pytest.raises(CASReadbackFailed):
        run(args, clock)
    assert api.ref_oid(n.registry_ref) == n.after
    assert api.ref_oid(n.new_ref) == n.merge
    assert api.comment_calls == 0
    assert _inspect(**args)["journal_stage"] == "REF-ACK"


def test_foreign_overlap_pin_refused_before_dispatch(tmp_path):
    n, api, args = fixture(tmp_path)
    args["resolutions"] = {"not-a-real-overlap.txt": None}
    with pytest.raises(ValueError, match="overlap"):
        run(args)
    assert api.ref_calls == api.comment_calls == 0
    assert not list(args["journal_directory"].iterdir())


def test_concurrent_native_cas_has_one_winner(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    n, first, args = fixture(tmp_path)
    second = NativeDispatch(n)
    other = tmp_path / "other-journal"
    other.mkdir(mode=0o700)
    barrier = Barrier(2)
    for api in (first, second):
        original = api.cas

        def synchronized(request, original=original):
            barrier.wait(timeout=15)
            return original(request)

        api.cas = synchronized

    def attempt(a):
        try:
            return run(a)
        except CASMutationUnconfirmed:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(attempt, args)
        b = pool.submit(attempt, {**args, "api": second, "journal_directory": other})
        receipts = [a.result(timeout=25), b.result(timeout=25)]
    assert sum(receipt is not None for receipt in receipts) == 1
    assert first.ref_calls + second.ref_calls == 2
    assert first.comment_calls + second.comment_calls == 1
    assert api.ref_oid(n.registry_ref) == n.after
    assert api.ref_oid(n.new_ref) == n.merge
