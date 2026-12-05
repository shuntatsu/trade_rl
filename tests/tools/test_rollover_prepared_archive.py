"""Only an exact durable pre-dispatch journal may be abandoned."""

from __future__ import annotations

import hashlib
import io
import json
import os
import urllib.error
from datetime import timedelta
from email.message import Message
from types import SimpleNamespace

import pytest

from tests.tools.test_github_coordination_cooperative_rollover import WriterWire
from tests.tools.test_github_coordination_production_rollover_preview import (
    NOW,
    TASK,
    TOKEN,
)
from tools import github_coordination_cooperative_rollover as core
from tools import github_coordination_production_workflow_history as history
from tools import github_coordination_rollover_transaction as tx


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(tx, "_clock", lambda: NOW)
    monkeypatch.setattr(
        "tools.github_coordination_production_rollover_preview._clock", lambda: NOW
    )
    wire = WriterWire(tmp_path, monkeypatch)
    wire.setup_authorization()
    directory = tmp_path / "journal"
    directory.mkdir(mode=0o700)
    return wire, directory


def _fault_after_prepared(wire, directory, monkeypatch, *, persistent):
    """Inject the observed exact HTTP 502 after durable PREPARED."""
    journal = directory / f"rollover-{wire.registry_oid}.jsonl"
    original = wire.open
    failures = []
    sleeps = []

    def interrupted(req, timeout):
        if (
            req.get_method() == "GET"
            and req.full_url.endswith("/git/commits/" + wire.registry_oid)
            and journal.exists()
            and [
                json.loads(line)["stage"] for line in journal.read_bytes().splitlines()
            ]
            == ["PREPARED"]
            and (persistent or not failures)
        ):
            failures.append(req.full_url)
            raise urllib.error.HTTPError(
                req.full_url, 502, "synthetic", Message(), io.BytesIO()
            )
        return original(req, timeout)

    monkeypatch.setattr(wire, "open", interrupted)
    monkeypatch.setattr(history, "time", SimpleNamespace(sleep=sleeps.append))
    return journal, failures, sleeps


def stop_prepared(wire, directory, monkeypatch):
    with monkeypatch.context() as mp:
        journal, failures, sleeps = _fault_after_prepared(
            wire, directory, mp, persistent=True
        )
        with pytest.raises(RuntimeError, match="production history GET failed"):
            wire.execute(directory)
    raw = journal.read_bytes()
    assert [json.loads(line)["stage"] for line in raw.splitlines()] == ["PREPARED"]
    assert len(failures) == 2 and sleeps == [2]
    assert not wire.writes
    return journal, raw


def abandon(wire, directory, raw, **overrides):
    args = dict(
        task_id=TASK,
        epoch=1,
        expected_before_oid=wire.registry_oid,
        expected_candidate_oid=wire.candidate,
        expected_evidence_sha256=wire.evidence_digest,
        expected_journal_sha256=hashlib.sha256(raw).hexdigest(),
        expected_current_main_sha=wire.main,
        source_repository=wire.root,
        implementation=wire.impl_pins,
        journal_directory=directory,
        record=True,
    )
    args.update(overrides)
    return core.archive_prepared_cooperative_rollover(TOKEN, **args)


def test_abandon_prepared_preserves_bytes_and_permits_only_fresh_attempt(
    env, monkeypatch
):
    wire, directory = env
    journal, raw = stop_prepared(wire, directory, monkeypatch)
    before = wire.git("for-each-ref")
    comment = dict(wire.comment)
    original_candidate = wire.candidate
    receipt = abandon(wire, directory, raw)
    archive = directory / receipt["archive_name"]
    assert not journal.exists()
    assert archive.read_bytes() == raw
    assert receipt["local_archive_created"] is True
    assert receipt["retry_authorized"] is False
    assert receipt["worker_execution_authorized"] is False
    assert wire.git("for-each-ref") == before
    assert wire.comment == comment
    assert not wire.writes
    with pytest.raises(ValueError, match="abandoned"):
        wire.execute(directory)
    assert not journal.exists()
    later = NOW + timedelta(minutes=1)
    monkeypatch.setattr(tx, "_clock", lambda: later)
    monkeypatch.setattr(
        "tools.github_coordination_production_rollover_preview._clock", lambda: later
    )
    wire.approval_id += 1
    wire.setup_authorization()
    assert wire.candidate != original_candidate
    result = wire.execute(directory)
    assert result["registry_persisted"] is result["projection_published"] is True
    assert archive.read_bytes() == raw
    assert [
        json.loads(line)["stage"] for line in journal.read_bytes().splitlines()
    ] == list(tx._STAGES)
    assert [x[0] for x in wire.writes] == ["refs", "projection"]


def test_abandon_refuses_dispatch_intent(env):
    wire, directory = env
    wire.write_fault = "ref-reject"
    with pytest.raises(tx.RolloverReconciliationRequired):
        wire.execute(directory)
    journal = directory / f"rollover-{wire.registry_oid}.jsonl"
    raw = journal.read_bytes()
    assert json.loads(raw.splitlines()[-1])["stage"] == "REF-DISPATCH-INTENT"
    before = wire.git("for-each-ref")
    with pytest.raises(ValueError, match="PREPARED"):
        abandon(wire, directory, raw)
    assert journal.read_bytes() == raw
    assert wire.git("for-each-ref") == before


def test_single_502_after_prepared_finishes_without_second_dispatch(env, monkeypatch):
    wire, directory = env
    journal, failures, sleeps = _fault_after_prepared(
        wire, directory, monkeypatch, persistent=False
    )
    result = wire.execute(directory)
    assert result["registry_persisted"] is result["projection_published"] is True
    assert len(failures) == 1 and sleeps == [2]
    assert [
        json.loads(line)["stage"] for line in journal.read_bytes().splitlines()
    ] == list(tx._STAGES)
    assert [x[0] for x in wire.writes] == ["refs", "projection"]


def test_abandon_rejects_changed_before_observations(env, monkeypatch):
    wire, directory = env
    journal, raw = stop_prepared(wire, directory, monkeypatch)
    with pytest.raises(ValueError, match="exact PREPARED"):
        abandon(wire, directory, raw, expected_journal_sha256="a" * 64)
    with pytest.raises(ValueError, match="record=True"):
        abandon(wire, directory, raw, record=False)
    before = wire.git("for-each-ref")
    old_comment = dict(wire.comment)
    wire.comment["body"] = wire.plan.new_comment_body
    with pytest.raises(ValueError, match="projection differs"):
        abandon(wire, directory, raw)
    wire.comment = old_comment
    assert journal.read_bytes() == raw
    assert wire.git("for-each-ref") == before
    assert not wire.writes
    assert list(directory.iterdir()) == [journal]


def test_abandon_after_main_advance_and_expiry(tmp_path, monkeypatch):
    from tests.tools.test_github_coordination_partial_reconciliation import (
        ReconciliationWire,
    )

    monkeypatch.setattr(tx, "_clock", lambda: NOW)
    monkeypatch.setattr(
        "tools.github_coordination_production_rollover_preview._clock", lambda: NOW
    )
    wire = ReconciliationWire(tmp_path, monkeypatch)
    wire.setup_authorization()
    directory = tmp_path / "journal"
    directory.mkdir(mode=0o700)
    journal, raw = stop_prepared(wire, directory, monkeypatch)
    original_main, current_main = wire.advance_reviewed_main()
    assert original_main != current_main
    monkeypatch.setattr(tx, "_clock", lambda: NOW + timedelta(hours=2))
    before = wire.git("for-each-ref")
    receipt = abandon(wire, directory, raw)
    archive = directory / receipt["archive_name"]
    assert receipt["observed_main_sha"] == current_main
    assert archive.read_bytes() == raw
    assert not journal.exists()
    assert wire.git("for-each-ref") == before
    assert not wire.writes
    # Corruption or misnaming of even a local archived record is not accepted.
    archive.write_bytes(raw + b" ")
    fd = tx._open_journal_directory(directory, exclusive=True)
    try:
        with pytest.raises(ValueError, match="journal"):
            tx._require_no_prior_intent(fd, journal.name, schema=core._SCHEMA)
    finally:
        os.close(fd)
