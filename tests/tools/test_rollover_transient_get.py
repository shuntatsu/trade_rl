"""Retry only bounded authenticated GET exchanges, never a mutation."""

import io
import urllib.error
from email.message import Message
from types import SimpleNamespace

import pytest

from tests.tools.test_production_conditional_reads import BRANCH, OBJECT, TOKEN, Wire
from tools import github_coordination_cooperative_rollover_http as http
from tools import github_coordination_production_workflow_history as history
from tools.github_coordination_production_rollover_preview import (
    _ProductionRolloverReadApi,
)


def test_502_retries_same_get_without_reusing_failed_validator(monkeypatch):
    wire = Wire(monkeypatch)
    api = _ProductionRolloverReadApi(TOKEN, branch=BRANCH)
    original = wire.open
    sleeps = []
    monkeypatch.setattr(history, "time", SimpleNamespace(sleep=sleeps.append))
    with history.production_conditional_reads(TOKEN) as stats:
        assert api._request_json("GET", OBJECT) == {"n": 1}

        def once(req, timeout):
            wire.open = original
            wire.error = 502
            try:
                return original(req, timeout)
            finally:
                wire.error = None
                wire.value = {"n": 2}
                wire.etag = '"v2"'

        wire.open = once
        assert api._request_json("GET", OBJECT) == {"n": 2}
        assert stats.requests == 3
        assert stats.not_modified == 0
        assert [x[1] for x in wire.requests] == [None, '"v1"', None]
    assert sleeps == [2]
    assert len({x[0] for x in wire.requests}) == 1


@pytest.mark.parametrize("code", [502, 503, 504])
def test_persistent_transient_failure_has_one_retry(monkeypatch, code):
    wire = Wire(monkeypatch)
    wire.error = code
    sleeps = []
    monkeypatch.setattr(history, "time", SimpleNamespace(sleep=sleeps.append))
    api = _ProductionRolloverReadApi(TOKEN, branch=BRANCH)
    with pytest.raises(RuntimeError):
        api._request_json("GET", OBJECT)
    assert len(wire.requests) == 2
    assert sleeps == [2]


def test_retry_is_charged_to_writer_request_cap(monkeypatch):
    wire = Wire(monkeypatch)
    wire.error = 502
    sleeps = []
    monkeypatch.setattr(history, "time", SimpleNamespace(sleep=sleeps.append))
    monkeypatch.setattr(http, "_MAX_REQUESTS", 1)
    api = http._WriterApi(TOKEN, task_id="test-etag", epoch=1)
    with pytest.raises(RuntimeError, match="request bound"):
        api._request_json("GET", OBJECT)
    assert len(wire.requests) == 1
    assert not sleeps


@pytest.mark.parametrize("retry_after", ["999", "bad"])
def test_retry_after_outside_bound_refuses(monkeypatch, retry_after):
    wire = Wire(monkeypatch)
    calls = []

    def unavailable(req, timeout):
        calls.append(req.full_url)
        h = Message()
        h["Retry-After"] = retry_after
        raise urllib.error.HTTPError(req.full_url, 503, "unavailable", h, io.BytesIO())

    wire.open = unavailable
    api = _ProductionRolloverReadApi(TOKEN, branch=BRANCH)
    with pytest.raises(RuntimeError):
        api._request_json("GET", OBJECT)
    assert len(calls) == 1
