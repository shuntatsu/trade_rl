"""Authenticated ETag revalidation is never an offline freshness substitute."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from email.message import Message

import pytest

from tools import github_coordination_production_workflow_history as history
from tools.github_coordination_production_rollover_preview import (
    _ProductionRolloverReadApi,
)

TOKEN = "synthetic-only"
BRANCH = "agent/test-etag/e0001-shuntatsu"
OBJECT = "git/commits/" + "a" * 40


def response(value, etag='"v1"'):
    result = io.BytesIO(json.dumps(value).encode())
    result.headers = Message()
    if etag is not None:
        result.headers["ETag"] = etag
    return result


class Wire:
    def __init__(self, monkeypatch):
        self.requests = []
        self.value = {"n": 1}
        self.etag = '"v1"'
        self.error = None
        self.force_304 = False
        monkeypatch.setattr(urllib.request, "build_opener", lambda *h: self)

    def open(self, req, timeout):
        assert timeout == 30 and req.get_method() == "GET"
        self.requests.append(
            (
                req.full_url,
                req.get_header("If-none-match"),
                req.get_header("Authorization"),
            )
        )
        if self.error is not None:
            raise urllib.error.HTTPError(
                req.full_url, self.error, "synthetic", Message(), io.BytesIO()
            )
        if self.force_304 or (
            self.etag is not None and req.get_header("If-none-match") == self.etag
        ):
            headers = Message()
            if self.etag is not None:
                headers["ETag"] = self.etag
            raise urllib.error.HTTPError(
                req.full_url, 304, "synthetic", headers, io.BytesIO()
            )
        return response(self.value, self.etag)


def test_conditional_revalidation_checks_actual_server_and_returns_fresh_parse(
    monkeypatch,
):
    wire = Wire(monkeypatch)
    api = _ProductionRolloverReadApi(TOKEN, branch=BRANCH)
    with history.production_conditional_reads(TOKEN) as stats:
        result = api._request_json("GET", OBJECT)
        assert result == {"n": 1}
        result["n"] = 99
        other = _ProductionRolloverReadApi(TOKEN, branch=BRANCH)
        assert other._request_json("GET", OBJECT) == {"n": 1}
        wire.value = {"n": 2}
        wire.etag = 'W/"v2"'
        assert api._request_json("GET", OBJECT) == {"n": 2}
        assert api._request_json("GET", OBJECT) == {"n": 2}
        assert stats.requests == 4 and stats.not_modified == 2
        assert [r[1] for r in wire.requests] == [None, '"v1"', '"v1"', 'W/"v2"']
    assert api._request_json("GET", OBJECT) == {"n": 2}
    assert wire.requests[-1][1] is None


@pytest.mark.parametrize("code", [401, 403, 404, 429, 500])
def test_http_failure_never_serves_cached_body(monkeypatch, code):
    wire = Wire(monkeypatch)
    api = _ProductionRolloverReadApi(TOKEN, branch=BRANCH)
    with history.production_conditional_reads(TOKEN):
        api._request_json("GET", OBJECT)
        wire.error = code
        with pytest.raises(RuntimeError):
            api._request_json("GET", OBJECT)
        assert len(wire.requests) == 2


def test_unsolicited_or_mismatched_304_fails_closed(monkeypatch):
    wire = Wire(monkeypatch)
    api = _ProductionRolloverReadApi(TOKEN, branch=BRANCH)
    with history.production_conditional_reads(TOKEN):
        wire.force_304 = True
        with pytest.raises(ValueError, match="304"):
            api._request_json("GET", OBJECT)
        wire.force_304 = False
        api._request_json("GET", OBJECT)
        wire.force_304 = True
        wire.etag = '"different"'
        with pytest.raises(ValueError, match="304"):
            api._request_json("GET", OBJECT)


@pytest.mark.parametrize("etag", [None, "*", '"a", "b"', "unquoted"])
def test_unusable_validator_never_sent(monkeypatch, etag):
    wire = Wire(monkeypatch)
    wire.etag = etag
    api = _ProductionRolloverReadApi(TOKEN, branch=BRANCH)
    with history.production_conditional_reads(TOKEN):
        api._request_json("GET", OBJECT)
        api._request_json("GET", OBJECT)
    assert [r[1] for r in wire.requests] == [None, None]


@pytest.mark.parametrize(
    "suffix,query",
    [
        ("", None),
        ("git/ref/heads/" + BRANCH, None),
        ("issues/1717/comments", {"per_page": "100", "page": "1"}),
        ("actions/runs", {"per_page": "100", "page": "1"}),
    ],
)
def test_authority_scope_not_cacheable(suffix, query):
    assert not history._conditional_scope(suffix, query)


def test_other_session_identity_refused():
    with history.production_conditional_reads(TOKEN):
        session = history._CONDITIONAL_SESSION.get()
        assert session is not None
        with pytest.raises(ValueError):
            session.require_token("synthetic-other")


def test_exact_page_scope_and_eviction(monkeypatch):
    wire = Wire(monkeypatch)
    monkeypatch.setattr(history, "_MAX_CACHED_ENTRIES", 1)
    session = history._ConditionalReadSession(TOKEN)
    session.remember("page=1", '"v1"', b"[]")
    session.remember("page=2", '"v1"', b"[]")
    assert list(session.entries) == ["page=2"]
    assert session.bytes_used == 2
    session.forget("page=2")
    assert session.bytes_used == 0
    assert wire.requests == []


def test_no_nested_context_and_cache_cleared_on_error(monkeypatch):
    wire = Wire(monkeypatch)
    api = _ProductionRolloverReadApi(TOKEN, branch=BRANCH)
    with pytest.raises(RuntimeError, match="abort"):
        with history.production_conditional_reads(TOKEN):
            api._request_json("GET", OBJECT)
            with pytest.raises(ValueError, match="nested"):
                with history.production_conditional_reads(TOKEN):
                    pass
            raise RuntimeError("abort")
    with history.production_conditional_reads(TOKEN):
        api._request_json("GET", OBJECT)
    assert [x[1] for x in wire.requests] == [None, None]


def test_failed_full_response_cannot_leave_old_validator(monkeypatch):
    wire = Wire(monkeypatch)
    api = _ProductionRolloverReadApi(TOKEN, branch=BRANCH)
    with history.production_conditional_reads(TOKEN):
        assert api._request_json("GET", OBJECT) == {"n": 1}
        wire.etag = '"new"'
        bad = response({"n": 2}, wire.etag)
        bad.seek(0)
        bad.truncate()
        bad.write(b'{"n":1,"n":2}')
        bad.seek(0)
        with monkeypatch.context() as mp:
            mp.setattr(wire, "open", lambda *args, **kwargs: bad)
            with pytest.raises(ValueError, match="strict"):
                api._request_json("GET", OBJECT)
        wire.etag = '"v1"'
        wire.force_304 = True
        with pytest.raises(ValueError, match="304"):
            api._request_json("GET", OBJECT)
        assert wire.requests[-1][1] is None
