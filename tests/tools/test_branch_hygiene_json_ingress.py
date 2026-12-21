"""Raw REST JSON admission must not silently overwrite material identities."""

from __future__ import annotations

import io
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from tools.branch_hygiene import BranchInfo, GitHubApi, OpenPullRequestRefs

SHA = "a" * 40
BASE = "b" * 40
REPO = "shuntatsu/trade_rl"


def _api(monkeypatch: pytest.MonkeyPatch, raw: bytes) -> GitHubApi:
    api = GitHubApi(
        repository=REPO, token="synthetic", api_url="https://github.invalid"
    )
    monkeypatch.setattr(
        "tools.branch_hygiene.urllib.request.build_opener",
        lambda *_: SimpleNamespace(open=lambda *a, **kw: io.BytesIO(raw)),
    )
    return api


@pytest.mark.parametrize(
    "raw",
    [
        f'[{{"name":"fix/source","commit":{{"sha":"{SHA}"}},"protected":true,"protected":false}}]',
        f'[{{"name":"fix/source","commit":{{"sha":"{BASE}","sha":"{SHA}"}},"protected":false}}]',
        f'[{{"name":"fix/source","name":"fix/source","commit":{{"sha":"{SHA}"}},"protected":false}}]',
    ],
)
def test_branch_raw_json_duplicate_identity_refuses(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    with pytest.raises(RuntimeError, match="response JSON is malformed"):
        _api(monkeypatch, raw.encode()).branches()


def test_open_pr_raw_json_duplicate_repo_cannot_hide_local_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = (
        f'[{{"number":1,"state":"open","head":{{"ref":"fix/source","sha":"{SHA}",'
        f'"repo":{{"full_name":"{REPO}","full_name":"other/repo"}}}},'
        f'"base":{{"ref":"main","sha":"{BASE}","repo":{{"full_name":"{REPO}"}}}}}}]'
    )
    with pytest.raises(RuntimeError, match="response JSON is malformed"):
        _api(monkeypatch, raw.encode()).open_pull_request_refs()


def test_closed_pr_raw_json_duplicate_merge_timestamp_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = (
        f'[{{"number":1,"state":"closed","merged_at":null,'
        f'"merged_at":"2026-12-21T00:00:00Z",'
        f'"head":{{"ref":"fix/source","sha":"{SHA}","repo":{{"full_name":"{REPO}"}}}},'
        f'"base":{{"ref":"main","repo":{{"full_name":"{REPO}"}}}}}}]'
    )
    with pytest.raises(RuntimeError, match="response JSON is malformed"):
        _api(monkeypatch, raw.encode()).merged_pr_source_refs()


def test_workflow_raw_json_duplicate_count_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = b'{"total_count":1,"total_count":0,"workflow_runs":[]}'
    with pytest.raises(RuntimeError, match="response JSON is malformed"):
        _api(monkeypatch, raw).active_workflow_branch_names()


@pytest.mark.parametrize(
    "raw",
    [
        b'{"extra":NaN}',
        b'{"extra":Infinity}',
        b'{"extra":-Infinity}',
        b'{"secret":',
        b'{"secret":"\xff"}',
    ],
)
def test_malformed_json_response_refuses_without_payload_diagnostic(
    monkeypatch: pytest.MonkeyPatch, raw: bytes
) -> None:
    with pytest.raises(RuntimeError, match="response JSON is malformed") as error:
        _api(monkeypatch, raw)._request_json("GET", "branches")
    assert str(error.value) == "GitHub API GET branches response JSON is malformed"
    assert error.value.__suppress_context__ is True


def test_valid_branch_and_open_pr_raw_json_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = f'[{{"name":"fix/日本語","commit":{{"sha":"{SHA}"}},"protected":false}}]'
    assert _api(monkeypatch, raw.encode()).branches() == (
        BranchInfo("fix/日本語", SHA, False),
    )
    raw = (
        f'[{{"number":1,"state":"open","head":{{"ref":"fix/source","sha":"{SHA}",'
        f'"repo":{{"full_name":"{REPO}"}}}},'
        f'"base":{{"ref":"main","sha":"{BASE}","repo":{{"full_name":"{REPO}"}}}}}}]'
    )
    assert _api(monkeypatch, raw.encode()).open_pull_request_refs() == (
        OpenPullRequestRefs("fix/source", SHA, "main", BASE),
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (b"", None),
        (b"null", None),
        (b'{"extra":[1,true,null,"x"]}', {"extra": [1, True, None, "x"]}),
    ],
)
def test_valid_json_response_control(
    monkeypatch: pytest.MonkeyPatch, raw: bytes, expected: Any
) -> None:
    assert _api(monkeypatch, raw)._request_json("GET", "branches") == expected


def test_excessive_json_nesting_refuses_without_payload_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    depth = max(10000, sys.getrecursionlimit() + 100)
    raw = b"[" * depth + b"0" + b"]" * depth
    with pytest.raises(RuntimeError, match="response JSON is malformed") as error:
        _api(monkeypatch, raw)._request_json("GET", "branches")
    assert str(error.value) == "GitHub API GET branches response JSON is malformed"
    assert error.value.__suppress_context__ is True


@pytest.mark.parametrize("raw", [b"", b"null"])
def test_missing_branch_roster_is_not_an_empty_roster(
    monkeypatch: pytest.MonkeyPatch, raw: bytes
) -> None:
    with pytest.raises(RuntimeError, match="did not return a list"):
        _api(monkeypatch, raw).branches()


def test_unicode_escaped_duplicate_key_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = b'{"name":"first","' + bytes([92]) + b'u006eame":"second"}'
    with pytest.raises(RuntimeError, match="response JSON is malformed"):
        _api(monkeypatch, raw)._request_json("GET", "branches")


@pytest.mark.parametrize(
    "raw",
    [
        b'{"extra":1e309}',
        b'{"extra":-1e309}',
        b'{"extra":[{"value":9.99e999}]}',
    ],
)
def test_float_overflow_response_refuses_without_payload_diagnostic(
    monkeypatch: pytest.MonkeyPatch, raw: bytes
) -> None:
    with pytest.raises(RuntimeError, match="response JSON is malformed") as error:
        _api(monkeypatch, raw)._request_json("GET", "branches")
    assert str(error.value) == "GitHub API GET branches response JSON is malformed"
    assert error.value.__suppress_context__ is True


def test_overflow_in_unused_branch_metadata_is_not_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = (
        f'[{{"name":"fix/source","commit":{{"sha":"{SHA}"}},'
        '"protected":false,"extra":1e309}]'
    )
    with pytest.raises(RuntimeError, match="response JSON is malformed"):
        _api(monkeypatch, raw.encode()).branches()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (b'{"extra":1.25e2}', {"extra": 125.0}),
        (
            b'{"extra":[-1.5e-3,1.7976931348623157e308]}',
            {"extra": [-0.0015, 1.7976931348623157e308]},
        ),
    ],
)
def test_finite_json_float_controls(
    monkeypatch: pytest.MonkeyPatch, raw: bytes, expected: Any
) -> None:
    assert _api(monkeypatch, raw)._request_json("GET", "branches") == expected


@pytest.mark.parametrize(
    "raw",
    [
        b'{"default_branch":"main"}',
        b'{"default_branch":"main","full_name":null}',
        b'{"default_branch":"main","full_name":7}',
        b'{"default_branch":"main","full_name":"other/repo"}',
        b'{"default_branch":"main","full_name":"shuntatsu/trade_rl "}',
        b'{"default_branch":"main","full_name":"shuntatsu//trade_rl"}',
    ],
)
def test_repository_default_branch_rejects_crosswired_metadata(
    monkeypatch: pytest.MonkeyPatch, raw: bytes
) -> None:
    with pytest.raises(RuntimeError, match="repository metadata identity differs"):
        _api(monkeypatch, raw).repository_default_branch()


@pytest.mark.parametrize("name", ["shuntatsu/trade_rl", "SHUNTATSU/Trade_RL"])
def test_repository_default_branch_accepts_bound_metadata(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    raw = f'{{"default_branch":"main","full_name":"{name}"}}'.encode()
    assert _api(monkeypatch, raw).repository_default_branch() == "main"


@pytest.mark.parametrize(
    "name",
    [
        "\u017fhuntatsu/trade_rl",
        " shuntatsu/trade_rl",
        "shuntatsu/.",
        "shuntatsu/..",
        "shuntatsu/trade_rl/extra",
    ],
)
def test_repository_metadata_rejects_path_and_unicode_aliases(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    raw = f'{{"default_branch":"main","full_name":"{name}"}}'.encode()
    with pytest.raises(RuntimeError, match="^repository metadata identity differs$"):
        _api(monkeypatch, raw).repository_default_branch()
