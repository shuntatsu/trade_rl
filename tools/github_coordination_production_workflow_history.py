"""Owner-authenticated GET-only census for one durable production write lease.

No mutation, dispatch grant, complete historical roster or server clock fence.
This adapter is separate from the disposable rollover transaction.
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from tools.agent_repo.coordination.leases import lease_branch_name
from tools.agent_repo.coordination.registry import REGISTRY_V2
from tools.github_coordination_cooperative_bootstrap import (
    OWNER_ID,
    OWNER_LOGIN,
    OWNER_NODE_ID,
    REGISTRY_PATH,
    REGISTRY_REF,
    REPOSITORY,
    REPOSITORY_ID,
    REPOSITORY_NODE_ID,
)
from tools.github_coordination_cooperative_enrollment import _require_registry_tree
from tools.github_coordination_disposable_e2e import (
    _NoRedirect,
    _reject_duplicate_keys,
    _reject_nonfinite_json_constant,
)
from tools.github_coordination_registry_snapshot import (
    RegistryRefSnapshot,
    _ref_state,
    observe_registry_snapshot,
)
from tools.github_coordination_workflow_history import (
    _FENCE,
    _MAX_ATTEMPTS_PER_RUN,
    observe_fenced_workflow_history,
)
from tools.github_workflow_attempts import _mapping, _positive_int, _sha
from tools.github_workflow_ref_guard import _valid_branch_name

_API = "https://api.github.com"
_REPO_URL = f"{_API}/repos/{REPOSITORY}"
_REGISTRY_SUFFIX = "git/ref/" + REGISTRY_REF.removeprefix("refs/")
_OBJECT = re.compile(r"git/(commits|trees|blobs)/[0-9a-f]{40}")
_RUN = re.compile(
    r"actions/runs/([1-9][0-9]{0,19})(?:/(artifacts|attempts/([1-9][0-9]{0,2})(/jobs)?))?"
)
_MAX_BYTES = 16 * 1024 * 1024
_MAX_TRANSIENT_GET_RETRIES = 8
_MAX_RETRY_AFTER_SECONDS = 10


_MAX_CACHED_BYTES = 64 * 1024 * 1024
_MAX_CACHED_ENTRIES = 512
_ETAG = re.compile(r'(?:W/)?"[!#-~]{1,256}"')


@dataclass
class ConditionalReadStats:
    requests: int = 0
    not_modified: int = 0


def _response_etag(response: Any) -> str | None:
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    rows = headers.get_all("ETag")
    if type(rows) is not list or len(rows) != 1:
        return None
    value = rows[0]
    # Only one syntactically safe opaque tag; never wildcard or tag list.
    if type(value) is not str or _ETAG.fullmatch(value) is None:
        return None
    return value


class _ConditionalReadSession:
    def __init__(self, token: str) -> None:
        self.token_digest = hashlib.sha256(token.encode("ascii")).digest()
        self.entries: OrderedDict[str, tuple[str, bytes]] = OrderedDict()
        self.bytes_used = 0
        self.stats = ConditionalReadStats()

    def require_token(self, token: str) -> None:
        if not hmac.compare_digest(
            self.token_digest, hashlib.sha256(token.encode("ascii")).digest()
        ):
            raise ValueError("conditional read session token differs")

    def forget(self, url: str) -> None:
        old = self.entries.pop(url, None)
        if old is not None:
            self.bytes_used -= len(old[1])

    def remember(self, url: str, etag: str | None, raw: bytes) -> None:
        self.forget(url)
        if etag is None or len(raw) > _MAX_CACHED_BYTES:
            return
        while self.entries and (
            self.bytes_used + len(raw) > _MAX_CACHED_BYTES
            or len(self.entries) >= _MAX_CACHED_ENTRIES
        ):
            self.forget(next(iter(self.entries)))
        self.entries[url] = etag, raw
        self.bytes_used += len(raw)


_CONDITIONAL_SESSION: ContextVar[_ConditionalReadSession | None] = ContextVar(
    "production_conditional_read_session", default=None
)


@contextmanager
def production_conditional_reads(token: str) -> Iterator[ConditionalReadStats]:
    """Opt-in, bounded in-memory server-revalidated GETs for one owner session.

    No response is served without an actual authenticated HTTPS observation.
    The normal route/identity/JSON checks and total request bound still apply.
    Mutable authority endpoints are not conditionally read.
    """
    if (
        type(token) is not str
        or not token
        or any(not 33 <= ord(c) <= 126 for c in token)
    ):
        raise ValueError("conditional read session requires native owner token")
    if _CONDITIONAL_SESSION.get() is not None:
        raise ValueError("nested conditional read sessions are not allowed")
    session = _ConditionalReadSession(token)
    binding = _CONDITIONAL_SESSION.set(session)
    try:
        yield session.stats
    finally:
        session.entries.clear()
        session.bytes_used = 0
        _CONDITIONAL_SESSION.reset(binding)


def _conditional_scope(suffix: str, query: dict[str, str] | None) -> bool:
    # Authority, exact approval/target Issue comments, workflow and refs
    # continue to receive unconditional fresh reads.
    return _OBJECT.fullmatch(suffix) is not None or (
        suffix in ("issues", "issues/comments") and query is not None
    )


class _TransientGetFailure(RuntimeError):
    def __init__(self, delay: int) -> None:
        super().__init__("production history GET failed")
        self.delay = delay


def _transient_get_delay(exc: urllib.error.HTTPError) -> int | None:
    if exc.code not in (502, 503, 504):
        return None
    headers = exc.headers
    values = None if headers is None else headers.get_all("Retry-After")
    if values is None:
        return 2
    if (
        type(values) is not list
        or len(values) != 1
        or type(values[0]) is not str
        or re.fullmatch(r"[0-9]{1,2}", values[0]) is None
        or int(values[0]) > _MAX_RETRY_AFTER_SECONDS
    ):
        return None
    return max(2, int(values[0]))


def _is_transient_connection_failure(exc: BaseException) -> bool:
    """Recognize only transport interruptions for an identical GET retry.

    URLError may carry arbitrary text or permanent TLS/DNS/auth-related errors.
    Do not infer transience from messages, or accept a partial response body.
    """
    if isinstance(exc, urllib.error.HTTPError):
        return False
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(reason, ssl.SSLError):
        return isinstance(reason, ssl.SSLEOFError)
    if isinstance(reason, socket.gaierror):
        return reason.errno == socket.EAI_AGAIN
    return isinstance(
        reason, (TimeoutError, ConnectionError, http.client.IncompleteRead)
    )


def _page(query: dict[str, str] | None, limit: int) -> bool:
    return (
        query is not None
        and query.get("per_page") == "100"
        and query.get("page") in {str(i) for i in range(1, limit + 1)}
    )


class _ProductionHistoryReadApi:
    def __init__(self, token: str, *, branch: str) -> None:
        if (
            type(token) is not str
            or not token
            or any(not 33 <= ord(c) <= 126 for c in token)
        ):
            raise ValueError("a native nonempty single-line owner token is required")
        match = _FENCE.fullmatch(branch) if _valid_branch_name(branch) else None
        if match is None:
            raise ValueError("expected canonical owner lease branch")
        task, epoch, owner = match.groups()
        if (
            owner != OWNER_LOGIN
            or lease_branch_name(task, int(epoch), OWNER_LOGIN) != branch
        ):
            raise ValueError("expected canonical owner lease branch")
        self._token = token
        self._branch = branch
        self._run_attempts: dict[int, int] = {}
        self._transient_get_retries = 0

    def _retry_get_budget(self) -> bool:
        if self._transient_get_retries >= _MAX_TRANSIENT_GET_RETRIES:
            return False
        self._transient_get_retries += 1
        return True

    def _read_response(
        self,
        suffix: str,
        *,
        query: dict[str, str] | None = None,
        owner_identity: bool = False,
    ) -> Any:
        # The retry must use the same query, even if the caller retains
        # a reference to the original mutable dictionary.
        query = dict(query) if type(query) is dict else query
        try:
            return self._read_response_once(
                suffix, query=query, owner_identity=owner_identity
            )
        except _TransientGetFailure as exc:
            if not self._retry_get_budget():
                raise RuntimeError("production history GET failed") from None
            time.sleep(exc.delay)
        return self._read_response_once(
            suffix, query=query, owner_identity=owner_identity
        )

    def _read_response_once(
        self,
        suffix: str,
        *,
        query: dict[str, str] | None = None,
        owner_identity: bool = False,
    ) -> Any:
        if (
            type(suffix) is not str
            or type(owner_identity) is not bool
            or (
                query is not None
                and (
                    type(query) is not dict
                    or any(
                        type(k) is not str or type(v) is not str
                        for k, v in query.items()
                    )
                )
            )
            or (owner_identity and (suffix != "" or query is not None))
            or (not owner_identity and not self._allowed(suffix, query))
        ):
            raise ValueError("production history GET path/query is outside scope")
        url = (
            f"{_API}/user"
            if owner_identity
            else _REPO_URL
            + ("/" + urllib.parse.quote(suffix, safe="/") if suffix else "")
        )
        if query is not None:
            url += "?" + urllib.parse.urlencode(query)
        request = urllib.request.Request(
            url,
            method="GET",
            headers={
                "Authorization": f"Bearer {self._token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "trade-rl-production-workflow-history",
            },
        )
        session = _CONDITIONAL_SESSION.get()
        if session is not None:
            session.require_token(self._token)
        cache = (
            session
            if session is not None and _conditional_scope(suffix, query)
            else None
        )
        previous = cache.entries.get(url) if cache is not None else None
        if previous is not None:
            request.add_header("If-None-Match", previous[0])
        if cache is not None:
            cache.stats.requests += 1
        etag = None
        not_modified = False
        try:
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({}), _NoRedirect()
            )
            with opener.open(request, timeout=30) as response:
                if cache is not None:
                    cache.forget(url)
                if getattr(response, "status", 200) != 200:
                    raise ValueError("unexpected successful HTTP status")
                raw = response.read(_MAX_BYTES + 1)
                etag = _response_etag(response) if cache is not None else None
        except urllib.error.HTTPError as exc:
            try:
                if exc.code != 304:
                    if cache is not None:
                        cache.forget(url)
                    delay = _transient_get_delay(exc)
                    if delay is not None and exc.geturl() == url:
                        raise _TransientGetFailure(delay) from None
                    raise RuntimeError("production history GET failed") from None
                if (
                    previous is None
                    or cache is None
                    or exc.geturl() != url
                    or _response_etag(exc) != previous[0]
                    or exc.read(1) != b""
                ):
                    if cache is not None:
                        cache.forget(url)
                    raise ValueError(
                        "HTTP 304 does not match the exact validated request"
                    ) from None
                etag, raw = previous
                not_modified = True
            finally:
                exc.close()
        except (urllib.error.URLError, OSError, http.client.IncompleteRead) as exc:
            if cache is not None:
                cache.forget(url)
            # Use the existing single-retry and shared request-budget path.
            # A failed stream is discarded; no cached or partial bytes are used.
            if _is_transient_connection_failure(exc):
                raise _TransientGetFailure(2) from None
            raise RuntimeError("production history GET failed") from None
        if not raw or len(raw) > _MAX_BYTES:
            if cache is not None:
                cache.forget(url)
            raise ValueError("production history response empty or oversized")
        try:
            value = json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_nonfinite_json_constant,
            )
        except (UnicodeDecodeError, ValueError, RecursionError):
            if cache is not None:
                cache.forget(url)
            raise ValueError("production history requires strict UTF-8 JSON") from None
        if cache is not None:
            cache.remember(url, etag, raw)
            if not_modified:
                cache.stats.not_modified += 1
        return value

    def _get(
        self,
        suffix: str,
        *,
        query: dict[str, str] | None = None,
        owner_identity: bool = False,
    ) -> dict[str, Any]:
        return _mapping(
            self._read_response(suffix, query=query, owner_identity=owner_identity),
            "production history response",
        )

    def _allowed(self, suffix: str, query: dict[str, str] | None) -> bool:
        if suffix in ("", _REGISTRY_SUFFIX, "git/ref/heads/" + self._branch):
            return query is None
        if _OBJECT.fullmatch(suffix):
            return (
                query == {"recursive": "1"}
                if suffix.startswith("git/trees/")
                else query is None
            )
        if suffix == "actions/runs":
            return (
                _page(query, 10)
                and query is not None
                and set(query) == {"branch", "per_page", "page"}
                and query["branch"] == self._branch
            )
        match = _RUN.fullmatch(suffix)
        if match is None:
            return False
        run_id, subpath, attempt, jobs = match.groups()
        latest = self._run_attempts.get(int(run_id))
        if latest is None:
            return False
        if attempt is not None and int(attempt) > latest:
            return False
        if subpath == "artifacts" or jobs is not None:
            return (
                _page(query, 101)
                and query is not None
                and set(query) == {"per_page", "page"}
            )
        return query is None

    def _request_json(
        self, method: str, suffix: str, *, query: dict[str, str] | None = None
    ) -> dict[str, Any]:
        if type(method) is not str or method != "GET":
            raise ValueError("production history transport permits only GET")
        result = self._get(suffix, query=query)
        if suffix == "actions/runs":
            rows = result.get("workflow_runs")
            if type(rows) is not list or len(rows) > 100:
                raise ValueError("production history run page malformed")
            if query is not None and query["page"] == "1":
                self._run_attempts.clear()
            for raw in rows:
                row = _mapping(raw, "listed run")
                run_id = _positive_int(row.get("id"), "run ID")
                attempt = _positive_int(row.get("run_attempt"), "latest attempt")
                if (
                    run_id in self._run_attempts
                    or run_id >= 10**20
                    or attempt > _MAX_ATTEMPTS_PER_RUN
                    or row.get("head_branch") != self._branch
                ):
                    raise ValueError("production history listed run fence differs")
                self._run_attempts[run_id] = attempt
        return result

    def identity(self) -> None:
        user = self._get("", owner_identity=True)
        repo = self._request_json("GET", "")
        owner = _mapping(repo.get("owner"), "repository owner")
        permissions = _mapping(repo.get("permissions"), "repository permissions")
        for value in (user, owner):
            if (
                _positive_int(value.get("id"), "owner ID") != OWNER_ID
                or value.get("node_id") != OWNER_NODE_ID
                or value.get("login") != OWNER_LOGIN
                or value.get("type") != "User"
            ):
                raise ValueError("production history owner identity differs")
        if (
            _positive_int(repo.get("id"), "repository ID") != REPOSITORY_ID
            or repo.get("node_id") != REPOSITORY_NODE_ID
            or repo.get("full_name") != REPOSITORY
            or repo.get("default_branch") != "main"
            or repo.get("fork") is not False
            or repo.get("archived") is not False
            or repo.get("disabled") is not False
            or any(permissions.get(k) is not True for k in ("admin", "pull", "push"))
        ):
            raise ValueError(
                "production history repository identity or permissions differ"
            )


def observe_production_workflow_history(
    token: str,
    *,
    task_id: str,
    epoch: int,
    expected_registry_oid: str,
    expected_head_sha: str,
) -> dict[str, Any]:
    """Read one exact registered owner lease and all its visible workflow history.

    The token is provided explicitly by a trusted owner process. Read the
    canonical v2 registry before and after the bounded census. Do not infer
    absent/deleted historical data, atomic freshness, expiry or write authority.
    """
    oid = _sha(expected_registry_oid, "expected registry OID")
    head = _sha(expected_head_sha, "expected lease HEAD")
    if type(epoch) is not int or not 1 <= epoch < 10**19:
        raise ValueError("expected bounded positive lease epoch")
    branch = lease_branch_name(task_id, epoch, OWNER_LOGIN)
    api = _ProductionHistoryReadApi(token, branch=branch)

    def registry() -> RegistryRefSnapshot:
        if _ref_state(api, REGISTRY_REF) != oid:
            raise ValueError("production history registry ref differs from pin")
        snapshot = observe_registry_snapshot(
            api,
            expected_repository=REPOSITORY,
            ref_name=REGISTRY_REF,
            registry_path=REGISTRY_PATH,
            expected_repository_identity=(REPOSITORY_ID, REPOSITORY_NODE_ID),
        )
        if snapshot.ref_oid != oid or snapshot.registry.schema_version != REGISTRY_V2:
            raise ValueError("production history requires pinned v2 registry")
        _require_registry_tree(api, oid, snapshot.registry.canonical_bytes())
        return snapshot

    api.identity()
    before = registry()
    matches = [e for e in before.registry.entries if e.status.task_id == task_id]
    if len(matches) != 1:
        raise ValueError("production history Task missing or ambiguous")
    entry = matches[0]
    status = entry.status
    timing = entry.lease_timing
    if (
        status.owner != OWNER_LOGIN
        or status.lease_epoch != epoch
        or status.lease_branch != branch
        or status.head_sha != head
        or timing is None
    ):
        raise ValueError("production history durable lease fence differs")
    result = observe_fenced_workflow_history(
        api,
        repository=REPOSITORY,
        repository_id=REPOSITORY_ID,
        repository_node_id=REPOSITORY_NODE_ID,
        branch=branch,
        head_sha=head,
    )
    if registry() != before:
        raise ValueError("production history registry changed")
    api.identity()
    if (
        _ref_state(api, REGISTRY_REF) != oid
        or _ref_state(api, "refs/heads/" + branch) != head
    ):
        raise ValueError("production history final ref pins differ")
    return {
        **result,
        "registry_ref_oid": oid,
        "registry_digest": before.registry_digest,
        "task_id": task_id,
        "lease_epoch": epoch,
        "lease_expires_us": timing.expires_us,
        "authenticated_owner_id": OWNER_ID,
        "owner_identity_double_read": True,
        "registry_source_double_read": True,
        "production_dispatch_authorized": False,
    }


__all__ = [
    "ConditionalReadStats",
    "observe_production_workflow_history",
    "production_conditional_reads",
]
