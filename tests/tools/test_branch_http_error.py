"""HTTP error handling checks using only synthetic response bodies."""

import io
import traceback
import urllib.error
import urllib.request

import pytest

from tools.branch_hygiene import GitHubApi


class _TrackedBody(io.BytesIO):
    def __init__(self) -> None:
        super().__init__(b"synthetic diagnostic payload")
        self.read_calls = 0

    def read(self, size: int = -1) -> bytes:
        self.read_calls += 1
        return super().read(size)


@pytest.mark.parametrize(
    "invariant", ["no-read", "no-body", "closed", "status", "no-reason"]
)
def test_http_error_response_boundary(
    monkeypatch: pytest.MonkeyPatch, invariant: str
) -> None:
    body = _TrackedBody()
    failure = urllib.error.HTTPError(
        "https://api.github.test/repos/owner/repo",
        403,
        "synthetic reason phrase",
        {},
        body,
    )

    class Opener:
        def open(self, *args: object, **kwargs: object) -> None:
            raise failure

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: Opener())
    api = GitHubApi(
        repository="owner/repo", token="synthetic", api_url="https://api.github.test"
    )
    try:
        with pytest.raises(RuntimeError) as caught:
            api.repository_default_branch()
        if invariant == "no-read":
            assert body.read_calls == 0
        elif invariant == "no-body":
            assert "synthetic diagnostic payload" not in str(caught.value)
        elif invariant == "closed":
            assert body.closed
        elif invariant == "status":
            assert "HTTP 403" in str(caught.value)
        else:
            assert "synthetic reason phrase" not in "".join(
                traceback.format_exception(caught.value)
            )
    finally:
        body.close()


class _UnreadableBody(io.BytesIO):
    """Every byte-access API is a failing oracle, even if the caller discards it."""

    def __init__(self, close_error: BaseException | None = None) -> None:
        super().__init__(b"synthetic diagnostic payload")
        self.attempts = 0
        self.close_calls = 0
        self.close_error = close_error

    def _deny_read(self, *args: object, **kwargs: object) -> bytes:
        self.attempts += 1
        raise AssertionError("unexpected response body access")

    read = read1 = readinto = readinto1 = readline = readlines = _deny_read
    getvalue = getbuffer = __iter__ = __next__ = _deny_read

    def close(self) -> None:
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error
        super().close()


@pytest.mark.parametrize(
    "read_method",
    [
        "read",
        "read1",
        "readinto",
        "readinto1",
        "readline",
        "readlines",
        "getvalue",
        "getbuffer",
        "__iter__",
        "__next__",
    ],
)
def test_no_read_oracle_detects_alternative_access(read_method: str) -> None:
    body = _UnreadableBody()
    try:
        with pytest.raises(AssertionError, match="unexpected response body access"):
            getattr(body, read_method)()
        assert body.attempts == 1
    finally:
        body.close()


@pytest.mark.parametrize("close_error_type", [None, OSError, ValueError, RuntimeError])
def test_http_error_cleanup_preserves_sanitized_failure(
    monkeypatch: pytest.MonkeyPatch, close_error_type: type[Exception] | None
) -> None:
    close_error = (
        None
        if close_error_type is None
        else close_error_type("synthetic cleanup failure")
    )
    body = _UnreadableBody(close_error)
    failure = urllib.error.HTTPError(
        "https://api.github.test/repos/owner/repo",
        403,
        "synthetic reason phrase",
        {},
        body,
    )

    class Opener:
        def open(self, *args: object, **kwargs: object) -> None:
            raise failure

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: Opener())
    api = GitHubApi(
        repository="owner/repo", token="synthetic", api_url="https://api.github.test"
    )
    try:
        with pytest.raises(RuntimeError, match="HTTP 403") as caught:
            api.repository_default_branch()
        assert body.attempts == 0
        assert body.close_calls == 1
        if close_error_type is None:
            assert body.closed
        diagnostics = str(caught.value) + "".join(
            traceback.format_exception(caught.value)
        )
        for marker in (
            "synthetic diagnostic payload",
            "synthetic reason phrase",
            "synthetic cleanup failure",
        ):
            assert marker not in diagnostics
    finally:
        body.close_error = None
        io.BytesIO.close(body)


@pytest.mark.parametrize("control_error", [KeyboardInterrupt, SystemExit])
def test_http_error_cleanup_does_not_swallow_process_control(
    monkeypatch: pytest.MonkeyPatch, control_error: type[BaseException]
) -> None:
    body = _UnreadableBody(control_error())
    failure = urllib.error.HTTPError(
        "https://api.github.test/repos/owner/repo", 403, "synthetic", {}, body
    )

    class Opener:
        def open(self, *args: object, **kwargs: object) -> None:
            raise failure

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: Opener())
    api = GitHubApi(
        repository="owner/repo", token="synthetic", api_url="https://api.github.test"
    )
    try:
        with pytest.raises(control_error):
            api.repository_default_branch()
        assert body.attempts == 0
        assert body.close_calls == 1
    finally:
        body.close_error = None
        io.BytesIO.close(body)
