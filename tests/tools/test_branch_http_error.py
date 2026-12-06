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
