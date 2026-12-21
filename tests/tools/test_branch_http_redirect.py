"""Real loopback HTTP transport checks; no GitHub credential or remote access."""

from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from tools.branch_hygiene import GitHubApi


@contextmanager
def _server(handler: type[BaseHTTPRequestHandler]) -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.parametrize("status", [200, 301, 302, 303, 307, 308])
def test_api_does_not_follow_redirect(
    status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    observed: list[tuple[str, str | None]] = []
    payload = b'{"default_branch":"main","full_name":"shuntatsu/trade_rl"}'

    class Target(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            observed.append(("target", self.headers.get("Authorization")))
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with _server(Target) as target:

        class Origin(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                observed.append(("origin", self.headers.get("Authorization")))
                self.send_response(status)
                if status != 200:
                    self.send_header("Location", target + "/unexpected")
                body = payload if status == 200 else b""
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with _server(Origin) as origin:
            api = GitHubApi(
                repository="shuntatsu/trade_rl", token="synthetic", api_url=origin
            )
            if status == 200:
                assert api.repository_default_branch() == "main"
            else:
                error = None
                try:
                    api.repository_default_branch()
                except RuntimeError as exc:
                    error = exc

    assert observed == [("origin", "Bearer synthetic")]
    if status != 200:
        assert error is not None and f"HTTP {status}" in str(error)
