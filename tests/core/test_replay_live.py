"""scripts/replay_live.py must not report success for something it did not test. No server or engine is used."""

from __future__ import annotations

import json
import runpy
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from canitoolcall.probe import ProbeRequestError

live = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts" / "replay_live.py"))


@pytest.fixture
def server() -> Iterator[tuple[str, list[str]]]:
    """A loopback server that redirects ``/away/...`` and records every request line."""
    seen: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            seen.append(self.requestline)
            self.rfile.read(int(self.headers["Content-Length"]))
            if self.path.startswith("/away"):
                self.send_response(302)
                self.send_header("Location", "/elsewhere")
            else:
                self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            seen.append(self.requestline)
            self.send_error(404)

        def log_message(self, *args: object) -> None: ...

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", seen
    httpd.shutdown()
    httpd.server_close()


def _main(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["replay_live.py", "vllm", *args])
    live["main"]()


def test_no_captures_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit, match="2"):
        _main(monkeypatch, "--replay-only", "--out", str(tmp_path / "typo"))
    assert "no captures" in capsys.readouterr().err


def test_old_captures_are_not_mixed_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "single").mkdir()
    with pytest.raises(SystemExit, match="2"):
        _main(monkeypatch, "--out", str(tmp_path))
    assert "not empty" in capsys.readouterr().err


def test_requests_ignore_proxies_and_redirects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server: tuple[str, list[str]]
) -> None:
    url, seen = server
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")  # nothing listens there
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    live["capture"](url, "m", "single", False, tmp_path)
    assert json.loads((tmp_path / "single" / "request.json").read_text(encoding="utf-8"))["model"] == "m"
    with pytest.raises(ProbeRequestError, match="not followed"):
        live["capture"](f"{url}/away", "m", "single", False, tmp_path)
    assert seen == ["POST /v1/chat/completions HTTP/1.1", "POST /away/v1/chat/completions HTTP/1.1"]


def test_another_server_version_is_noticed() -> None:
    assert live["other_version"](("your server runs 0.34.0, this replay ran 0.35.0: parsers may differ",))
    assert not live["other_version"](("only the first choice is replayed",))
