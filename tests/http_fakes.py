"""Scripted HTTP answers, played below ``requests`` so the real transport is exercised.

``Playback`` goes one step further: it is a real server, for answers that were recorded.
"""

from __future__ import annotations

import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import requests
from requests.adapters import BaseAdapter

from devtool.interfaces import ChatRequest, ILanguageModel
from devtool.utils.http_transport import HttpTransport


class Raw(io.BytesIO):
    """A response body that can fail partway, like a dropped connection."""

    def __init__(self, body: bytes, error: Exception | None = None):
        super().__init__(body)
        self._error = error

    def stream(self, amount: int, decode_content: bool = False):
        while chunk := self.read(amount):
            yield chunk
        if self._error:
            raise self._error


def reply(
    status: int = 200,
    body: Any = b"{}",
    headers: dict[str, str] | None = None,
    error: Exception | None = None,
) -> requests.Response:
    """Build a response. A body that is not bytes is sent as JSON."""
    response = requests.Response()
    response.status_code = status
    response.headers.update(headers or {})
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    response.raw = Raw(raw, error)
    return response


class ScriptedAdapter(BaseAdapter):
    """Plays back replies in order, recording what would have been sent."""

    def __init__(self, *script: requests.Response | Exception):
        super().__init__()
        self.script = list(script)
        self.sent: list[tuple[requests.PreparedRequest, dict[str, Any]]] = []

    def send(self, request, **kwargs):
        self.sent.append((request, kwargs))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        step.request, step.url = request, request.url
        return step

    def close(self):
        pass

    def payload(self, index: int = -1) -> dict[str, Any]:
        """Return the JSON body of one recorded request, the last one by default."""
        body = self.sent[index][0].body
        assert body is not None
        return json.loads(body)


def make(*script: Any, url: str = "http://localhost:11434", **kwargs: Any):
    """Return (transport, adapter, list of waits)."""
    adapter = ScriptedAdapter(*script)
    session = requests.Session()
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    waits: list[float] = []
    transport = HttpTransport(
        url,
        provider_name="work",
        model="m1",
        session=session,
        sleep=waits.append,
        **kwargs,
    )
    return transport, adapter, waits


def refused() -> Exception:
    """Return the error of a server that is not running."""
    return requests.ConnectionError("refused")


# ── Recorded answers ─────────────────────────────────────────────────────────


def read_answer(file: Path, *, cut: bool = False) -> bytes:
    """Return the bytes that a server sent, from what ``curl -i`` shows of them.

    Args:
        file: The status, the headers, an empty line, and the body.
        cut: Leave out the second half of a stream, as if the connection was lost.
    """
    head, _, body = file.read_text(encoding="utf-8").partition("\n\n")
    content, headers = body.encode(), head.split("\n")
    if "Transfer-Encoding: chunked" in headers:
        lines = content.splitlines(keepends=True)
        sent = lines[: len(lines) // 2] if cut else [*lines, b""]
        content = b"".join(b"%x\r\n%s\r\n" % (len(line), line) for line in sent)
    else:
        headers.append(f"Content-Length: {len(content)}")
    return "\r\n".join([*headers, "", ""]).encode() + content


class _Player(BaseHTTPRequestHandler):
    server: Playback

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.asked.append((self.path, dict(self.headers), json.loads(body)))
        if self.path == self.server.path:
            self.wfile.write(self.server.answer)
        else:
            self.send_error(404)

    def log_message(self, *args: Any) -> None:
        """Keep the output of the tests clean."""


class Playback(HTTPServer):
    """A server on this machine that gives the same answer to every request.

    ``path`` is the only address that it knows. ``asked`` has the path, the headers and
    the payload of each request.
    """

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Player)
        self.url = f"http://127.0.0.1:{self.server_port}"
        self.path, self.answer = "", b""
        self.asked: list[tuple[str, dict[str, str], dict[str, Any]]] = []


def send(llm: ILanguageModel, request: ChatRequest, stream: bool) -> None:
    """Ask *llm*, and wait until the whole answer is here."""
    if stream:
        list(llm.stream_events(request))
    else:
        llm.complete(request)
