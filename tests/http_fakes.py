"""Scripted HTTP answers, played below ``requests`` so the real transport is exercised."""

from __future__ import annotations

import io
import json
from typing import Any

import requests
from requests.adapters import BaseAdapter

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
