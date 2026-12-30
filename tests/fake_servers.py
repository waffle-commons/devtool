"""Real servers on 127.0.0.1, for the code that looks for servers and their models."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class FakeServer:
    """Gives the answers that it has, and remembers what it was asked.

    Args:
        answers: The body for each request, as in ``{"GET /v1/models": …}``. A body that
            is not bytes is sent as JSON, and a pair is a status and a body.
    """

    def __init__(self, answers: Mapping[str, Any]) -> None:
        self.answers = dict(answers)
        self.asked: list[str] = []
        self.keys: list[str | None] = []
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                request = f"{self.command} {self.path}"
                outer.asked.append(request)
                outer.keys.append(self.headers.get("Authorization"))
                answer = outer.answers.get(request, (404, {"error": "not found"}))
                status, body = answer if isinstance(answer, tuple) else (200, answer)
                raw = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_POST = do_GET

            def log_message(self, format: str, *args: Any) -> None:
                """Keep the output of the tests clean."""

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._http.server_port
        self._thread = threading.Thread(target=self._http.serve_forever, args=(0.01,))
        self._thread.start()

    @property
    def url(self) -> str:
        """The address without a path."""
        return f"http://127.0.0.1:{self.port}"

    def close(self) -> None:
        """Stop, and wait until the port is free."""
        self._http.shutdown()
        self._http.server_close()
        self._thread.join()


def ollama(**sizes: int) -> dict[str, Any]:
    """Return the answers of Ollama with these models: ``__`` stands for a colon."""
    models = [{"name": n.replace("__", ":"), "size": s} for n, s in sizes.items()]
    parts = [
        {"response": "O", "message": {"content": "O"}},
        {"response": "K", "message": {"content": "K"}},
        {"done": True, "done_reason": "stop", "prompt_eval_count": 9, "eval_count": 2},
    ]
    answer = "\n".join(map(json.dumps, parts)).encode()
    vector = {"embedding": [0.1] * 4, "embeddings": [[0.1] * 4]}
    return {
        "GET /api/version": {"version": "0.30.1"},
        "GET /api/tags": {"models": models},
        "POST /api/generate": answer,
        "POST /api/chat": answer,
        "POST /api/embeddings": vector,
        "POST /api/embed": vector,
    }


def openai(*models: str, owner: str | None = None) -> dict[str, Any]:
    """Return the answers of a server with an OpenAI-compatible API and these models."""
    entries: list[dict[str, Any]] = [{"id": name, "object": "model"} for name in models]
    for entry in entries if owner else []:
        entry["owned_by"] = owner
    parts = [
        {"choices": [{"delta": {"content": "<think>hm</think>"}}]},
        {"choices": [{"delta": {"content": "OK"}, "finish_reason": "stop"}]},
    ]
    answer = "".join(f"data: {json.dumps(part)}\n\n" for part in parts)
    return {
        "GET /v1/models": {"object": "list", "data": entries},
        "POST /v1/chat/completions": (answer + "data: [DONE]\n\n").encode(),
        "POST /v1/embeddings": {"data": [{"index": 0, "embedding": [0.1] * 4}]},
    }
