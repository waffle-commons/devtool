"""Characterization tests: the exact HTTP traffic of every LLM command (RFC 028 P1).

Each scenario runs the real CLI and records requests at ``Session.request``, the layer
below ``requests.post``, so the recordings survive a change of HTTP client code.
Regenerate on purpose only: ``UPDATE_GOLDENS=1 python -m pytest tests/test_wire_goldens.py``.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import pytest
import requests
from typer.testing import CliRunner

from devtool.main import app

GOLDEN_DIR = Path(__file__).parent / "goldens"
SOURCE = "def add(a: int, b: int) -> int:\n    return a + b\n"
VECTOR = [0.1, 0.2, 0.3]
DIFF = "diff --git a/calc.py b/calc.py\n+def add(a, b):\n+    return a + b\n"

OLLAMA_CONFIG = """
[ollama]
endpoint = "http://ollama.test:11434"
num_ctx = 8000
num_ctx_fast = 4000
num_ctx_coding = 8001
num_ctx_review = 12000
num_predict_fast = 500
num_predict_coding = 4001
num_predict_review = 4002
num_predict_default = 4003
keep_alive = "7m"

[models]
default = "m-default"
fast = "m-fast"
coding = "m-coding"
review = "m-review"
embedding = "m-embedding"
"""

_OPENAI_ROUTE = (
    '{{ provider = "openai", endpoint = "http://localhost:8000", '
    'model = "{model}", api_key = "test-key" }}'
)
OPENAI_CONFIG = "[models]\n" + "\n".join(
    f"{purpose} = {_OPENAI_ROUTE.format(model='o-' + purpose)}"
    for purpose in ("default", "fast", "coding", "review", "embedding")
)

# name -> (CLI runs, models each run must reach, in order of first use)
SCENARIOS: dict[str, tuple[list[list[str]], list[str]]] = {
    "commit": ([["commit"]], ["fast"]),
    "review": ([["review", "--compare", "main"]], ["review"]),
    "review_fix": ([["review", "--compare", "main", "--fix"]], ["review"]),
    "review_rag": (
        [["index"], ["review", "--compare", "main", "--use-rag"]],
        ["embedding", "review"],
    ),
    "sec_audit": ([["sec-audit", "calc.py"]], ["review"]),
    "sec_audit_rag": (
        [["index"], ["sec-audit", "calc.py", "--use-rag"]],
        ["embedding", "fast", "review"],
    ),
    "docgen_single": ([["docgen", "calc.py", "--type", "reference"]], ["coding"]),
    "docgen_complete": ([["docgen", "calc.py"]], ["coding"]),
    "testgen": ([["testgen", "calc.py"]], ["coding"]),
    "testgen_rag": (
        [["index"], ["testgen", "calc.py", "--use-rag"]],
        ["embedding", "coding"],
    ),
    "repo_analysis": ([["repo-analysis", "."]], ["fast", "default"]),
    "ask": ([["index"], ["ask", "what does add do?"]], ["embedding", "default"]),
    "mock_data": ([["mock-data", "schema.sql", "--rows", "2"]], ["default"]),
    "debug_ollama": ([["debug-ollama"]], []),
}


def _fake_response(url: str, body: dict[str, Any] | None) -> requests.Response:
    """Answer like Ollama or an OpenAI-compatible server, streaming when asked to."""
    streaming = bool(body and body.get("stream"))
    if url.endswith("/api/chat"):
        lines = [{"message": {"content": c}, "done": c == "k"} for c in "ok"]
        text = "\n".join(map(json.dumps, lines))
        content = text if streaming else json.dumps({"message": {"content": "ok"}})
    elif url.endswith("/v1/chat/completions"):
        events = [{"choices": [{"delta": {"content": c}}]} for c in "ok"]
        text = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
        content = (
            text + "data: [DONE]\n\n"
            if streaming
            else json.dumps({"choices": [{"message": {"content": "ok"}}]})
        )
    elif url.endswith("/api/embed"):
        content = json.dumps({"embeddings": [VECTOR for _ in body["input"]]})
    elif url.endswith("/v1/embeddings"):
        data = [{"index": i, "embedding": VECTOR} for i, _ in enumerate(body["input"])]
        content = json.dumps({"data": data})
    elif url.endswith("/api/tags"):
        content = json.dumps({"models": [{"name": "m-default:latest"}]})
    else:
        raise AssertionError(f"Unexpected URL: {url}")
    response = requests.Response()
    response.status_code = 200
    response.url = url
    response.raw = io.BytesIO(content.encode())
    return response


@pytest.fixture
def wire(tmp_path, monkeypatch) -> list[dict[str, Any]]:
    """Run in a tiny project and record every outgoing HTTP request."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "calc.py").write_text(SOURCE)
    (project / "schema.sql").write_text("CREATE TABLE t (id INT);\n")
    monkeypatch.chdir(project)

    # What else runs on this machine is not part of a recording.
    monkeypatch.setattr("devtool.commands.doctor.find_servers", list)
    git = "devtool.utils.git_utils"
    monkeypatch.setattr(f"{git}.stage_all", lambda: True)
    monkeypatch.setattr(f"{git}.has_staged_changes", lambda: True)
    monkeypatch.setattr(f"{git}.get_staged_diff", lambda: DIFF)
    monkeypatch.setattr(f"{git}.get_staged_files", lambda: [])
    monkeypatch.setattr(f"{git}.get_branch_files", lambda branch: [])
    monkeypatch.setattr(f"{git}.get_branch_diff", lambda branch: (DIFF, "main"))

    calls: list[dict[str, Any]] = []

    def _record(
        self: requests.Session, method: str, url: str, **kwargs: Any
    ) -> requests.Response:
        headers = kwargs.get("headers") or {}
        calls.append(
            {
                "method": method.upper(),
                "url": url,
                "authorization": headers.get("Authorization"),
                "json": kwargs.get("json"),
            }
        )
        return _fake_response(url, kwargs.get("json"))

    monkeypatch.setattr(requests.Session, "request", _record)
    return calls


def _check_golden(name: str, recorded: dict[str, Any]) -> None:
    path = GOLDEN_DIR / f"{name}.json"
    if os.environ.get("UPDATE_GOLDENS"):
        GOLDEN_DIR.mkdir(exist_ok=True)
        path.write_text(json.dumps(recorded, indent=2, ensure_ascii=False) + "\n")
    assert recorded == json.loads(path.read_text())


@pytest.mark.parametrize("backend", ["ollama", "openai"])
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_wire_traffic_is_unchanged(
    scenario: str, backend: str, wire: list[dict[str, Any]], user_file: Path
) -> None:
    if backend == "openai" and scenario == "debug_ollama":
        pytest.skip("there is no recording of debug-ollama with another server")
    user_file.write_text(OLLAMA_CONFIG if backend == "ollama" else OPENAI_CONFIG)
    runs, purposes = SCENARIOS[scenario]

    results = [CliRunner().invoke(app, args, input="n\n") for args in runs]
    for result in results:
        # A crash also exits with 1: never let one be recorded as normal behavior.
        assert result.exception is None or isinstance(result.exception, SystemExit)
    exit_codes = [result.exit_code for result in results]

    models = list(dict.fromkeys(c["json"]["model"] for c in wire if c["json"]))
    prefix = "m-" if backend == "ollama" else "o-"
    assert models == [prefix + purpose for purpose in purposes]
    _check_golden(f"{backend}_{scenario}", {"exit_codes": exit_codes, "requests": wire})
