"""``devtool review`` with the Claude API, from the config to the screen and to the log.

Everything is real except for the server. What that one answers is in
``fixtures/providers/anthropic``.
"""

import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from devtool.main import app
from devtool.utils.egress_log import log_path

from .http_fakes import ScriptedAdapter, reply
from .terminal import flat

STREAMS = Path(__file__).parent / "fixtures/providers/anthropic"
KEY = "not-a-real-key"
CONFIG = """
[privacy]
allow_cloud = true
[models]
review = "anthropic"
"""


def _git(*arguments: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", *identity, *arguments], check=True, capture_output=True)


@pytest.fixture
def repo(project: Path, user_file: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A branch where one file has changed, and a config that allows the Claude API."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    user_file.write_text(CONFIG)
    _git("init", "-b", "main")
    for branch, code in (("main", "x = 1\n"), ("topic", "canary = 2\n")):
        _git("checkout", "-B", branch)
        (project / "a.py").write_text(code)
        _git("add", "a.py")
        _git("commit", "-m", "change")
    return project


def _review(server: ScriptedAdapter, stream: str) -> tuple[int, str]:
    """Return the exit code and what is on the screen, in one line."""
    server.script = [reply(body=(STREAMS / f"{stream}.sse").read_bytes())]
    result = CliRunner().invoke(app, ["review", "--compare", "main"])
    assert "Traceback" not in result.output
    return result.exit_code, flat(result.output)


def test_a_review(repo: Path, server: ScriptedAdapter) -> None:
    exit_code, shown = _review(server, "usage")
    assert exit_code == 0
    assert "☁ review → anthropic/claude-sonnet-5-6 · " in shown
    assert " B · secrets ✓" in shown
    assert "Hello" in shown
    assert "anthropic/claude-sonnet-5-6 · 2.1k in / 9 out · " in shown

    [(request, _)] = server.sent
    assert request.url == "https://api.anthropic.com/v1/messages"
    assert request.headers["x-api-key"] == KEY
    payload = server.payload()
    assert (payload["model"], payload["max_tokens"]) == ("claude-sonnet-5-6", 32_000)
    assert "canary" in payload["messages"][0]["content"]

    log = log_path().read_text()
    [entry] = [json.loads(line) for line in log.splitlines()]
    assert (entry["provider"], entry["model"]) == ("anthropic", "claude-sonnet-5-6")
    assert entry["host"] == "api.anthropic.com"
    assert entry["bytes"] == len(request.body or b"")
    for private in ("canary", KEY):
        assert private not in log
    assert KEY not in shown


@pytest.mark.parametrize("show", [True, False])
def test_the_reasoning_is_apart_from_the_answer(
    repo: Path, server: ScriptedAdapter, user_file: Path, show: bool
) -> None:
    user_file.write_text(f"{CONFIG}[general]\nshow_thoughts = {str(show).lower()}\n")
    exit_code, shown = _review(server, "thinking")
    assert (exit_code, "Hello" in shown) == (0, True)
    assert ("A greeting. I answer it." in shown) is show


@pytest.mark.parametrize(
    ("config", "code", "reason"),
    [
        (CONFIG.replace("true", "false"), "canary = 2\n", "Cloud use not allowed"),
        (CONFIG, 'canary = "AKIAIOSFODNN7EXAMPLE"\n', "Secrets detected"),
    ],
)
def test_the_guard_comes_before_the_api(
    repo: Path,
    server: ScriptedAdapter,
    user_file: Path,
    config: str,
    code: str,
    reason: str,
) -> None:
    user_file.write_text(config)
    (repo / "a.py").write_text(code)
    _git("commit", "--allow-empty", "-am", "another change")
    exit_code, shown = _review(server, "text")
    assert exit_code == 1
    assert reason in shown
    assert server.sent == []
    assert not log_path().exists()


@pytest.mark.parametrize(
    ("stream", "expected", "message"),
    [
        ("max_tokens", 0, "max_output_tokens under [options.review]"),
        ("refusal", 1, "declined to answer: This request may be about an attack."),
        ("overloaded", 1, "The server is too busy."),
    ],
)
def test_an_answer_that_is_not_complete(
    repo: Path, server: ScriptedAdapter, stream: str, expected: int, message: str
) -> None:
    exit_code, shown = _review(server, stream)
    assert exit_code == expected
    assert message in shown
