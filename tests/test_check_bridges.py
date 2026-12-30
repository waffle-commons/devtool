"""Tests for what `providers`, `models` and `doctor` say about a program of a vendor.

The programs are fake ones: the real ones would use the account of whoever runs this.
"""

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from devtool import container
from devtool.main import app
from devtool.utils.egress_log import log_path

from .fake_servers import FakeServer, ollama
from .program_fakes import FakeProgram, recording, replay
from .terminal import flat

TITLES = {"claude_code": "Claude Code", "antigravity": "Antigravity"}
VERSIONS = {"claude_code": "2.1.358 (Claude Code)", "antigravity": "1.6.4"}
RECORDINGS = {"claude_code": "claude_code/ok", "antigravity": "antigravity/strict"}
# How each one is asked for its models. The names for Claude Code are always the same.
QUESTIONS = {"claude_code": [], "antigravity": [["models"]]}
pytestmark = pytest.mark.parametrize("type", [*TITLES])


@pytest.fixture(autouse=True)
def program(
    make_program: Callable[[str], FakeProgram],
    start: Callable[[Mapping[str, Any]], FakeServer],
    type: str,
    user_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> FakeProgram:
    """The user has it, has accepted its terms, and uses it for reviews."""
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr("devtool.commands.doctor.find_servers", list)
    monkeypatch.setattr("devtool.utils.providers._bridge._versions", {})
    program = make_program("vendor-tool")
    _install(program, type)
    server = start(ollama(gemma4__latest=1, vectors=1))
    user_file.write_text(f"""
[privacy]
allow_cloud = true
[providers.ollama]
base_url = "{server.url}"
models = {{ embedding = "vectors" }}
[providers.plan]
type = "{type}"
binary = "{program.path}"
accept_terms = true
[models]
review = "plan"
""")
    return program


def _install(program: FakeProgram, type: str, *, version: str = "") -> None:
    program.does(f"""
if arguments == ["--version"]:
    say({version or VERSIONS[type]!r})
    sys.exit()
if arguments == ["models"]:
    say("Fetching...", "opus\\tOpus")
    sys.exit()
if arguments[0] == "conversations":
    sys.exit()
""" + replay(recording(RECORDINGS[type])))


def _run(*arguments: str) -> Result:
    container.reset()
    return CliRunner().invoke(app, arguments, catch_exceptions=False)


def _asked(program: FakeProgram) -> list[list[str]]:
    return [call["arguments"] for call in program.calls]


def test_the_list_shows_the_program(program: FakeProgram, type: str) -> None:
    result = _run("providers", "list")
    [row] = [line.split() for line in result.stdout.splitlines() if "plan " in line]
    shown = [type, "☁", "cloud", "subscription", "ready", str(program.path)]
    assert row == ["plan", *shown]
    assert result.stderr == ""
    assert _asked(program) == [["--version"]]


@pytest.mark.parametrize(
    "old, new, state, reason",
    [
        ("accept_terms = true", "", "not usable", "you have not accepted the terms"),
        ("allow_cloud = true", "", "not allowed", "To allow it, add --allow-cloud"),
        ("vendor-tool", "no-tool", "not usable", "plan: The program /"),
    ],
)
def test_the_list_says_why_it_cannot_be_used(
    program: FakeProgram, user_file: Path, old: str, new: str, state: str, reason: str
) -> None:
    user_file.write_text(user_file.read_text().replace(old, new))
    result = _run("providers", "list")
    [row] = [line for line in result.stdout.splitlines() if "plan " in line]
    assert state in row
    assert reason in flat(result.stderr)
    assert program.calls == []
    assert _run("providers", "test", "plan").exit_code == 1
    assert program.calls == []


def test_a_test_asks_on_the_plan_and_says_so(program: FakeProgram, type: str) -> None:
    first = _run("providers", "test", "plan")
    assert first.exit_code == 0, first.output
    assert f"plan  {program.path}\n" in first.stdout
    assert f"✓ {TITLES[type]} is installed, and has " in first.stdout
    assert f"✓ {TITLES[type]} chooses the model itself (review)." in first.stdout
    assert "✓ Its default model writes answers (" in first.stdout
    assert (
        "The next test is a question to the model. It uses your plan." in first.stderr
    )
    assert "This is experimental" in first.stderr
    [question] = [call for call in program.calls if call["text"]]
    assert question["text"] == "Reply with OK."
    entries = [json.loads(line) for line in log_path().read_text().splitlines()]
    assert [entry["purpose"] for entry in entries if entry["bytes"]] == ["review"]

    second = _run("providers", "test", "plan")
    assert "uses your plan" in second.stderr
    assert "experimental" not in second.stderr


def test_an_old_version_is_not_ready(program: FakeProgram, type: str) -> None:
    _install(program, type, version="1.0.0")
    result = _run("doctor")
    assert result.exit_code == 1
    assert f"✗ plan: {TITLES[type]} 1.0.0 is too old" in result.stdout
    assert _asked(program) == [["--version"]]


def test_doctor_does_not_use_the_plan(program: FakeProgram, type: str) -> None:
    result = _run("doctor")
    assert f"✓ {TITLES[type]} is installed.\n" in result.stdout
    assert (
        "→ `devtool providers test plan` tells if you are signed in." in result.stdout
    )
    assert f"✓ {TITLES[type]} chooses the model itself (review)." in result.stdout
    assert _asked(program) == [["--version"], *QUESTIONS[type]]


def test_the_choice_of_the_program_is_shown_as_a_model(
    program: FakeProgram, type: str
) -> None:
    rows = [line.split() for line in _run("models", "plan").stdout.splitlines()]
    assert ["plan/default", "☁", "cloud", "✓", "review"] in rows
    assert ["plan/opus", "☁", "cloud"] in rows
    assert _asked(program) == [["--version"], *QUESTIONS[type]]
