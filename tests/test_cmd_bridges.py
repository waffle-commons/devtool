"""Whole commands with a program that works on a plan of the user (RFC 028 §6.4, §6.5).

The programs are fake ones: the real ones would use the account of whoever runs this.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from devtool import container
from devtool.main import app
from devtool.utils.egress_log import log_path

from .program_fakes import FakeProgram, recording, replay
from .terminal import flat

runner = CliRunner()

VERSIONS = {"claude_code": "2.1.358 (Claude Code)", "antigravity": "1.6.4"}
RECORDINGS = {"claude_code": "claude_code/ok", "antigravity": "antigravity/strict"}
ANSWERS = {"claude_code": "OK", "antigravity": "manage_task"}
BRIDGES = pytest.mark.parametrize("type", [*VERSIONS])
CODE = "+x = 'the changed line'"


@pytest.fixture
def program(make_program: Callable[[str], FakeProgram], type: str) -> FakeProgram:
    program = make_program("vendor-tool")
    program.does(
        f'if arguments == ["--version"]:\n    say({VERSIONS[type]!r})\n    sys.exit()\n'
        'if arguments[0] == "conversations":\n    sys.exit()\n'
        + replay(recording(RECORDINGS[type]))
    )
    return program


@pytest.fixture(autouse=True)
def branch(project: Path, mocker: Any) -> None:
    _change_branch(project, mocker, CODE)


def _change_branch(project: Path, mocker: Any, diff: str) -> None:
    git = "devtool.utils.git_utils"
    mocker.patch(f"{git}.get_branch_diff", return_value=(diff, "main"))
    mocker.patch(f"{git}.get_branch_files", return_value=[project / "a.py"])
    mocker.patch("devtool.container.read_old_files", return_value=[])


def _config(type: str, program: FakeProgram, *, accepted: bool = True) -> str:
    return f"""
[privacy]
allow_cloud = true
[providers.plan]
type = "{type}"
binary = "{program.path}"
accept_terms = {str(accepted).lower()}
[models]
review = "plan"
"""


def _review(*options: str) -> Result:
    container.reset()
    return runner.invoke(app, ["review", "--compare", "main", *options])


@BRIDGES
def test_a_review(user_file: Path, program: FakeProgram, type: str) -> None:
    user_file.write_text(_config(type, program))
    first = _review()
    assert first.exit_code == 0, first.output
    assert ANSWERS[type] in first.stdout
    assert "review → plan/default ☁" in flat(first.stdout)
    assert "This is experimental" in flat(first.stderr)

    call = program.calls[1]
    assert CODE in call["text"]
    assert "the changed line" not in str(call["arguments"]) + str(call["files"])
    [entry] = [json.loads(line) for line in log_path().read_text().splitlines()]
    assert (entry["provider"], entry["purpose"]) == ("plan", "review")
    assert entry["bytes"] == len(call["text"].encode())
    assert program.is_gone()

    second = _review()
    assert second.exit_code == 0
    assert "experimental" not in second.stderr


@BRIDGES
def test_a_secret_stays_here(
    user_file: Path, project: Path, program: FakeProgram, type: str, mocker: Any
) -> None:
    user_file.write_text(_config(type, program))
    _change_branch(project, mocker, '+key = "AKIAIOSFODNN7EXAMPLE"')
    result = _review()
    assert result.exit_code == 1
    assert "looks like a secret" in flat(result.stderr)
    assert [call["arguments"] for call in program.calls] == [["--version"]]
    assert not log_path().exists()


@BRIDGES
def test_no_program_starts_without_consent(
    user_file: Path, program: FakeProgram, type: str
) -> None:
    user_file.write_text(_config(type, program, accepted=False))
    result = _review()
    assert result.exit_code == 1
    assert "you have not accepted the terms" in flat(result.stderr)
    user_file.write_text(_config(type, program).replace("allow_cloud = true", ""))
    result = _review()
    assert result.exit_code == 1
    assert "Cloud use not allowed" in result.stderr
    user_file.write_text(_config(type, program))
    assert _review("--local-only").exit_code == 1
    assert program.calls == []


@pytest.mark.parametrize("type", ["claude_code"])
def test_many_calls(
    user_file: Path, program: FakeProgram, type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("devtool.utils.bridge_usage.MANY_CALLS", 1)
    user_file.write_text(_config(type, program))
    assert "call number" not in _review().stderr
    assert "This is call number 2 to Claude Code" in flat(_review().stderr)
