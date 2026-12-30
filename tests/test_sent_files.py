"""Tests for the privacy rules around the files that a command really sends (RFC 028 §5).

A folder can have rules of its own. They hold when a command starts above that folder, and
when git decides which files are sent.
"""

import os
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from devtool.main import app
from devtool.utils.git_utils import get_branch_files, get_staged_files

from .http_fakes import ScriptedAdapter, reply

runner = CliRunner()

MINE = """
[routing]
default_provider = "claude"
[privacy]
allow_cloud = true
[providers.claude]
type = "openai_compat"
base_url = "https://claude.example.com/v1"
models = { default = "sonnet" }
[providers.gpu]
type = "ollama"
base_url = "http://10.0.0.5:11434"
"""
RULE = '[privacy]\nmode = "local-only"'
REFUSAL = "client/.devtool.toml allows only models on this machine"
ANSWER = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}


def _run(*arguments: str, answer: str = "n\n") -> Result:
    return runner.invoke(app, list(arguments), input=answer)


def _git(*arguments: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", *identity, *arguments], check=True, capture_output=True)


@pytest.fixture
def mono(tmp_path: Path, user_file: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """My repository, on a branch. One of its folders is for a client with that rule."""
    monkeypatch.setenv("COLUMNS", "300")
    user_file.write_text(MINE)
    root = tmp_path / "mono"
    (root / "client").mkdir(parents=True)
    monkeypatch.chdir(root)
    _git("init", "-b", "main")
    (root / "client" / ".devtool.toml").write_text(RULE)
    (root / "client" / "app.py").write_text("secret = 1\n")
    (root / "mine.py").write_text("y = 1\n")
    _git("add", ".")
    _git("commit", "-m", "start")
    _git("checkout", "-b", "topic")
    return root


def _change(file: Path, *, staged: bool, committed: bool) -> None:
    file.write_text(file.read_text() + "z = 2\n")
    if staged or committed:
        _git("add", ".")
    if committed:
        _git("commit", "-m", "change")


BY_GIT = {
    "commit": (("commit",), {"staged": False, "committed": False}),
    "testgen": (("testgen",), {"staged": False, "committed": False}),
    "review": (("review",), {"staged": True, "committed": True}),
    "sec-audit": (("sec-audit", "--staged"), {"staged": True, "committed": False}),
}


@pytest.mark.parametrize(("command", "how"), BY_GIT.values(), ids=BY_GIT)
@pytest.mark.parametrize("changed", ["client/app.py", "mine.py"])
def test_the_files_that_git_names(
    mono: Path,
    server: ScriptedAdapter,
    command: tuple[str, ...],
    how: dict[str, bool],
    changed: str,
) -> None:
    server.script = [reply(body=ANSWER)]
    _change(mono / changed, **how)
    result = _run(*command)
    if changed == "mine.py":
        assert REFUSAL not in result.stderr
        assert len(server.sent) == 1
    else:
        assert result.exit_code == 1
        assert REFUSAL in result.stderr
        assert server.sent == []


@pytest.mark.parametrize("command", ["sec-audit", "docgen", "repo-analysis"])
@pytest.mark.parametrize("target", [".", None])
def test_the_files_of_a_folder(
    mono: Path, server: ScriptedAdapter, command: str, target: str | None
) -> None:
    result = _run(command, *([target] if target else []))
    assert result.exit_code == 1
    assert REFUSAL in result.stderr
    assert server.sent == []
    (mono / "client" / "app.py").unlink()  # nothing that the rule is about is left
    server.script = [reply(body=ANSWER) for _ in range(5)]
    assert REFUSAL not in _run(command, *([target] if target else [])).stderr
    assert server.sent


def test_the_files_of_an_index(mono: Path, server: ScriptedAdapter) -> None:
    """They may not go to another machine, not even to compute their vectors."""
    result = _run("index", "-m", "embedding=gpu/vectors")
    assert result.exit_code == 1
    assert "gpu/vectors is on another machine" in result.stderr
    assert REFUSAL in result.stderr
    assert server.sent == []


def test_the_files_that_a_question_finds(mono: Path, server: ScriptedAdapter) -> None:
    """The index was built here, but the answer would come from the cloud."""
    server.script = [reply(body={"embedding": [1.0, 0.0]}) for _ in range(3)]
    assert _run("index").exit_code == 0
    server.sent.clear()
    server.script = [reply(body={"embedding": [1.0, 0.0]})]
    result = _run("ask", "What is secret?")
    assert result.exit_code == 1
    assert REFUSAL in result.stderr
    [(request, _)] = server.sent  # the question itself, to this machine
    assert "localhost" in str(request.url)

    server.script = [reply(body={"embedding": [1.0, 0.0]}), reply(body=ANSWER)]
    _change(mono / "mine.py", staged=True, committed=True)
    assert REFUSAL in _run("review", "--use-rag").stderr

    server.script = [reply(body={"embedding": [1.0, 0.0]})]
    result = _run("ask", "What is secret?", "-m", "ollama/tiny")
    assert REFUSAL not in result.stderr


def test_only_the_changed_files_of_an_index_are_sent_again(
    mono: Path, server: ScriptedAdapter, user_file: Path
) -> None:
    rule = mono / "client" / ".devtool.toml"
    rule.write_text("# No rule yet")
    before = rule.stat()
    vector = {"embedding": [1.0, 0.0]}
    server.script = [reply(body=vector) for _ in range(3)]
    assert _run("index", "-m", "embedding=gpu/vectors").exit_code == 0
    rule.write_text(RULE)
    os.utime(rule, ns=(before.st_atime_ns, before.st_mtime_ns))
    for file, is_sent in (("mine.py", True), ("client/app.py", False)):
        (mono / file).write_text("changed = 1\n")
        server.sent.clear()
        server.script = [reply(body=vector) for _ in range(2)]
        result = _run("index", "--update", "-m", "embedding=gpu/vectors")
        assert (REFUSAL in result.stderr) is not is_sent
        assert bool(server.sent) is is_sent


@pytest.mark.parametrize("complete", [False, True])
def test_the_document_that_is_updated(
    mono: Path, server: ScriptedAdapter, complete: bool
) -> None:
    old = mono / "client" / "docs" / "tutorial" / "mine.md"
    old.parent.mkdir(parents=True)
    old.write_text("# Secret")
    options = [] if complete else ["--type", "tutorial"]
    result = _run("docgen", "mine.py", "--output-dir", "client/docs", *options)
    assert result.exit_code == 1
    assert REFUSAL in result.stderr
    assert server.sent == []


def test_the_test_file_that_is_updated(mono: Path, server: ScriptedAdapter) -> None:
    (mono / "src").mkdir()
    (mono / "src" / "a.py").write_text("x = 1")
    (mono / "tests").mkdir()
    (mono / "tests" / "test_a.py").write_text("secret = 1")
    (mono / "tests" / ".devtool.toml").write_text(RULE)
    result = _run("testgen", "src/a.py")
    assert result.exit_code == 1
    assert "tests/.devtool.toml allows only models on this machine" in result.stderr
    assert server.sent == []


# ── What git names ───────────────────────────────────────────────────────────


def test_every_file_of_a_diff(mono: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """From any folder, with any name, and also when it does not exist anymore."""
    (mono / "client" / "app.py").unlink()
    (mono / 'a b\n"é.py').write_text("x = 1")
    _git("add", ".")
    expected = [mono / 'a b\n"é.py', mono / "client" / "app.py"]
    monkeypatch.chdir(mono / "client")
    assert sorted(get_staged_files()) == expected
    assert sorted(get_branch_files("HEAD")) == expected
    assert get_branch_files("main") == []
    _git("commit", "-m", "both")
    assert get_staged_files() == []
    assert sorted(get_branch_files("main")) == expected


def test_without_the_list_of_files_nothing_is_sent(
    mono: Path, server: ScriptedAdapter
) -> None:
    result = _run("review", "--compare", "main")
    assert result.exit_code == 0  # there is no difference yet
    with pytest.raises(Exception, match="git cannot list the files of this diff"):
        get_branch_files("no-such-branch")
