"""Tests for the privacy rules around the files that a command really sends (RFC 028 §5).

A folder can have rules of its own. They hold when a command starts above that folder, and
when git decides which files are sent.
"""

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from devtool.errors import DevtoolError
from devtool.main import app
from devtool.utils.git_utils import (
    get_branch_files,
    get_staged_diff,
    get_staged_files,
    read_old_files,
)

from .http_fakes import ScriptedAdapter, reply
from .terminal import flat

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
VECTOR = {"embeddings": [[1.0, 0.0]]}
VECTORS = {"embeddings": [[1.0, 0.0]] * 3}  # for the three files of the repository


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
    server.script = [reply(body=VECTORS)]
    assert _run("index").exit_code == 0
    server.sent.clear()
    server.script = [reply(body=VECTOR)]
    result = _run("ask", "What is secret?")
    assert result.exit_code == 1
    assert REFUSAL in result.stderr
    [(request, _)] = server.sent  # the question itself, to this machine
    assert "localhost" in str(request.url)

    server.script = [reply(body=VECTOR), reply(body=ANSWER)]
    _change(mono / "mine.py", staged=True, committed=True)
    assert REFUSAL in _run("review", "--use-rag").stderr

    server.script = [reply(body=VECTOR)]
    result = _run("ask", "What is secret?", "-m", "ollama/tiny")
    assert REFUSAL not in result.stderr


@pytest.fixture
def indexed(mono: Path, server: ScriptedAdapter) -> Path:
    """The same repository with an index, where the client only has a branch."""
    (mono / ".gitignore").write_text(".devtool/\n")
    _git("checkout", "-b", "client-work")
    _git("add", ".")
    _git("commit", "-m", "ignore")
    server.script = [reply(body=VECTORS)]
    assert _run("index").exit_code == 0
    _git("checkout", "-b", "without")
    _git("rm", "-r", "client")
    _git("commit", "-m", "without the client")
    _git("checkout", "client-work")
    server.sent.clear()
    return mono


# What each command asks for before its last question, which has the text of the index.
ASK = {
    "ask": (("ask", "What is secret?"), [VECTOR]),
    "sec-audit": (("sec-audit", "mine.py", "--use-rag"), [ANSWER, VECTOR]),
    "testgen": (("testgen", "mine.py", "--use-rag"), [VECTOR]),
    "repo-analysis": (("repo-analysis", ".", "--use-rag"), [VECTOR] * 5),
}


@pytest.mark.parametrize("how", ["another branch", "another name", "another content"])
@pytest.mark.parametrize(("command", "first"), ASK.values(), ids=ASK)
def test_text_that_is_not_in_the_files_anymore(
    indexed: Path,
    server: ScriptedAdapter,
    command: tuple[str, ...],
    first: list[dict[str, Any]],
    how: str,
) -> None:
    """The rule of a folder is gone with it, but the index still has its text."""
    server.script = [reply(body=body) for body in first]
    assert REFUSAL in _run(*command).stderr
    if how == "another branch":
        _git("checkout", "without")
    elif how == "another name":
        _git("mv", "client", "customer")
    else:
        (indexed / "client" / ".devtool.toml").unlink()
        (indexed / "client" / "app.py").write_text("public = 1\n")
    server.sent.clear()
    server.script = [reply(body=body) for body in [*first, ANSWER]]
    result = _run(*command)
    sent = [body for url, body in _payloads(server) if "claude.example.com" in url]
    assert len(sent) == first.count(ANSWER) + 1
    assert not [body for body in sent if "secret = 1" in body or "mode = " in body]
    assert "text that is not in the files anymore" in result.stderr
    assert "client/app.py" in result.stderr
    assert "`devtool index --update`" in result.stderr


def _payloads(server: ScriptedAdapter) -> list[tuple[str, str]]:
    return [
        (str(request.url), (request.body or b"").decode()) for request, _ in server.sent
    ]


def test_the_advice_about_a_distance_sends_nothing(
    indexed: Path, server: ScriptedAdapter
) -> None:
    """The closest chunk is protected, but only its distance is shown."""
    server.script = [reply(body={"embeddings": [[0.0, 1.0]]}) for _ in range(2)]
    result = _run("ask", "What is secret?", "--threshold", "0.1")
    assert "To accept it, raise the limit" in result.stdout
    assert REFUSAL not in result.stderr
    assert all("localhost" in url for url, _ in _payloads(server))


def test_only_the_changed_files_of_an_index_are_sent_again(
    mono: Path, server: ScriptedAdapter, user_file: Path
) -> None:
    rule = mono / "client" / ".devtool.toml"
    rule.write_text("# No rule yet")
    before = rule.stat()
    server.script = [reply(body=VECTORS)]
    assert _run("index", "-m", "embedding=gpu/vectors").exit_code == 0
    rule.write_text(RULE)
    os.utime(rule, ns=(before.st_atime_ns, before.st_mtime_ns))
    for file, is_sent in (("mine.py", True), ("client/app.py", False)):
        (mono / file).write_text("changed = 1\n")
        server.sent.clear()
        server.script = [reply(body=VECTOR)]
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


@pytest.mark.parametrize("renames", ["true", "copies", "false"])
@pytest.mark.parametrize("command", ["commit", "review"])
def test_a_file_that_leaves_a_protected_folder(
    mono: Path, server: ScriptedAdapter, renames: str, command: str
) -> None:
    """Its diff still has lines that were only ever in that folder."""
    _git("config", "diff.renames", renames)
    lines = "".join(f"line_{number} = {number}\n" for number in range(20))
    source = mono / "client" / "app.py"
    source.write_text(f"secret = 1\n{lines}")
    _git("add", ".")
    _git("commit", "-m", "more")
    _git("branch", "-f", "main")
    if renames == "copies":
        source.write_text(source.read_text() + "z = 2\n")
    else:
        source.unlink()
    (mono / "public.py").write_text(lines)
    _git("add", ".")
    if command == "review":
        _git("commit", "-m", "leave")
    result = _run(command)
    assert result.exit_code == 1
    assert REFUSAL in result.stderr
    assert server.sent == []


DIFFS = {
    "commit": ("commit",),
    "sec-audit": ("sec-audit", "--staged"),
    "review": ("review", "--compare", "main"),
    "review of the last commit": ("review", "--compare", "HEAD"),
}


@pytest.mark.parametrize("rule", [RULE, "[privacy]\nallow_cloud = false", "[privacy"])
@pytest.mark.parametrize("name", DIFFS)
def test_the_rules_of_a_folder_that_is_gone(
    mono: Path, server: ScriptedAdapter, name: str, rule: str
) -> None:
    """All of its lines are in the diff, but the file with its rules is deleted too."""
    (mono / "client" / ".devtool.toml").write_text(rule)
    _git("commit", "-a", "-m", "rule", "--allow-empty")
    _git("branch", "-f", "main")
    _git("rm", "-r", "client")
    (mono / "client").mkdir(exist_ok=True)  # as if something else was still in it
    if name == "review":
        _git("commit", "-m", "without the client")
    result = _run(*DIFFS[name])
    assert result.exit_code == 1
    where = "commit " if name == "review" else "the last commit"
    assert f"client/.devtool.toml in {where}" in result.stderr
    assert server.sent == []
    assert _run(*DIFFS[name], "-m", "ollama/tiny").exit_code != 1 or server.sent


def test_the_rules_of_a_folder_that_was_not_checked_out(
    mono: Path, server: ScriptedAdapter
) -> None:
    _change(mono / "client" / "app.py", staged=True, committed=True)
    _git("sparse-checkout", "set", "--no-cone", "/*", "!/client/")
    assert not (mono / "client").exists()
    result = _run("review", "--compare", "main")
    assert result.exit_code == 1
    assert "client/.devtool.toml in commit " in result.stderr
    assert "allows only models on this machine" in result.stderr
    assert server.sent == []
    server.script = [reply(body=ANSWER)]
    _git("checkout", "-b", "other", "main")
    _change(mono / "mine.py", staged=True, committed=True)
    _run("review", "--compare", "main")
    assert len(server.sent) == 1  # this one is not about the client


def test_the_first_commit_of_all(
    tmp_path: Path, user_file: Path, server: ScriptedAdapter, monkeypatch: Any
) -> None:
    """There is no older one that could have rules."""
    user_file.write_text(MINE)
    monkeypatch.chdir(tmp_path)
    _git("init", "-b", "main")
    (tmp_path / "a.py").write_text("x = 1\n")
    server.script = [reply(body=ANSWER)]
    assert _run("commit").exit_code == 0
    assert len(server.sent) == 1
    assert read_old_files("a.py", "HEAD") == []


def test_old_rules_that_git_does_not_tell(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(DevtoolError, match="git cannot find the old x files"):
        read_old_files("x", "main")


@pytest.mark.parametrize("name", DIFFS)
def test_a_diff_has_only_what_is_in_the_repository(
    mono: Path, server: ScriptedAdapter, name: str
) -> None:
    """Tools for encrypted files let git show what they contain, but nobody else may."""
    decode = mono.parent / "decode.sh"
    decode.write_text('#!/bin/sh\nrev "$1"\n')
    other = mono.parent / "other.sh"
    other.write_text("#!/bin/sh\necho another tool\n")
    for tool in (decode, other):
        tool.chmod(0o755)
    _git("config", "diff.vault.textconv", str(decode))
    _git("config", "diff.external", str(other))
    _git("config", "color.ui", "always")
    (mono / ".gitattributes").write_text("*.enc diff=vault\n")
    (mono / "prod.enc").write_text("eno :drowssap\n")
    _git("add", ".")
    _git("commit", "-m", "encrypted")
    _git("branch", "-f", "main")
    (mono / "prod.enc").write_text("owt :drowssap\n")
    _git("add", ".")
    if name == "review":
        _git("commit", "-m", "change")
    server.script = [reply(body=ANSWER)]
    _run(*DIFFS[name])
    [(_, sent)] = _payloads(server)
    assert "-eno :drowssap\\n+owt :drowssap" in sent
    assert "password: two" not in sent and "another tool" not in sent


@pytest.mark.parametrize("command", ["sec-audit", "docgen", "repo-analysis", "index"])
def test_a_link_that_leads_out_of_the_repository(
    mono: Path, server: ScriptedAdapter, command: str
) -> None:
    """Anybody can write a repository, and the files of the user are none of its business."""
    _git("rm", "-r", "client")
    private = mono.parent / "private.py"
    private.write_text("private = 1\n")
    (mono / "conf.py").symlink_to("../private.py")
    (mono / "same.py").symlink_to("mine.py")
    vectors = {"embeddings": [[1.0, 0.0]] * 2}  # for mine.py and same.py
    server.script = [reply(body=vectors if command == "index" else ANSWER)] * 9
    where = [] if command == "index" else ["."]
    result = _run(command, *where)
    assert "These links lead out of the repository" in flat(result.stderr)
    assert "conf.py" in result.stderr and "same.py" not in result.stderr
    sent = "".join(text for _, text in _payloads(server))
    assert "private = 1" not in sent and "y = 1" in sent
    server.sent.clear()
    if command in ("sec-audit", "docgen"):  # the user can still ask for it by name
        _run(command, "conf.py")
        assert "private = 1" in "".join(text for _, text in _payloads(server))


def test_the_settings_of_git_do_not_hide_a_file(
    mono: Path, server: ScriptedAdapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Paths from the current folder would be looked for in the root."""
    _change(mono / "client" / "app.py", staged=True, committed=False)
    plain = get_staged_diff()
    _git("config", "diff.relative", "true")
    monkeypatch.chdir(mono / "client")
    assert get_staged_files() == [mono / "client" / "app.py"]
    assert get_staged_diff() == plain
    result = _run("sec-audit", "--staged")
    assert "app.py" not in result.stdout
    assert ".devtool.toml allows only models on this machine" in result.stderr
    assert server.sent == []


def test_the_content_of_a_submodule_is_not_in_a_diff(mono: Path) -> None:
    """Nobody would look for the rules that it contains."""
    library = mono.parent / "library"
    library.mkdir()
    _git("-C", str(library), "init", "-b", "main")
    (library / "a.py").write_text("x = 1\n")
    _git("-C", str(library), "add", ".")
    _git("-C", str(library), "commit", "-m", "one")
    _git("-c", "protocol.file.allow=always", "submodule", "add", str(library), "sub")
    _git("commit", "-m", "submodule")
    (mono / "sub" / "a.py").write_text("private = 1\n")
    _git("-C", "sub", "commit", "-a", "-m", "two")
    _git("add", ".")
    for setting in ("short", "log", "diff"):
        _git("config", "diff.submodule", setting)
        diff = get_staged_diff() or ""
        assert "+Subproject commit" in diff
        assert "private" not in diff
    assert get_staged_files() == [mono / "sub"]


def test_without_the_list_of_files_nothing_is_sent(
    mono: Path, server: ScriptedAdapter
) -> None:
    result = _run("review", "--compare", "main")
    assert result.exit_code == 0  # there is no difference yet
    with pytest.raises(Exception, match="git cannot list the files of this diff"):
        get_branch_files("no-such-branch")
