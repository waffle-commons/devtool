"""Tests for reading what the user asks for, and for remembering it."""

import errno
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from devtool.config.model import RouteConfig, Selection, Source
from devtool.config.selections import make_selection, read_environment
from devtool.errors import ConfigError
from devtool.utils.state_store import read_selection, write_selection


@pytest.mark.parametrize(
    ("models", "expected"),
    [
        ([], Selection("flags")),
        (["opus"], Selection("flags", model="opus")),
        (["review=opus"], Selection("flags", {"review": "opus"})),
        (["review=a/b=c", "x"], Selection("flags", {"review": "a/b=c"}, "x")),
        (["hf.co/a=b"], Selection("flags", model="hf.co/a=b")),
        (["a", "a", " a "], Selection("flags", model="a")),
    ],
)
def test_make_selection(models: list[str], expected: Selection) -> None:
    assert make_selection("flags", models) == expected


@pytest.mark.parametrize(
    ("models", "message"),
    [
        (["a", "b"], "-m names two models for the same purposes: a and b"),
        (["fast=a", "fast=b"], "-m names two models for fast: a and b"),
        (["review="], "needs the name of a model, not 'review='"),
        ([""], "needs the name of a model"),
        (["a\x1b[2Jb"], r"not 'a\\x1b\[2Jb'"),
        (["reviw=opus"], "no purpose 'reviw'. Did you mean review?"),
        (["embed=x"], "Did you mean embedding?"),
        (["Fast=x"], "Did you mean fast?"),
    ],
)
def test_requests_that_make_no_sense(models: list[str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        make_selection("flags", models)


@pytest.mark.parametrize("name", ["", " ", "a\nb"])
def test_a_name_that_is_empty_is_a_mistake(name: str) -> None:
    """As in ``--provider "$NOT_SET"``: ignoring it would send the code elsewhere."""
    with pytest.raises(ConfigError, match="^--provider needs the name of a provider"):
        make_selection("flags", provider=name)
    with pytest.raises(ConfigError, match="^--profile needs the name of a profile"):
        make_selection("flags", provider="x", profile=name)


def test_an_empty_selection_is_false() -> None:
    assert not Selection("flags")
    assert Selection("flags", profile="x")
    assert Selection("flags", {"fast": "x"})


def test_the_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    assert not read_environment()
    monkeypatch.setenv("DEVTOOL_MODEL", "  opus   review=sonnet ")
    monkeypatch.setenv("DEVTOOL_PROVIDER", "gpu ")
    monkeypatch.setenv("DEVTOOL_PROFILE", "mixed")
    assert read_environment() == Selection(
        "env", {"review": "sonnet"}, "opus", "gpu", "mixed"
    )
    for name in ("DEVTOOL_MODEL", "DEVTOOL_PROVIDER", "DEVTOOL_PROFILE"):
        monkeypatch.setenv(name, " ")  # how people switch a variable off
    assert not read_environment()
    monkeypatch.setenv("DEVTOOL_MODEL", "a b")
    with pytest.raises(ConfigError, match="^DEVTOOL_MODEL names two models"):
        read_environment()


# ── What `devtool use` remembers ─────────────────────────────────────────────

REPO, OTHER = Path("/work/my app"), Path("/work/other")


@pytest.fixture
def state_file() -> Path:
    return Path.home() / ".devtool" / "state.toml"


def test_nothing_is_remembered_at_first(state_file: Path) -> None:
    assert read_selection() == Selection("global")
    assert read_selection(REPO) == Selection("repo")
    assert not state_file.parent.exists()


def test_selections_are_remembered_apart(state_file: Path) -> None:
    models = {"review": "opus", "fast": RouteConfig("box")}
    everywhere = Selection("global", models, RouteConfig("claude", "org/x"))
    here = Selection("repo", profile="mixed")
    write_selection(everywhere)
    write_selection(here, REPO)
    assert read_selection() == everywhere
    assert read_selection(REPO) == here
    assert read_selection(OTHER) == Selection("repo")
    assert state_file.read_text() == """\
# Written by `devtool use`. `devtool use --reset` clears it.

[global]
model = { provider = "claude", model = "org/x" }
models = { review = "opus", fast = { provider = "box" } }

[repos."/work/my app"]
profile = "mixed"
"""
    assert state_file.stat().st_mode & 0o777 == 0o600
    assert state_file.parent.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("repo", [None, REPO])
def test_what_could_not_be_read_again_is_not_written(
    state_file: Path, repo: Path | None
) -> None:
    """Otherwise every command would stop, in every folder."""
    write_selection(Selection("global", model="a"))
    before = state_file.read_text()
    for choice in (
        Selection("global", model=RouteConfig("gpu", " m")),
        Selection("global", {"fast": RouteConfig("gpu", "m\n")}),
        Selection("global", profile=" "),
    ):
        with pytest.raises(ConfigError, match="This choice cannot be saved: "):
            write_selection(choice, repo)
    assert state_file.read_text() == before


def test_clearing_one_keeps_the_others(state_file: Path) -> None:
    write_selection(Selection("global", model="a"))
    write_selection(Selection("repo", model="b"), REPO)
    write_selection(Selection("repo", model="c"), OTHER)
    write_selection(Selection("repo"), REPO)
    assert not read_selection(REPO)
    write_selection(Selection("global"))
    assert not read_selection()
    assert read_selection(OTHER).model == "c"


@pytest.fixture
def git(tmp_path: Path) -> Callable[..., None]:
    """Run git in a folder, away from the settings of the developer."""
    names = ("AUTHOR_NAME", "AUTHOR_EMAIL", "COMMITTER_NAME", "COMMITTER_EMAIL")
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "GIT_CONFIG_GLOBAL": os.devnull,
        **{f"GIT_{name}": "a@example.com" for name in names},
    }

    def run(folder: Path, *arguments: str) -> None:
        command = ["git", "-c", "protocol.file.allow=always", *arguments]
        subprocess.run(command, cwd=folder, env=env, check=True, capture_output=True)

    return run


def test_the_worktrees_of_a_repository_share_its_choice(
    tmp_path: Path, git: Callable[..., None]
) -> None:
    main, library = tmp_path / "main", tmp_path / "library"
    for repo in (main, library):
        repo.mkdir()
        git(repo, "init", "-q")
        git(repo, "commit", "-q", "--allow-empty", "-m", "x")
    git(main, "submodule", "add", "-q", str(library), "sub")
    git(main, "worktree", "add", "-q", "../tree")
    git(tmp_path, "clone", "-q", "--bare", "main", "bare.git")
    git(tmp_path / "bare.git", "worktree", "add", "-q", "../a")
    git(tmp_path / "bare.git", "worktree", "add", "-q", "--detach", "../b")

    folders = {name: tmp_path / name for name in ("main", "tree", "main/sub", "a", "b")}
    source: Source = "repo"
    for name in ("tree", "main/sub", "b"):
        write_selection(Selection(source, model=name), folders[name])
    assert {name: read_selection(path).model for name, path in folders.items()} == {
        "main": "tree",
        "tree": "tree",
        "main/sub": "main/sub",
        "a": "b",
        "b": "b",
    }


DAMAGED = [
    b"[global",
    b"\xff",
    b"[global]\nmodel = 1",
    b"[global]\nmodel = { model = 'x' }",
    b"[global]\nmodel = { provider = 'x', models = 'y' }",
    b"[global]\nmodels = { reviews = 'x' }",
    b"[repos]\nx = 1",
    b"[other]",
]


@pytest.mark.parametrize("content", DAMAGED)
def test_a_damaged_file_is_an_error(state_file: Path, content: bytes) -> None:
    """Going on without it could send code to a place that was switched off."""
    state_file.parent.mkdir()
    state_file.write_bytes(content)
    for use in (
        lambda: read_selection(),
        lambda: read_selection(REPO),
        lambda: write_selection(Selection("global", model="x")),
        lambda: write_selection(Selection("repo"), REPO),
    ):
        with pytest.raises(ConfigError, match="state.toml is damaged") as caught:
            use()
        assert "devtool use --reset" in caught.value.hint
    assert state_file.read_bytes() == content
    write_selection(Selection("global"))  # what `devtool use --reset` does
    assert not read_selection()


def test_a_folder_that_cannot_be_written(state_file: Path) -> None:
    state_file.parent.write_text("a file where the folder should be")
    with pytest.raises(ConfigError, match="state.toml cannot be read"):
        write_selection(Selection("global", model="x"))


def test_a_disk_that_is_full(mocker: Any) -> None:
    error = OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
    mocker.patch("devtool.utils.state_store.write_private", side_effect=error)
    with pytest.raises(ConfigError, match="state.toml cannot be written: No space"):
        write_selection(Selection("global", model="x"))
