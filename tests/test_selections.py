"""Tests for reading what the user asks for, and for remembering it."""

from pathlib import Path

import pytest

from devtool.config.model import Selection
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
    everywhere = Selection("global", {"review": "opus"}, "sonnet")
    here = Selection("repo", profile="mixed")
    write_selection(everywhere)
    write_selection(here, REPO)
    assert read_selection() == everywhere
    assert read_selection(REPO) == here
    assert read_selection(OTHER) == Selection("repo")
    assert state_file.read_text() == """\
# Written by `devtool use`. `devtool use --reset` clears it.

[global]
model = "sonnet"
models = { review = "opus" }

[repos."/work/my app"]
profile = "mixed"
"""
    assert state_file.stat().st_mode & 0o777 == 0o600
    assert state_file.parent.stat().st_mode & 0o777 == 0o700


def test_clearing_one_keeps_the_others(state_file: Path) -> None:
    write_selection(Selection("global", model="a"))
    write_selection(Selection("repo", model="b"), REPO)
    write_selection(Selection("repo", model="c"), OTHER)
    write_selection(Selection("repo"), REPO)
    assert not read_selection(REPO)
    write_selection(Selection("global"))
    assert not read_selection()
    assert read_selection(OTHER).model == "c"


DAMAGED = [
    b"[global",
    b"\xff",
    b"[global]\nmodel = 1",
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
    with pytest.raises(ConfigError, match="cannot be"):
        write_selection(Selection("global", model="x"))
