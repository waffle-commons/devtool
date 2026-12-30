"""Tests for what the user is told about the programs that work on a plan."""

import json
import stat
from pathlib import Path

import pytest

from devtool.config import ProviderConfig
from devtool.config.bridges import BRIDGES
from devtool.utils import bridge_usage
from devtool.utils.bridge_usage import (
    count_call,
    find_notice,
    listen,
    remember_notice,
    tell,
)
from devtool.utils.private_files import state_dir

CLAUDE = ProviderConfig("work", "claude_code")
GOOGLE = ProviderConfig("other", "antigravity")


@pytest.mark.parametrize("provider", [CLAUDE, GOOGLE], ids=lambda p: p.type)
def test_the_notice_says_what_it_means(provider: ProviderConfig) -> None:
    bridge = BRIDGES[provider.type]
    notice = find_notice(provider)
    assert notice.startswith(f"{provider.name} starts {bridge.title}, which works on")
    for part in ("experimental", "plan of your account", bridge.data_use, bridge.terms):
        assert part in notice


def test_each_notice_appears_once() -> None:
    remember_notice(CLAUDE)
    assert find_notice(CLAUDE) == ""
    assert find_notice(ProviderConfig("another-name", "claude_code")) == ""
    assert find_notice(GOOGLE)
    remember_notice(GOOGLE)
    assert find_notice(CLAUDE) == find_notice(GOOGLE) == ""
    path = state_dir() / "notices.json"
    assert json.loads(path.read_text()) == ["antigravity", "claude_code"]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_other_providers_have_no_notice() -> None:
    assert find_notice(ProviderConfig("ollama", "ollama", "http://localhost:1")) == ""


@pytest.mark.parametrize("content", ["{", "5", '{"claude_code": 1}', "\\udc00"])
def test_a_damaged_file_shows_the_notice_again(content: str) -> None:
    state_dir().mkdir()
    (state_dir() / "notices.json").write_text(content)
    assert find_notice(CLAUDE)
    remember_notice(CLAUDE)
    assert find_notice(CLAUDE) == ""


def test_a_notice_that_cannot_be_remembered_stops_nothing() -> None:
    Path.home().joinpath(".devtool").write_text("a file, not a folder")
    remember_notice(CLAUDE)
    assert find_notice(CLAUDE)


def test_many_calls_are_mentioned_once() -> None:
    told: list[str] = []
    listen(told.append)
    for _ in range(bridge_usage.MANY_CALLS):
        count_call("Claude Code")
        count_call("Antigravity")
    assert told == []
    for _ in range(50):
        count_call("Claude Code")
    [message] = told
    assert "call number 21 to Claude Code" in message


def test_only_the_last_listener_is_told() -> None:
    first: list[str] = []
    second: list[str] = []
    tell("nobody listens, and nothing happens")
    listen(first.append)
    listen(second.append)
    tell("hello")
    assert (first, second) == ([], ["hello"])
