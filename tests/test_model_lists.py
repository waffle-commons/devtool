"""Tests for devtool.utils.model_lists — the model lists of last time."""

import json
import stat
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from devtool.config.providers import ProviderConfig
from devtool.errors import DevtoolError
from devtool.utils.model_lists import keep_list, read_lists
from devtool.utils.providers.catalog import ListedModel

BOX = ProviderConfig("box", "openai_compat", "http://me:not-a-real-one@localhost:1/v1")
SHOP = ProviderConfig("shop", "openai_compat", "https://api.shop.example/v1")
MODELS = [ListedModel("a", 7), ListedModel("b")]


@pytest.fixture
def cache() -> Path:
    return Path.home() / ".devtool" / "cache" / "models.json"


def test_a_list_can_be_read_again(cache: Path) -> None:
    assert read_lists([BOX, SHOP]) == {}
    keep_list(BOX, MODELS)
    keep_list(SHOP, [])
    lists = read_lists([BOX, SHOP])
    assert {name: list(kept.models) for name, kept in lists.items()} == {
        "box": MODELS,
        "shop": [],
    }
    age = datetime.now(timezone.utc) - lists["box"].updated
    assert timedelta() <= age < timedelta(minutes=1)
    assert read_lists([SHOP]).keys() == {"shop"}


def test_only_the_user_can_read_it_and_it_has_no_password(cache: Path) -> None:
    keep_list(BOX, MODELS)
    assert stat.S_IMODE(cache.stat().st_mode) == 0o600
    assert "not-a-real-one" not in cache.read_text()


@pytest.mark.parametrize(
    "changes", [{"base_url": "http://localhost:2/v1"}, {"type": "ollama"}]
)
def test_the_list_of_another_server_does_not_count(changes: dict[str, str]) -> None:
    keep_list(BOX, MODELS)
    assert read_lists([replace(BOX, **changes)]) == {}


@pytest.mark.parametrize("content", ["", "{", "[]", "[" * 100_000, '{"box": 1}'])
def test_a_damaged_file_counts_as_empty(cache: Path, content: str) -> None:
    cache.parent.mkdir(parents=True)
    cache.write_text(content)
    assert read_lists([BOX]) == {}
    keep_list(BOX, MODELS)
    assert read_lists([BOX])["box"].models == tuple(MODELS)


@pytest.mark.parametrize(
    "changes",
    [{"updated": 1}, {"updated": "yesterday"}, {"updated": "0001-01-01T00:00:00"}],
)
def test_a_damaged_entry_is_left_out(cache: Path, changes: dict[str, Any]) -> None:
    keep_list(BOX, MODELS)
    keep_list(SHOP, MODELS)
    content = json.loads(cache.read_text())
    content["box"].update(changes)
    cache.write_text(json.dumps(content))
    assert read_lists([BOX, SHOP]).keys() == {"shop"}


def test_the_reason_is_given_if_it_cannot_be_written() -> None:
    (Path.home() / ".devtool").write_text("not a folder")
    with pytest.raises(DevtoolError, match=r"~/.devtool/cache/models.json cannot be"):
        keep_list(BOX, MODELS)
