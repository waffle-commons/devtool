"""Tests for devtool.commands.models — the models of every provider."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from devtool.commands.models import app as models_app
from devtool.main import app
from devtool.utils.egress_log import log_path

from .fake_servers import FakeServer, ollama, openai
from .terminal import flat

Start = Callable[[Mapping[str, Any]], FakeServer]


def _run(*arguments: str) -> Result:
    result = CliRunner().invoke(app, ["models", *arguments], catch_exceptions=False)
    assert "not-a-real" not in result.output
    return result


@pytest.fixture
def servers(start: Start, user_file: Path) -> dict[str, FakeServer]:
    """Two servers on this machine. The second one counts as cloud, and wants a key."""
    found = {
        "ollama": start(
            ollama(**{"gemma4:latest": 9_600_000_000, "nomic-embed-text:latest": 1})
        ),
        "shop": start(openai("m2", "m1")),
    }
    found["ollama"].answers["GET /api/tags"]["models"].append(
        {"name": "big:120b-cloud", "size": 380}
    )
    user_file.write_text(f"""
[providers.ollama]
base_url = "{found['ollama'].url}"
[providers.shop]
type = "openai_compat"
base_url = "{found['shop'].url}/v1"
locality = "cloud"
api_key = "ENV:SHOP_KEY"
[models]
review = "shop/m1"
""")
    return found


@pytest.fixture
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHOP_KEY", "not-a-real-key")


def test_every_model_is_shown_with_its_place(
    servers: dict[str, FakeServer], key: None
) -> None:
    """The list of a provider in the cloud needs no consent: it gets no code for it."""
    result = _run()
    assert result.exit_code == 0, result.output
    rows = [line.split() for line in result.stdout.splitlines()]
    assert rows == [
        ["model", "where", "size", "used", "for"],
        ["ollama/big:120b-cloud", "☁", "cloud"],
        [
            "ollama/gemma4:latest",
            "local",
            "9.6",
            "GB",
            "✓",
            "default,",
            "fast,",
            "coding",
        ],
        ["ollama/nomic-embed-text:latest", "local", "0.0", "GB", "✓", "embedding"],
        ["shop/m1", "☁", "cloud", "✓", "review"],
        ["shop/m2", "☁", "cloud"],
    ]
    assert servers["shop"].asked == ["GET /v1/models"]
    assert log_path().read_text().count("\n") == 1


def test_the_answers_are_kept_until_the_user_asks_again(
    servers: dict[str, FakeServer], key: None
) -> None:
    assert "--refresh" not in _run().stdout
    servers["shop"].answers["GET /v1/models"]["data"].append({"id": "m3"})
    result = _run()
    assert "m3" not in result.stdout
    assert "`devtool models --refresh` asks again." in flat(result.stdout)
    assert len(servers["shop"].asked) == 1
    assert "shop/m3" in _run("--refresh").stdout
    assert "shop/m3" in _run().stdout


def test_one_provider_can_be_chosen(servers: dict[str, FakeServer], key: None) -> None:
    result = _run("shop")
    assert "shop/m1" in result.stdout
    assert "ollama" not in result.stdout
    assert servers["ollama"].asked == []


def test_a_name_that_is_in_no_list_is_shown_if_it_is_used(
    servers: dict[str, FakeServer], user_file: Path, key: None
) -> None:
    """For the server of MLX, this is the model that it was started with."""
    text = user_file.read_text()
    user_file.write_text(text.replace('"shop/m1"', '"shop/default_model"'))
    rows = [line.split() for line in _run("shop").stdout.splitlines()]
    assert ["shop/default_model", "☁", "cloud", "✓", "review"] in rows
    assert ["shop/m1", "☁", "cloud"] in rows
    assert "does not list" not in _run("shop").stdout


def test_a_provider_that_cannot_be_asked_does_not_hide_the_others(
    servers: dict[str, FakeServer],
) -> None:
    result = _run()
    assert result.exit_code == 0
    assert "ollama/gemma4:latest" in result.stdout
    assert "⚠ shop needs an API key" in result.stdout
    assert servers["shop"].asked == []

    result = _run("shop")  # then there is nothing else to show
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "needs an API key" in flat(result.stderr)


def test_who_was_not_asked_did_not_answer(
    servers: dict[str, FakeServer], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SHOP_KEY", "not-a-real-key€")  # HTTP cannot send this
    result = _run()
    assert "⚠ shop: The value of Authorization contains" in result.stdout
    assert "does not tell" not in result.stdout
    assert servers["shop"].asked == []


def test_nothing_leaves_a_machine_that_only_allows_itself(
    servers: dict[str, FakeServer], key: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DEVTOOL_LOCAL_ONLY", "1")
    result = _run()
    assert "shop is not asked: it is on another machine" in result.stdout
    assert servers["shop"].asked == []
    assert "ollama/gemma4:latest" in result.stdout


def test_a_list_of_last_time_needs_nobody(
    servers: dict[str, FakeServer], key: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither the key nor the server has to be there."""
    _run()
    monkeypatch.delenv("SHOP_KEY")
    servers["shop"].answers.clear()
    assert "shop/m1" in _run().stdout


def test_what_is_missing_is_told(
    servers: dict[str, FakeServer], user_file: Path, key: None
) -> None:
    user_file.write_text(user_file.read_text() + 'coding = "ollama/gemma5"\n')
    result = _run()
    assert "✗ ollama does not have gemma5 (coding)." in result.stdout
    assert "Did you mean gemma4:latest?" in result.stdout
    servers["shop"].answers["GET /v1/models"] = {"data": []}
    servers["ollama"].answers["GET /api/tags"] = (404, b"")
    result = _run("--refresh")
    assert "⚠ shop has no models yet." in result.stdout
    assert "⚠ ollama does not tell which models it has: 127.0.0.1 " in result.stdout
    assert "used for" not in result.stdout  # an empty table


def test_a_provider_in_use_does_not_have_to_be_declared(
    servers: dict[str, FakeServer], user_file: Path
) -> None:
    text = f"[providers.ollama]\nbase_url = '{servers['ollama'].url}'\n"
    user_file.write_text(text + "[models]\nreview = 'groq/x'\n")
    result = _run()
    assert "⚠ groq needs an API key" in result.stdout
    result = CliRunner().invoke(app, ["-m", "review=mistral/x", "models"])
    assert "⚠ mistral needs an API key" in result.stdout
    assert "groq" not in result.stdout


def test_a_list_that_cannot_be_kept_is_shown_all_the_same(
    servers: dict[str, FakeServer], key: None
) -> None:
    (Path.home() / ".devtool").mkdir()
    (Path.home() / ".devtool" / "cache").write_text("not a folder")
    result = _run()
    assert result.exit_code == 0
    assert "ollama/gemma4:latest" in result.stdout
    assert "models.json cannot be written" in flat(result.stderr)


def test_an_unknown_name_is_refused() -> None:
    result = _run("nobody")
    assert result.exit_code == 1
    assert "'nobody' is not defined" in result.stderr


@pytest.mark.parametrize("length", [45, 110])
def test_a_long_name_is_never_cut(
    servers: dict[str, FakeServer], key: None, length: int
) -> None:
    """The names are there to be copied, and the terminal is only 80 wide."""
    name = "org/" + "x" * length
    servers["shop"].answers["GET /v1/models"] = {"data": [{"id": name}]}
    output = _run("shop").stdout
    assert output.count("x") == length
    assert "cloud" in output
    assert (f"shop/{name} " in output) is (length < 80)


def test_an_option_can_be_behind_the_name(
    servers: dict[str, FakeServer], key: None
) -> None:
    for arguments in (["shop", "--refresh"], ["--refresh", "shop"]):
        assert "shop/m1" in _run(*arguments).stdout
    assert len(servers["shop"].asked) == 2


# ── A command after "models" ─────────────────────────────────────────────────


@pytest.fixture
def fetch(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Add a command, as other packages do."""
    fetched: list[str] = []
    monkeypatch.setattr(
        models_app, "registered_commands", [*models_app.registered_commands]
    )

    @models_app.command("fetch")
    def _fetch(name: str) -> None:
        fetched.append(name)

    return fetched


def test_a_command_is_not_taken_for_a_provider(
    servers: dict[str, FakeServer], fetch: list[str]
) -> None:
    result = CliRunner().invoke(models_app, ["fetch", "mine"])
    assert result.exit_code == 0, result.output
    assert fetch == ["mine"]
    assert result.output == ""
    assert servers["ollama"].asked == []
    result = CliRunner().invoke(models_app, ["ollama"])
    assert "ollama/gemma4:latest" in result.stdout


def test_the_usage_of_a_command_has_no_provider_in_front(fetch: list[str]) -> None:
    result = CliRunner().invoke(app, ["models", "fetch", "--help"])
    assert "models fetch [OPTIONS]" in flat(result.output)
    result = CliRunner().invoke(app, ["models", "--help"])
    assert "models [OPTIONS] [PROVIDER] COMMAND" in flat(result.output)
    assert "fetch" in result.output
