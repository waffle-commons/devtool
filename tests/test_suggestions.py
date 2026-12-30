"""Tests for devtool.commands._suggestions — the name that was probably meant."""

from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from devtool import container
from devtool.commands._suggestions import suggest_model
from devtool.config import ProviderConfig
from devtool.errors import DevtoolError, ModelNotFoundError
from devtool.main import app
from devtool.utils.model_lists import keep_list
from devtool.utils.providers.catalog import ListedModel

from .http_fakes import ScriptedAdapter, refused, reply
from .terminal import flat

BOX = ProviderConfig("box", "openai_compat", "http://localhost:9000/v1")
LIST = {"data": [{"id": "org/coder-30b"}, {"id": "writer"}]}


@pytest.fixture
def ask(
    user_file: Path, project: Path, server: ScriptedAdapter
) -> Callable[..., Result]:
    """Ask for test data with a model of a server that always says it has no such model."""
    user_file.write_text(
        '[providers.box]\ntype = "openai_compat"\nbase_url = "http://localhost:9000/v1"'
    )
    (project / "schema.sql").write_text("CREATE TABLE t (id INT);")

    def _ask(model: str, answer: object = LIST) -> Result:
        listed = answer if isinstance(answer, Exception) else reply(200, answer)
        missing = {"error": {"message": "This model does not exist."}}
        server.script[:] = [reply(404, missing), listed]
        return CliRunner().invoke(
            app, ["mock-data", "schema.sql", "-m", model], catch_exceptions=False
        )

    return _ask


def test_the_closest_model_of_the_server_is_suggested(
    ask: Callable[..., Result], server: ScriptedAdapter
) -> None:
    result = ask("box/coder-3b")
    assert result.exit_code == 1
    hint = "→ Did you mean org/coder-30b? If not: Check the model name"
    assert hint in flat(result.stderr)
    assert [sent.url for sent, _ in server.sent] == [
        "http://localhost:9000/v1/chat/completions",
        "http://localhost:9000/v1/models",
    ]


def test_nothing_is_suggested_if_no_name_is_close(ask: Callable[..., Result]) -> None:
    result = ask("box/something-else")
    assert result.exit_code == 1
    assert "Did you mean" not in result.stderr
    assert "→ Check the model name" in flat(result.stderr)


def test_the_list_of_last_time_helps_if_there_is_no_other(
    ask: Callable[..., Result],
) -> None:
    assert "Did you mean" not in ask("box/writr", refused()).stderr
    keep_list(BOX, [ListedModel("writer")])
    assert "Did you mean writer?" in flat(ask("box/writr", refused()).stderr)


@pytest.mark.parametrize(
    "error",
    [
        DevtoolError("Something else.", provider_name="box", model="m"),
        ModelNotFoundError("No name.", provider_name="box"),
        ModelNotFoundError("Nobody.", model="m"),
        ModelNotFoundError("Unknown.", provider_name="nobody", model="m"),
    ],
)
def test_nobody_is_asked_about_other_errors(
    error: DevtoolError, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(container, "list_models", lambda _: pytest.fail("asked"))
    suggest_model(error)
    assert error.hint == ""


def test_an_error_without_a_hint_gets_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(container, "list_models", lambda _: [{"name": "gemma4:e4b"}])
    error = ModelNotFoundError("No.", provider_name="ollama", model="gemma4")
    suggest_model(error)
    assert error.hint == "Did you mean gemma4:e4b?"
