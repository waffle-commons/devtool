"""Tests for devtool.utils.providers.catalog — what one can say about every provider."""

from typing import Any

import pytest

from devtool.config.providers import ProviderConfig
from devtool.utils.providers.catalog import (
    ListedModel,
    find_model,
    install_command,
    is_open_choice,
    read_list,
    suggest_name,
    tell_place,
    tell_presence,
)

OLLAMA = ProviderConfig("ollama", "ollama", "http://localhost:11434")
SERVER = ProviderConfig("box", "openai_compat", "http://localhost:8000/v1")
PROGRAM = ProviderConfig("plan", "claude_code", binary="claude")
INSIDE = ProviderConfig("mini", "inprocess", models={"embedding": "org/m"})


def _models(*names: str) -> list[ListedModel]:
    return [ListedModel(name) for name in names]


@pytest.mark.parametrize(
    "entry, model",
    [
        ({"name": "gemma4:latest", "size": 6_000}, ListedModel("gemma4:latest", 6_000)),
        ({"id": "org/m", "object": "model"}, ListedModel("org/m")),
        ({"id": "m", "name": "A nice model"}, ListedModel("m")),
        ({"id": "m.gguf", "meta": {"size": 7}}, ListedModel("m.gguf", 7)),
        ({"id": "m", "meta": None}, ListedModel("m")),
        ({"id": "m", "size": "big"}, ListedModel("m")),
        ({"id": "m", "size": True}, ListedModel("m")),
        ({"id": "m", "size": -1}, ListedModel("m")),
    ],
)
def test_each_api_has_its_own_words(entry: Any, model: ListedModel) -> None:
    assert read_list([entry]) == [model]


@pytest.mark.parametrize(
    "entries", [None, {"id": "m"}, ["m"], [{}], [{"id": 1}], [{"id": ""}]]
)
def test_what_makes_no_sense_is_left_out(entries: Any) -> None:
    assert read_list(entries) == []


def test_a_name_that_cannot_be_shown_is_left_out() -> None:
    """A line break would add a line of its own to a config file."""
    assert read_list([{"id": "a\nb"}, {"id": "a\x1b[2J"}, {"id": "c"}]) == _models("c")


@pytest.mark.parametrize(
    "provider, model, listed, found",
    [
        (OLLAMA, "Gemma4", ["other:latest", "gemma4:latest"], "gemma4:latest"),
        (OLLAMA, "gemma4", ["gemma4:e4b"], ""),
        (OLLAMA, "default", ["gemma4:latest"], ""),  # it has no such thing
        (SERVER, "default", ["a", "b"], "a"),
        (SERVER, "default", [], ""),
        (SERVER, "b", ["a", "b"], "b"),
        (SERVER, "B", ["a", "b"], ""),
        (SERVER, "org/m:groq", ["org/m"], "org/m"),
        (SERVER, "org/m:groq", ["org/m", "org/m:groq"], "org/m:groq"),
        (SERVER, "m", [""], ""),
    ],
)
def test_a_model_is_found_however_it_is_written(
    provider: ProviderConfig, model: str, listed: list[str], found: str
) -> None:
    result = find_model(provider, model, _models(*listed))
    assert (result.name if result else "") == found


@pytest.mark.parametrize(
    "model, question",
    [
        ("gema4", "Did you mean gemma4:latest?"),
        ("gemma4:latst", "Did you mean gemma4:latest?"),
        ("gemma4:e4b", "Did you mean gemma4:latest?"),
        ("qwen3-8", "Did you mean Qwen/Qwen3-8B?"),
        ("QWEN3-8B", "Did you mean Qwen/Qwen3-8B?"),
        ("coder", "Did you mean org/a-very-long-name-of-a-coder-model?"),
        ("something-else", ""),
        ("Qwen/Qwen3-8B", ""),  # it is there: the question would make no sense
    ],
)
def test_the_closest_name_is_suggested(model: str, question: str) -> None:
    names = ("gemma4:latest", "Qwen/Qwen3-8B", "org/a-very-long-name-of-a-coder-model")
    assert suggest_name(model, _models(*names)) == question


def test_only_some_providers_can_install_a_model() -> None:
    far = ProviderConfig("far", "ollama", "http://me:not-a-real-one@10.0.0.5:11434")
    assert install_command(OLLAMA, "gemma4") == "ollama pull gemma4"
    command = install_command(far, "a b")
    assert command == "OLLAMA_HOST='http://(hidden)@10.0.0.5:11434' ollama pull 'a b'"
    assert install_command(SERVER, "gemma4") == ""
    assert install_command(PROGRAM, "opus") == ""
    assert install_command(INSIDE, "org/m") == "devtool models fetch mini"


@pytest.mark.parametrize(
    "provider, place, presence, pays",
    [
        (OLLAMA, "http://localhost:11434", "ollama answers", "local"),
        (
            ProviderConfig(
                "gw", "openai_compat", "https://me:not-a-real-one@a.example"
            ),
            "https://(hidden)@a.example",
            "gw answers",
            "api",
        ),
        (PROGRAM, "claude", "Claude Code is installed", "subscription"),
        (INSIDE, "inside devtool", "mini runs inside devtool", None),
    ],
)
def test_every_kind_of_provider_has_its_words(
    provider: ProviderConfig, place: str, presence: str, pays: str | None
) -> None:
    assert tell_place(provider) == place
    assert tell_presence(provider) == presence
    assert pays is None or provider.access_mode == pays


def test_some_names_are_in_no_list() -> None:
    """A program knows best what its default model is, and so does the server of MLX."""
    models = _models("opus", "sonnet")
    for provider, name in ((PROGRAM, "default"), (SERVER, "default_model")):
        assert is_open_choice(provider, name)
        assert find_model(provider, name, models) is None
        assert find_model(provider, "sonnet", models) == models[1]
        assert not is_open_choice(provider, "sonnet")
    assert not is_open_choice(SERVER, "default")
    assert find_model(SERVER, "default", models) == models[0]
