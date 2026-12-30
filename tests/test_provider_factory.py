"""Tests for devtool.utils.providers — building the adapter that a provider needs.

The adapters have their own tests: test_provider_ollama.py, test_provider_openai_compat.py,
test_provider_anthropic.py.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from devtool.config import ProviderConfig
from devtool.config.providers import PRESETS
from devtool.errors import (
    ConfigError,
    ModelNotFoundError,
    ProviderError,
    ProviderUnavailable,
)
from devtool.interfaces import GenerationOptions
from devtool.utils.providers import (
    build_embedding_model,
    build_language_model,
    list_models,
)

from .http_fakes import ScriptedAdapter, refused, reply

OLLAMA = ProviderConfig(
    "ollama", "ollama", "https://ollama.test:11434", keep_alive="7m"
)
WORK = ProviderConfig("work", "openai_compat", "https://work.test:8000/v1")
CLAUDE = ProviderConfig("gate", "anthropic", "https://gate.test:4000")
CLAUDE_ANSWER = (
    Path(__file__).parent / "fixtures/providers/anthropic/text.sse"
).read_bytes()
LIMITS = GenerationOptions(context_window=4096, max_output_tokens=100)


def _change(provider: ProviderConfig, **changes: Any) -> ProviderConfig:
    return ProviderConfig(**{**vars(provider), **changes})


def test_a_model_of_ollama(server: ScriptedAdapter) -> None:
    server.script = [reply(body={"response": " Hello \n", "done": True})]
    model = build_language_model(OLLAMA, "gemma4", LIMITS, timeout=42)
    assert model.generate("question", "system") == "Hello"
    request, options = server.sent[0]
    assert request.url == "https://ollama.test:11434/api/generate"
    assert "Authorization" not in request.headers
    assert options["timeout"] == (10, 42)
    assert server.payload() == {
        "model": "gemma4",
        "prompt": "question",
        "system": "system",
        "stream": False,
        "options": {"num_ctx": 4096, "num_predict": 100},
        "keep_alive": "7m",
    }


@pytest.mark.parametrize(
    ("changes", "sent"),
    [
        ({}, {"max_tokens": 100}),
        (
            {"max_tokens_field": "max_completion_tokens"},
            {"max_completion_tokens": 100},
        ),
    ],
)
def test_a_model_of_an_openai_compatible_server(
    server: ScriptedAdapter, changes: dict[str, Any], sent: dict[str, int]
) -> None:
    server.script = [reply(body={"choices": [{"message": {"content": "Hi"}}]})]
    model = build_language_model(_change(WORK, **changes), "gpt", LIMITS, timeout=42)
    assert model.generate("question", "system") == "Hi"
    assert server.sent[0][0].url == "https://work.test:8000/v1/chat/completions"
    payload = server.payload()
    messages = payload.pop("messages")
    assert messages[1] == {"role": "user", "content": "question"}
    assert payload == {"model": "gpt", "stream": False, **sent}


def test_no_limit_is_not_sent_to_an_openai_compatible_server(
    server: ScriptedAdapter,
) -> None:
    """Ollama knows -1 as "no limit". Elsewhere it is an invalid request."""
    server.script = [reply(body={"choices": [{"message": {"content": "Hi"}}]})]
    unlimited = GenerationOptions(max_output_tokens=-1)
    build_language_model(WORK, "gpt", unlimited, timeout=42).generate("q", "s")
    assert not {"max_tokens", "max_completion_tokens"} & set(server.payload())


@pytest.mark.parametrize("provider", [OLLAMA, WORK])
def test_the_key_and_the_timeout_of_a_provider(
    server: ScriptedAdapter,
    monkeypatch: pytest.MonkeyPatch,
    provider: ProviderConfig,
) -> None:
    monkeypatch.setenv("WORK_KEY", "s3cret")
    provider = _change(provider, api_key="ENV:WORK_KEY", request_timeout=900)
    chat = {"response": "Hi", "choices": [{"message": {"content": "Hi"}}]}
    vectors = {"embedding": [0.1], "data": [{"embedding": [0.1]}]}
    server.script = [reply(body=chat), reply(body=vectors)]
    llm = build_language_model(provider, "chat", LIMITS, timeout=42)
    assert llm.generate("question", "system") == "Hi"
    assert build_embedding_model(provider, "embed", timeout=42).embed("text") == [0.1]
    for request, options in server.sent:
        assert request.headers["Authorization"] == "Bearer s3cret"
        assert options["timeout"] == (10, 900)


@pytest.mark.parametrize("key", ["not-a-real-key", ""])
def test_a_model_of_the_claude_api(server: ScriptedAdapter, key: str) -> None:
    """Its key has a header of its own. A gateway may need none."""
    server.script = [reply(body=CLAUDE_ANSWER), reply(body={"data": [{"id": "m"}]})]
    provider = _change(CLAUDE, api_key=key, request_timeout=900)
    model = build_language_model(provider, "claude-haiku-5-5", LIMITS, timeout=42)
    assert model.generate("question", "system") == "Hello there"
    assert server.payload()["max_tokens"] == 100
    assert list_models(provider) == [{"id": "m"}]
    urls = [request.url for request, _ in server.sent]
    assert urls[0] == "https://gate.test:4000/v1/messages"
    assert urls[1].startswith("https://gate.test:4000/v1/models?")
    assert [options["timeout"] for _, options in server.sent] == [(10, 900), (10, 10)]
    for request, _ in server.sent:
        assert request.headers["anthropic-version"] == "2023-06-01"
        assert request.headers.get("x-api-key", "") == key
        assert "Authorization" not in request.headers


def test_the_claude_api_has_no_embeddings(server: ScriptedAdapter) -> None:
    """It is the reason that counts, even if the key is missing as well."""
    for provider in (CLAUDE, PRESETS["anthropic"]):
        with pytest.raises(ConfigError, match="cannot compute embeddings") as caught:
            build_embedding_model(provider, "m", timeout=42)
        assert caught.value.provider_name == provider.name
        assert "another model" in caught.value.hint
    assert server.sent == []


@pytest.mark.parametrize("build", [build_language_model, build_embedding_model])
def test_a_model_knows_where_it_runs(build: Callable[..., Any]) -> None:
    """The host name alone does not tell for a gateway, or for a tunnel."""
    how = {"options": LIMITS} if build is build_language_model else {}
    gateway = _change(WORK, base_url="http://localhost:4000/v1", gateway=True)
    assert build(gateway, "m", timeout=1, **how).info.locality == "cloud"
    tunnel = _change(gateway, declared_locality="lan")
    assert build(tunnel, "m", timeout=1, **how).info.locality == "lan"
    assert build(tunnel, "m", timeout=1, **how).info.provider_name == "work"


# ── The model that the server runs ───────────────────────────────────────────


def test_whatever_the_server_serves(server: ScriptedAdapter) -> None:
    server.script = [reply(body={"data": [{}, {"id": "qwen"}, {"id": "other"}]})]
    model = build_language_model(WORK, "default", LIMITS, timeout=42)
    assert model.info.model == "qwen"
    assert server.sent[0][0].url == "https://work.test:8000/v1/models"
    assert server.sent[0][1]["timeout"] == (10, 10)


@pytest.mark.parametrize("models", [[], [{}], [{"id": None}]])
def test_a_server_that_does_not_say(
    server: ScriptedAdapter, models: list[dict[str, Any]]
) -> None:
    server.script = [reply(body={"data": models})]
    with pytest.raises(ModelNotFoundError) as caught:
        build_embedding_model(WORK, "default", timeout=42)
    assert "work/<model>" in caught.value.hint


def test_ollama_may_have_a_model_called_default(server: ScriptedAdapter) -> None:
    assert build_embedding_model(OLLAMA, "default", 42).info.model == "default"
    assert server.sent == []


@pytest.mark.parametrize(
    ("provider", "url", "answer"),
    [
        (OLLAMA, "https://ollama.test:11434/api/tags", {"models": [{"name": "m"}]}),
        (WORK, "https://work.test:8000/v1/models", {"data": [{"name": "m"}]}),
    ],
)
def test_list_models_gives_up_quickly(
    server: ScriptedAdapter, provider: ProviderConfig, url: str, answer: dict[str, Any]
) -> None:
    server.script = [reply(body=answer)]
    assert list_models(_change(provider, request_timeout=900)) == [{"name": "m"}]
    request, options = server.sent[0]
    assert (request.url, options["timeout"]) == (url, (10, 10))


# ── Failures ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("provider", "message"),
    [
        (_change(WORK, type="inprocess"), "no support for the type inprocess"),
        (PRESETS["foundry-local"], "it needs a base_url"),
        (_change(WORK, base_url="ENV:WORK_URL"), "the variable WORK_URL"),
    ],
)
def test_a_provider_that_cannot_be_used(provider: ProviderConfig, message: str) -> None:
    for build in (
        lambda: build_language_model(provider, "m", LIMITS, 42),
        lambda: build_embedding_model(provider, "m", 42),
        lambda: list_models(provider),
    ):
        with pytest.raises(ConfigError, match=message) as caught:
            build()
        assert f"[providers.{provider.name}]" in caught.value.hint


def test_a_missing_key(server: ScriptedAdapter) -> None:
    with pytest.raises(ConfigError, match="WORK_KEY"):
        build_language_model(_change(WORK, api_key="ENV:WORK_KEY"), "m", LIMITS, 42)
    assert server.sent == []


def test_a_key_that_no_header_can_carry(server: ScriptedAdapter) -> None:
    broken = _change(WORK, api_key="secret\nkey")
    with pytest.raises(ProviderError, match="contains a character") as caught:
        build_language_model(broken, "m", LIMITS, 42)
    assert "secret" not in str(caught.value)
    assert server.sent == []


@pytest.mark.parametrize("provider", [OLLAMA, WORK])
def test_failures_are_typed_and_silent(
    server: ScriptedAdapter, capsys: pytest.CaptureFixture[str], provider: Any
) -> None:
    """The commands decide what to show: nothing in utils/ prints."""
    text = build_language_model(provider, "m", LIMITS, 42)
    for call in (
        lambda: text.generate("p", "s"),
        lambda: list(text.stream("p", "s")),
        lambda: build_embedding_model(provider, "m", 42).embed("text"),
        lambda: list_models(provider),
    ):
        server.script = [refused()]
        with pytest.raises(ProviderUnavailable) as caught:
            call()
        assert "Is the server running?" in caught.value.hint
    assert capsys.readouterr() == ("", "")
