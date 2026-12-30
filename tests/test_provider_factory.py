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
from devtool.interfaces import ChatRequest, GenerationOptions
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
CHAT = {"choices": [{"message": {"content": "Hi"}}]}


def _change(provider: ProviderConfig, **changes: Any) -> ProviderConfig:
    return ProviderConfig(**{**vars(provider), **changes})


def test_a_model_of_ollama(server: ScriptedAdapter) -> None:
    server.script = [reply(body={"message": {"content": " Hello \n"}, "done": True})]
    model = build_language_model(OLLAMA, "gemma4", LIMITS, timeout=42)
    assert model.generate("question", "system") == "Hello"
    request, options = server.sent[0]
    assert request.url == "https://ollama.test:11434/api/chat"
    assert "Authorization" not in request.headers
    assert options["timeout"] == (10, 42)
    assert server.payload() == {
        "model": "gemma4",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "question"},
        ],
        "stream": False,
        "truncate": False,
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
    answer = {"message": {"content": "Hi"}}
    chat = {**answer, "choices": [answer]}
    vectors = {"embeddings": [[0.1]], "data": [{"embedding": [0.1]}]}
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


def test_a_gateway_that_wants_other_headers(server: ScriptedAdapter) -> None:
    server.script = [reply(body=CLAUDE_ANSWER)]
    version = {"anthropic-version": "made-up"}
    provider = _change(
        CLAUDE,
        api_key="not-a-real-key",
        auth_header="Authorization",
        extra_headers=version,
    )
    build_language_model(provider, "claude-haiku-5-5", LIMITS, 1).generate("q", "s")
    headers = server.sent[0][0].headers
    assert headers["Authorization"] == "Bearer not-a-real-key"
    assert headers["anthropic-version"] == "made-up"
    assert "x-api-key" not in headers


def test_what_a_preset_knows_is_not_asked(server: ScriptedAdapter) -> None:
    provider = _change(PRESETS["cerebras"], api_key="not-a-real-key")
    model = build_language_model(provider, "m", LIMITS, timeout=42)
    known = model.info.capabilities
    assert (known.max_context, known.least_context) == (None, 64_000)
    assert server.sent == []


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


def test_what_a_server_supports_and_expects(server: ScriptedAdapter) -> None:
    azure = _change(
        PRESETS["azure-openai"],
        base_url="https://made-up.openai.azure.com/openai/v1",
        api_key="not-a-real-key",
        extra_headers={"X-Team": "not-a-real-token"},
    )
    server.script = [reply(body=CHAT)]
    options = GenerationOptions(max_output_tokens=9, reasoning="low")
    model = build_language_model(azure, "my-deployment", options, timeout=42)
    assert model.generate("question", "system") == "Hi"
    headers = server.sent[0][0].headers
    assert headers["api-key"] == "not-a-real-key"
    assert headers["X-Team"] == "not-a-real-token"
    assert "Authorization" not in headers
    payload = server.payload()
    assert payload["reasoning_effort"] == "low"
    assert payload["max_completion_tokens"] == 9


def test_nothing_identifies_devtool_or_its_user(server: ScriptedAdapter) -> None:
    server.script = [reply(body=CHAT)]
    build_language_model(WORK, "gpt", LIMITS, timeout=42).generate("q", "s")
    headers = {name.lower() for name in server.sent[0][0].headers}
    assert headers == {
        "accept",
        "accept-encoding",
        "connection",
        "content-length",
        "content-type",
        "user-agent",
    }
    assert server.sent[0][0].headers["User-Agent"].startswith("python-requests/")


# ── Hugging Face, in the cloud and on this machine ───────────────────────────

HUB = PRESETS["huggingface"]
ENDPOINT = ProviderConfig(
    "mine",
    "openai_compat",
    "https://made-up.us-east-1.aws.endpoints.huggingface.cloud/v1",
    api_key="ENV:HF_TOKEN",
)


@pytest.mark.parametrize("provider", [HUB, ENDPOINT])
def test_a_model_in_the_cloud_of_hugging_face(
    server: ScriptedAdapter, monkeypatch: pytest.MonkeyPatch, provider: ProviderConfig
) -> None:
    monkeypatch.setenv("HF_TOKEN", "not-a-real-key")
    server.script = [reply(body=CHAT)]
    name = "openai/gpt-oss-120b:groq"
    model = build_language_model(provider, name, LIMITS, timeout=42)
    assert model.generate("question", "system") == "Hi"
    request = server.sent[0][0]
    assert request.url == f"{provider.base_url}/chat/completions"
    assert request.headers["Authorization"] == "Bearer not-a-real-key"
    assert server.payload()["model"] == model.info.model == name
    assert model.info.locality == "cloud"


@pytest.mark.parametrize(
    ("provider", "model", "expected"),
    [
        (HUB, "openai/gpt-oss-120b", True),
        (HUB, "openai/gpt-oss-120b:fastest", True),
        (HUB, "openai/gpt-oss-120b:cheapest", True),
        (HUB, "openai/gpt-oss-120b:groq", False),
        (ENDPOINT, "openai/gpt-oss-120b", False),
        (PRESETS["groq"], "openai/gpt-oss-120b", False),
    ],
)
def test_who_decides_which_company_runs_a_model(
    provider: ProviderConfig, model: str, expected: bool
) -> None:
    assert provider.is_auto_routed(model) is expected
    assert _change(provider, name="another").is_auto_routed(model) is expected


def test_transformers_serve_refuses_unknown_fields(server: ScriptedAdapter) -> None:
    """It does not know how much a model should reason, so it is not told."""
    event = (
        b'data: {"choices": [{"delta": {"content": "Hi"}, "finish_reason": "stop"}]}'
    )
    server.script = [reply(body=event)]
    options = GenerationOptions(reasoning="low")
    local = PRESETS["transformers-serve"]
    model = build_language_model(local, "Qwen/Qwen3-0.6B", options, timeout=42)
    request = ChatRequest.single_turn("system", "question")
    assert [e.text for e in model.stream_events(request)] == ["Hi", ""]
    assert model.info.locality == "local"
    assert {*server.payload()} == {"model", "messages", "stream", "stream_options"}


def test_embeddings_of_tei(server: ScriptedAdapter) -> None:
    server.script = [reply(body={"data": [{"embedding": [0.1, 0.2]}]})]
    model = build_embedding_model(PRESETS["tei"], "BAAI/bge-small-en-v1.5", timeout=42)
    assert model.embed("text") == [0.1, 0.2]
    assert server.sent[0][0].url == "http://localhost:8080/v1/embeddings"
    assert server.payload() == {"model": "BAAI/bge-small-en-v1.5", "input": ["text"]}


# ── The model that the server runs ───────────────────────────────────────────


def test_mlx_has_a_name_for_the_model_it_runs() -> None:
    """Its list has every model on the disk, so the first one may be another."""
    assert PRESETS["mlx"].model_for("default") == "default_model"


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


def test_a_model_that_is_passed_on_to_a_cloud_has_to_be_named(
    server: ScriptedAdapter,
) -> None:
    """Ollama lists those of its cloud too. Using one needs the consent of the user."""
    ollama = _change(WORK, base_url="http://localhost:11434/v1")
    cloud = {"id": "gpt-oss:120b-cloud"}
    lists = [[cloud, {"id": "gemma4"}], [{}, cloud], [cloud]]
    server.script = [reply(body={"data": models}) for models in lists]
    model = build_language_model(ollama, "default", LIMITS, timeout=42)
    assert model.info.model == "gemma4"
    with pytest.raises(
        ModelNotFoundError, match="only lists models that run"
    ) as caught:
        build_embedding_model(ollama, "default", timeout=42)
    assert "work/gpt-oss:120b-cloud" in caught.value.hint
    # This provider is in the cloud itself, so the consent covers all that it lists.
    model = build_language_model(WORK, "default", LIMITS, timeout=42)
    assert model.info.model == cloud["id"]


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
