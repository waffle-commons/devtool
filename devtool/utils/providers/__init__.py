"""One adapter per LLM API (RFC 028 §6).

An adapter only translates: a request into the JSON that the API expects, and its answer
into stream events. The ``HttpTransport`` it receives owns the endpoint, the credentials,
the timeouts and the retries. Adapters never read the config and never print.

The functions below build the adapter that a provider needs. This is where its API key is
looked up: a missing key only fails the commands that use this provider.
"""

from collections.abc import Callable, Mapping
from typing import Any

from ...config.providers import SERVED_MODEL, ProviderConfig
from ...config.secrets import resolve_headers
from ...errors import ConfigError, ModelNotFoundError
from ...interfaces import GenerationOptions, IEmbeddingModel, ILanguageModel
from ..http_transport import EgressRecord, HttpTransport
from ..subprocess_runner import SubprocessRunner
from . import inprocess
from ._bridge import BridgeLanguageModel
from .anthropic import API_VERSION, AnthropicLanguageModel
from .antigravity import AntigravityLanguageModel
from .claude_code import ClaudeCodeLanguageModel
from .ollama import OllamaEmbeddingModel, OllamaLanguageModel
from .openai_compat import OpenAICompatEmbeddingModel, OpenAICompatLanguageModel

_LIST_MODELS_TIMEOUT = 10  # seconds: a server that is up answers this at once
_BRIDGES: Mapping[str, type[BridgeLanguageModel]] = {
    "antigravity": AntigravityLanguageModel,
    "claude_code": ClaudeCodeLanguageModel,
}

OnEgress = Callable[[EgressRecord], None]


def build_language_model(
    provider: ProviderConfig,
    model: str,
    options: GenerationOptions,
    timeout: float,
    on_egress: OnEgress | None = None,
) -> ILanguageModel:
    """Build the adapter that generates text with *model*.

    Args:
        provider: Where the model runs.
        model: Its name there, or ``default`` for whatever the server serves.
        options: Used for the options that a request leaves unset.
        timeout: Seconds to wait for data, unless the provider has its own setting.
        on_egress: Called before every request. If it raises, nothing is sent.

    Raises:
        DevtoolError: If the provider cannot be used.
    """
    if provider.bridge:
        limit = provider.request_timeout or timeout
        bridge = _build_bridge(provider, model, options, limit, on_egress)
        bridge.check_version()
        return bridge
    model = _served_model(provider, model, on_egress)
    http = _connect(provider, model, provider.request_timeout or timeout, on_egress)
    if provider.type == "ollama":
        return OllamaLanguageModel(
            http, model, options=options, keep_alive=provider.keep_alive
        )
    if provider.type == "anthropic":
        return AnthropicLanguageModel(http, model, options=options)
    return OpenAICompatLanguageModel(
        http,
        model,
        options=options,
        max_tokens_field=provider.max_tokens_field,
        supports=provider.supports,
        least_context=provider.max_context,
    )


def build_embedding_model(
    provider: ProviderConfig,
    model: str,
    timeout: float,
    on_egress: OnEgress | None = None,
) -> IEmbeddingModel:
    """Build the adapter that computes embeddings. See ``build_language_model``."""
    if provider.type == "inprocess":
        return inprocess.InProcessEmbeddingModel(provider, model)
    if provider.type == "anthropic":
        raise ConfigError(
            f"{provider.name} cannot compute embeddings: the Claude API has none.",
            provider_name=provider.name,
            hint='Use another model for "embedding", such as ollama/nomic-embed-text.',
        )
    model = _served_model(provider, model, on_egress)
    http = _connect(provider, model, provider.request_timeout or timeout, on_egress)
    if provider.type == "ollama":
        return OllamaEmbeddingModel(http, model, keep_alive=provider.keep_alive)
    return OpenAICompatEmbeddingModel(http, model)


def list_models(
    provider: ProviderConfig, on_egress: OnEgress | None = None
) -> list[dict[str, Any]]:
    """Return the models that *provider* has, as it describes them.

    Raises:
        DevtoolError: If the provider cannot be used.
    """
    if provider.type == "inprocess":
        return inprocess.list_models(provider)
    if provider.bridge:
        options = GenerationOptions()
        bridge = _build_bridge(provider, "", options, _LIST_MODELS_TIMEOUT, on_egress)
        return bridge.list_models()
    http = _connect(provider, "", _LIST_MODELS_TIMEOUT, on_egress)
    if provider.type == "ollama":
        return OllamaLanguageModel(http, "").list_models()
    if provider.type == "anthropic":
        return AnthropicLanguageModel(http, "").list_models()
    return OpenAICompatLanguageModel(http, "").list_models()


def check_settings(provider: ProviderConfig) -> None:
    """Make sure that nothing is missing to ask *provider*. This sends nothing.

    A program tells its version, but not whether the user has signed in.

    Raises:
        DevtoolError: If the provider cannot be used.
    """
    provider.check()
    if provider.bridge:
        options, limit = GenerationOptions(), _LIST_MODELS_TIMEOUT
        _build_bridge(provider, "", options, limit, None).check_version()
    elif provider.base_url:
        _connect(provider, "", _LIST_MODELS_TIMEOUT, None).close()


def is_named_by_server(provider: ProviderConfig, model: str) -> bool:
    """Tell whether the server has to be asked which model this is, to build it."""
    has_servers = not provider.bridge and provider.type not in ("ollama", "inprocess")
    return has_servers and model == SERVED_MODEL


def _served_model(
    provider: ProviderConfig, model: str, on_egress: OnEgress | None
) -> str:
    """Replace ``default`` by the first model that the server lists and runs itself.

    One that it passes on to a cloud needs the consent of the user, who has to name it.
    """
    if not is_named_by_server(provider, model):
        return model
    listed = (str(m.get("id") or "") for m in list_models(provider, on_egress))
    names = [name for name in listed if name]
    for name in names:
        if not provider.forwards(name):
            return name
    message = f"{provider.name} does not say which model it serves."
    hint = f"Name it: {provider.name}/<model>."
    if names:
        message = f"{provider.name} only lists models that run in the cloud."
        hint = f"To use one of them, name it: {provider.name}/{names[0]}."
    raise ModelNotFoundError(message, provider_name=provider.name, hint=hint)


def _build_bridge(
    provider: ProviderConfig,
    model: str,
    options: GenerationOptions,
    timeout: float,
    on_egress: OnEgress | None,
) -> BridgeLanguageModel:
    """Build the adapter for a program that works on the plan of the user."""
    provider.check()
    adapter = _BRIDGES[provider.type]
    runner = SubprocessRunner(
        provider.binary,
        provider_name=provider.name,
        model=model,
        host=provider.host,
        variables=adapter.variables,
        install_hint=adapter.install_hint,
        silence_limit=timeout,
        on_egress=on_egress,
    )
    return adapter(runner, model, options=options)


def _connect(
    provider: ProviderConfig, model: str, timeout: float, on_egress: OnEgress | None
) -> HttpTransport:
    provider.check()
    headers = resolve_headers(provider)
    if provider.type == "anthropic":
        headers = {"anthropic-version": API_VERSION} | headers
    return HttpTransport(
        provider.base_url,
        provider_name=provider.name,
        model=model,
        headers=headers,
        read_timeout=timeout,
        locality=provider.locality,
        allow_insecure_http=provider.allow_insecure_http,
        on_egress=on_egress,
    )
