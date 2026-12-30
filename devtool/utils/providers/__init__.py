"""One adapter per LLM API (RFC 028 §6).

An adapter only translates: a request into the JSON that the API expects, and its answer
into stream events. The ``HttpTransport`` it receives owns the endpoint, the credentials,
the timeouts and the retries. Adapters never read the config and never print.

The functions below build the adapter that a provider needs. This is where its API key is
looked up: a missing key only fails the commands that use this provider.
"""

from typing import Any

from ...config.providers import SERVED_MODEL, ProviderConfig
from ...config.secrets import resolve_key
from ...errors import ConfigError, ModelNotFoundError
from ...interfaces import GenerationOptions, IEmbeddingModel, ILanguageModel
from ..http_transport import HttpTransport
from ._shared import given
from .anthropic import API_VERSION, AnthropicLanguageModel
from .ollama import OllamaEmbeddingModel, OllamaLanguageModel
from .openai_compat import OpenAICompatEmbeddingModel, OpenAICompatLanguageModel

_LIST_MODELS_TIMEOUT = 10  # seconds: a server that is up answers this at once


def build_language_model(
    provider: ProviderConfig, model: str, options: GenerationOptions, timeout: float
) -> ILanguageModel:
    """Build the adapter that generates text with *model*.

    Args:
        provider: Where the model runs.
        model: Its name there, or ``default`` for whatever the server serves.
        options: Used for the options that a request leaves unset.
        timeout: Seconds to wait for data, unless the provider has its own setting.

    Raises:
        DevtoolError: If the provider cannot be used.
    """
    model = _served_model(provider, model)
    http = _connect(provider, model, provider.request_timeout or timeout)
    if provider.type == "ollama":
        return OllamaLanguageModel(
            http, model, options=options, keep_alive=provider.keep_alive
        )
    if provider.type == "anthropic":
        return AnthropicLanguageModel(http, model, options=options)
    return OpenAICompatLanguageModel(
        http, model, options=options, max_tokens_field=provider.max_tokens_field
    )


def build_embedding_model(
    provider: ProviderConfig, model: str, timeout: float
) -> IEmbeddingModel:
    """Build the adapter that computes embeddings. See ``build_language_model``."""
    if provider.type == "anthropic":
        raise ConfigError(
            f"{provider.name} cannot compute embeddings: the Claude API has none.",
            provider_name=provider.name,
            hint='Use another model for "embedding", such as ollama/nomic-embed-text.',
        )
    model = _served_model(provider, model)
    http = _connect(provider, model, provider.request_timeout or timeout)
    if provider.type == "ollama":
        return OllamaEmbeddingModel(http, model, keep_alive=provider.keep_alive)
    return OpenAICompatEmbeddingModel(http, model)


def list_models(provider: ProviderConfig) -> list[dict[str, Any]]:
    """Return the models that *provider* has, as it describes them.

    Raises:
        DevtoolError: If the provider cannot be used.
    """
    http = _connect(provider, "", _LIST_MODELS_TIMEOUT)
    if provider.type == "ollama":
        return OllamaLanguageModel(http, "").list_models()
    if provider.type == "anthropic":
        return AnthropicLanguageModel(http, "").list_models()
    return OpenAICompatLanguageModel(http, "").list_models()


def _served_model(provider: ProviderConfig, model: str) -> str:
    """Replace ``default`` by the first model that the server lists."""
    if model != SERVED_MODEL or provider.type == "ollama":
        return model
    names = (str(served.get("id") or "") for served in list_models(provider))
    name = next(filter(None, names), "")
    if name:
        return name
    raise ModelNotFoundError(
        f"{provider.name} does not say which model it serves.",
        provider_name=provider.name,
        hint=f"Name it: {provider.name}/<model>.",
    )


def _connect(provider: ProviderConfig, model: str, timeout: float) -> HttpTransport:
    provider.check()
    key = resolve_key(provider)
    return HttpTransport(
        provider.base_url,
        provider_name=provider.name,
        model=model,
        headers=_headers(provider.type, key),
        read_timeout=timeout,
        locality=provider.locality,
        allow_insecure_http=True,  # https becomes mandatory with the egress guard (P3)
    )


def _headers(type: str, key: str) -> dict[str, str]:
    """Return the headers that an API of this *type* needs, with the key if any."""
    if type == "anthropic":
        return given(**{"anthropic-version": API_VERSION, "x-api-key": key or None})
    return {"Authorization": f"Bearer {key}"} if key else {}
