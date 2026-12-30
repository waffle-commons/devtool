"""Adapter for the native Ollama API (RFC 028 §6.1)."""

import shlex
from contextlib import contextmanager
from typing import Any, Iterator

from ...config.providers import PRESETS
from ...errors import ModelNotFoundError
from ...interfaces import (
    Capabilities,
    ChatRequest,
    Completion,
    GenerationOptions,
    IEmbeddingModel,
    ILanguageModel,
    ModelInfo,
    StreamEvent,
    Usage,
)
from ..http_transport import HttpTransport
from ..sse import parse_ndjson
from ._shared import given, to_events, to_vector


def full_name(model: str) -> str:
    """Return the name that Ollama looks up: it ignores case, and has a default tag."""
    name = model.lower()
    return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"


def pull_command(address: str, model: str) -> str:
    """Return the command that installs *model* on the server at *address*."""
    command = f"ollama pull {shlex.quote(model)}"
    if address == PRESETS["ollama"].base_url:  # the one that Ollama itself assumes
        return command
    return f"OLLAMA_HOST={shlex.quote(address)} {command}"


class OllamaLanguageModel(ILanguageModel):
    """Text generation through ``/api/generate``.

    ``GenerationOptions.reasoning`` is not sent yet: it comes with ``/api/chat`` (P6).

    Args:
        http: Transport bound to the Ollama server.
        model: Name of an installed model, such as ``gemma4:latest``.
        options: Used for the options that a request leaves unset.
        keep_alive: How long Ollama keeps the model in memory, such as ``10m``.
    """

    def __init__(
        self,
        http: HttpTransport,
        model: str,
        *,
        options: GenerationOptions = GenerationOptions(),
        keep_alive: str | int | None = None,
    ) -> None:
        self.info = _model_info(http, model, Capabilities(list_models=True))
        self._http = http
        self._options = options
        self._keep_alive = keep_alive

    def stream_events(self, request: ChatRequest) -> Iterator[StreamEvent]:
        """Answer step by step, as the model writes."""
        payload = self._payload(request, stream=True)
        with _pull_hint(self._http, self.info.model):
            lines = self._http.stream_lines("POST", "/api/generate", payload)
            yield from to_events(self._http, parse_ndjson(lines), _convert)

    def complete(self, request: ChatRequest) -> Completion:
        """Answer in one piece."""
        payload = self._payload(request, stream=False)
        with _pull_hint(self._http, self.info.model):
            answer = self._http.request_json("POST", "/api/generate", payload)
        return Completion.from_events(to_events(self._http, [answer], _convert))

    def list_models(self) -> list[dict[str, Any]]:
        """Return the installed models, as Ollama describes them.

        Raises:
            ProviderError: If the server cannot be reached, or is not Ollama.
        """
        answer = self._http.request_json("GET", "/api/tags")
        if "models" not in answer:
            raise self._http.malformed_answer()
        return answer["models"] or []

    def _payload(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        # This endpoint takes a single prompt; conversations need /api/chat (P6).
        [message] = request.messages
        options = request.options.with_defaults(self._options)
        settings = given(
            num_ctx=options.context_window,
            num_predict=options.max_output_tokens,
            temperature=options.temperature,
        )
        return {
            "model": self.info.model,
            "prompt": message.content,
            "system": request.system,
            "stream": stream,
            "options": {**settings, **options.extra},
            **given(keep_alive=self._keep_alive),
        }


class OllamaEmbeddingModel(IEmbeddingModel):
    """Embeddings through ``/api/embeddings``.

    Args:
        http: Transport bound to the Ollama server.
        model: Name of an installed embedding model.
        keep_alive: How long Ollama keeps the model in memory, such as ``10m``.
    """

    def __init__(
        self,
        http: HttpTransport,
        model: str,
        *,
        keep_alive: str | int | None = None,
    ) -> None:
        capabilities = Capabilities(streaming=False, embeddings=True)
        self.info = _model_info(http, model, capabilities)
        self._http = http
        self._keep_alive = keep_alive

    def embed(self, text: str) -> list[float]:
        """Return a vector embedding for *text*."""
        payload = {
            "model": self.info.model,
            "prompt": text,
            **given(keep_alive=self._keep_alive),
        }
        with _pull_hint(self._http, self.info.model):
            answer = self._http.request_json("POST", "/api/embeddings", payload)
        return to_vector(self._http, answer.get("embedding"))


def _model_info(
    http: HttpTransport, model: str, capabilities: Capabilities
) -> ModelInfo:
    return ModelInfo(
        provider_name=http.provider_name,
        provider_type="ollama",
        model=model,
        locality=http.locality,
        access_mode="local",
        capabilities=capabilities,
    )


@contextmanager
def _pull_hint(http: HttpTransport, model: str) -> Iterator[None]:
    """Say how to install a missing model."""
    try:
        yield
    except ModelNotFoundError as error:
        error.hint = f"Run `{pull_command(http.base_url, model)}`."
        raise


def _convert(part: dict[str, Any]) -> list[StreamEvent] | None:
    """Map a whole answer, or one streamed chunk: both have the same fields.

    The separate ``thinking`` field is still ignored, as before this adapter (P6).
    """
    if "response" not in part and "done" not in part:
        return None
    events: list[StreamEvent] = []
    if part.get("response"):
        events.append(StreamEvent("text", part["response"]))
    if part.get("done"):
        if "eval_count" in part:
            usage = Usage(part.get("prompt_eval_count") or 0, part["eval_count"] or 0)
            events.append(StreamEvent("usage", usage=usage))
        reason = part.get("done_reason")
        stop_reason = "end" if reason == "stop" else reason
        events.append(StreamEvent("done", stop_reason=stop_reason))
    return events
