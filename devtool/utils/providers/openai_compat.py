"""Adapter for every server that speaks the OpenAI chat API (RFC 028 §6.2)."""

from itertools import chain
from typing import Any, Iterator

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
from ..sse import parse_ndjson, parse_sse
from ._shared import given, to_events, to_vector


class OpenAICompatLanguageModel(ILanguageModel):
    """Text generation through ``/chat/completions``.

    The API has no field for ``GenerationOptions.context_window``: the server decides.
    ``reasoning`` is not sent yet, because some servers reject unknown fields (P6).

    Args:
        http: Transport bound to the API root, version segment included (``…/v1``).
        model: Model name, as the server knows it.
        options: Used for the options that a request leaves unset.
        max_tokens_field: How the server calls the output limit. A negative limit means
            none, and is not sent.
    """

    def __init__(
        self,
        http: HttpTransport,
        model: str,
        *,
        options: GenerationOptions = GenerationOptions(),
        max_tokens_field: str = "max_tokens",
    ) -> None:
        self.info = _model_info(http, model, Capabilities(list_models=True))
        self._http = http
        self._options = options
        self._max_tokens_field = max_tokens_field

    def stream_events(self, request: ChatRequest) -> Iterator[StreamEvent]:
        """Answer step by step, as the model writes."""
        payload = self._payload(request, stream=True)
        lines = self._http.stream_lines("POST", "/chat/completions", payload)
        # Every `data:` line is a whole JSON object here, and some servers leave out the
        # blank line that should end each event. Adding one keeps the stream live.
        ended = chain.from_iterable((line, "") for line in lines)
        parts = parse_ndjson(event.data for event in parse_sse(ended))
        return to_events(self._http, parts, _convert)

    def complete(self, request: ChatRequest) -> Completion:
        """Answer in one piece."""
        payload = self._payload(request, stream=False)
        answer = self._http.request_json("POST", "/chat/completions", payload)
        return Completion.from_events(to_events(self._http, [answer], _convert))

    def list_models(self) -> list[dict[str, Any]]:
        """Return the models this key can use, as the server describes them.

        Raises:
            ProviderError: If the server cannot be reached, or refuses the key.
        """
        answer = self._http.request_json("GET", "/models")
        if "data" not in answer:
            raise self._http.malformed_answer()
        return answer["data"] or []

    def _payload(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        options = request.options.with_defaults(self._options)
        limit = options.max_output_tokens
        settings = given(
            **{self._max_tokens_field: limit if limit is None or limit > 0 else None},
            temperature=options.temperature,
        )
        turns = [{"role": m.role, "content": m.content} for m in request.messages]
        return {
            "model": self.info.model,
            "messages": [{"role": "system", "content": request.system}, *turns],
            "stream": stream,
            **settings,
            **options.extra,
        }


class OpenAICompatEmbeddingModel(IEmbeddingModel):
    """Embeddings through ``/embeddings``.

    Args:
        http: Transport bound to the API root, version segment included (``…/v1``).
        model: Model name, as the server knows it.
    """

    def __init__(self, http: HttpTransport, model: str) -> None:
        capabilities = Capabilities(streaming=False, embeddings=True)
        self.info = _model_info(http, model, capabilities)
        self._http = http

    def embed(self, text: str) -> list[float]:
        """Return a vector embedding for *text*."""
        payload = {"model": self.info.model, "input": text}
        answer = self._http.request_json("POST", "/embeddings", payload)
        try:
            vector = answer["data"][0]["embedding"]
        except (IndexError, KeyError, TypeError) as exc:
            raise self._http.malformed_answer() from exc
        return to_vector(self._http, vector)


def _model_info(
    http: HttpTransport, model: str, capabilities: Capabilities
) -> ModelInfo:
    return ModelInfo(
        provider_name=http.provider_name,
        provider_type="openai_compat",
        model=model,
        locality=http.locality,
        access_mode="api" if http.locality == "cloud" else "local",
        capabilities=capabilities,
    )


def _convert(part: dict[str, Any]) -> list[StreamEvent] | None:
    """Map a whole answer (``message``), or one streamed chunk of it (``delta``).

    Separate reasoning fields are still ignored, as before this adapter (P6).
    """
    if "choices" not in part:
        return None
    events: list[StreamEvent] = []
    for choice in (part["choices"] or [])[:1]:
        content = (choice.get("delta") or choice.get("message") or {}).get("content")
        if content:
            events.append(StreamEvent("text", content))
        reason = choice.get("finish_reason")
        if reason:
            stop_reason = "end" if reason == "stop" else reason
            events.append(StreamEvent("done", stop_reason=stop_reason))
    counts = part.get("usage")
    if counts:
        usage = Usage(
            counts.get("prompt_tokens") or 0, counts.get("completion_tokens") or 0
        )
        events.append(StreamEvent("usage", usage=usage))
    return events
