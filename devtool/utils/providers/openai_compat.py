"""Adapter for every server that speaks the OpenAI chat API (RFC 028 §6.2)."""

import re
from contextlib import suppress
from typing import Any, Collection, Iterable, Iterator, Sequence

from ...config.providers import OPTIONAL_FIELDS
from ...errors import (
    ContextLengthExceededError,
    ProviderError,
    RequestRefusedError,
)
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
from ..sse import SSE_DONE, parse_ndjson, parse_sse
from ._shared import AskedCapabilities, given, to_events, to_vectors

_LIMIT_FIELDS = ("max_tokens", "max_completion_tokens")
# What a server may refuse although it is part of the API, because of the model.
_REFUSABLE = (
    *_LIMIT_FIELDS,
    "temperature",
    "reasoning_effort",
    "stream_options",
    "stream",
)
# The levels of ``GenerationOptions.reasoning``, and the next best for those that not all
# models have.
_EFFORTS = {
    "off": ("none", "low"),
    "low": ("low",),
    "medium": ("medium",),
    "high": ("high",),
    "max": ("max", "high"),
}
# How servers call the ends of an answer that have a name of our own.
_STOP_REASONS = {"stop": "end", "model_length": "window", "abort": "aborted"}
# How servers call the context window in their list of models.
_CONTEXT_FIELDS = (
    "max_model_len",
    "context_length",
    "context_window",
    "max_context_length",
)


class OpenAICompatLanguageModel(ILanguageModel):
    """Text generation through ``/chat/completions``.

    The API has no field for ``GenerationOptions.context_window``: the server decides.

    Not all models accept the same fields. When the server says that it refuses one, the
    request is sent again with the other name of that field, or without it, and so are
    those that follow. The same goes for an output limit that takes too much of the context
    window: some servers refuse a text that does not fit together with the longest answer.

    Args:
        http: Transport bound to the API root, version segment included (``…/v1``).
        model: Model name, as the server knows it.
        options: Used for the options that a request leaves unset.
        max_tokens_field: How the server calls the output limit. A negative limit means
            none, and is not sent.
        supports: The fields among ``OPTIONAL_FIELDS`` that the server knows. The others
            are never sent.
        max_context: How much the model can read, in tokens. Without it, the server is
            asked when something needs to know.
    """

    def __init__(
        self,
        http: HttpTransport,
        model: str,
        *,
        options: GenerationOptions = GenerationOptions(),
        max_tokens_field: str = "max_tokens",
        supports: Collection[str] = (),
        least_context: int | None = None,
    ) -> None:
        capabilities = AskedCapabilities(
            lambda: None if least_context else find_context_window(http, model),
            reasoning_stream=True,
            list_models=True,
            least_context=least_context,
        )
        self.info = _model_info(http, model, capabilities)
        self._http = http
        self._options = options
        self._limit_fields = dict.fromkeys((max_tokens_field, *_LIMIT_FIELDS))
        self._supports = supports
        self._refused: set[str] = set()  # names of fields, and levels of reasoning
        self._highest_limit: int | None = None  # for the answer

    def stream_events(self, request: ChatRequest) -> Iterator[StreamEvent]:
        """Answer step by step, as the model writes."""
        return self._answer(request, stream=True)

    def complete(self, request: ChatRequest) -> Completion:
        """Answer in one piece."""
        return Completion.from_events(self._answer(request, stream=False))

    def list_models(self) -> list[dict[str, Any]]:
        """Return the models this key can use, as the server describes them.

        Raises:
            ProviderError: If the server cannot be reached, or refuses the key.
        """
        answer = self._http.request_json("GET", "/models", list_field="data")
        if "data" not in answer:
            raise self._http.malformed_answer()
        return answer["data"] or []

    def _answer(self, request: ChatRequest, *, stream: bool) -> Iterator[StreamEvent]:
        """Send *request* until the server refuses none of its settings anymore."""
        started = False
        while True:
            payload = self._payload(request, stream=stream)
            try:
                for event in self._send(payload):
                    started = True
                    yield event
                return
            except RequestRefusedError as error:
                refused = _find_refused(payload, error.message)
                if started or refused <= self._refused:
                    raise
                self._refused |= refused
            except ContextLengthExceededError:
                if started or not self._leave_room(payload):
                    raise

    def _leave_room(self, payload: dict[str, Any]) -> bool:
        """Give the answer half of the context window at most, if it can have more now."""
        asked = max(payload.get(field) or 0 for field in _LIMIT_FIELDS)
        half = (self.info.capabilities.max_context or 0) // 2
        if not 0 < half < asked or half == self._highest_limit:
            return False
        self._highest_limit = half
        return True

    def _send(self, payload: dict[str, Any]) -> Iterator[StreamEvent]:
        if not payload.get("stream"):
            answer = self._http.request_json("POST", "/chat/completions", payload)
            return to_events(self._http, [answer], _convert)
        lines = self._http.stream_lines("POST", "/chat/completions", payload)
        return self._until_the_end(lines)

    def _until_the_end(self, lines: Iterable[str]) -> Iterator[StreamEvent]:
        """Map a stream. One that neither says why nor that it ends has broken off.

        Some servers end every answer by closing the connection, so this looks the same as
        an answer in the middle of which they failed.
        """
        is_over = False

        def _separate() -> Iterator[str]:
            # Every `data:` line is a whole JSON object here, and some servers leave out
            # the blank line that should end each event. Adding one keeps the stream live.
            nonlocal is_over
            for line in lines:
                is_over = is_over or line.removeprefix("data:").strip() == SSE_DONE
                yield from (line, "")

        parts = parse_ndjson(event.data for event in parse_sse(_separate()))
        for event in to_events(self._http, parts, _convert):
            if event.kind == "done" and not event.stop_reason and not is_over:
                raise self._http.cut_answer()
            yield event

    def _payload(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        options = request.options.with_defaults(self._options)
        limit = options.max_output_tokens
        if limit and self._highest_limit:
            limit = min(limit, self._highest_limit)
        stream = stream and "stream" not in self._refused
        settings: dict[str, Any] = {
            "stream": stream,
            "temperature": options.temperature,
            "reasoning_effort": self._first_accepted(
                _EFFORTS.get(options.reasoning or "", ())
            ),
            "stream_options": {"include_usage": True} if stream else None,
        }
        limit_field = self._first_accepted(self._limit_fields)
        if limit_field and limit and limit > 0:
            settings[limit_field] = limit
        left_out = self._refused | ({*OPTIONAL_FIELDS} - {*self._supports})
        turns = [{"role": m.role, "content": m.content} for m in request.messages]
        return {
            "model": self.info.model,
            "messages": [{"role": "system", "content": request.system}, *turns],
            **{k: v for k, v in given(**settings).items() if k not in left_out},
            **options.extra,
        }

    def _first_accepted(self, choices: Iterable[str]) -> str | None:
        return next((name for name in choices if name not in self._refused), None)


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
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per text, in the same order."""
        payload = {"model": self.info.model, "input": list(texts)}
        answer = self._http.request_json("POST", "/embeddings", payload)
        try:
            # The order of the answer is not guaranteed. Without numbers, it has to do.
            numbered = [
                (item.get("index", place), item["embedding"])
                for place, item in enumerate(answer["data"])
            ]
            numbered.sort(key=lambda pair: pair[0])
        except (AttributeError, KeyError, TypeError) as exc:
            raise self._http.malformed_answer() from exc
        vectors = [vector for _, vector in numbered]
        return to_vectors(self._http, vectors, len(texts))


def find_context_window(http: HttpTransport, model: str) -> int | None:
    """Ask a server how much *model* can read. There is no standard way to tell it.

    Args:
        http: Transport bound to the root of the API.
        model: Model name, as the server knows it.

    Returns:
        The size of the context window in tokens, or None if the server does not tell.
    """
    places = {"/models": _read_model_list}
    if http.locality != "cloud":  # llama.cpp and LM Studio have an API of their own too
        places |= {"../props": _read_props, "../api/v1/models": _read_lmstudio_list}
    for path, read in places.items():
        with suppress(ProviderError, AttributeError, LookupError, TypeError):
            size = read(http.request_json("GET", path, list_field="data"), model)
            if isinstance(size, int) and size > 0:
                return size
    return None


def _read_model_list(answer: dict[str, Any], model: str) -> Any:
    listed: dict[str, dict[str, Any]] = {}
    for known in answer["data"]:
        listed |= dict.fromkeys((known["id"], *(known.get("aliases") or ())), known)
    if len(answer["data"]) == 1:  # a server with a single model answers to any name
        listed[model] = answer["data"][0]
    name, _, company = model.partition(":")
    known = listed.get(model) or listed[name]
    if known.get("providers"):  # on Hugging Face, each company has a limit of its own
        limits = {p["provider"]: p.get("context_length") for p in known["providers"]}
        return limits.get(company) or min(filter(None, limits.values()), default=None)
    sizes = [known.get(field) for field in _CONTEXT_FIELDS]
    sizes.append((known.get("meta") or {}).get("n_ctx"))  # llama.cpp
    return next(filter(None, sizes), None)


def _read_props(answer: dict[str, Any], model: str) -> Any:
    return answer["default_generation_settings"]["n_ctx"]


def _read_lmstudio_list(answer: dict[str, Any], model: str) -> Any:
    for known in answer["models"]:
        loaded = {m["id"]: m["config"] for m in known["loaded_instances"]}
        if model in (known["key"], *loaded):
            sizes = [config["context_length"] for config in loaded.values()]
            return next(iter(sizes), known["max_context_length"])
    return None


def _find_refused(payload: dict[str, Any], complaint: str) -> set[str]:
    """List what *complaint*, an error of the server, says about fields of *payload*."""
    named = {
        field
        for field in _REFUSABLE
        if field in payload and re.search(rf"\b{field}\b", complaint)
    }
    # The model may know the field, but not this level.
    return {payload[f] if f == "reasoning_effort" else f for f in named}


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
    """Map a whole answer (``message``), or one streamed chunk of it (``delta``)."""
    if "choices" not in part:
        return None
    events: list[StreamEvent] = []
    for choice in (part["choices"] or [])[:1]:
        message = choice.get("delta") or choice.get("message") or {}
        # Two names for the same text: a server that sends both repeats itself.
        thinking = message.get("reasoning_content") or message.get("reasoning")
        if thinking:
            events.append(StreamEvent("thinking", thinking))
        events += _convert_content(message.get("content"))
        reason = choice.get("finish_reason")
        if reason:
            stop_reason = _STOP_REASONS.get(reason, reason)
            events.append(StreamEvent("done", stop_reason=stop_reason))
    counts = part.get("usage")
    if counts:
        usage = Usage(
            counts.get("prompt_tokens") or 0, counts.get("completion_tokens") or 0
        )
        events.append(StreamEvent("usage", usage=usage))
    return events


def _convert_content(content: Any) -> Iterator[StreamEvent]:
    """Map the text of an answer. Mistral sends a list, with the reasoning as a part."""
    if not isinstance(content, list):
        if content:
            yield StreamEvent("text", content)
        return
    for part in content:
        if part["type"] == "thinking":
            texts = (piece.get("text", "") for piece in part["thinking"])
            yield StreamEvent("thinking", "".join(texts))
        elif part["type"] == "text":
            yield StreamEvent("text", part["text"])
