"""Adapter for the native Ollama API (RFC 028 §6.1)."""

import shlex
from contextlib import contextmanager
from functools import cached_property
from typing import Any, Iterator, Sequence

from ...config.providers import PRESETS
from ...errors import (
    ContextLengthExceededError,
    InvalidRequestError,
    ModelNotFoundError,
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
from ..sse import parse_ndjson
from ._shared import AskedCapabilities, given, to_events, to_vector, to_vectors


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


_WINDOW_HINT = "Raise context_window under [options.<purpose>], or send less code."


class OllamaLanguageModel(ILanguageModel):
    """Text generation through ``/api/chat``.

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
        capabilities = AskedCapabilities(
            self._find_max_context, reasoning_stream=True, list_models=True
        )
        self.info = _model_info(http, model, capabilities)
        self._http = http
        self._options = options
        self._keep_alive = keep_alive
        self._can_think = True  # until the model refuses

    def stream_events(self, request: ChatRequest) -> Iterator[StreamEvent]:
        """Answer step by step, as the model writes."""
        return self._answer(request, stream=True)

    def complete(self, request: ChatRequest) -> Completion:
        """Answer in one piece."""
        return Completion.from_events(self._answer(request, stream=False))

    def list_models(self) -> list[dict[str, Any]]:
        """Return the installed models, as Ollama describes them.

        Raises:
            ProviderError: If the server cannot be reached, or is not Ollama.
        """
        answer = self._http.request_json("GET", "/api/tags")
        if "models" not in answer:
            raise self._http.malformed_answer()
        return answer["models"] or []

    def _answer(self, request: ChatRequest, *, stream: bool) -> Iterator[StreamEvent]:
        """Send *request*, a second time without ``think`` if the model refuses that."""
        with _pull_hint(self._http, self.info.model):
            payload = self._payload(request, stream=stream)
            try:
                yield from self._send(payload)
            except RequestRefusedError as error:
                if "think" not in payload or "think" not in error.message:
                    raise
                self._can_think = False
                del payload["think"]
                yield from self._send(payload)
            except ContextLengthExceededError as error:
                error.hint = _WINDOW_HINT
                raise

    def _send(self, payload: dict[str, Any]) -> Iterator[StreamEvent]:
        if payload["stream"]:
            lines = self._http.stream_lines("POST", "/api/chat", payload)
            return to_events(self._http, parse_ndjson(lines), _convert)
        answer = self._http.request_json("POST", "/api/chat", payload)
        return to_events(self._http, [answer], _convert)

    def _payload(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        options = request.options.with_defaults(self._options)
        settings = given(
            num_ctx=options.context_window,
            num_predict=options.max_output_tokens,
            temperature=options.temperature,
        )
        turns = [{"role": m.role, "content": m.content} for m in request.messages]
        if request.system:  # an empty one would replace the one that the model has
            turns.insert(0, {"role": "system", "content": request.system})
        return {
            "model": self.info.model,
            "messages": turns,
            "stream": stream,
            "truncate": False,  # else it drops the beginning of a long text, and is silent
            "options": {**settings, **options.extra},
            **given(
                keep_alive=self._keep_alive, think=self._choose_think(options.reasoning)
            ),
        }

    def _choose_think(self, reasoning: str | None) -> bool | str | None:
        """Translate the setting ``reasoning`` into what the model knows.

        Some models have levels, others can only turn reasoning on and off. A level that
        a model does not have is no error for Ollama: it then does what is usual for the
        model, which may be not to reason at all.
        """
        if reasoning is None or not self._can_think:
            return None
        if reasoning == "off":
            return False
        controls = self._description.get("thinking") or {}  # only a recent Ollama tells
        levels = controls.get("values", [reasoning])
        choices = (reasoning, "high") if reasoning == "max" else (reasoning,)
        return next((level for level in choices if level in levels), True)

    def _find_max_context(self) -> int | None:
        facts = self._description.get("model_info") or {}
        size = facts.get(f"{facts.get('general.architecture')}.context_length")
        return size if isinstance(size, int) else None

    @cached_property
    def _description(self) -> dict[str, Any]:
        """What Ollama tells about the model. It is empty if Ollama does not answer."""
        try:
            return self._http.request_json(
                "POST", "/api/show", {"model": self.info.model}
            )
        except ProviderError:  # the request that needs the model will say why
            return {}


class OllamaEmbeddingModel(IEmbeddingModel):
    """Embeddings through ``/api/embed``.

    Servers from before that endpoint only have ``/api/embeddings``, which takes one text at
    a time. Its vectors have the same direction, but not the length 1.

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
        self._takes_batches = True

    def embed(self, text: str) -> list[float]:
        """Return a vector embedding for *text*."""
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per text, in the same order."""
        with _pull_hint(self._http, self.info.model):
            if self._takes_batches:
                try:
                    return self._embed_together(texts)
                except InvalidRequestError as error:
                    if error.status_code != 404:
                        raise
                    self._takes_batches = False
            return [self._embed_alone(text) for text in texts]

    def _embed_together(self, texts: Sequence[str]) -> list[list[float]]:
        # By default, Ollama would cut a text that is too long without saying so.
        payload = self._payload(input=list(texts), truncate=False)
        answer = self._http.request_json("POST", "/api/embed", payload)
        return to_vectors(self._http, answer.get("embeddings"), len(texts))

    def _embed_alone(self, text: str) -> list[float]:
        payload = self._payload(prompt=text)
        answer = self._http.request_json("POST", "/api/embeddings", payload)
        return to_vector(self._http, answer.get("embedding"))

    def _payload(self, **content: Any) -> dict[str, Any]:
        return {
            "model": self.info.model,
            **content,
            **given(keep_alive=self._keep_alive),
        }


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
    """Map a whole answer, or one streamed chunk: both have the same fields."""
    if "message" not in part and "done" not in part:
        return None
    message = part.get("message") or {}
    events: list[StreamEvent] = []
    if message.get("thinking"):
        events.append(StreamEvent("thinking", message["thinking"]))
    if message.get("content"):
        events.append(StreamEvent("text", message["content"]))
    if part.get("done"):
        if "eval_count" in part:
            usage = Usage(part.get("prompt_eval_count") or 0, part["eval_count"] or 0)
            events.append(StreamEvent("usage", usage=usage))
        reason = part.get("done_reason")
        stop_reason = "end" if reason == "stop" else reason
        events.append(StreamEvent("done", stop_reason=stop_reason))
    return events
