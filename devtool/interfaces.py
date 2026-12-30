"""Abstract interfaces for devtool's core dependencies.

These ABCs decouple business logic from concrete implementations (Ollama, FAISS, etc.),
enabling testability and backend-swapping.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Iterator, Literal, Mapping, Optional, Sequence

from .errors import ContextLengthExceededError

# ── Domain types (RFC 028 §4.1) ──────────────────────────────────────────────

Locality = Literal["local", "lan", "cloud"]
AccessMode = Literal["local", "api", "subscription"]


@dataclass(frozen=True)
class Message:
    """One turn of a conversation. The system prompt lives in ``ChatRequest``."""

    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class GenerationOptions:
    """Provider-neutral generation settings. ``None`` means the provider's default."""

    max_output_tokens: int | None = None
    temperature: float | None = None
    context_window: int | None = None
    reasoning: Literal["off", "low", "medium", "high", "max"] | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def with_defaults(self, defaults: "GenerationOptions") -> "GenerationOptions":
        """Return these options, taking each one left unset from *defaults*."""
        chosen = {name: v for name, v in vars(self).items() if v is not None}
        chosen["extra"] = {**defaults.extra, **self.extra}
        return replace(defaults, **chosen)


@dataclass(frozen=True)
class ChatRequest:
    """Everything a provider needs to answer once."""

    system: str
    messages: tuple[Message, ...]
    options: GenerationOptions = field(default_factory=GenerationOptions)

    @classmethod
    def single_turn(cls, system: str, prompt: str) -> "ChatRequest":
        """Ask one question, without a conversation before it."""
        return cls(system=system, messages=(Message("user", prompt),))


@dataclass(frozen=True)
class Usage:
    """Token counts reported by the provider."""

    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class StreamEvent:
    """One step of a streamed answer.

    ``text_was_thinking`` corrects the past: all text so far was in fact reasoning. It
    happens with models that send ``</think>`` without ever opening the block.

    ``stop_reason`` is ``"end"`` when the model had finished, one of ``CUTS`` when it had
    not, None when the server did not say. Other values are the provider's own.
    """

    kind: Literal["text", "thinking", "text_was_thinking", "usage", "done"]
    text: str = ""
    usage: Usage | None = None
    stop_reason: str | None = None


@dataclass(frozen=True)
class Cut:
    """Why an answer is not complete, and what the user can do about it.

    ``cause`` completes a sentence such as "The answer …". ``advice`` can name a setting
    under ``[options.{purpose}]``.
    """

    cause: str
    advice: str


# The stop reasons of answers that are not complete. No others count: servers have names
# of their own for a normal end, such as "eos_token" or "stop_sequence".
CUTS: Mapping[str, Cut] = {
    "length": Cut(
        "reached the output limit",
        "To raise it, set max_output_tokens under [options.{purpose}] in .devtool.toml.",
    ),
    "window": Cut(
        "filled the context window of the model",
        "Send less code, or use a model with a larger context window.",
    ),
    "content_filter": Cut(
        "ran into a content filter of the provider",
        "Use another model for this, or leave out the content that the filter stops.",
    ),
    "insufficient_system_resource": Cut(
        "ran out of resources on the server", "Try again later."
    ),
    "aborted": Cut("got interrupted by the server", "Try again."),
    "error": Cut("ran into an error on the server", "Try again, or use another model."),
}


@dataclass(frozen=True)
class Completion:
    """A whole answer. ``text`` never contains the model's reasoning."""

    text: str
    thinking: str = ""
    usage: Usage | None = None
    stop_reason: str | None = None

    @property
    def cut(self) -> Cut | None:
        """Why it ends too early, or None if it is complete."""
        return CUTS.get(self.stop_reason or "")

    @property
    def is_cut(self) -> bool:
        """Whether it ends too early."""
        return self.cut is not None

    @classmethod
    def from_events(cls, events: Iterable[StreamEvent]) -> "Completion":
        """Consume a stream of events into one answer."""
        parts: dict[str, list[str]] = {"text": [], "thinking": []}
        usage: Usage | None = None
        stop_reason: str | None = None
        for event in events:
            if event.kind in parts:
                parts[event.kind].append(event.text)
            elif event.kind == "text_was_thinking":
                parts["thinking"] += parts["text"]
                parts["text"] = []
            usage = event.usage or usage
            stop_reason = event.stop_reason or stop_reason
        return cls(
            text="".join(parts["text"]),
            thinking="".join(parts["thinking"]),
            usage=usage,
            stop_reason=stop_reason,
        )


@dataclass(frozen=True)
class Capabilities:
    """What a provider supports, so callers never have to guess from its name.

    ``max_context`` is how much the model can read, in tokens. If nobody tells that,
    ``least_context`` is what it can read in any case.
    """

    streaming: bool = True
    reasoning_stream: bool = False
    embeddings: bool = False
    native_system: bool = True
    max_context: int | None = field(default=None, repr=False)  # may ask the server
    least_context: int | None = None
    list_models: bool = False


@dataclass(frozen=True)
class ModelInfo:
    """Identity of a routed model: who serves it, where it runs, how it is paid for.

    ``revision`` is for models that devtool runs itself: servers do not tell.
    """

    provider_name: str
    provider_type: str
    model: str
    locality: Locality
    access_mode: AccessMode
    capabilities: Capabilities = field(default_factory=Capabilities)
    revision: str = ""


# ── Contracts ────────────────────────────────────────────────────────────────


class ILanguageModel(ABC):
    """Contract for a text-generation backend. It fails with ``DevtoolError``s only."""

    info: ModelInfo

    @abstractmethod
    def stream_events(self, request: ChatRequest) -> Iterator[StreamEvent]:
        """Answer step by step, as the model writes. The last event is ``done``."""

    def complete(self, request: ChatRequest) -> Completion:
        """Answer in one piece."""
        return Completion.from_events(self.stream_events(request))

    # String-based API from before RFC 028, kept for one release.

    def generate(self, prompt: str, system: str) -> Optional[str]:
        """Return the answer without its reasoning, or None if it is empty."""
        return (
            self.complete(ChatRequest.single_turn(system, prompt)).text.strip() or None
        )

    def stream(self, prompt: str, system: str) -> Iterator[str]:
        """Yield the answer in chunks, with its reasoning between ``<think>`` tags."""
        thinking = False
        for event in self.stream_events(ChatRequest.single_turn(system, prompt)):
            if event.kind == "text_was_thinking":
                thinking = False
                yield "</think>"
            elif event.text:
                if thinking != (event.kind == "thinking"):
                    thinking = not thinking
                    yield "<think>" if thinking else "</think>"
                yield event.text


_SHORTEST_START = 100  # characters: the vector of fewer says too little about a text


class IEmbeddingModel(ABC):
    """Contract for a text-embedding backend. It fails with ``DevtoolError``s only."""

    info: ModelInfo

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Return a vector embedding for *text*."""

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per text, in the same order."""
        return [self.embed(text) for text in texts]

    def embed_start(self, text: str) -> tuple[list[float], bool]:
        """Return the vector of *text*, or of its start if the model reads no more.

        Returns:
            The vector, and whether it leaves out the end of the text.

        Raises:
            ContextLengthExceededError: If even a short start is too long.
        """
        start = text
        while True:
            try:
                return self.embed(start), start != text
            except ContextLengthExceededError:
                if len(start) // 2 < _SHORTEST_START:
                    raise
                start = start[: len(start) // 2]


class IIndexStore(ABC):
    """Contract for a vector index store (FAISS, Chroma, etc.). Vectors have the length 1."""

    name: str  # as in the setting ``index_backend``
    metric: str  # how distances are computed

    @abstractmethod
    def save(
        self,
        vectors: list[list[float]],
        metadata: list[dict[str, Any]],
        store_path: str,
    ) -> None:
        """Persist vectors and their metadata."""

    @abstractmethod
    def load(self, store_path: str) -> tuple[Any, list[dict[str, Any]]]:
        """Load index + metadata from disk. Returns (index_handle, metadata)."""

    @abstractmethod
    def search(
        self, index: Any, query_vector: list[float], top_k: int
    ) -> list[tuple[float, int]]:
        """Search *index* for nearest neighbours. Returns list of (distance, id).

        The distance is 1 - cosine: 0 for the same direction, 1 for a right angle.
        """

    @abstractmethod
    def exists(self, store_path: str) -> bool:
        """Return True if a persisted index exists at *store_path*."""

    @abstractmethod
    def reconstruct(self, index: Any, ids: list[int]) -> list[list[float]]:
        """Return the vectors of *index* that have these ids, in the same order."""
