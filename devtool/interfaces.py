"""Abstract interfaces for devtool's core dependencies.

These ABCs decouple business logic from concrete implementations (Ollama, FAISS, etc.),
enabling testability and backend-swapping.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Literal, Mapping, Optional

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


@dataclass(frozen=True)
class ChatRequest:
    """Everything a provider needs to answer once."""

    system: str
    messages: tuple[Message, ...]
    options: GenerationOptions = field(default_factory=GenerationOptions)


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
    """

    kind: Literal["text", "thinking", "text_was_thinking", "usage", "done"]
    text: str = ""
    usage: Usage | None = None
    stop_reason: str | None = None


@dataclass(frozen=True)
class Completion:
    """A whole answer. ``text`` never contains the model's reasoning."""

    text: str
    thinking: str = ""
    usage: Usage | None = None
    stop_reason: str | None = None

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
    """What a provider supports, so callers never have to guess from its name."""

    streaming: bool = True
    reasoning_stream: bool = False
    embeddings: bool = False
    native_system: bool = True
    max_context: int | None = None
    list_models: bool = False


@dataclass(frozen=True)
class ModelInfo:
    """Identity of a routed model: who serves it, where it runs, how it is paid for."""

    provider_name: str
    provider_type: str
    model: str
    locality: Locality
    access_mode: AccessMode
    capabilities: Capabilities = field(default_factory=Capabilities)


# ── Contracts ────────────────────────────────────────────────────────────────


class ILanguageModel(ABC):
    """Contract for a text-generation backend (streaming and synchronous)."""

    @abstractmethod
    def generate(self, prompt: str, system: str) -> Optional[str]:
        """Synchronous, non-streaming text generation. Returns full response or None."""
        ...

    @abstractmethod
    def stream(self, prompt: str, system: str) -> Iterator[str]:
        """Streaming text generation. Yields string chunks."""
        ...


class IEmbeddingModel(ABC):
    """Contract for a text-embedding backend."""

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Return a vector embedding for *text*."""
        ...


class IIndexStore(ABC):
    """Contract for a vector index store (FAISS, Chroma, etc.)."""

    @abstractmethod
    def save(
        self, vectors: list[list[float]], metadata: list[dict], store_path: str
    ) -> None:
        """Persist vectors and their metadata."""
        ...

    @abstractmethod
    def load(self, store_path: str) -> tuple[Any, list[dict]]:
        """Load index + metadata from disk. Returns (index_handle, metadata)."""
        ...

    @abstractmethod
    def search(
        self, index: Any, query_vector: list[float], top_k: int
    ) -> list[tuple[float, int]]:
        """Search *index* for nearest neighbours. Returns list of (distance, id)."""
        ...

    @abstractmethod
    def exists(self, store_path: str) -> bool:
        """Return True if a persisted index exists at *store_path*."""
        ...
