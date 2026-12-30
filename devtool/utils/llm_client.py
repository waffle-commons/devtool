"""LLM entry points from before RFC 028, kept until config v2 (P2).

The adapters live in ``devtool/utils/providers``. This module builds them from the config.
Every failure is a ``DevtoolError``, and nothing is printed here.

All prompt engineering lives in devtool/prompts.py.
All orchestration lives in devtool/services/generation_service.py.
"""

from functools import cached_property
from typing import Any, Callable, Iterator, Optional

from ..config import Config
from ..interfaces import (
    ChatRequest,
    Completion,
    GenerationOptions,
    IEmbeddingModel,
    ILanguageModel,
    ModelInfo,
    StreamEvent,
)
from .http_transport import HttpTransport
from .providers.ollama import OllamaEmbeddingModel as OllamaEmbeddingAdapter
from .providers.ollama import OllamaLanguageModel as OllamaAdapter
from .providers.openai_compat import (
    OpenAICompatEmbeddingModel,
    OpenAICompatLanguageModel,
)

_LIST_MODELS_TIMEOUT = 10


def _ollama_transport(
    config: Config, model: str, timeout: float | None = None
) -> HttpTransport:
    return HttpTransport(
        config.ollama_endpoint,
        provider_name="ollama",
        model=model,
        read_timeout=timeout or config.request_timeout,
        allow_insecure_http=True,  # https becomes mandatory with the egress guard (P3)
    )


def _openai_transport(
    endpoint: str, model: str, api_key: str | None, timeout: float
) -> HttpTransport:
    return HttpTransport(
        f"{endpoint.rstrip('/')}/v1",
        provider_name="openai",
        model=model,
        headers={"Authorization": f"Bearer {api_key}"} if api_key else None,
        read_timeout=timeout,
        allow_insecure_http=True,  # https becomes mandatory with the egress guard (P3)
    )


class _LazyLanguageModel(ILanguageModel):
    """Builds its adapter on first use.

    A bad endpoint or key must only fail the commands that need it, and the container
    creates the models of every purpose at once.
    """

    def __init__(self, build: Callable[[], ILanguageModel]) -> None:
        self._build = build

    @cached_property
    def _adapter(self) -> ILanguageModel:
        return self._build()

    @cached_property
    def info(self) -> ModelInfo:  # type: ignore[override]  # it is assignable
        return self._adapter.info

    def stream_events(self, request: ChatRequest) -> Iterator[StreamEvent]:
        return self._adapter.stream_events(request)

    def complete(self, request: ChatRequest) -> Completion:
        return self._adapter.complete(request)


class _LazyEmbeddingModel(IEmbeddingModel):
    """Builds its adapter on first use, for the same reason."""

    def __init__(self, build: Callable[[], IEmbeddingModel]) -> None:
        self._build = build

    @cached_property
    def _adapter(self) -> IEmbeddingModel:
        return self._build()

    @cached_property
    def info(self) -> ModelInfo:  # type: ignore[override]  # it is assignable
        return self._adapter.info

    def embed(self, text: str) -> list[float]:
        return self._adapter.embed(text)


class OllamaLanguageModel(_LazyLanguageModel):
    """The Ollama model that the config assigns to *purpose* (RFC 012)."""

    def __init__(self, config: Config, *, purpose: str = "default") -> None:
        model = config.resolve_model(purpose)
        options = GenerationOptions(
            max_output_tokens=config.resolve_num_predict(purpose),
            context_window=config.resolve_num_ctx(purpose),
        )
        super().__init__(
            lambda: OllamaAdapter(
                _ollama_transport(config, model),
                model,
                options=options,
                keep_alive=config.keep_alive,
            )
        )


class OllamaEmbeddingModel(_LazyEmbeddingModel):
    """The Ollama embedding model named in the config."""

    def __init__(self, config: Config) -> None:
        model = config.embedding_model
        super().__init__(
            lambda: OllamaEmbeddingAdapter(
                _ollama_transport(config, model), model, keep_alive=config.keep_alive
            )
        )


class OpenAIProvider(_LazyLanguageModel):
    """A model behind an OpenAI-compatible endpoint (RFC 017)."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        api_key: Optional[str] = None,
        timeout: int = 300,
    ) -> None:
        super().__init__(
            lambda: OpenAICompatLanguageModel(
                _openai_transport(endpoint, model, api_key, timeout), model
            )
        )


class OpenAIEmbeddingProvider(_LazyEmbeddingModel):
    """An embedding model behind an OpenAI-compatible endpoint (RFC 017)."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        api_key: Optional[str] = None,
        timeout: int = 300,
    ) -> None:
        super().__init__(
            lambda: OpenAICompatEmbeddingModel(
                _openai_transport(endpoint, model, api_key, timeout), model
            )
        )


# ── Module-level functions, removed in P2 ────────────────────────────────────


def list_models(config: Config) -> list[dict[str, Any]]:
    """List the models installed in Ollama."""
    http = _ollama_transport(config, "", _LIST_MODELS_TIMEOUT)
    return OllamaAdapter(http, "").list_models()


def generate_commit_message(diff: str, config: Config) -> Optional[str]:
    from ..prompts import commit_prompt

    system, user = commit_prompt(diff)
    return OllamaLanguageModel(config, purpose="fast").generate(user, system)


def pre_review_code_stream(
    diff: str,
    config: Config,
    rag_context: Optional[str] = None,
    *,
    fix_mode: bool = False,
) -> Iterator[str]:
    from ..prompts import pre_review_prompt

    system, user = pre_review_prompt(diff, rag_context=rag_context, fix_mode=fix_mode)
    yield from OllamaLanguageModel(config, purpose="review").stream(user, system)


def sec_audit_stream(
    code: str,
    config: Config,
    rag_context: Optional[str] = None,
    *,
    fix_mode: bool = False,
) -> Iterator[str]:
    from ..prompts import sec_audit_prompt

    system, user = sec_audit_prompt(code, rag_context=rag_context, fix_mode=fix_mode)
    yield from OllamaLanguageModel(config, purpose="review").stream(user, system)


def docgen_stream(
    source_code: str,
    doc_type: str,
    language: str,
    config: Config,
    context_hint: str = "",
    existing_doc: Optional[str] = None,
) -> Iterator[StreamEvent]:
    from ..prompts import docgen_prompt

    system, user = docgen_prompt(
        source_code,
        doc_type,
        language,
        context_hint=context_hint,
        existing_doc=existing_doc,
    )
    model = OllamaLanguageModel(config, purpose="coding")
    return model.stream_events(ChatRequest.single_turn(system, user))


def testgen_code_stream(
    source_code: str,
    language: str,
    framework: str,
    config: Config,
    existing_test_content: Optional[str] = None,
    rag_context: Optional[str] = None,
) -> Iterator[str]:
    from ..prompts import gen_test_prompt

    system, user = gen_test_prompt(
        source_code,
        language,
        framework,
        existing_test_content=existing_test_content,
        rag_context=rag_context,
    )
    yield from OllamaLanguageModel(config, purpose="coding").stream(user, system)


def summarize_file(content: str, config: Config) -> Optional[str]:
    from ..prompts import summarize_file_prompt

    system, user = summarize_file_prompt(content)
    return OllamaLanguageModel(config, purpose="fast").generate(user, system)


def repo_architect_stream(tree: str, summaries: str, config: Config) -> Iterator[str]:
    from ..prompts import repo_architect_prompt

    system, user = repo_architect_prompt(tree, summaries)
    yield from OllamaLanguageModel(config, purpose="default").stream(user, system)


def get_embedding(text: str, config: Config) -> list[float]:
    return OllamaEmbeddingModel(config).embed(text)


def stream_generate(prompt: str, system: str, config: Config) -> Iterator[str]:
    yield from OllamaLanguageModel(config).stream(prompt, system)
