"""LLM entry points from before RFC 028, kept while the commands migrate.

The adapters live in ``devtool/utils/providers``. This module builds them from the config,
and keeps the failure behavior that the commands still expect: the error is printed here
and the answer is empty. Commands that handle typed errors will not need it.

All prompt engineering lives in devtool/prompts.py.
All orchestration lives in devtool/services/generation_service.py.
"""

from functools import cached_property
from typing import Any, Callable, Iterator, Optional

from rich.console import Console
from rich.markup import escape

from ..config import Config
from ..errors import DevtoolError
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

_err_console = Console(stderr=True)


def _print_error(error: DevtoolError) -> None:
    hint = f"\n  → {escape(error.hint)}" if error.hint else ""
    _err_console.print(
        f"[bold red]✗ {error.title}:[/bold red] {escape(error.message)}{hint}"
    )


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


class _LegacyLanguageModel(ILanguageModel):
    """An adapter whose string-based methods print errors instead of raising them.

    The adapter is built on first use: a bad endpoint or key must only fail the commands
    that need it, and the container builds the models of every purpose at once.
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

    def generate(self, prompt: str, system: str) -> Optional[str]:
        try:
            return super().generate(prompt, system)
        except DevtoolError as error:
            _print_error(error)
            return None

    def stream(self, prompt: str, system: str) -> Iterator[str]:
        try:
            yield from super().stream(prompt, system)
        except DevtoolError as error:
            _print_error(error)


class _LegacyEmbeddingModel(IEmbeddingModel):
    """An adapter, built on first use, that prints its errors before raising them."""

    def __init__(self, build: Callable[[], IEmbeddingModel]) -> None:
        self._build = build

    @cached_property
    def _adapter(self) -> IEmbeddingModel:
        return self._build()

    @cached_property
    def info(self) -> ModelInfo:  # type: ignore[override]  # it is assignable
        return self._adapter.info

    def embed(self, text: str) -> list[float]:
        try:
            return self._adapter.embed(text)
        except DevtoolError as error:
            _print_error(error)
            raise


class OllamaLanguageModel(_LegacyLanguageModel):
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


class OllamaEmbeddingModel(_LegacyEmbeddingModel):
    """The Ollama embedding model named in the config."""

    def __init__(self, config: Config) -> None:
        model = config.embedding_model
        super().__init__(
            lambda: OllamaEmbeddingAdapter(
                _ollama_transport(config, model), model, keep_alive=config.keep_alive
            )
        )


class OpenAIProvider(_LegacyLanguageModel):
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


class OpenAIEmbeddingProvider(_LegacyEmbeddingModel):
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


def list_models(config: Config) -> Optional[list[dict[str, Any]]]:
    """List the models installed in Ollama, or print why it failed and return None."""
    model = config.ollama_model
    try:
        http = _ollama_transport(config, model, _LIST_MODELS_TIMEOUT)
        return OllamaAdapter(http, model).list_models()
    except DevtoolError as error:
        _print_error(error)
        return None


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
) -> Iterator[str]:
    from ..prompts import docgen_prompt

    system, user = docgen_prompt(
        source_code,
        doc_type,
        language,
        context_hint=context_hint,
        existing_doc=existing_doc,
    )
    yield from OllamaLanguageModel(config, purpose="coding").stream(user, system)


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
