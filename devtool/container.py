"""Dependency injection: wires the config, the models and the services together.

Commands get assembled services from here instead of importing concrete modules. Nothing
is built before it is needed, so a provider that is down, or a key that is missing, only
fails the commands that use it.
"""

from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import Config, ProviderConfig, Selection, load_config
from .config.files import find_rules
from .config.selections import make_selection, read_environment
from .interfaces import IEmbeddingModel, IIndexStore, ILanguageModel
from .utils.path_utils import find_repo_root

if TYPE_CHECKING:
    from .services.generation_service import GenerationService
    from .services.rag_service import RAGService
    from .services.routing import Route

_flags = Selection("flags")
_targets: tuple[Path, ...] = ()  # the places whose privacy rules count
_used: set[str] = set()  # the purposes whose model was given to a command


def apply_overrides(
    *,
    models: Iterable[str] = (),
    provider: str | None = None,
    profile: str | None = None,
    target: Path | None = None,
) -> None:
    """Take the command line into account. What a later call names wins.

    Args:
        models: Values of ``-m``: ``ref`` or ``purpose=ref``.
        provider: Value of ``--provider``.
        profile: Value of ``--profile``.
        target: The file or folder that the command works on, if it takes one.

    Raises:
        ConfigError: If the flags make no sense.
    """
    global _flags, _targets
    chosen = make_selection("flags", models, provider=provider, profile=profile)
    _flags = Selection(
        "flags",
        {**_flags.models, **chosen.models},
        chosen.model or _flags.model,
        chosen.provider or _flags.provider,
        chosen.profile or _flags.profile,
    )
    _targets = (*_targets, target) if target else _targets
    _forget_all()


def protect(files: Iterable[Path]) -> None:
    """Apply the privacy rules of the folders around *files* too.

    A command calls this once it knows which files it is about to send: a folder inside
    the one that it works on may have rules of its own.

    Raises:
        PolicyError: If these rules forbid a model that the command uses.
    """
    global _targets
    found = [path for path in find_rules(files) if path not in _targets]
    if not found:
        return
    _targets = (*_targets, *found)
    _forget_all()
    for purpose in sorted(_used):
        get_route(purpose)


def _is_sent() -> bool:
    """Tell whether what a search finds may go to a model on another machine."""
    purposes = _used - {"embedding"}
    return not purposes or any(find_route(p).locality != "local" for p in purposes)


def reset() -> None:
    """Forget everything, as if devtool had just started."""
    global _flags, _targets
    _flags, _targets = Selection("flags"), ()
    _used.clear()
    _forget_all()


def _forget_all() -> None:
    for cached in _CACHED:
        cached.cache_clear()


# ── Config and routes ────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Return the merged configuration."""
    return load_config(*_targets)


@lru_cache(maxsize=1)
def get_selections() -> tuple[Selection, ...]:
    """Return what the user asks for on top of the config, the strongest first."""
    from .utils.state_store import read_selection

    repo = find_repo_root(Path.cwd())
    here = read_selection(repo) if repo else Selection("repo")
    return _flags, read_environment(), here, read_selection()


@lru_cache(maxsize=None)
def find_route(purpose: str) -> "Route":
    """Return the model chosen for *purpose*, to show it. It may be forbidden.

    Raises:
        ConfigError: If a name leads nowhere.
    """
    from .services.routing import resolve_route

    return resolve_route(purpose, get_config(), get_selections())


def get_route(purpose: str) -> "Route":
    """Return the model to use for *purpose*, once the privacy rules allow it.

    Raises:
        DevtoolError: If a name leads nowhere, or if the work may not go there.
    """
    from .services.routing import check_route

    _used.add(purpose)
    route = find_route(purpose)
    check_route(route, get_config())
    return route


# ── Models ───────────────────────────────────────────────────────────────────


@lru_cache(maxsize=None)
def get_language_model(purpose: str = "default") -> ILanguageModel:
    """Return the model that generates text for *purpose*."""
    from .utils.providers import build_language_model

    route = get_route(purpose)
    timeout = get_config().request_timeout
    return build_language_model(route.provider, route.model, route.options, timeout)


@lru_cache(maxsize=1)
def get_embedding_model() -> IEmbeddingModel:
    """Return the model that computes embeddings."""
    from .utils.providers import build_embedding_model

    route = get_route("embedding")
    timeout = get_config().request_timeout
    return build_embedding_model(route.provider, route.model, timeout)


def list_models(provider: ProviderConfig) -> list[dict[str, Any]]:
    """Return the models that a provider has, as it describes them."""
    from .utils import providers

    return providers.list_models(provider)


# ── Services ─────────────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def get_index_store() -> IIndexStore:
    """Return the vector store: ``faiss``, or ``linear`` in pure Python."""
    if get_config().index_backend == "linear":
        from .services.linear_store import LinearIndexStore

        return LinearIndexStore()
    from .services.faiss_store import FaissIndexStore

    return FaissIndexStore()


@lru_cache(maxsize=1)
def get_rag_service() -> "RAGService":
    """Return the service that indexes and searches a codebase."""
    from .services.rag_service import RAGService

    embedder, store = get_embedding_model(), get_index_store()
    return RAGService(embedder, store, protect=protect, is_sent=_is_sent)


@lru_cache(maxsize=1)
def get_generation_service() -> "GenerationService":
    """Return the service that turns each task into a prompt and an answer."""
    from .services.generation_service import GenerationService

    return GenerationService(get_language_model)


_CACHED = (
    get_config,
    get_selections,
    find_route,
    get_language_model,
    get_embedding_model,
    get_index_store,
    get_rag_service,
    get_generation_service,
)
