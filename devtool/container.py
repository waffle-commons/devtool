"""Dependency injection: wires the config, the models and the services together.

Commands get assembled services from here instead of importing concrete modules. Nothing
is built before it is needed, so a provider that is down, or a key that is missing, only
fails the commands that use it.
"""

from collections.abc import Callable, Iterable
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import Config, ProviderConfig, Selection, load_config
from .config.files import find_rules
from .config.model import PrivacyFlags
from .config.selections import is_on, make_selection, read_environment
from .errors import ConfigError
from .interfaces import (
    GenerationOptions,
    IEmbeddingModel,
    IIndexStore,
    ILanguageModel,
)
from .utils.path_utils import find_repo_root

if TYPE_CHECKING:
    from .services.budget import Budget
    from .services.egress_guard import EgressGuard
    from .services.generation_service import GenerationService
    from .services.rag_service import RAGService
    from .services.routing import Route
    from .services.timing import Timing
    from .utils.http_transport import EgressRecord
    from .utils.providers.inprocess import ModelFiles

_flags = Selection("flags")
_privacy_flags = PrivacyFlags()
_is_verbose = False
_timings: list[tuple["Route", "Timing"]] = []  # of the requests, if someone wants them
_targets: tuple[Path, ...] = ()  # the places whose privacy rules count
_used: set[str] = set()  # the purposes whose model was given to a command


def apply_overrides(
    *,
    models: Iterable[str] = (),
    provider: str | None = None,
    profile: str | None = None,
    privacy: PrivacyFlags = PrivacyFlags(),
    verbose: bool = False,
    target: Path | None = None,
) -> None:
    """Take the command line into account. What a later call names wins.

    Args:
        models: Values of ``-m``: ``ref`` or ``purpose=ref``.
        provider: Value of ``--provider``.
        profile: Value of ``--profile``.
        privacy: What the options about privacy say.
        verbose: Value of ``--verbose``.
        target: The file or folder that the command works on, if it takes one.

    Raises:
        ConfigError: If the flags make no sense.
    """
    global _flags, _privacy_flags, _is_verbose, _targets
    chosen = make_selection("flags", models, provider=provider, profile=profile)
    combined = _privacy_flags.add(privacy)
    if combined.local_only and combined.allow_cloud:
        raise ConfigError(
            "--local-only and --allow-cloud contradict each other.",
            hint="Leave one of them out.",
        )
    _privacy_flags = combined
    _is_verbose = _is_verbose or verbose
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


def confirm_egress() -> None:
    """Remember that the user agrees to send large texts in this run."""
    global _privacy_flags
    _privacy_flags = _privacy_flags.add(PrivacyFlags(confirmed=True))


def reset() -> None:
    """Forget everything, as if devtool had just started."""
    global _flags, _privacy_flags, _is_verbose, _targets
    _flags, _privacy_flags, _targets = Selection("flags"), PrivacyFlags(), ()
    _is_verbose = False
    _timings.clear()
    _used.clear()
    _forget_all()


def _forget_all() -> None:
    for cached in _CACHED:
        cached.cache_clear()


# ── Config and routes ────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Return the merged configuration, with the privacy options of this run."""
    config = load_config(*_targets)
    return replace(config, privacy=_privacy_flags.apply(config.privacy))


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
    """Return the model that generates text for *purpose*.

    One that runs on another machine only gets what the privacy rules let through.
    """
    from .services.egress_guard import GuardedLanguageModel
    from .services.timing import TimedLanguageModel
    from .utils.providers import build_language_model

    route = get_route(purpose)
    model = build_language_model(
        route.provider,
        route.model,
        route.options,
        get_config().request_timeout,
        _log_egress(route),
    )
    if route.locality != "local":
        model = GuardedLanguageModel(
            model, get_egress_guard, route.label, lambda: _check_again(route)
        )
    if not (_is_verbose or is_on("DEVTOOL_DEBUG")):
        return model
    return TimedLanguageModel(model, lambda timing: _timings.append((route, timing)))


def get_budget(purpose: str, needed: int) -> "Budget":
    """Return how much text a request for *purpose* may contain.

    Args:
        purpose: What the model is asked for.
        needed: The size of what is waiting to be sent, in tokens.
    """
    from .services.budget import make_budget

    model = get_language_model(purpose)
    options = get_route(purpose).options
    return make_budget(options, lambda: model.info.capabilities.max_context, needed)


def take_timings() -> "list[tuple[Route, Timing]]":
    """Return how the requests since the last call went, if ``--verbose`` is on."""
    taken = [*_timings]
    _timings.clear()
    return taken


@lru_cache(maxsize=1)
def get_embedding_model() -> IEmbeddingModel:
    """Return the model that computes embeddings. See ``get_language_model``."""
    from .services.egress_guard import GuardedEmbeddingModel
    from .utils.providers import build_embedding_model

    route = get_route("embedding")
    timeout = get_config().request_timeout
    model = build_embedding_model(
        route.provider, route.model, timeout, _log_egress(route)
    )
    if route.locality == "local":
        return model
    return GuardedEmbeddingModel(model, get_egress_guard, lambda: _check_again(route))


def list_models(provider: ProviderConfig) -> list[dict[str, Any]]:
    """Return the models that a provider has, as it describes them."""
    from .services.routing import Route
    from .utils import providers

    route = Route("models", provider, "", GenerationOptions(), "")
    return providers.list_models(provider, _log_egress(route))


# ── What leaves this machine ─────────────────────────────────────────────────


@lru_cache(maxsize=1)
def get_egress_guard() -> "EgressGuard":
    """Return what applies the privacy rules to the texts for other machines."""
    from .services.egress_guard import EgressGuard
    from .utils.anonymizer import Anonymizer
    from .utils.secrets_scanner import IGNORE_FILE, SecretsScanner, read_patterns

    # A project may only make the rules stricter, so its own exceptions do not count.
    own = Path.home() / IGNORE_FILE
    exceptions = read_patterns(own)
    is_misled = (Path.cwd() / IGNORE_FILE).is_file() and Path.cwd() != Path.home()
    return EgressGuard(
        get_config().privacy,
        SecretsScanner(exceptions),
        Anonymizer(ignored=exceptions),
        is_confirmed=lambda: _privacy_flags.confirmed,
        project_exceptions=is_misled,
    )


def _check_again(route: "Route") -> None:
    """Refuse *route* if rules that were found since it was chosen forbid it."""
    from .services.routing import check_route

    check_route(route, get_config())


def admit_download(files: "ModelFiles") -> "Callable[[EgressRecord], None]":
    """Return what writes down each request for the files of a model.

    Raises:
        PolicyError: If they may not be downloaded.
    """
    from .services.routing import check_download

    check_download(files.host, get_config())
    return _write_down(
        purpose="download",
        provider=files.provider_name,
        model=files.model,
        host=files.host,
    )


def _log_egress(route: "Route") -> "Callable[[EgressRecord], None] | None":
    """Return what writes down each request of *route*, or None if it stays here."""
    if route.locality == "local":
        return None
    return _write_down(
        purpose=route.purpose,
        provider=route.provider.name,
        model=route.model,
        host=route.host,
    )


def _write_down(**about: str) -> "Callable[[EgressRecord], None]":
    from .utils.egress_log import add_entry

    def write_down(record: "EgressRecord") -> None:
        if get_config().privacy.audit_log:
            add_entry(record, about)

    return write_down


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
    get_egress_guard,
    get_index_store,
    get_rag_service,
    get_generation_service,
)
