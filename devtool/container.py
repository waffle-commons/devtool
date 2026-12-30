"""Dependency injection: wires the config, the models and the services together.

Commands get assembled services from here instead of importing concrete modules. Nothing
is built before it is needed, so a provider that is down, or a key that is missing, only
fails the commands that use it.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import Config, ProviderConfig, Selection, load_config
from .config.files import CONFIG_NAME, ConfigFile, find_rules, read_old_rules
from .config.model import PrivacyFlags
from .config.selections import is_on, make_selection, read_environment
from .errors import ConfigError
from .interfaces import (
    GenerationOptions,
    IEmbeddingModel,
    IIndexStore,
    ILanguageModel,
)
from .utils.git_utils import read_old_files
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
    from .utils.secrets_scanner import SecretsScanner

_flags = Selection("flags")
_privacy_flags = PrivacyFlags()
_is_verbose = False
_timings: list[tuple["Route", "Timing"]] = []  # of the requests, if someone wants them
_embeddings: list[tuple["Route", "Timing"]] = []  # the same for embeddings
_targets: tuple[Path, ...] = ()  # the places whose privacy rules count
_old_rules: tuple[ConfigFile, ...] = ()  # those that are only in older commits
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


def protect(files: Iterable[Path], base: str | None = None) -> None:
    """Apply the privacy rules of the folders around *files* too.

    A command calls this once it knows which files it is about to send: a folder inside
    the one that it works on may have rules of its own.

    Args:
        files: The files.
        base: What git compared them with, if this is about a diff: a branch, or ``HEAD``.
            It can have lines of a folder that is not here anymore, and neither are its
            rules.

    Raises:
        PolicyError: If these rules forbid a model that the command uses.
    """
    global _targets, _old_rules
    files = [*files]
    found = [path for path in find_rules(files) if path not in _targets]
    old: list[ConfigFile] = []
    if base and files:
        old = read_old_rules(files, read_old_files(CONFIG_NAME, base))
    if not found and not old:
        return
    _targets, _old_rules = (*_targets, *found), (*_old_rules, *old)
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
    global _flags, _privacy_flags, _is_verbose, _targets, _old_rules
    _flags, _privacy_flags = Selection("flags"), PrivacyFlags()
    _targets, _old_rules = (), ()
    _is_verbose = False
    _timings.clear()
    _embeddings.clear()
    _used.clear()
    _forget_all()


def _forget_all() -> None:
    for cached in _CACHED:
        cached.cache_clear()


# ── Config and routes ────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Return the merged configuration, with the privacy options of this run."""
    config = load_config(*_targets, old_rules=_old_rules)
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
    model = _build(
        route,
        lambda: build_language_model(
            route.provider,
            route.model,
            route.options,
            get_config().request_timeout,
            _log_egress(route),
        ),
    )
    if route.locality != "local":
        model = GuardedLanguageModel(
            model, get_egress_guard, route.label, lambda: _check_again(route)
        )
    if not _is_measured():
        return model
    return TimedLanguageModel(model, lambda timing: _timings.append((route, timing)))


def _is_measured() -> bool:
    return _is_verbose or is_on("DEVTOOL_DEBUG")


def _build[M](route: "Route", build: "Callable[[], M]") -> M:
    """Build a model. If its server is asked for the name first, this is a request too."""
    from .services.timing import measure
    from .utils.providers import is_named_by_server

    if not _is_measured() or not is_named_by_server(route.provider, route.model):
        return build()
    with measure(
        "said which model it serves", lambda timing: _timings.append((route, timing))
    ):
        return build()


def get_budget(purpose: str, needed: int) -> "Budget":
    """Return how much text a request for *purpose* may contain.

    Args:
        purpose: What the model is asked for.
        needed: The size of what is waiting to be sent, in tokens.
    """
    from .services.budget import make_budget

    info = get_language_model(purpose).info
    known = info.capabilities
    return make_budget(
        get_route(purpose).options,
        lambda: known.max_context,
        needed,
        least=known.least_context,
        own_server=info.locality != "cloud",
    )


def take_timings(*, is_over: bool = False) -> "list[tuple[Route, Timing]]":
    """Return how the requests since the last call went, if ``--verbose`` is on.

    Args:
        is_over: Whether the command is over. Only then come those for embeddings, all in
            one: an index can need thousands.
    """
    from .services.timing import add_up

    taken = [*_timings]
    _timings.clear()
    if is_over and _embeddings:
        route = _embeddings[-1][0]
        taken.append((route, add_up([timing for _, timing in _embeddings])))
        _embeddings.clear()
    return taken


@lru_cache(maxsize=1)
def get_embedding_model() -> IEmbeddingModel:
    """Return the model that computes embeddings. See ``get_language_model``."""
    from .services.egress_guard import GuardedEmbeddingModel
    from .services.timing import TimedEmbeddingModel
    from .utils.providers import build_embedding_model

    route = get_route("embedding")
    timeout = get_config().request_timeout
    model = _build(
        route,
        lambda: build_embedding_model(
            route.provider, route.model, timeout, _log_egress(route)
        ),
    )
    if _is_measured():
        model = TimedEmbeddingModel(
            model, lambda timing: _embeddings.append((route, timing))
        )
    if route.locality == "local":
        return model
    return GuardedEmbeddingModel(model, get_egress_guard, lambda: _check_again(route))


def list_models(provider: ProviderConfig) -> list[dict[str, Any]]:
    """Return the models that a provider has, as it describes them.

    Raises:
        DevtoolError: If it does not tell, or if it may not even be asked.
    """
    from .services.diagnosis import check_contact
    from .services.routing import Route
    from .utils import providers

    check_contact(provider, get_config())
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
    exceptions = read_patterns(Path.home() / IGNORE_FILE)
    is_misled = (Path.cwd() / IGNORE_FILE).is_file() and Path.cwd() != Path.home()
    privacy = get_config().privacy
    return EgressGuard(
        privacy,
        SecretsScanner(exceptions),
        Anonymizer(ignored=exceptions) if privacy.anonymize else None,
        is_confirmed=lambda: _privacy_flags.confirmed,
        project_exceptions=is_misled,
    )


def get_local_scanner() -> "SecretsScanner":
    """Return what looks for secrets before any model is asked, even one that runs here.

    It knows the exceptions of the user, those of the repository, and those of the current
    folder. What leaves this machine is scanned again, without those of the project.
    """
    from .utils.secrets_scanner import IGNORE_FILE, SecretsScanner, read_patterns

    here = Path.cwd()
    folders = dict.fromkeys([Path.home(), find_repo_root(here) or here, here])
    return SecretsScanner(
        [
            pattern
            for folder in folders
            for pattern in read_patterns(folder / IGNORE_FILE)
        ]
    )


def _clean_for_embedding(whole: str, parts: Sequence[str]) -> list[str]:
    """Return parts of a file as the model for embeddings may get them."""
    if get_route("embedding").locality == "local":
        return [*parts]
    return get_egress_guard().clean_parts(whole, parts)


def _screen_found(name: str, whole: str, parts: Sequence[str]) -> list[str]:
    """Return parts of a file that a search found, as another machine may get them."""
    return get_egress_guard().screen_parts(name, whole, parts)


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
    return RAGService(
        embedder,
        store,
        protect=protect,
        is_sent=_is_sent,
        clean=_clean_for_embedding,
        screen=_screen_found,
    )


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
