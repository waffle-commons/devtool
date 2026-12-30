"""What the config file of a project may do (RFC 028 §5, D5).

That file comes with a repository, so anybody may have written it. Until the user trusts
it, it can only choose among the providers of the user. Trusted or not, it can forbid
sending code to the cloud, and never allow it.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from typing import Any, get_args

from ..errors import ConfigError
from ..interfaces import Locality
from .building import OPTION_NAMES, Misfit, build_provider
from .files import ConfigFile
from .model import (
    BUILTIN_PROVIDER,
    GENERATION_PURPOSES,
    Config,
    ModelRef,
    PrivacyConfig,
    RouteConfig,
    to_ref,
)
from .providers import PRESETS, ProviderConfig
from .references import config_route, find_names, resolve_reference
from .schema import Problem, format_path
from .secrets import is_key_reference

# What an untrusted project may set freely: nothing here decides where code goes.
_HARMLESS = ("general", "rag", "options")
_HARMLESS_FOR_PROVIDERS = (*OPTION_NAMES, "keep_alive", "request_timeout")
_PLACES = {"local": "on this machine", "lan": "on your network"}


def is_trusted(file: ConfigFile, trusted: Mapping[str, str]) -> bool:
    """Tell whether the user accepted this very content, at this very place."""
    return trusted.get(str(file.path.resolve())) == file.digest


def use_own_names(data: Mapping[str, Any], user: Config) -> dict[str, Any]:
    """Give the servers in the file of a project the names that they have for the user.

    The members of a team may call the same server by different names. A project that only
    leads to servers of the user then needs no trust, and the user's own settings for a
    server apply, such as its key.

    Args:
        data: The content of the file.
        user: The config without that file.
    """
    providers, models = dict(data.get("providers", {})), dict(data.get("models", {}))
    elsewhere = {
        name
        for section in ("aliases", "profiles", "routing", "model_options")
        for name in _find_texts(data.get(section, {}))
    }
    for name, declared in data.get("providers", {}).items():
        try:
            theirs = build_provider(name, declared)
        except Misfit:
            continue
        own = _find_own_name(theirs, declared.get("api_key", ""), user)
        if not _has_address(declared) or name in elsewhere or own in ("", name):
            continue
        if _has_address(providers.get(own, {})):  # there, this name means another one
            continue
        renamed = {}
        for purpose, value in models.items():
            ref = to_ref(value)
            if isinstance(ref, str):
                provider, _, model = ref.partition("/")
                ref = RouteConfig(provider, model or theirs.model_for(purpose))
            if ref.provider == name:
                renamed[purpose] = {"provider": own, "model": ref.model}
        if not all(route["model"] for route in renamed.values()):
            continue  # it relies on a model that the project does not name
        models |= renamed
        limits = _keep_harmless(providers.pop(name))
        if limits:
            providers[own] = {**providers.get(own, {}), **limits}
    renamed_data = {**data, "providers": providers, "models": models}
    return {k: v for k, v in renamed_data.items() if v or k in data}


def _find_texts(content: Any) -> set[str]:
    """Return the names of providers that a part of a file may contain."""
    if isinstance(content, Mapping):
        return {
            text
            for item in content.items()
            for part in item
            for text in _find_texts(part)
        }
    return {str(content), str(content).split("/")[0]}


def _has_address(declared: Mapping[str, Any]) -> bool:
    """Tell a server from a few settings for one that the user has."""
    return "base_url" in declared or "preset" in declared


def _find_own_name(server: ProviderConfig, key: str, user: Config) -> str:
    """Return how the user calls *server*, or an empty string.

    The *key* that the project names for it must be the same too, if there is one.
    """
    mine = {BUILTIN_PROVIDER: PRESETS[BUILTIN_PROVIDER], **user.providers}
    names = [
        name
        for name, known in mine.items()
        if _is_same_server(server, known) and key in ("", known.api_key)
    ]
    return server.name if server.name in names else "".join(names[:1])


def _is_same_server(one: ProviderConfig, other: ProviderConfig) -> bool:
    return one.type == other.type and (
        one.base_url.rstrip("/") == other.base_url.rstrip("/")
    )


def _keep_harmless(declared: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in declared.items() if k in _HARMLESS_FOR_PROVIDERS}


def restrict(
    data: Mapping[str, Any], user: Config
) -> tuple[dict[str, Any], dict[str, str]]:
    """Keep what an untrusted project may set, and list what it may not.

    Args:
        data: The content of its file.
        user: The config without that file.

    Returns:
        The settings that apply, and the names of the others, each with the reason if it
        is not obvious.
    """
    allowed: dict[str, Any] = {}
    refused: dict[str, str] = {}
    theirs = {
        name
        for section in ("providers", "aliases", "profiles")
        for name in data.get(section, {})
    }
    for section, content in data.items():
        if section in _HARMLESS:
            allowed[section] = content
        elif section == "models":
            allowed[section] = routes = {}
            for purpose, value in content.items():
                try:
                    ref = to_ref(value)
                    _check_names(ref, theirs, user)
                    routes[purpose] = _check_route(ref, purpose, user)
                except ConfigError as error:
                    refused[f"models.{purpose}"] = error.message.rstrip(".")
            reason = _check_stand_in(routes, user)
            if reason:
                refused["models.default"] = reason
                del routes["default"]
        elif section == "providers":
            for name, declared in content.items():
                changes = _find_changes(name, declared, user)
                refused |= {format_path((section, name, *path)): "" for path in changes}
                limits = _keep_harmless(declared)
                is_own = name in {BUILTIN_PROVIDER, *user.providers}
                if limits and is_own and [] not in changes:
                    allowed.setdefault(section, {})[name] = limits
        elif section not in ("privacy", "schema_version"):
            refused[section] = ""
    return allowed, refused


def _check_names(ref: ModelRef, theirs: set[str], user: Config) -> None:
    """Refuse a name that only the project defines: without it, it means a model."""
    for name in (find_names(ref) & theirs) - user.names:
        raise ConfigError(f"the project defines {name} itself")


def _check_route(ref: ModelRef, purpose: str, user: Config) -> dict[str, str]:
    """Return where a project sends the work of *purpose*, if it may.

    It may stay on this machine, or go where the user already sends this work. A project
    never makes code leave for another place. The answer is in the explicit form, so that
    nothing can give its name another meaning afterwards.

    Raises:
        ConfigError: If it may not, with the reason.
    """
    provider, model = resolve_reference(ref, purpose, user)
    current = _find_current(purpose, user)
    if provider.name not in {BUILTIN_PROVIDER, *user.providers}:
        raise ConfigError(f"{provider.name} is not one of your providers")
    if provider.locality == "cloud":
        raise ConfigError(f"{provider.name} is in the cloud")
    if provider.locality == "lan" and provider != current:
        raise ConfigError(f"you do not use {provider.name} for this")
    return {"provider": provider.name, "model": model}


def _find_current(purpose: str, config: Config) -> ProviderConfig | None:
    """Return the provider that *config* chooses for *purpose*, if it names a model."""
    try:
        return config_route(purpose, config)[0]
    except ConfigError:
        return None


def _check_stand_in(routes: Mapping[str, Any], user: Config) -> str:
    """Tell why the model for ``default`` cannot be accepted, or return "".

    It also stands in for the kinds of work that are not listed, and they may not leave for
    another place either.
    """
    if "default" not in routes:
        return ""
    chosen = {purpose: to_ref(route) for purpose, route in routes.items()}
    after = replace(user, models={**user.models, **chosen})
    for purpose in GENERATION_PURPOSES:
        provider = _find_current(purpose, after)
        is_moved = provider != _find_current(purpose, user)
        if provider and provider.locality != "local" and is_moved:
            return f"you do not use {provider.name} for {purpose}"
    return ""


def _find_changes(
    name: str, declared: Mapping[str, Any], user: Config
) -> list[list[str]]:
    """List the settings of a provider that a project would change.

    Repeating what is already in effect is fine: many projects have a copy of the example.
    The answer is a list with an empty path if the project means another server.
    """
    known = user.provider(name)
    if known is None:
        return [[]]
    # What the project leaves out is as the user has it.
    in_effect = {"type": known.type, "base_url": known.base_url}
    if "preset" in declared:
        del in_effect["base_url"]
    try:
        theirs = build_provider(name, {**in_effect, **declared})
    except Misfit:
        return [[]]
    if not _is_same_server(theirs, known):
        return [[]]
    is_same = {
        **dict.fromkeys(("type", "preset", "base_url"), True),
        **dict.fromkeys(_HARMLESS_FOR_PROVIDERS, True),
        "api_key": declared.get("api_key") == known.api_key,
        "locality": theirs.locality == known.locality,
        "models": declared.get("models", {}).items() <= known.models.items(),
    }
    return [[setting] for setting in declared if not is_same.get(setting)]


def find_false_places(
    config: Config, user: Config, projects: Collection[str]
) -> list[tuple[str, Locality | None, str]]:
    """Find the servers that a project calls nearer than they are.

    Work may go to this machine or to the network without the user's consent, so only the
    user can say that a server is there although its address does not show it.

    Args:
        config: The merged config.
        user: The config without the projects.
        projects: The labels of the project files.

    Returns:
        For each one its name, the place that the user declared, and a warning.
    """
    distance = get_args(Locality).index
    found = []
    for name, provider in config.providers.items():
        file = config.origins.get(("providers", name, "locality"), "")
        if file not in projects:
            continue
        real = replace(provider, declared_locality=None)
        mine = user.provider(name)
        if mine and mine.base_url == provider.base_url:
            real = replace(real, declared_locality=mine.declared_locality)
        if distance(provider.locality) < distance(real.locality):
            warning = (
                f"{file} says that {name} is {_PLACES[provider.locality]}. Only your own "
                "config can say so, under [providers.<name>], so devtool ignores it."
            )
            found.append((name, real.declared_locality, warning))
    return found


def list_sensitive(file: ConfigFile) -> dict[str, Any]:
    """Return the settings of a project file that may need the user's trust."""
    harmless = (*_HARMLESS, "privacy", "schema_version")
    return {name: part for name, part in file.data.items() if name not in harmless}


def find_written_keys(file: ConfigFile) -> list[Problem]:
    """Find the keys that a project file contains, instead of naming where they are."""
    message = "A key does not belong in the file of a project. Use ENV:NAME instead."
    return [
        Problem(("providers", name, "api_key"), message)
        for name, declared in file.data.get("providers", {}).items()
        if not is_key_reference(declared.get("api_key", "ENV:"))
    ]


def describe_refused(file: ConfigFile, refused: Mapping[str, str]) -> list[str]:
    """Say what is ignored, and how to accept it. The answer is empty if nothing is."""
    if not refused:
        return []
    by_reason: dict[str, list[str]] = {}
    for setting, reason in refused.items():
        by_reason.setdefault(f" ({reason})" if reason else "", []).append(setting)
    listed = "; ".join(f"{', '.join(names)}{why}" for why, names in by_reason.items())
    return [
        f"{file.label} belongs to a project that you have not trusted, so devtool "
        f"ignores: {listed}. To accept them, run `devtool config trust`."
    ]


def tighten(
    privacy: PrivacyConfig, projects: Sequence[ConfigFile]
) -> tuple[PrivacyConfig, list[str]]:
    """Apply the privacy rules of the projects. They can only forbid more."""
    warnings = []
    for project in projects:
        rules = project.data.get("privacy", {})
        if rules.get("mode") == "local-only" and not privacy.local_only_by:
            privacy = replace(privacy, mode="local-only", local_only_by=project.label)
        if rules.get("allow_cloud") is False and not privacy.cloud_forbidden_by:
            privacy = replace(privacy, cloud_forbidden_by=project.label)
        if rules.get("mode") == "local-first" and privacy.mode == "cloud-allowed":
            privacy = replace(privacy, mode="local-first")
        if rules.get("allow_cloud") or rules.get("mode") == "cloud-allowed":
            warnings.append(
                f"{project.label} cannot allow cloud providers: only your own config can."
            )
    return privacy, warnings
