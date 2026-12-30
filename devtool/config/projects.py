"""What the config file of a project may do (RFC 028 §5, D5).

That file comes with a repository, so anybody may have written it. Until the user trusts
it, it can only choose among the providers of the user. Trusted or not, it can forbid
sending code to the cloud, and never allow it.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from ..errors import ConfigError
from .files import ConfigFile
from .model import BUILTIN_PROVIDER, Config, ModelRef, PrivacyConfig, to_ref
from .providers import api_root
from .references import config_route, find_names, resolve_reference
from .schema import Problem, format_path
from .secrets import is_key_reference

# What an untrusted project may set freely: nothing here decides where code goes.
_HARMLESS = ("general", "rag", "options")


def is_trusted(file: ConfigFile, trusted: Mapping[str, str]) -> bool:
    """Tell whether the user accepted this very content, at this very place."""
    return trusted.get(str(file.path.resolve())) == file.digest


def restrict(file: ConfigFile, user: Config) -> tuple[dict[str, Any], dict[str, str]]:
    """Keep what an untrusted project may set, and list what it may not.

    Args:
        file: The file of the project.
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
        for name in file.data.get(section, {})
    }
    for section, content in file.data.items():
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
        elif section == "providers":
            for name, declared in content.items():
                refused |= dict.fromkeys(_find_changes(name, declared, user), "")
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
    current, _, _ = config_route(purpose, user)
    if provider.name not in {BUILTIN_PROVIDER, *user.providers}:
        raise ConfigError(f"{provider.name} is not one of your providers")
    if provider.locality == "cloud":
        raise ConfigError(f"{provider.name} is in the cloud")
    if provider.locality == "lan" and provider.name != current.name:
        raise ConfigError(f"you do not use {provider.name} for this")
    return {"provider": provider.name, "model": model}


def _find_changes(name: str, declared: Mapping[str, Any], user: Config) -> list[str]:
    """List the settings of a provider that a project would change.

    Repeating what is already in effect is fine: many projects have a copy of the example.
    """
    known = user.provider(name)
    if known is None:
        return [format_path(("providers", name))]
    in_effect = {
        "type": known.type,
        "base_url": known.base_url.rstrip("/"),
        "keep_alive": known.keep_alive,
        "locality": known.locality,
        "models": known.models,
    }
    changes = []
    for setting, value in declared.items():
        if setting == "base_url":
            is_openai = known.type == "openai_compat"
            value = api_root(value) if is_openai else value.rstrip("/")
        same = value == in_effect.get(setting)
        if setting == "models":
            same = value.items() <= known.models.items()
        if not same:
            changes.append(format_path(("providers", name, setting)))
    return changes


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
