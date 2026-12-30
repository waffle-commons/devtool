"""What the shell completes: names from the config, and known models (RFC 028 §5.1).

This runs in the middle of a command line, each time that somebody presses the tab key. So
it never asks a server, never prints anything, and never fails.
"""

import re
from collections.abc import Callable, Iterable
from contextlib import suppress

from .. import container
from ..config import PURPOSES, Config, ProviderConfig
from ..config.model import BUILTIN_PROVIDER
from ..config.providers import PRESETS, SERVED_MODEL
from ..config.references import find_names, locate
from ..config.selections import is_asked_by_bash
from ..errors import ConfigError
from ..utils.model_lists import read_lists

# The shell evaluates what it gets, and some of these names come from a repository or from
# a server. With other characters, they could be commands.
_HARMLESS = re.compile(r"[\w./:@+=-]+", re.ASCII)


def complete_model(incomplete: str) -> list[str]:
    """Complete the value of ``-m``, with or without a purpose in front of it."""
    if is_asked_by_bash() and re.search("[:=]", incomplete):
        # Bash only replaces what is behind the last of these. The rest of the name would
        # then be there twice.
        return []
    purpose, equals, name = incomplete.partition("=")
    if not equals or purpose not in PURPOSES:
        return _offer(lambda config: _list_models(incomplete, config))
    return _offer(
        lambda config: [f"{purpose}={ref}" for ref in _list_models(name, config)]
    )


def complete_provider(incomplete: str) -> list[str]:
    """Complete the name of a provider."""
    return _offer(lambda config: [p.name for p in _list_providers(incomplete, config)])


def complete_profile() -> list[str]:
    """Complete the name of a profile."""
    return _offer(lambda config: config.profiles)


def complete_choice(incomplete: str) -> list[str]:
    """Complete what ``devtool use`` takes: the same as ``-m``, or a profile."""
    return [*complete_model(incomplete), *complete_profile()]


def _offer(find: Callable[[Config], Iterable[str]]) -> list[str]:
    try:
        names = set(find(container.get_config()))
    except Exception:  # the command itself says what is wrong, once it is started
        return []
    return sorted(filter(_HARMLESS.fullmatch, names))


def _list_providers(typed: str, config: Config) -> list[ProviderConfig]:
    """List the providers of the user. The others only help who starts to type a name."""
    names = {BUILTIN_PROVIDER, *config.providers, *(PRESETS if typed else ())}
    return [provider for name in names if (provider := config.provider(name))]


def _list_models(typed: str, config: Config) -> list[str]:
    """List what can stand for a model: aliases, providers that choose one, and models."""
    providers = _list_providers(typed, config)
    names = [*config.aliases, *(p.name for p in providers if p.models)]
    models = {(p.name, model) for p in providers for model in p.models.values()}
    refs = [*config.aliases.values(), *config.models.values()]
    refs += [ref for profile in config.profiles.values() for ref in profile.values()]
    for ref in refs:
        with suppress(ConfigError):
            route = locate(ref, config)
            models.add((route.provider, route.model))
    for name, kept in read_lists(providers).items():
        models |= {(name, model.name) for model in kept.models}
    models = {
        (name, model) for name, model in models if model not in ("", SERVED_MODEL)
    }
    names += [f"{name}/{model}" for name, model in models]
    if typed:  # without it, the models of the default provider would be there twice
        names += [
            model
            for name, model in models
            if name == config.default_provider and not find_names(model) & config.names
        ]
    return names
