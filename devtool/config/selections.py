"""What the user asks for on top of the config: flags, variables, ``devtool use``."""

import os
from collections.abc import Iterable
from difflib import get_close_matches

from ..errors import ConfigError
from .model import PURPOSES, Selection, Source
from .schema import is_text

# How each source is called when it says something wrong: for a model, a provider, a
# profile. `devtool use` takes the names of all three.
SETTINGS: dict[Source, tuple[str, str, str]] = {
    "flags": ("-m", "--provider", "--profile"),
    "env": ("DEVTOOL_MODEL", "DEVTOOL_PROVIDER", "DEVTOOL_PROFILE"),
    "repo": ("devtool use",) * 3,
    "global": ("devtool use",) * 3,
}


def make_selection(
    source: Source,
    models: Iterable[str] = (),
    *,
    provider: str | None = None,
    profile: str | None = None,
) -> Selection:
    """Read a choice of models.

    Args:
        source: Where the choice comes from.
        models: References to models. ``purpose=ref`` is for one purpose, and a plain
            ``ref`` for all of them except ``embedding``.
        provider: The provider to use for all purposes except ``embedding``. An empty
            name is a mistake: it often comes from a variable that is not set.
        profile: The profile to apply.

    Raises:
        ConfigError: If it makes no sense, whatever the config says.
    """
    setting, *others = SETTINGS[source]
    for other, kind, name in zip(others, ("provider", "profile"), (provider, profile)):
        if name is not None and not is_text(name):
            raise ConfigError(f"{other} needs the name of a {kind}, not {name!r}.")
    plain = ""
    by_purpose: dict[str, str] = {}
    for text in map(str.strip, models):
        purpose, equals, ref = text.partition("=")
        if not (equals and purpose in PURPOSES):
            _refuse_misspelled(purpose if equals else "", setting)
            purpose, ref = "", text
        if not is_text(ref):
            raise ConfigError(f"{setting} needs the name of a model, not {text!r}.")
        known = by_purpose.get(purpose) if purpose else plain
        if known and known != ref:
            whom = f"for {purpose}" if purpose else "for the same purposes"
            raise ConfigError(
                f"{setting} names two models {whom}: {known} and {ref}.",
                hint="Use <purpose>=<model> to give each purpose its own.",
            )
        if purpose:
            by_purpose[purpose] = ref
        else:
            plain = ref
    return Selection(source, by_purpose, plain, provider or "", profile or "")


def is_asked_by_bash() -> bool:
    """Tell whether bash wants to know how a word goes on that somebody is typing."""
    return os.environ.get("_DEVTOOL_COMPLETE") == "complete_bash"


def read_environment() -> Selection:
    """Read ``DEVTOOL_MODEL``, ``DEVTOOL_PROVIDER`` and ``DEVTOOL_PROFILE``.

    ``DEVTOOL_MODEL`` can hold several references, with spaces between them.
    """
    return make_selection(
        "env",
        os.environ.get("DEVTOOL_MODEL", "").split(),
        provider=os.environ.get("DEVTOOL_PROVIDER", "").strip() or None,
        profile=os.environ.get("DEVTOOL_PROFILE", "").strip() or None,
    )


def is_on(variable: str) -> bool:
    """Tell whether a variable such as ``DEVTOOL_DEBUG`` turns something on."""
    return os.environ.get(variable, "").lower() not in ("", "0", "false", "no", "off")


def _refuse_misspelled(name: str, setting: str) -> None:
    """Catch ``reviw=opus``: it would silently mean a model of that name."""
    close = get_close_matches(name, PURPOSES, n=1, cutoff=0.7)
    if close:
        raise ConfigError(
            f"{setting}: there is no purpose {name!r}. Did you mean {close[0]}?",
            hint=f"The purposes are {', '.join(PURPOSES)}.",
        )
