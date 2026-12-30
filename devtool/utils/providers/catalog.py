"""What one can say about every provider and its models, in the same words (RFC 028 §8)."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from difflib import get_close_matches
from typing import Any

from ...config.providers import SERVED_MODEL, ProviderConfig
from ...config.schema import is_text
from ...config.secrets import hide_password
from .ollama import full_name, pull_command

# What the server of MLX calls the model that it was started with.
_STARTED_MODEL = "default_model"


@dataclass(frozen=True)
class ListedModel:
    """A model that a provider has. ``size`` is in bytes, or 0 if nobody told."""

    name: str
    size: int = 0


def read_list(entries: Any) -> list[ListedModel]:
    """Read what ``list_models`` returns: each API has its own words for the same things.

    A server chooses these names, so those that cannot be shown as they are are left out.
    """
    models = []
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        name = entry.get("id") or entry.get("name")
        if isinstance(name, str) and is_text(name):
            models.append(ListedModel(name, _read_size(entry)))
    return models


def _read_size(entry: dict[str, Any]) -> int:
    details = entry.get("meta")
    for source in (entry, details if isinstance(details, dict) else {}):
        size = source.get("size")
        if type(size) is int and size > 0:
            return size
    return 0


def find_model(
    provider: ProviderConfig, model: str, models: Sequence[ListedModel]
) -> ListedModel | None:
    """Find *model* in the list of its provider, however its name is written.

    The model ``default`` is the first one, but a program chooses it by its own rules. A
    name can end with the host that a router must choose, as in ``org/model:host``, while
    the list only has the first part.
    """
    if provider.type == "ollama":
        wanted = full_name(model)
        return next((one for one in models if full_name(one.name) == wanted), None)
    if model == SERVED_MODEL and not provider.bridge:
        return next(iter(models), None)
    known = {one.name: one for one in models}
    return known.get(model) or known.get(model.rpartition(":")[0])


def is_open_choice(provider: ProviderConfig, model: str) -> bool:
    """Tell whether *model* lets the provider choose. No list has such a name."""
    return model == (SERVED_MODEL if provider.bridge else _STARTED_MODEL)


def suggest_name(model: str, models: Iterable[ListedModel]) -> str:
    """Ask whether the closest name in a list was meant, or return an empty string."""
    names: dict[str, str] = {}
    for name in (one.name for one in models if one.name != model):
        key = name.lower()
        # People often leave out who published a model, or its tag.
        for part in (key, key.rpartition("/")[2], key.partition(":")[0]):
            names.setdefault(part, name)
    asked = model.lower()
    close = get_close_matches(asked, names, n=1)
    close = close or [part for part in names if asked in part]
    return f"Did you mean {names[close[0]]}?" if close else ""


def install_command(provider: ProviderConfig, model: str) -> str:
    """Return the command that installs *model*, or an empty string if there is none.

    A provider that has one only runs what is installed: its list is complete.
    """
    if provider.type == "ollama":
        return pull_command(hide_password(provider.base_url), model)
    if provider.type == "inprocess":
        return f"devtool models fetch {provider.name}"
    return ""


def tell_place(provider: ProviderConfig) -> str:
    """Return the address of a provider without its password, or what it has instead."""
    if provider.type == "inprocess":
        return "inside devtool"
    return provider.binary or hide_password(provider.base_url)


def tell_presence(provider: ProviderConfig) -> str:
    """Say that a provider is there, in the words of the check that it has passed."""
    if provider.type == "inprocess":
        return f"{provider.name} runs inside devtool"
    if provider.bridge:  # nobody knows yet whether the user has signed in
        return f"{provider.bridge.title} is installed"
    return f"{provider.name} answers"
