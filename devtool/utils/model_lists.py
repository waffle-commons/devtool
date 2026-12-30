"""The model lists that providers gave, kept in ``~/.devtool/cache`` (RFC 028 §5.1).

Shell completion reads them: it must never wait for a server.
"""

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config.providers import ProviderConfig
from ..config.secrets import hide_password
from ..errors import DevtoolError
from .path_utils import short_path
from .private_files import state_dir, write_private
from .providers.catalog import ListedModel, read_list


@dataclass(frozen=True)
class KeptList:
    """The models of a provider, and when it named them."""

    models: tuple[ListedModel, ...]
    updated: datetime


def _cache_file() -> Path:
    return state_dir() / "cache" / "models.json"


def read_lists(providers: Iterable[ProviderConfig]) -> dict[str, KeptList]:
    """Return the lists that are kept for *providers*, by name.

    A list that came from another address is left out. A damaged file counts as empty:
    everything in it can be asked again.
    """
    content = _read()
    found = {p.name: _parse(content.get(p.name), p) for p in providers}
    return {name: kept for name, kept in found.items() if kept}


def keep_list(provider: ProviderConfig, models: Sequence[ListedModel]) -> None:
    """Keep the models of a provider for later.

    Raises:
        DevtoolError: If the file cannot be written.
    """
    entry = {
        **_identify(provider),
        "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "models": [asdict(model) for model in models],
    }
    content = {**_read(), provider.name: entry}
    try:
        write_private(_cache_file(), json.dumps(content, ensure_ascii=False, indent=1))
    except OSError as error:
        label = short_path(_cache_file())
        raise DevtoolError(f"{label} cannot be written: {error.strerror}.") from error


def _identify(provider: ProviderConfig) -> dict[str, str]:
    """Return what tells whether a provider is still the same one."""
    return {"type": provider.type, "address": hide_password(provider.base_url)}


def _read() -> dict[str, Any]:
    try:
        content = json.loads(_cache_file().read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    return content if isinstance(content, dict) else {}


def _parse(entry: Any, provider: ProviderConfig) -> KeptList | None:
    if not isinstance(entry, dict):
        return None
    if {name: entry.get(name) for name in ("type", "address")} != _identify(provider):
        return None
    try:
        updated = datetime.fromisoformat(entry["updated"]).astimezone(timezone.utc)
    except (KeyError, OverflowError, TypeError, ValueError):
        return None
    return KeptList(tuple(read_list(entry.get("models"))), updated)
