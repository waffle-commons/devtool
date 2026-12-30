"""What ``devtool use`` remembers, in ``~/.devtool/state.toml`` (RFC 028 §5.1).

Nothing is ever written into a repository: its selection is stored here, under its path.
"""

import tomllib
from pathlib import Path
from typing import Any

from ..config.model import PURPOSES, Selection, Source
from ..config.schema import TEXT, Named, Table, find_problems, format_path
from ..errors import ConfigError
from .path_utils import short_path
from .private_files import state_dir, write_private
from .toml_writer import Inline, dumps

_HEADER = "# Written by `devtool use`. `devtool use --reset` clears it.\n\n"
_SELECTION = Table(
    {
        "model": TEXT,
        "provider": TEXT,
        "profile": TEXT,
        "models": Table(dict.fromkeys(PURPOSES, TEXT)),
    }
)
_SCHEMA = Table({"global": _SELECTION, "repos": Named(_SELECTION)})


def _state_file() -> Path:
    return state_dir() / "state.toml"


def read_selection(repo: Path | None = None) -> Selection:
    """Return what the user chose for *repo*, or everywhere if it is None.

    Raises:
        ConfigError: If the file is damaged. Ignoring it could change where code goes.
    """
    state = _read()
    source: Source = "repo" if repo else "global"
    stored = state.get("repos", {}).get(str(repo)) if repo else state.get("global")
    return Selection(source, **(stored or {}))


def write_selection(selection: Selection, repo: Path | None = None) -> None:
    """Remember a choice for *repo*, or everywhere if it is None.

    An empty one clears it. Clearing the global one also repairs a damaged file.

    Raises:
        ConfigError: If the file cannot be read or written.
    """
    try:
        state = _read()
    except ConfigError:
        if repo or selection:
            raise
        state = {}
    stored: dict[str, Any] = {
        "model": selection.model,
        "provider": selection.provider,
        "profile": selection.profile,
        "models": Inline(selection.models),
    }
    stored = {name: value for name, value in stored.items() if value}
    if repo:
        repos = {**state.get("repos", {}), str(repo): stored}
        state["repos"] = {path: chosen for path, chosen in repos.items() if chosen}
    else:
        state["global"] = stored
    text = dumps({name: table for name, table in state.items() if table})
    try:
        write_private(_state_file(), _HEADER + text)
    except OSError as error:
        label = short_path(_state_file())
        raise ConfigError(f"{label} cannot be written: {error.strerror}.") from error


def _read() -> dict[str, Any]:
    path = _state_file()
    label = short_path(path)
    try:
        state = tomllib.loads(path.read_bytes().decode())
    except FileNotFoundError:
        return {}
    except OSError as error:
        raise ConfigError(f"{label} cannot be read: {error.strerror}.") from error
    except ValueError as error:  # not UTF-8, or not TOML
        raise _damaged(label, str(error)) from error
    for problem in find_problems(state, _SCHEMA):
        raise _damaged(label, f"{format_path(problem.path)}: {problem.message}")
    for stored in (state.get("global", {}), *state.get("repos", {}).values()):
        if "models" in stored:
            stored["models"] = Inline(stored["models"])
    return state


def _damaged(label: str, reason: str) -> ConfigError:
    return ConfigError(
        f"{label} is damaged: {reason}",
        hint="Run `devtool use --reset` to start again.",
    )
