"""What ``devtool use`` remembers, in ``~/.devtool/state.toml`` (RFC 028 §5.1).

Nothing is ever written into a repository: its selection is stored here, under its path.
"""

import tomllib
from pathlib import Path
from typing import Any

from ..config.model import PURPOSES, ModelRef, RouteConfig, Selection, Source, to_ref
from ..config.schema import (
    TEXT,
    Named,
    Table,
    Value,
    find_problems,
    format_path,
    is_text,
)
from ..errors import ConfigError
from .path_utils import short_path
from .private_files import state_dir, write_private
from .toml_writer import Inline, dumps

_HEADER = "# Written by `devtool use`. `devtool use --reset` clears it.\n\n"


def _is_choice(value: Any) -> bool:
    if not isinstance(value, dict):
        return is_text(value)
    known = "provider" in value and set(value) <= {"provider", "model"}
    return known and all(map(is_text, value.values()))


_CHOICE = Value('the name of an alias, or { provider = "x", model = "y" }', _is_choice)
_SELECTION = Table(
    {
        "model": _CHOICE,
        "profile": TEXT,
        "models": Table(dict.fromkeys(PURPOSES, _CHOICE)),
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
    stored = (
        state.get("repos", {}).get(_name_repo(repo)) if repo else state.get("global")
    ) or {}
    return Selection(
        source,
        {purpose: to_ref(ref) for purpose, ref in stored.get("models", {}).items()},
        to_ref(stored.get("model", "")),
        profile=stored.get("profile", ""),
    )


def write_selection(selection: Selection, repo: Path | None = None) -> None:
    """Remember a choice for *repo*, or everywhere if it is None.

    An empty one clears it. Clearing the global one also repairs a damaged file.

    Raises:
        ConfigError: If the file cannot be read or written, or if the choice makes no
            sense. The file is then unchanged.
    """
    try:
        state = _read()
    except ConfigError:
        if repo or selection:
            raise
        state = {}
    models = {purpose: _to_value(ref) for purpose, ref in selection.models.items()}
    stored: dict[str, Any] = {
        "model": _to_value(selection.model),
        "profile": selection.profile,
        "models": Inline(models),
    }
    stored = {name: value for name, value in stored.items() if value}
    if repo:
        repos = {**state.get("repos", {}), _name_repo(repo): stored}
        state["repos"] = {path: chosen for path, chosen in repos.items() if chosen}
    else:
        state["global"] = stored
    for problem in find_problems(state, _SCHEMA):  # it could not be read again
        reason = f"{format_path(problem.path)}: {problem.message}"
        raise ConfigError(f"This choice cannot be saved: {reason}")
    text = dumps({name: table for name, table in state.items() if table})
    try:
        write_private(_state_file(), _HEADER + text)
    except OSError as error:
        label = short_path(_state_file())
        raise ConfigError(f"{label} cannot be written: {error.strerror}.") from error


def _to_value(ref: ModelRef) -> str | Inline:
    if isinstance(ref, RouteConfig):
        return Inline({name: text for name, text in vars(ref).items() if text})
    return ref


def _name_repo(root: Path) -> str:
    """Return the path that stands for a repository, the same for all its worktrees.

    A worktree has a file called ``.git``, which leads to its own data and from there to
    those of the repository. That of a submodule leads to its own data only.
    """
    try:
        pointer = (root / ".git").read_text()
        own = root / pointer.removeprefix("gitdir:").strip()
        common = (own / (own / "commondir").read_text().strip()).resolve()
    except (OSError, ValueError):  # .git is a folder: the ordinary case
        return str(root)
    return str(common.parent if common.name == ".git" else common)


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
        for name, value in stored.items():
            stored[name] = Inline(value) if isinstance(value, dict) else value
    return state


def _damaged(label: str, reason: str) -> ConfigError:
    return ConfigError(
        f"{label} is damaged: {reason}",
        hint="Run `devtool use --reset` to start again.",
    )
