"""Finds the config files, reads them, and checks them one by one (RFC 028 §5)."""

import hashlib
import os
import tomllib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..errors import ConfigError
from ..utils.path_utils import find_repo_root, short_path
from .legacy import drop_empty, find_legacy_problems, is_legacy, upgrade
from .schema import (
    SCHEMA,
    KeyPath,
    Problem,
    find_inactive,
    find_line,
    find_problems,
    format_path,
)

CONFIG_NAME = ".devtool.toml"
_DEPRECATED = (
    "{} is in the old format. It still works; `devtool config migrate` converts it."
)
_OLD_HINT = (
    "This file is in the old format. Correct it, then `devtool config migrate` can "
    "convert it."
)


@dataclass(frozen=True)
class ConfigFile:
    """One file. ``data`` is always in the current format, whatever the file uses.

    ``of_project`` tells whether it belongs to a project, and not to the user. ``ignored``
    lists the settings that mean nothing, which only an old file may have.
    """

    path: Path
    text: str
    digest: str
    data: dict[str, Any]
    of_project: bool = False
    legacy: bool = False
    ignored: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        """The path of the file, in a short form for messages."""
        return short_path(self.path)

    def locate(self, path: KeyPath) -> str:
        """Name the file, and the line of a setting if the file has it as such."""
        line = None if self.legacy else find_line(self.text, path)
        return f"{self.label}, line {line}" if line else self.label


def is_config_chosen() -> bool:
    """Tell whether DEVTOOL_CONFIG names a file to use instead of ``~/.devtool.toml``."""
    return bool(os.environ.get("DEVTOOL_CONFIG"))


def user_config_path() -> Path:
    """Return the path of the user's own file, which may not exist."""
    if is_config_chosen():
        return Path(os.environ["DEVTOOL_CONFIG"]).expanduser()
    return Path.home() / CONFIG_NAME


def read_user_file() -> ConfigFile | None:
    """Read the user's own file, if there is one.

    Raises:
        ConfigError: If it is not valid, or if DEVTOOL_CONFIG names a missing file.
    """
    path = user_config_path()
    if path.is_file():
        return _read(path, of_project=False)
    if is_config_chosen():
        raise ConfigError(
            f"DEVTOOL_CONFIG names a file that does not exist: {path}",
            hint="Correct the variable, or unset it.",
        )
    return None


def find_project_files() -> list[Path]:
    """List the config files of the current project, the closest one last.

    They are looked for from the root of the repository down to the current folder, so
    that the settings of a repository also hold in its subfolders.
    """
    folder = Path.cwd().resolve()
    root = find_repo_root(folder) or folder
    folders = [folder, *folder.parents]
    return _config_files(reversed(folders[: folders.index(root) + 1]))


def find_rules(places: Iterable[Path]) -> list[Path]:
    """List the config files in all the folders around *places*, the outermost first.

    Their privacy rules protect what is below them, wherever devtool runs from. Unlike the
    settings, rules do not stop at the root of a repository: they can only forbid.
    """
    folders: set[Path] = set()
    for place in places:
        folders.add(place if place.is_dir() else place.parent)
        if place.is_symlink():
            folders.add(place.resolve().parent)
    around = {
        above
        for folder in folders
        for path in (folder.absolute(), folder.resolve())
        for above in (path, *path.parents)
    }
    return _config_files(sorted(around, key=lambda path: (len(path.parts), path)))


def _config_files(folders: Iterable[Path]) -> list[Path]:
    """List the config files in *folders*, except those of the user."""
    own = {user_config_path().resolve(), (Path.home() / CONFIG_NAME).resolve()}
    candidates = (folder / CONFIG_NAME for folder in folders)
    return [path for path in candidates if path.is_file() and path.resolve() not in own]


def read_project_file(path: Path) -> ConfigFile:
    """Read the file of a project.

    Raises:
        ConfigError: If it is not valid.
    """
    return _read(path, of_project=True)


def _read(path: Path, *, of_project: bool) -> ConfigFile:
    label = short_path(path)
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8-sig")  # some editors of Windows add a mark in front
        data = tomllib.loads(text)
    except OSError as error:
        raise ConfigError(f"{label} cannot be read: {error.strerror}.") from error
    except UnicodeDecodeError as error:
        raise ConfigError(f"{label} is not a text file in UTF-8.") from error
    except (ValueError, RecursionError) as error:
        raise ConfigError(
            f"{label} is not valid TOML: {error}.",
            hint="Correct the file: devtool does not guess what it was meant to say.",
        ) from error

    legacy = is_legacy(data)
    if legacy:
        data = drop_empty(data)
    problems = find_legacy_problems(data) if legacy else find_problems(data, SCHEMA)
    unknown: list[Problem] = []
    wrong: list[Problem] = []
    for problem in problems:
        (unknown if legacy and problem.unknown else wrong).append(problem)
    digest = hashlib.sha256(raw).hexdigest()
    file = ConfigFile(path, text, digest, data, of_project)
    if not legacy:
        raise_problems(wrong, file.locate)
        return file
    raise_problems(wrong, file.locate, hint=_OLD_HINT)
    ignored = tuple(
        f"{file.locate(p.path)}: {format_path(p.path)} is ignored. {p.message}"
        for p in unknown
    )
    data = upgrade(data, of_project=of_project)
    return replace(file, data=data, legacy=True, ignored=ignored)


def list_notes(file: ConfigFile) -> list[str]:
    """List what the user should know about a file that is valid."""
    notes = list(file.ignored)
    if file.legacy:
        notes.append(_DEPRECATED.format(file.label))
    inactive = find_inactive(file.data)
    if inactive:
        listed = ", ".join(inactive)
        notes.append(f"{file.label}: this version does not use {listed} yet.")
    return notes


def raise_problems(
    problems: Iterable[Problem],
    locate: Callable[[KeyPath], str],
    hint: str = "The settings are described in .devtool.toml.example.",
) -> None:
    """Raise an error that lists *problems*, if there are any."""
    lines = [
        f"{locate(problem.path)}, {format_path(problem.path)}: {problem.message}"
        for problem in problems
    ]
    if lines:
        raise ConfigError("\n".join(lines), hint=hint)
