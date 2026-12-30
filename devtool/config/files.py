"""Finds the config files, reads them, and checks them one by one (RFC 028 §5)."""

import hashlib
import os
import tomllib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..errors import ConfigError
from ..interfaces import Locality
from ..utils.path_utils import find_repo_root, short_path
from .legacy import find_legacy_problems, is_legacy, upgrade
from .model import Config
from .providers import ProviderConfig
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


@dataclass(frozen=True)
class ConfigFile:
    """One file. ``data`` is always in the current format, whatever the file uses.

    ``ignored`` lists the settings that mean nothing, which only an old file may have.
    """

    path: Path
    text: str
    digest: str
    data: dict[str, Any]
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
        return _read(path, None)
    if is_config_chosen():
        raise ConfigError(
            f"DEVTOOL_CONFIG names a file that does not exist: {path}",
            hint="Correct the variable, or unset it.",
        )
    return None


def find_project_files(start: Path) -> list[Path]:
    """List the config files that apply to *start*, the closest one last.

    They are looked for from the root of the repository down to *start*, so that the rules
    of a repository also hold in its subfolders.
    """
    folder = start.resolve()
    if not folder.is_dir():
        folder = folder.parent
    root = find_repo_root(folder) or folder
    folders = [folder, *folder.parents]
    folders = folders[: folders.index(root) + 1]
    own = user_config_path().resolve()
    candidates = (parent / CONFIG_NAME for parent in reversed(folders))
    return [path for path in candidates if path.is_file() and path.resolve() != own]


def read_project_file(path: Path, user: Config) -> ConfigFile:
    """Read the file of a project, given what the user's own file says."""
    return _read(path, user)


def _read(path: Path, user: Config | None) -> ConfigFile:
    label = short_path(path)
    try:
        raw = path.read_bytes()
        text = raw.decode()
        data = tomllib.loads(text)
    except OSError as error:
        raise ConfigError(f"{label} cannot be read: {error.strerror}.") from error
    except UnicodeDecodeError as error:
        raise ConfigError(f"{label} is not a text file in UTF-8.") from error
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(
            f"{label} is not valid TOML: {error}.",
            hint="Correct the file: devtool does not guess what it was meant to say.",
        ) from error

    legacy = is_legacy(data)
    problems = find_legacy_problems(data) if legacy else find_problems(data, SCHEMA)
    unknown: list[Problem] = []
    wrong: list[Problem] = []
    for problem in problems:
        (unknown if legacy and problem.unknown else wrong).append(problem)
    file = ConfigFile(path, text, hashlib.sha256(raw).hexdigest(), data)
    raise_problems(wrong, file.locate)
    if not legacy:
        return file
    ignored = tuple(
        f"{file.locate(p.path)}: {format_path(p.path)} is ignored. {p.message}"
        for p in unknown
    )
    data = upgrade(data, _locate_endpoint, user)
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


def _locate_endpoint(url: str) -> Locality | None:
    """Tell where an endpoint is. It may be written as ``ENV:NAME``."""
    url = expand(url)
    return None if url.startswith("ENV:") else ProviderConfig("", "", url).locality


def expand(value: str) -> str:
    """Replace ``ENV:NAME`` by the variable, or leave it if the variable is not set."""
    if not value.startswith("ENV:"):
        return value
    return os.environ.get(value.removeprefix("ENV:")) or value


def raise_problems(
    problems: Iterable[Problem], locate: Callable[[KeyPath], str]
) -> None:
    """Raise an error that lists *problems*, if there are any."""
    lines = [
        f"{locate(problem.path)}, {format_path(problem.path)}: {problem.message}"
        for problem in problems
    ]
    if lines:
        raise ConfigError(
            "\n".join(lines),
            hint="The settings are described in .devtool.toml.example.",
        )
