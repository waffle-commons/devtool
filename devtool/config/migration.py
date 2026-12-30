"""Converts files from the format before RFC 028 (``devtool config migrate``)."""

import re
import tomllib
from pathlib import Path

from ..errors import ConfigError
from ..utils.path_utils import short_path
from ..utils.private_files import replace_file, state_dir, write_private
from ..utils.toml_writer import dumps
from .files import (
    CONFIG_NAME,
    ConfigFile,
    find_project_files,
    raise_problems,
    read_project_file,
    read_user_file,
)
from .legacy import find_losses
from .summary import hide_secrets

_HEADER = """\
# Settings of devtool. .devtool.toml.example describes all of them.
# Converted from the old format.{backup}

"""


def find_old_files() -> list[ConfigFile]:
    """List the files in the old format that apply in the current folder.

    Raises:
        ConfigError: If one of the files is not valid.
    """
    projects = map(read_project_file, find_project_files())
    return [file for file in (read_user_file(), *projects) if file and file.legacy]


def adds_consent(file: ConfigFile) -> bool:
    """Tell whether the conversion of *file* has to allow the cloud.

    The old format did not ask, so a file that sends code there must keep working.
    """
    before, after = tomllib.loads(file.text), file.data
    return "allow_cloud" in after.get("privacy", {}) and "allow_cloud" not in (
        before.get("privacy", {})
    )


def convert(file: ConfigFile, *, hidden: bool = False) -> str:
    """Return the content of an old *file* in the current format.

    Args:
        file: The file to convert.
        hidden: Leave out its keys and passwords, to show the result.

    Raises:
        ConfigError: If the current format cannot say the same.
    """
    raise_problems(
        find_losses(tomllib.loads(file.text)),
        file.locate,
        hint="This file has not changed. Correct it, then run the command again.",
    )
    data = hide_secrets(file.data) if hidden else file.data
    # The file of a project goes to people who do not have the backup.
    backup = "" if file.of_project else f" Yours: {short_path(_backup_path(file))}"
    return _HEADER.format(backup=backup) + dumps(data)


def write_converted(file: ConfigFile) -> str:
    """Convert *file* in place, and keep the old version in the user's own folder.

    It may contain a key, so it must not be where git would find it.

    Returns:
        The path of the old version, in a short form for messages.

    Raises:
        ConfigError: If it cannot be converted. The config is then unchanged.
    """
    if file.of_project and file.path.is_symlink():
        raise ConfigError(
            f"{file.label} is a link, and devtool does not change what the link of a "
            "project leads to.",
            hint="Run the command where the file itself is.",
        )
    backup, converted = _backup_path(file), convert(file)
    try:
        write_private(backup, file.text)
        replace_file(file.path, converted)
    except OSError as error:
        raise ConfigError(
            f"{file.label} cannot be converted: {error.strerror}.",
            hint="Your settings have not changed.",
        ) from error
    return short_path(backup)


def _backup_path(file: ConfigFile) -> Path:
    """Return a path that is free: a second migration must not destroy a backup."""
    folder = re.sub(r"[^\w.-]+", "-", file.path.absolute().parent.name)
    path = state_dir() / "backups" / f"{folder}{CONFIG_NAME}"
    free, number = path, 1
    while free.exists(follow_symlinks=False):
        number += 1
        free = path.with_name(f"{path.name}.{number}")
    return free
