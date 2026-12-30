"""Converts files from the format before RFC 028 (``devtool config migrate``)."""

from pathlib import Path

from ..errors import ConfigError
from ..utils.path_utils import short_path
from ..utils.private_files import replace_file
from ..utils.toml_writer import dumps
from .building import Merged, build
from .files import ConfigFile, find_project_files, read_project_file, read_user_file

_HEADER = """\
# Settings of devtool. .devtool.toml.example describes all of them.
# Converted from the old format: {backup} has your version, with its comments.

"""


def find_old_files() -> list[ConfigFile]:
    """List the files in the old format that apply in the current folder.

    Raises:
        ConfigError: If one of the files is not valid.
    """
    user_file = read_user_file()
    user = build(Merged(user_file))
    files = [read_project_file(path, user) for path in find_project_files(Path.cwd())]
    return [file for file in (user_file, *files) if file and file.legacy]


def convert(file: ConfigFile) -> str:
    """Return the content of an old *file* in the current format."""
    return _HEADER.format(backup=_free_backup(file.path).name) + dumps(file.data)


def write_converted(file: ConfigFile) -> str:
    """Convert *file* in place, and keep the old version next to it.

    Returns:
        The path of the old version, in a short form for messages.

    Raises:
        ConfigError: If a file cannot be written. The config is then unchanged.
    """
    backup, converted = _free_backup(file.path), convert(file)
    try:
        replace_file(backup, file.text, like=file.path)
        replace_file(file.path, converted, like=file.path)
    except OSError as error:
        raise ConfigError(
            f"{file.label} cannot be converted: {error.strerror}.",
            hint="Your settings have not changed.",
        ) from error
    return short_path(backup)


def _free_backup(path: Path) -> Path:
    """Return a name that is free: a second migration must not destroy a backup."""
    backup, number = path.with_name(f"{path.name}.bak"), 1
    while backup.exists():
        number += 1
        backup = path.with_name(f"{path.name}.bak{number}")
    return backup
