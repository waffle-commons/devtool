"""The project files that the user accepted, in ``~/.devtool`` (RFC 028 §5, D5)."""

import json
from pathlib import Path

from ..errors import ConfigError
from .path_utils import short_path
from .private_files import state_dir, write_private


def _trust_file() -> Path:
    return state_dir() / "trusted_projects.json"


def read_trusted() -> dict[str, str]:
    """Return the path of each trusted file, with the SHA-256 of what was accepted.

    A damaged list trusts nobody: the user is asked again.
    """
    try:
        content = json.loads(_trust_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(content, dict):
        return {}
    return {str(path): str(digest) for path, digest in content.items()}


def write_trusted(trusted: dict[str, str]) -> None:
    """Replace the list of trusted files.

    Raises:
        ConfigError: If it cannot be written.
    """
    text = json.dumps(trusted, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    try:
        write_private(_trust_file(), text)
    except OSError as error:
        label = short_path(_trust_file())
        raise ConfigError(f"{label} cannot be written: {error.strerror}.") from error
