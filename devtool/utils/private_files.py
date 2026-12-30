"""Files of the user, replaced in one step: no reader ever sees half of one."""

import os
import tempfile
from pathlib import Path


def state_dir() -> Path:
    """Return the folder where devtool keeps what it remembers between runs."""
    return Path.home() / ".devtool"


def write_private(path: Path, text: str) -> None:
    """Write *text* so that nobody else can read it. A link there is replaced.

    Args:
        path: The file to create or replace. Its folder is created if needed.
        text: The new content.

    Raises:
        OSError: If it cannot be written. The old content is then still there.
    """
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    _replace(path, text, 0o600)


def replace_file(path: Path, text: str) -> None:
    """Replace the content of a file, but not its permissions. A link stays a link.

    Raises:
        OSError: If it cannot be written. The old content is then still there.
    """
    _replace(path.resolve(), text, path.stat().st_mode & 0o777)


def _replace(path: Path, text: str, mode: int) -> None:
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    temporary = Path(name)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(text.encode())
        temporary.chmod(mode)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
