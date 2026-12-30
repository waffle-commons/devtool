"""Recognizes the folders that devtool wrote itself, for this user.

A repository can bring files that look like those of devtool, such as an index. Reading them
is a risk, so they need a signature first. It takes a key that is in ``~/.devtool``, where no
repository can put anything.
"""

import hashlib
import hmac
import json
import secrets
from pathlib import Path

from ..errors import DevtoolError
from .path_utils import short_path
from .private_files import state_dir, write_private

SIGNATURE_FILE = "signature"


def _key_file() -> Path:
    return state_dir() / "signing.key"


def _read_key() -> bytes:
    """Return the key of this user, or nothing if there is none yet."""
    try:
        return _key_file().read_bytes()
    except FileNotFoundError:
        return b""


def create_key() -> bytes:
    """Return the key of this user. The first time, this creates it.

    Raises:
        DevtoolError: If it cannot be written, or read.
    """
    try:
        if not _read_key():
            write_private(_key_file(), secrets.token_hex(32))
        return _read_key()
    except OSError as error:
        label = short_path(_key_file())
        raise DevtoolError(f"{label} cannot be written: {error.strerror}.") from error


def sign(folder: Path) -> None:
    """Mark the content of *folder* as written by devtool, for this user.

    Raises:
        DevtoolError: If the key of this user cannot be written.
        OSError: If the signature cannot be written.
    """
    signature = _compute_signature(folder, create_key())
    (folder / SIGNATURE_FILE).write_bytes(signature)


def is_signed(folder: Path) -> bool:
    """Tell whether *folder* is exactly as devtool wrote it for this user."""
    try:
        key = _read_key()
        expected = _compute_signature(folder, key)
        signature = (folder / SIGNATURE_FILE).read_bytes()
    except (OSError, ValueError):
        return False
    return bool(key) and hmac.compare_digest(signature, expected)


def _compute_signature(folder: Path, key: bytes) -> bytes:
    """Return the signature that the files in *folder* have with *key*.

    Raises:
        ValueError: If it contains something that devtool never writes, such as a folder.
        OSError: If a file cannot be read.
    """
    signature = hmac.new(key, digestmod="sha256")
    for path in sorted(folder.iterdir()):
        if not path.is_file():
            raise ValueError(f"{path.name} is not a file")
        if path.name != SIGNATURE_FILE:
            with path.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            signature.update(json.dumps([path.name, digest]).encode())
    return signature.hexdigest().encode()
