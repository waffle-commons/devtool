"""Reading the files that a command is about."""

import codecs
from pathlib import Path

from ..errors import UnreadableFileError


def decode(raw: bytes) -> str:
    """Return a text in UTF-8, or else in what Windows and Latin-1 have for most languages.

    A sign for "unknown" in the place of a letter would be worse than a wrong guess: the
    list of names that have to be replaced knows "Müller", but not what is left of it.
    """
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def read_source(path: Path) -> str:
    """Return the text of a file, with one sign at the end of each line.

    A mark in front says that it is in UTF-16, as some programs for Windows write it. Read
    as UTF-8, that would have a zero between all letters.

    Raises:
        UnreadableFileError: If it cannot be read.
    """
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise _explain(path, error) from error
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        text = raw.decode("utf-16", errors="replace")
    else:
        text = decode(raw.removeprefix(codecs.BOM_UTF8))
    return unify_lines(text)


def read_document(path: Path) -> str:
    """Return the text of a file, exactly as it is.

    This is for one that is about to be written again: nothing in it may change by itself.

    Raises:
        UnreadableFileError: If it cannot be read, or if it is not UTF-8.
    """
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise UnreadableFileError(
            f"Error reading {path}: it is not a text in UTF-8.",
            hint="Convert it to UTF-8 first, so that nothing in it is lost.",
        ) from error
    except OSError as error:
        raise _explain(path, error) from error


def unify_lines(text: str) -> str:
    """Return a text whose lines all end with ``\\n``."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _explain(path: Path, error: OSError) -> UnreadableFileError:
    return UnreadableFileError(f"Error reading {path}: {error.strerror or error}.")
