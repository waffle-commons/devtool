"""File-system path utilities: collecting source files, ignore-dir logic.

This module is the single source of truth for the ``_IGNORE_DIRS`` set and
the helper used to decide whether a path lives inside an ignored directory.
``rag_service`` and ``repo_analysis`` import from here instead of redefining
the set locally.
"""

from collections.abc import Iterable
from pathlib import Path

from ..errors import UnreadableFileError
from .text_files import read_source

# Directory *names* (not paths) that should be skipped during traversal.
# Names are matched against directory components RELATIVE TO the scan root —
# absolute-path components are never inspected, so a benign macOS temp path
# such as ``/private/var/folders/...`` is NOT skipped just because it
# contains a "var" segment.
_IGNORE_DIRS: frozenset[str] = frozenset(
    {
        "vendor",
        "node_modules",
        ".git",
        "bin",
        "obj",
        "var",
        "cache",
        ".venv",
        "venv",
        "__pycache__",
        "dist",
        "build",
        ".devtool",
    }
)

_SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".php",
        ".cs",
        ".ts",
        ".js",
        ".java",
        ".kt",
        ".go",
        ".rb",
        ".rs",
        ".c",
        ".cpp",
        ".h",
        ".jsx",
        ".tsx",
        ".vue",
    }
)


def find_repo_root(path: Path) -> Path | None:
    """Return the root of the git repository around *path*, or None."""
    folders = [path, *path.parents]
    return next((folder for folder in folders if (folder / ".git").exists()), None)


def short_path(path: Path) -> str:
    """Write *path* for a message: from the current folder, or from ``~``."""
    for base, prefix in ((Path.cwd(), Path()), (Path.home(), Path("~"))):
        if path.is_relative_to(base):
            return str(prefix / path.relative_to(base))
    return str(path)


def is_ignored_path(path: Path, root: Path) -> bool:
    """Return True if *path* lives inside an ignored directory relative to *root*.

    The check inspects only the directory components BETWEEN ``root`` and
    ``path`` — components of ``root`` itself are out of scope. This makes the
    function robust against the scan root being placed inside a directory
    whose name happens to be in ``_IGNORE_DIRS`` (e.g. macOS tmp dirs under
    ``/private/var/folders/...``).
    """
    try:
        rel = path.relative_to(root)
    except ValueError:
        # *path* is not under *root* — fall back to the path's own parts.
        rel = path
    return any(part in _IGNORE_DIRS for part in rel.parts)


def list_source_files(root: Path) -> list[Path]:
    """List the source files in a directory, without those of dependencies and builds."""
    return [
        item
        for item in sorted(root.rglob("*"))
        if not is_ignored_path(item, root)
        and item.is_file()
        and item.suffix.lower() in _SOURCE_EXTENSIONS
    ]


def split_strays(files: Iterable[Path], root: Path) -> tuple[list[Path], list[Path]]:
    """Separate the files below *root* from links that lead out of its repository.

    Anybody can have written a repository, and a link in it can lead to any file that the
    user may read.

    Returns:
        The files that are in the repository, and the links that lead out of it.
    """
    folder = real_path(root)
    base = find_repo_root(folder) or folder
    inside: list[Path] = []
    strays: list[Path] = []
    for file in files:
        is_stray = file.is_symlink() and not real_path(file).is_relative_to(base)
        (strays if is_stray else inside).append(file)
    return inside, strays


def join_source_files(files: Iterable[Path]) -> str:
    """Return the content of *files*, each under its name. Unreadable ones are left out."""
    parts: list[str] = []
    for file in files:
        try:
            parts.append(f"### File: {file}\n{read_source(file)}")
        except UnreadableFileError:
            continue
    return "\n\n".join(parts)


def real_path(path: Path) -> Path:
    """Return where *path* leads, once all links are followed as far as possible."""
    try:
        return path.resolve()
    except RuntimeError:  # before Python 3.13, links that lead to each other
        return path.absolute()
