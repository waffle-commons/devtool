"""The vector indexes of a project on disk, and what each one says about itself.

There is one index per embedding model and backend, so going back to one costs nothing. A
manifest tells which model built an index: the vectors of two models cannot be compared.
"""

import errno
import hashlib
import json
import os
import re
import shlex
import shutil
import tempfile
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from ..errors import DevtoolError
from ..interfaces import ModelInfo
from .providers.ollama import full_name
from .signatures import create_key, is_signed, sign

VECTORSTORE_DIR = ".devtool/vectorstore"
MANIFEST_FILE = "manifest.json"
_SCHEMA = 1
# The ends of the names of folders that are being written, and being deleted.
_UNFINISHED, _DISCARDED = ".new", ".old"
_AN_HOUR = 3600
# Where the only index of a project was, before there were manifests: for each backend,
# the files that it consists of.
_OLD_FILES = {"faiss": ("metadata.json", "index.faiss"), "linear": ("vectors.json",)}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _own_version() -> str:
    try:
        return version("devtool")
    except PackageNotFoundError:  # it runs from a folder, without being installed
        return "unknown"


@dataclass(frozen=True)
class Manifest:
    """What an index says about itself.

    ``revision`` is for models that devtool runs itself: servers do not tell. In an index
    that is not ``normalized``, vectors have the length that the model gave them. Older
    versions of devtool did that, and such vectors cannot be compared with new ones.
    """

    provider: str
    provider_type: str
    model: str
    dimension: int
    backend: str
    metric: str
    chunker: int
    chunks: int
    updated: str = field(default_factory=_now)
    devtool: str = field(default_factory=_own_version)
    revision: str = ""
    normalized: bool = False
    schema: int = _SCHEMA

    @property
    def label(self) -> str:
        """The model that built the index, as in ``ollama/nomic-embed-text:latest``."""
        return label_model(self.provider, self._full_name(self.model), self.revision)

    @property
    def folder_name(self) -> str:
        """The name of the folder of this index: one per model, size and backend.

        The first parts are for people. They can be the same for two models, so the last
        one is a checksum.
        """
        identity = (self.label, str(self.dimension), self.backend)
        checksum = hashlib.sha256("\n".join(identity).encode()).hexdigest()[:8]
        parts = (self.provider, self._full_name(self.model), str(self.dimension))
        readable = (re.sub(r"[^A-Za-z0-9_.-]+", "-", part)[:60] for part in parts)
        return "--".join((*readable, checksum))

    @property
    def is_sound(self) -> bool:
        """Whether every value has its type, and can be shown. A repository may have it."""
        values = vars(self)
        texts = [value for value in values.values() if isinstance(value, str)]
        return (
            all(type(values[item.name]) is item.type for item in fields(self))
            and all(text.isprintable() for text in texts)
            and self.schema == _SCHEMA
        )

    def is_for(self, model: ModelInfo) -> bool:
        """Tell whether *model* built this index."""
        same_name = self._full_name(self.model) == self._full_name(model.model)
        same_revision = self.revision == model.revision
        return self.provider == model.provider_name and same_name and same_revision

    def _full_name(self, model: str) -> str:
        return full_name(model) if self.provider_type == "ollama" else model


@dataclass(frozen=True)
class StoredIndex:
    """An index on disk. There is no manifest if an older version of devtool built it."""

    folder: Path
    updated: datetime
    backend: str
    manifest: Manifest | None = None

    @property
    def label(self) -> str:
        """The model that built the index, if it is known."""
        return self.manifest.label if self.manifest else "an unknown model"

    @property
    def age_in_hours(self) -> float:
        """How long ago the index was built or updated."""
        return (datetime.now(timezone.utc) - self.updated).total_seconds() / 3600

    def may_be_for(self, model: ModelInfo) -> bool:
        """Tell whether *model* built this index, as far as one can know."""
        return self.manifest is None or self.manifest.is_for(model)

    @property
    def is_old(self) -> bool:
        """Whether an older version of devtool made it. New vectors are not like its own."""
        return not self.manifest or not self.manifest.normalized

    def find_problem(self) -> str:
        """Tell why this index cannot be used, or return an empty string.

        This must come before anything reads the vectors: they may come from a stranger,
        and FAISS is not made for such files.
        """
        if self.is_old:
            return "an older version of devtool made it"
        if not is_signed(self.folder):
            return (
                "its files are not those that devtool wrote on this computer. They are "
                "damaged, or came with the repository"
            )
        return ""


def label_model(provider: str, model: str, revision: str = "") -> str:
    """Return the name of a model in messages, with the start of its revision if any."""
    return f"{provider}/{model}" + (f"@{revision[:7]}" if revision else "")


def index_command(target_dir: str, *options: str) -> str:
    """Return the command that builds the index of a folder, to show it in a hint."""
    folder = [] if target_dir == "." else [target_dir]
    return shlex.join(["devtool", "index", *folder, *options])


def list_indexes(root: Path) -> list[StoredIndex]:
    """Return the indexes of a project, the latest first. Those without a manifest are last."""
    base = root / VECTORSTORE_DIR
    found = [_read(path.parent) for path in base.glob(f"*/{MANIFEST_FILE}")]
    known = [index for index in found if index]
    known.sort(key=lambda index: index.updated, reverse=True)
    for backend, names in _OLD_FILES.items():
        if all((base / name).is_file() for name in names):
            changed = (base / names[0]).stat().st_mtime
            updated = datetime.fromtimestamp(changed, timezone.utc)
            known.append(StoredIndex(base, updated, backend))
    return known


def _read(folder: Path) -> StoredIndex | None:
    """Return the index in *folder*, or None if its manifest cannot be understood."""
    if folder.is_symlink() or folder.suffix in (_UNFINISHED, _DISCARDED):
        return None
    if (folder / MANIFEST_FILE).is_symlink():  # to a file that has no end, perhaps
        return None
    try:
        text = (folder / MANIFEST_FILE).read_text(encoding="utf-8")
        manifest = Manifest(**json.loads(text))
        if not manifest.is_sound:
            return None
        updated = datetime.fromisoformat(manifest.updated).astimezone(timezone.utc)
    except (OSError, OverflowError, RecursionError, TypeError, ValueError):
        return None
    return StoredIndex(folder, updated, manifest.backend, manifest)


# ── Writing and deleting ─────────────────────────────────────────────────────


def check_writable(root: Path) -> None:
    """Make sure that an index can be stored: computing one can take hours.

    Raises:
        DevtoolError: If it cannot.
    """
    base = root / VECTORSTORE_DIR
    create_key()
    try:
        base.mkdir(parents=True, exist_ok=True)
        tempfile.TemporaryFile(dir=base).close()
    except OSError as error:
        raise _explain(error) from error


def save_index(root: Path, manifest: Manifest, write: Callable[[str], None]) -> None:
    """Store an index, in place of the previous one of the same model and backend.

    It is complete before it replaces anything: an interruption loses nothing. One without a
    manifest goes too, because no model can use it anymore.

    Args:
        root: The folder of the project.
        manifest: What the index says about itself.
        write: Writes the vectors into the folder that it receives.

    Raises:
        DevtoolError: If it cannot be written. The previous one stays.
    """
    folder = root / VECTORSTORE_DIR / manifest.folder_name
    _clean(folder.parent)
    unfinished = _name_temporary(folder, _UNFINISHED)
    text = json.dumps(asdict(manifest), ensure_ascii=False, indent=2)
    try:
        write(str(unfinished))
        (unfinished / MANIFEST_FILE).write_text(text + "\n", encoding="utf-8")
        sign(unfinished)
        _move(unfinished, folder)
        # The size of the vectors can have changed: the previous one has another folder.
        for index in list_indexes(root):
            known = index.manifest
            if index.folder != folder and (
                not known
                or (known.label, known.backend) == (manifest.label, manifest.backend)
            ):
                remove_index(index)
    except (OSError, RuntimeError) as error:  # FAISS raises the second one
        raise _explain(error) from error
    finally:
        shutil.rmtree(unfinished, ignore_errors=True)


def remove_index(index: StoredIndex) -> None:
    """Delete an index."""
    if index.manifest:
        _discard(index.folder)
        return
    for name in _OLD_FILES[index.backend]:
        (index.folder / name).unlink(missing_ok=True)


def _explain(error: Exception) -> DevtoolError:
    reason = error.strerror if isinstance(error, OSError) else ""
    return DevtoolError(
        f"The index cannot be written: {reason or error}.",
        hint=f"devtool keeps it in {VECTORSTORE_DIR}, in the folder that it indexes.",
    )


def _name_temporary(folder: Path, suffix: str) -> Path:
    """Return a name next to *folder* that no other run uses."""
    return folder.with_name(f"{folder.name}.{os.getpid()}{suffix}")


def _move(unfinished: Path, folder: Path) -> None:
    """Put a finished index in its place, even if another run does the same right now."""
    while True:
        _discard(folder)
        try:
            unfinished.rename(folder)
            return
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise


def _discard(folder: Path) -> None:
    """Delete a folder. It disappears at once, so nobody can find half of it."""
    doomed = _name_temporary(folder, _DISCARDED)
    try:
        folder.rename(doomed)
    except FileNotFoundError:
        return
    if doomed.is_symlink():
        doomed.unlink()
    shutil.rmtree(doomed, ignore_errors=True)


def _clean(base: Path) -> None:
    """Delete what runs that were killed have left."""
    for folder in [*base.glob(f"*{_UNFINISHED}"), *base.glob(f"*{_DISCARDED}")]:
        with suppress(OSError):
            if time.time() - folder.stat().st_mtime > _AN_HOUR:
                shutil.rmtree(folder)
