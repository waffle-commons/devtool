"""The vector indexes of a project on disk, and what each one says about itself.

There is one index per embedding model, so going back to a model costs nothing. A
manifest tells which model built an index: the vectors of two models cannot be compared.
"""

import json
import re
import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .providers.ollama import full_name

VECTORSTORE_DIR = ".devtool/vectorstore"
MANIFEST_FILE = "manifest.json"
_SCHEMA = 1
_UNFINISHED = ".new"
# Where the only index of a project was, before there were manifests.
_OLD_FILES = ("metadata.json", "vectors.json", "index.faiss")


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

    ``revision`` is for models that devtool runs itself: servers do not tell. Vectors are
    not ``normalized`` yet. Both are here so that a later version can trust old indexes.
    """

    provider: str
    provider_type: str
    model: str
    dimension: int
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
        return f"{self.provider}/{self._full_name(self.model)}"

    @property
    def folder_name(self) -> str:
        """The name of the folder of this index: one per model."""
        parts = (self.provider, self._full_name(self.model), self.dimension)
        return "--".join(re.sub(r"[^\w.-]+", "-", str(part))[:100] for part in parts)

    def is_for(self, provider: str, model: str) -> bool:
        """Tell whether *model* of *provider* built this index."""
        same_model = self._full_name(self.model) == self._full_name(model)
        return self.provider == provider and same_model

    def _full_name(self, model: str) -> str:
        return full_name(model) if self.provider_type == "ollama" else model


@dataclass(frozen=True)
class StoredIndex:
    """An index on disk. There is no manifest if an older version of devtool built it."""

    folder: Path
    updated: datetime
    manifest: Manifest | None = None

    @property
    def label(self) -> str:
        """The model that built the index, if it is known."""
        return self.manifest.label if self.manifest else "an unknown model"

    @property
    def age_in_hours(self) -> float:
        """How long ago the index was built or updated."""
        return (datetime.now(timezone.utc) - self.updated).total_seconds() / 3600

    def may_be_for(self, provider: str, model: str) -> bool:
        """Tell whether *model* built this index, as far as one can know."""
        return self.manifest is None or self.manifest.is_for(provider, model)


def list_indexes(root: Path) -> list[StoredIndex]:
    """Return the indexes of a project, the latest first. One without a manifest is last."""
    base = root / VECTORSTORE_DIR
    found = [_read(path.parent) for path in base.glob(f"*/{MANIFEST_FILE}")]
    known = [index for index in found if index]
    known.sort(key=lambda index: index.updated, reverse=True)
    for name in _OLD_FILES:
        if (base / name).is_file():
            changed = (base / name).stat().st_mtime
            return [
                *known,
                StoredIndex(base, datetime.fromtimestamp(changed, timezone.utc)),
            ]
    return known


def _read(folder: Path) -> StoredIndex | None:
    """Return the index in *folder*, or None if its manifest cannot be understood."""
    if folder.name.endswith(_UNFINISHED):
        return None
    try:
        text = (folder / MANIFEST_FILE).read_text(encoding="utf-8")
        manifest = Manifest(**json.loads(text))
        updated = datetime.fromisoformat(manifest.updated).astimezone(timezone.utc)
    except (OSError, OverflowError, TypeError, ValueError):
        return None
    if manifest.schema != _SCHEMA:
        return None
    return StoredIndex(folder, updated, manifest)


def save_index(root: Path, manifest: Manifest, write: Callable[[str], None]) -> None:
    """Store an index, in place of the previous one of the same model.

    It is complete before it replaces anything: an interruption loses nothing.

    Args:
        root: The folder of the project.
        manifest: What the index says about itself.
        write: Writes the vectors into the folder that it receives.
    """
    folder = root / VECTORSTORE_DIR / manifest.folder_name
    unfinished = folder.with_name(folder.name + _UNFINISHED)
    if unfinished.exists():
        shutil.rmtree(unfinished)
    write(str(unfinished))
    text = json.dumps(asdict(manifest), ensure_ascii=False, indent=2)
    (unfinished / MANIFEST_FILE).write_text(text + "\n", encoding="utf-8")
    for index in list_indexes(root):  # more than one if the size of its vectors changed
        if index.manifest and index.manifest.label == manifest.label:
            shutil.rmtree(index.folder)
    if folder.exists():  # its manifest makes no sense
        shutil.rmtree(folder)
    unfinished.rename(folder)


def remove_old_index(root: Path) -> None:
    """Remove the index that has no manifest, now that there is a better one."""
    for name in _OLD_FILES:
        (root / VECTORSTORE_DIR / name).unlink(missing_ok=True)
