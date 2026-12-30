"""Local RAG service: index source files and search by semantic similarity.

Depends on IEmbeddingModel and IIndexStore — no direct FAISS or Ollama imports.
"""

import math
import subprocess
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from ..errors import DevtoolError, IndexMismatchError
from ..interfaces import IEmbeddingModel, IIndexStore
from ..utils.index_files import (
    Manifest,
    StoredIndex,
    check_writable,
    index_command,
    list_indexes,
    remove_index,
    save_index,
)
from ..utils.path_utils import is_ignored_path
from .ast_chunker import CHUNKER_VERSION, chunk_file

# ── Constants ────────────────────────────────────────────────────────────────

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# RAG indexes a broader set of files than `list_source_files` (it also
# embeds prose-like assets: yaml, json, md, etc.).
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
        ".yaml",
        ".yml",
        ".toml",
        ".json",
        ".md",
    }
)


# ── File-system helpers (static, no dependencies) ───────────────────────────


def _is_ignored_by_git(filepath: Path, root: Path) -> bool:
    try:
        result = subprocess.run(
            ["git", "check-ignore", "-q", str(filepath)],
            capture_output=True,
            cwd=str(root),
        )
        return result.returncode == 0
    except Exception:
        return False


def _collect_source_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for item in sorted(root.rglob("*")):
        if is_ignored_path(item, root):
            continue
        if not item.is_file():
            continue
        if item.suffix.lower() not in _SOURCE_EXTENSIONS:
            continue
        if _is_ignored_by_git(item, root):
            continue
        files.append(item)
    return files


def _chunk_text(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def _is_chunk(entry: Any) -> bool:
    """Tell whether *entry* describes a piece of a file."""
    return (
        isinstance(entry, dict)
        and isinstance(entry.get("file"), str)
        and isinstance(entry.get("text"), str)
        and isinstance(entry.get("mtime", 0.0), (int, float))
    )


# ── RAGService ───────────────────────────────────────────────────────────────


ProgressCallback = Callable[[int, int, str], None]


class RAGService:
    """Orchestrates indexing and semantic search over a local codebase.

    All external dependencies are injected — making the class testable and
    backend-agnostic.

    Args:
        embedder: The model that computes the vectors.
        store: Keeps and compares them.
        protect: Called with the files whose content or name is about to be used. It
            raises an error if their privacy rules forbid that.
        is_sent: Tells whether what a search finds goes to another machine. Then only
            what the files still say counts: the rules around a file are for its content
            as it is now, and those of another branch are not known.

    Attributes:
        outdated: The files of which something was left out for that reason.
    """

    def __init__(
        self,
        embedder: IEmbeddingModel,
        store: IIndexStore,
        protect: Callable[[Iterable[Path]], None] = lambda files: None,
        is_sent: Callable[[], bool] = lambda: False,
    ):
        self._embedder = embedder
        self._store = store
        self._protect = protect
        self._is_sent = is_sent
        self._loaded: dict[Path, tuple[Any, list[dict]]] = {}
        self.outdated: set[str] = set()

    # -- Queries -----------------------------------------------------------

    def find_index(self, target_dir: str = ".") -> StoredIndex | None:
        """Return the index of the current embedding model, or None if there is no index.

        It may be one that does not say which model built it. This is only checked when
        it is used.

        Raises:
            IndexMismatchError: If there are indexes, but none for this model and backend.
        """
        stored = list_indexes(Path(target_dir).resolve())
        info = self._embedder.info
        mine = [i for i in stored if i.may_be_for(info.provider_name, info.model)]
        for index in mine:
            if index.backend == self._store.name:
                return index
        if not stored:
            return None
        if mine:
            message = (
                f"The index for {self._label} was made with another index_backend."
            )
            raise self._mismatch(message, target_dir)
        others = " and ".join(index.label for index in stored)
        message = f"There is no index for {self._label}, only for {others}."
        raise self._mismatch(message, target_dir)

    def indexed_files(self, target_dir: str = ".") -> list[str]:
        """Return the files that are in the index, in alphabetical order."""
        root = Path(target_dir).resolve()
        _, metadata = self._open(target_dir)
        files = {entry["file"] for entry in metadata}
        if self._is_sent():
            gone = {file for file in files if not (root / file).exists()}
            self.outdated |= gone
            files -= gone
        self._protect({root / file for file in files})
        return sorted(files)

    def _protect_entries(self, root: Path, entries: Iterable[dict]) -> None:
        self._protect({root / entry["file"] for entry in entries})

    @staticmethod
    def _is_current(root: Path, entry: dict) -> bool:
        """Tell whether a file still contains the chunk that was made from it."""
        try:
            return entry["text"] in (root / entry["file"]).read_text(errors="replace")
        except OSError:
            return False

    @property
    def _label(self) -> str:
        return f"{self._embedder.info.provider_name}/{self._embedder.info.model}"

    def _mismatch(self, message: str, target_dir: str) -> IndexMismatchError:
        return IndexMismatchError(
            message,
            hint=f"Run `{index_command(target_dir)}` with the same model options. The "
            "other indexes stay.",
        )

    def _open(self, target_dir: str) -> tuple[Any, list[dict]]:
        """Load the vectors and the metadata of the index that searches use."""
        root = Path(target_dir).resolve()
        if root not in self._loaded:
            index = self.find_index(target_dir)
            if index is None:
                raise FileNotFoundError(
                    f"No vector index found. Run `{index_command(target_dir)}` first to "
                    "build one."
                )
            loaded = self._load(index, target_dir)
            if index.manifest is None and not self._built(root, *loaded):
                message = f"{self._label} did not build this index."
                raise self._mismatch(message, target_dir)
            self._loaded[root] = loaded
        return self._loaded[root]

    def _load(self, index: StoredIndex, target_dir: str) -> tuple[Any, list[dict]]:
        """Read an index.

        Raises:
            DevtoolError: If it is not complete, or makes no sense.
        """
        cause: Exception | None = None
        try:
            vectors, metadata = self._store.load(str(index.folder))
            size = self._store.count(vectors)
            if 0 < size == len(metadata) and all(map(_is_chunk, metadata)):
                return vectors, metadata
        except (LookupError, OSError, RuntimeError, TypeError, ValueError) as error:
            cause = error
        raise DevtoolError(
            f"The index for {self._label} is damaged, or cannot be read.",
            hint=f"Run `{index_command(target_dir)}` with the same model options to "
            "build it again.",
        ) from cause

    def _built(self, root: Path, vectors: Any, metadata: list[dict]) -> bool:
        """Find out whether the current model built an index that does not say so.

        Only the same model gives the same vector for the same text. An update adds its
        chunks at the end, so the last one tells whether another model did that.
        """
        ends = sorted({0, len(metadata) - 1})
        if self._embedder.info.locality != "local" and not all(
            self._is_current(root, metadata[number]) for number in ends
        ):
            return False
        self._protect_entries(root, [metadata[number] for number in ends])
        for number, before in zip(ends, self._store.reconstruct(vectors, ends)):
            again = self._embedder.embed(metadata[number]["text"])
            if len(before) != len(again):
                return False
            lengths = math.hypot(*before) * math.hypot(*again)
            if math.sumprod(before, again) <= 0.99 * lengths:
                return False
        return True

    def _check_dimension(
        self, vector: list[float], index: Any, target_dir: str
    ) -> None:
        """Refuse to compare vectors of different sizes: the model has changed."""
        size = len(self._store.reconstruct(index, [0])[0])
        if len(vector) != size:
            message = (
                f"{self._label} gives vectors of {len(vector)} numbers now, but those of "
                f"its index have {size}."
            )
            raise self._mismatch(message, target_dir)

    @staticmethod
    def format_rag_context(results: list[dict[str, str]]) -> str:
        """Format search results for display in prompts.

        New format (RFC 016): includes similarity score and line numbers.

        Args:
            results: List of result dicts with 'file', 'text', 'score', and line metadata.

        Returns:
            Formatted context string.
        """
        if not results:
            return ""
        parts: list[str] = []
        for i, r in enumerate(results, 1):
            file_path = r.get("file", "unknown")
            similarity = r.get("score", "0.0000")
            line_start = r.get("line_start", "?")
            line_end = r.get("line_end", "?")
            text = r.get("text", "")

            header = f"[File: {file_path} | Similarity: {similarity} | Lines: {line_start}-{line_end}]"
            parts.append(f"{header}\n{text}")

        return "\n\n".join(parts)

    # -- Full build --------------------------------------------------------

    def build_index(
        self,
        target_dir: str,
        *,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> int:
        root = Path(target_dir).resolve()
        source_files = _collect_source_files(root)
        self._protect(source_files)

        all_chunks: list[str] = []
        metadata: list[dict] = []

        for filepath in source_files:
            try:
                content = filepath.read_text(errors="replace")
            except Exception:
                continue
            relative = str(filepath.relative_to(root))
            file_mtime = filepath.stat().st_mtime
            ast_chunks = chunk_file(filepath, content)
            for idx, chunk_dict in enumerate(ast_chunks):
                all_chunks.append(chunk_dict["text"])
                metadata.append(
                    {
                        "file": relative,
                        "chunk_index": idx,
                        "mtime": file_mtime,
                        **chunk_dict,
                    }
                )

        if not all_chunks:
            return 0
        check_writable(root)

        total = len(all_chunks)
        embeddings: list[list[float]] = []
        for i, chunk in enumerate(all_chunks):
            vec = self._embedder.embed(chunk)
            embeddings.append(vec)
            if progress_callback is not None:
                progress_callback(i + 1, total, metadata[i]["file"])

        self._save(root, embeddings, metadata)
        return total

    def _save(
        self, root: Path, vectors: list[list[float]], metadata: list[dict]
    ) -> None:
        """Store the index of the current model, in place of its previous one."""
        info = self._embedder.info
        manifest = Manifest(
            provider=info.provider_name,
            provider_type=info.provider_type,
            model=info.model,
            dimension=len(vectors[0]),
            backend=self._store.name,
            metric=self._store.metric,
            chunker=CHUNKER_VERSION,
            chunks=len(vectors),
        )
        save_index(
            root, manifest, lambda path: self._store.save(vectors, metadata, path)
        )
        self._loaded.pop(root, None)
        for index in list_indexes(root):
            if index.manifest is None and index.backend == self._store.name:
                self._remove_if_mine(root, index)

    def _remove_if_mine(self, root: Path, old: StoredIndex) -> None:
        """Delete an index that does not say so, if it is of this model: it has a new one.

        When this cannot be found out, it stays.
        """
        try:
            is_mine = self._built(root, *self._load(old, "."))
        except DevtoolError:  # it is damaged, or the model does not accept its text
            return
        if is_mine:
            remove_index(old)

    # -- Incremental update ------------------------------------------------

    def update_index(
        self,
        target_dir: str,
        *,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> tuple[int, int, int]:
        root = Path(target_dir).resolve()
        old_index, old_metadata = self._open(target_dir)

        # Build file -> latest mtime map
        old_mtimes: dict[str, float] = {}
        for entry in old_metadata:
            mtime = entry.get("mtime", 0.0)
            old_mtimes[entry["file"]] = max(old_mtimes.get(entry["file"], 0.0), mtime)

        source_files = _collect_source_files(root)
        current_files: dict[str, Path] = {
            str(fp.relative_to(root)): fp for fp in source_files
        }

        deleted_files: set[str] = set(old_mtimes.keys()) - set(current_files.keys())
        new_or_changed: list[str] = []
        for rel, fp in current_files.items():
            current_mtime = fp.stat().st_mtime
            if current_mtime != old_mtimes.get(rel):  # a file can also become older
                new_or_changed.append(rel)

        unchanged_files: set[str] = (
            set(current_files.keys()) - set(new_or_changed) - deleted_files
        )

        # Keep vectors for unchanged files
        kept_indices: list[int] = []
        kept_metadata: list[dict] = []
        for i, entry in enumerate(old_metadata):
            if entry["file"] in unchanged_files:
                kept_indices.append(i)
                kept_metadata.append(entry)

        # Chunk + embed new/changed files
        self._protect([current_files[rel] for rel in new_or_changed])
        check_writable(root)
        new_chunks: list[str] = []
        new_metadata: list[dict] = []
        for rel in new_or_changed:
            fp = current_files[rel]
            try:
                content = fp.read_text(errors="replace")
            except Exception:
                continue
            file_mtime = fp.stat().st_mtime
            ast_chunks = chunk_file(fp, content)
            for idx, chunk_dict in enumerate(ast_chunks):
                new_chunks.append(chunk_dict["text"])
                new_metadata.append(
                    {
                        "file": rel,
                        "chunk_index": idx,
                        "mtime": file_mtime,
                        **chunk_dict,
                    }
                )

        new_embeddings: list[list[float]] = []
        total_new = len(new_chunks)
        for i, chunk in enumerate(new_chunks):
            vec = self._embedder.embed(chunk)
            if i == 0:
                self._check_dimension(vec, old_index, target_dir)
            new_embeddings.append(vec)
            if progress_callback is not None:
                progress_callback(i + 1, total_new, new_metadata[i]["file"])

        kept_vectors = self._store.reconstruct(old_index, kept_indices)
        all_vectors = kept_vectors + new_embeddings
        final_metadata = kept_metadata + new_metadata

        if not all_vectors:  # nothing is left to search
            index = self.find_index(target_dir)
            if index:
                remove_index(index)
            self._loaded.pop(root, None)
            return 0, len(old_metadata), 0

        self._save(root, all_vectors, final_metadata)

        removed_chunks = len(old_metadata) - len(kept_metadata)
        return len(new_chunks), removed_chunks, len(kept_metadata)

    # -- Search ------------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        target_dir: str = ".",
        top_k: int = 5,
        max_distance: float = float("inf"),
    ) -> list[dict[str, str]]:
        """Search for relevant code chunks by semantic similarity (RFC 016).

        If the results go to another machine, chunks that their files do not contain
        anymore are left out. See :attr:`outdated`.

        Args:
            query: Natural language query or code snippet.
            target_dir: Root directory containing the index (default ".").
            top_k: Maximum number of results to return (default 5).
            max_distance: Confidence threshold; exclude chunks with
                distance > max_distance (default inf, no filtering for backward compatibility).

        Returns:
            List of result dicts with 'file', 'text', 'score', and other metadata.
            Empty list if no chunks meet the threshold.
        """
        results: list[dict[str, str]] = [
            {**entry, "score": f"{distance:.4f}"}
            for distance, entry in self._rank(query, target_dir, top_k, max_distance)
        ]
        self._protect_entries(Path(target_dir).resolve(), results)
        return results

    def closest_distance(self, query: str, target_dir: str = ".") -> float | None:
        """Return the distance of the closest chunk, or None if there is none to use."""
        closest = self._rank(query, target_dir, 1)
        return closest[0][0] if closest else None

    def _rank(
        self,
        query: str,
        target_dir: str,
        count: int,
        max_distance: float = math.inf,
    ) -> list[tuple[float, dict]]:
        """Return the closest chunks that may be used, each with its distance."""
        root = Path(target_dir).resolve()
        index, metadata = self._open(target_dir)
        vector = self._embedder.embed(query)
        self._check_dimension(vector, index, target_dir)
        is_sent = self._is_sent()
        # Look at all of them if some may be left out, so that there are still enough.
        looked_at = len(metadata) if is_sent else count
        found: list[tuple[float, dict]] = []
        for distance, number in self._store.search(index, vector, looked_at):
            if len(found) >= count:
                break
            if distance > max_distance:
                continue
            entry = metadata[number]
            if is_sent and not self._is_current(root, entry):
                self.outdated.add(entry["file"])
                continue
            found.append((distance, entry))
        return found

    def search_with_confidence(
        self,
        query: str,
        *,
        target_dir: str = ".",
        top_k: int = 5,
        confidence_threshold: float = 0.5,
    ) -> tuple[list[dict[str, str]], dict]:
        """Search with confidence reporting (RFC 016 Transparency).

        This method is the "transparent" version of search(), returning both results
        and a confidence report showing how many chunks passed the threshold.

        Args:
            query: Natural language query or code snippet.
            target_dir: Root directory containing the index (default ".").
            top_k: Maximum number of candidates to evaluate (default 5).
            confidence_threshold: Minimum similarity score (0.0-1.0). Only chunks
                with (1 - distance) >= threshold are returned. Default 0.5.

        Returns:
            Tuple of:
            - list[dict]: Results meeting the threshold (file, text, score, metadata)
            - dict: Confidence report with keys:
              - 'total_evaluated': number of chunks examined
              - 'passed_threshold': number of chunks that met the threshold
              - 'threshold': the confidence threshold used
              - 'min_score': lowest score in results
              - 'max_score': highest score in results

        Raises:
            FileNotFoundError: If index doesn't exist.
        """
        ranked = self._rank(query, target_dir, top_k)

        # Convert distance to confidence (1 - distance, so 1.0 is perfect, 0.0 is terrible)
        results: list[dict[str, str]] = []
        min_score = float("inf")
        max_score = 0.0

        for dist, chunk in ranked:
            confidence = 1.0 - dist  # Convert distance to similarity
            if confidence >= confidence_threshold:
                entry = dict(chunk)
                entry["score"] = f"{confidence:.4f}"
                entry["distance"] = f"{dist:.4f}"
                results.append(entry)
                min_score = min(min_score, confidence)
                max_score = max(max_score, confidence)

        self._protect_entries(Path(target_dir).resolve(), results)

        # Build confidence report
        confidence_report = {
            "total_evaluated": len(ranked),
            "passed_threshold": len(results),
            "threshold": confidence_threshold,
            "min_score": f"{min_score:.4f}" if min_score != float("inf") else "N/A",
            "max_score": f"{max_score:.4f}" if max_score > 0.0 else "N/A",
        }

        return results, confidence_report
