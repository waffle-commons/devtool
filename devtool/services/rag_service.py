"""Local RAG service: index source files and search by semantic similarity.

Depends on IEmbeddingModel and IIndexStore — no direct FAISS or adapter imports.
"""

import math
import subprocess
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence

from ..errors import (
    REQUEST_SPECIFIC_ERRORS,
    DevtoolError,
    IndexMismatchError,
    ProviderResponseError,
    UnreadableFileError,
)
from ..interfaces import IEmbeddingModel, IIndexStore
from ..utils.index_files import (
    Manifest,
    StoredIndex,
    check_writable,
    index_command,
    label_model,
    list_indexes,
    remove_index,
    save_index,
)
from ..utils.path_utils import is_ignored_path, split_strays
from ..utils.text_files import read_source
from .ast_chunker import CHUNKER_VERSION, chunk_file

# ── Constants ────────────────────────────────────────────────────────────────

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# How many texts go into one request. Some servers accept 32 by default (TEI), or limit the
# length of all texts together. With fewer, a slow machine also shows progress more often.
BATCH_SIZE = 16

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


def _to_unit(vector: Sequence[float]) -> list[float]:
    """Give a vector the length 1, so that only its direction counts.

    One without a direction, because it is zero or has a NaN, becomes zero.
    """
    length = math.hypot(*vector)
    if not 0 < length < math.inf:
        return [0.0] * len(vector)
    return [number / length for number in vector]


def _describe(distance: float, entry: dict[str, Any]) -> dict[str, str]:
    """Return a chunk that a search found, with its cosine similarity and its distance."""
    similarity = 1.0 - distance
    return {**entry, "score": f"{similarity:.4f}", "distance": f"{distance:.4f}"}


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
        clean: Takes a file and its chunks, and returns the chunks as the embedding model
            may get them.
        screen: Takes the name of a file, its content and some of its chunks, and returns
            them as another machine may get them. It raises an error if it may not.

    Attributes:
        outdated: The files of which something was left out for that reason.
        skipped: The files of which the new index lacks something, because the model gave
            no usable vector for it.
        shortened: The files that have chunks which are too long for the model. The new
            index only knows how those start.
        strays: The links that lead out of the repository. The new index does not know them.
    """

    def __init__(
        self,
        embedder: IEmbeddingModel,
        store: IIndexStore,
        protect: Callable[[Iterable[Path]], None] = lambda files: None,
        is_sent: Callable[[], bool] = lambda: False,
        clean: Callable[[str, Sequence[str]], list[str]] = lambda whole, parts: [
            *parts
        ],
        screen: Callable[[str, str, Sequence[str]], list[str]] = (
            lambda name, whole, parts: [*parts]
        ),
    ):
        self._embedder = embedder
        self._store = store
        self._protect = protect
        self._is_sent = is_sent
        self._clean = clean
        self._screen = screen
        self._loaded: dict[Path, tuple[Any, list[dict[str, Any]]]] = {}
        self.outdated: set[str] = set()
        self.skipped: set[str] = set()
        self.shortened: set[str] = set()
        self.strays: set[str] = set()

    # -- Queries -----------------------------------------------------------

    def find_index(self, target_dir: str = ".") -> StoredIndex | None:
        """Return the index of the current embedding model, or None if there is no index.

        It may be one that cannot be used. This is only checked when something is searched.

        Raises:
            IndexMismatchError: If there are indexes, but none for this model and backend.
        """
        stored = list_indexes(Path(target_dir).resolve())
        info = self._embedder.info
        mine = [index for index in stored if index.may_be_for(info)]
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

    def _admit(
        self, target_dir: str, results: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        """Return what a search found as it may be used.

        If it goes to another machine, it loses its secrets. A chunk can have a piece of a
        key that does not look like one, so this needs the whole file.
        """
        root = Path(target_dir).resolve()
        self._protect({root / result["file"] for result in results})
        if not self._is_sent():
            return results
        for result in results:
            name, text = result["file"], result["text"]
            whole = self._read_current(root, result) or text
            [result["text"]] = self._screen(name, whole, [text])
        return results

    @staticmethod
    def _read_current(root: Path, entry: dict[str, Any]) -> str | None:
        """Return the content of a file, if it still has the chunk that was made from it."""
        try:
            content = read_source(root / entry["file"])
        except UnreadableFileError:
            return None
        return content if entry["text"] in content else None

    @property
    def _label(self) -> str:
        info = self._embedder.info
        return label_model(info.provider_name, info.model, info.revision)

    def _mismatch(self, message: str, target_dir: str) -> IndexMismatchError:
        return IndexMismatchError(
            message,
            hint=f"Run `{index_command(target_dir)}` with the same model options. The "
            "other indexes stay.",
        )

    def _open(self, target_dir: str) -> tuple[Any, list[dict[str, Any]]]:
        """Load the vectors and the metadata of the index that searches use."""
        root = Path(target_dir).resolve()
        if root not in self._loaded:
            index = self.find_index(target_dir)
            if index is None:
                raise FileNotFoundError(
                    f"No vector index found. Run `{index_command(target_dir)}` first to "
                    "build one."
                )
            self._loaded[root] = self._load(index, target_dir)
        return self._loaded[root]

    def _load(
        self, index: StoredIndex, target_dir: str
    ) -> tuple[Any, list[dict[str, Any]]]:
        """Read an index, if devtool built it for this user.

        Raises:
            IndexMismatchError: If it cannot be used.
            DevtoolError: If it cannot be read.
        """
        hint = (
            f"Run `{index_command(target_dir)}` with the same model options to build it "
            "again."
        )
        problem = index.find_problem()
        if problem:
            message = f"The index for {index.label} cannot be used: {problem}."
            raise IndexMismatchError(message, hint=hint)
        try:
            return self._store.load(str(index.folder))
        except (OSError, RuntimeError, ValueError) as error:
            message = f"The index for {index.label} cannot be read: {error}."
            raise DevtoolError(message, hint=hint) from error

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

    def _find_files(self, root: Path) -> list[Path]:
        """List the files to index."""
        files, strays = split_strays(_collect_source_files(root), root)
        self.strays = {str(link.relative_to(root)) for link in strays}
        return files

    def _read_chunks(
        self, root: Path, files: Iterable[Path]
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Cut files into chunks.

        Returns:
            What the index keeps about each chunk, and its text for the embedding model.
        """
        entries: list[dict[str, Any]] = []
        texts: list[str] = []
        for file in files:
            try:
                content, mtime = read_source(file), file.stat().st_mtime
            except (OSError, UnreadableFileError):
                continue
            chunks = chunk_file(file, content)
            name = str(file.relative_to(root))
            for number, chunk in enumerate(chunks):
                entry = {"file": name, "chunk_index": number, "mtime": mtime, **chunk}
                entries.append(entry)
            texts += self._clean(content, [chunk["text"] for chunk in chunks])
        return entries, texts

    def _embed_all(
        self, chunks: Sequence[dict[str, Any]], texts: Sequence[str]
    ) -> Iterator[list[float]]:
        """Compute the vector of each chunk, with several chunks per request.

        A server can refuse a batch, or take too long for it, although it accepts each of
        its texts. The next batches have half the size then, down to one text.
        """
        self.shortened = set()
        size, done = BATCH_SIZE, 0
        while done < len(texts):
            batch = texts[done : done + size]
            try:
                vectors = self._embed_together(batch, chunks[done]["file"])
            except REQUEST_SPECIFIC_ERRORS:
                if len(batch) == 1:
                    raise
                size = len(batch) // 2
                continue
            yield from map(_to_unit, vectors)
            done += len(batch)

    def _embed_together(self, texts: Sequence[str], first: str) -> list[list[float]]:
        """Compute one vector per text. *first* is the file that the first one is from."""
        if len(texts) > 1:
            return self._embedder.embed_batch(texts)
        vector, is_shortened = self._embedder.embed_start(texts[0])
        if is_shortened:
            self.shortened.add(first)
        return [vector]

    def build_index(
        self,
        target_dir: str,
        *,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> int:
        """Index all source files of a folder, in place of its previous index.

        Args:
            target_dir: The folder.
            progress_callback: Called after each chunk, with its number, the number of all
                chunks, and its file.

        Returns:
            How many chunks the index has.
        """
        root = Path(target_dir).resolve()
        source_files = self._find_files(root)
        self._protect(source_files)
        metadata, texts = self._read_chunks(root, source_files)
        if not metadata:
            return 0
        check_writable(root)

        total = len(metadata)
        embeddings: list[list[float]] = []
        for i, vec in enumerate(self._embed_all(metadata, texts)):
            embeddings.append(vec)
            if progress_callback is not None:
                progress_callback(i + 1, total, metadata[i]["file"])

        return self._save(root, embeddings, metadata)

    def _save(
        self, root: Path, vectors: list[list[float]], metadata: list[dict[str, Any]]
    ) -> int:
        """Store the index of the current model, in place of its previous one.

        A vector without a direction is not similar to anything, so its chunk is left out.

        Returns:
            How many chunks the index has.

        Raises:
            DevtoolError: If it cannot be written, or if no vector is usable.
        """
        info = self._embedder.info
        pairs = list(zip(vectors, metadata))
        self.skipped = {entry["file"] for vector, entry in pairs if not any(vector)}
        pairs = [(vector, entry) for vector, entry in pairs if any(vector)]
        if not pairs:
            raise ProviderResponseError(
                f"{self._label} gives no usable vectors: all of them are zero.",
                provider_name=info.provider_name,
                model=info.model,
                hint="Choose another model for embeddings, with -m embedding=<model>.",
            )
        vectors, metadata = [pair[0] for pair in pairs], [pair[1] for pair in pairs]
        manifest = Manifest(
            provider=info.provider_name,
            provider_type=info.provider_type,
            model=info.model,
            dimension=len(vectors[0]),
            backend=self._store.name,
            metric=self._store.metric,
            chunker=CHUNKER_VERSION,
            chunks=len(vectors),
            revision=info.revision,
            normalized=True,
        )
        save_index(
            root, manifest, lambda path: self._store.save(vectors, metadata, path)
        )
        self._loaded.pop(root, None)
        return len(vectors)

    # -- Incremental update ------------------------------------------------

    def update_index(
        self,
        target_dir: str,
        *,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> tuple[int, int, int]:
        """Index the files that are new or have changed, and forget those that are gone.

        Of an index that an older devtool made, nothing can be kept: all files are new.

        Args:
            target_dir: The folder.
            progress_callback: See :meth:`build_index`.

        Returns:
            How many chunks were added, removed, and kept.
        """
        root = Path(target_dir).resolve()
        index = self.find_index(target_dir)
        old_index: Any = None
        old_metadata: list[dict[str, Any]] = []
        if not index or not index.is_old:
            old_index, old_metadata = self._open(target_dir)

        # Build file -> latest mtime map
        old_mtimes: dict[str, float] = {}
        for entry in old_metadata:
            mtime = entry.get("mtime", 0.0)
            old_mtimes[entry["file"]] = max(old_mtimes.get(entry["file"], 0.0), mtime)

        source_files = self._find_files(root)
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
        kept_metadata: list[dict[str, Any]] = []
        for i, entry in enumerate(old_metadata):
            if entry["file"] in unchanged_files:
                kept_indices.append(i)
                kept_metadata.append(entry)

        # Chunk + embed new/changed files
        changed = [current_files[rel] for rel in new_or_changed]
        self._protect(changed)
        check_writable(root)
        new_metadata, texts = self._read_chunks(root, changed)

        new_embeddings: list[list[float]] = []
        total_new = len(new_metadata)
        for i, vec in enumerate(self._embed_all(new_metadata, texts)):
            if i == 0 and old_metadata:
                self._check_dimension(vec, old_index, target_dir)
            new_embeddings.append(vec)
            if progress_callback is not None:
                progress_callback(i + 1, total_new, new_metadata[i]["file"])

        kept_vectors = self._store.reconstruct(old_index, kept_indices)
        all_vectors = kept_vectors + new_embeddings
        final_metadata = kept_metadata + new_metadata

        if not all_vectors:  # nothing is left to search
            if index:
                remove_index(index)
            self._loaded.pop(root, None)
            return 0, len(old_metadata), 0

        added_chunks = self._save(root, all_vectors, final_metadata) - len(
            kept_metadata
        )
        removed_chunks = len(old_metadata) - len(kept_metadata)
        return added_chunks, removed_chunks, len(kept_metadata)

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
                The distance is 1 - cosine similarity, whatever the model and the backend.

        Returns:
            List of result dicts with 'file', 'text', 'score' (the cosine similarity),
            'distance', and other metadata. Empty list if no chunks meet the threshold.
        """
        found = self._rank(query, target_dir, top_k, max_distance)
        return self._admit(target_dir, [_describe(*result) for result in found])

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
    ) -> list[tuple[float, dict[str, Any]]]:
        """Return the closest chunks that may be used, each with its distance."""
        root = Path(target_dir).resolve()
        index, metadata = self._open(target_dir)
        vector = _to_unit(self._embedder.embed_start(query)[0])
        self._check_dimension(vector, index, target_dir)
        if not any(vector):  # nothing is similar to it
            return []
        is_sent = self._is_sent()
        # Look at all of them if some may be left out, so that there are still enough.
        looked_at = len(metadata) if is_sent else count
        found: list[tuple[float, dict[str, Any]]] = []
        for distance, number in self._store.search(index, vector, looked_at):
            if len(found) >= count:
                break
            if distance > max_distance:
                continue
            entry = metadata[number]
            if is_sent and self._read_current(root, entry) is None:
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
    ) -> tuple[list[dict[str, str]], dict[str, Any]]:
        """Search with confidence reporting (RFC 016 Transparency).

        This method is the "transparent" version of search(), returning both results
        and a confidence report showing how many chunks passed the threshold.

        Args:
            query: Natural language query or code snippet.
            target_dir: Root directory containing the index (default ".").
            top_k: Maximum number of candidates to evaluate (default 5).
            confidence_threshold: Minimum cosine similarity (0.0-1.0) of the chunks that
                are returned. Default 0.5.

        Returns:
            Tuple of:
            - list[dict[str, str]]: Results meeting the threshold (file, text, score, metadata)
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

        results: list[dict[str, str]] = []
        min_score = float("inf")
        max_score = 0.0

        for dist, chunk in ranked:
            confidence = 1.0 - dist  # the cosine similarity
            if confidence >= confidence_threshold:
                results.append(_describe(dist, chunk))
                min_score = min(min_score, confidence)
                max_score = max(max_score, confidence)

        results = self._admit(target_dir, results)

        # Build confidence report
        confidence_report = {
            "total_evaluated": len(ranked),
            "passed_threshold": len(results),
            "threshold": confidence_threshold,
            "min_score": f"{min_score:.4f}" if min_score != float("inf") else "N/A",
            "max_score": f"{max_score:.4f}" if max_score > 0.0 else "N/A",
        }

        return results, confidence_report
