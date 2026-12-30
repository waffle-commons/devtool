"""Tests for devtool.services.rag_service — RAGService class."""

import errno
import hashlib
import json
import os
import subprocess
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from devtool.errors import (
    ContextLengthExceededError,
    DevtoolError,
    IndexMismatchError,
)
from devtool.interfaces import IEmbeddingModel, IIndexStore, Locality, ModelInfo
from devtool.services import rag_service
from devtool.services.faiss_store import FaissIndexStore
from devtool.services.linear_store import LinearIndexStore
from devtool.services.rag_service import RAGService, _chunk_text
from devtool.utils import index_files
from devtool.utils.index_files import (
    MANIFEST_FILE,
    VECTORSTORE_DIR,
    Manifest,
    list_indexes,
    save_index,
)

# Mark entire module as slow tests
pytestmark = pytest.mark.slow

# ── _chunk_text ──────────────────────────────────────────────────────────────


class TestChunkText:
    def test_small_text_returns_single_chunk(self):
        chunks = _chunk_text("hello", chunk_size=100, overlap=20)
        assert chunks == ["hello"]

    def test_exact_boundary(self):
        text = "a" * 100
        chunks = _chunk_text(text, chunk_size=100, overlap=20)
        # Overlap causes a second pass starting at position 80 (100-20)
        assert len(chunks) == 2
        assert chunks[0] == text
        assert chunks[1] == "a" * 20

    def test_overlap_produces_correct_chunks(self):
        text = "0123456789"  # 10 chars
        chunks = _chunk_text(text, chunk_size=6, overlap=2)
        # chunk 0: [0:6] = "012345", next start = 6-2=4
        # chunk 1: [4:10] = "456789", next start = 10-2=8
        # chunk 2: [8:14] = "89"
        assert chunks[0] == "012345"
        assert chunks[1] == "456789"
        assert chunks[2] == "89"

    def test_empty_text(self):
        chunks = _chunk_text("", chunk_size=100, overlap=20)
        assert chunks == []


# ── RAGService.format_rag_context ────────────────────────────────────────────


class TestFormatRagContext:
    def test_empty_results(self):
        assert RAGService.format_rag_context([]) == ""

    def test_single_result_rfc016_format(self):
        """Test: format includes file, similarity score, and line numbers (RFC 016)."""
        results = [
            {
                "file": "foo.py",
                "text": "def foo(): pass",
                "score": "0.7521",
                "line_start": 10,
                "line_end": 15,
            }
        ]
        output = RAGService.format_rag_context(results)
        assert "File: foo.py" in output
        assert "Similarity: 0.7521" in output
        assert "Lines: 10-15" in output
        assert "def foo(): pass" in output

    def test_multiple_results_rfc016_format(self):
        """Test: multiple results show each with metadata (RFC 016)."""
        results = [
            {
                "file": "a.py",
                "text": "class A: pass",
                "score": "0.8500",
                "line_start": 1,
                "line_end": 5,
            },
            {
                "file": "b.py",
                "text": "class B: pass",
                "score": "0.6200",
                "line_start": 20,
                "line_end": 25,
            },
        ]
        output = RAGService.format_rag_context(results)
        assert "File: a.py" in output
        assert "Similarity: 0.8500" in output
        assert "Lines: 1-5" in output
        assert "File: b.py" in output
        assert "Similarity: 0.6200" in output
        assert "Lines: 20-25" in output


# ── Models, stores and a project ─────────────────────────────────────────────


class Embedder(IEmbeddingModel):
    """Gives every text its own vector, which is another one for each model."""

    def __init__(
        self,
        model: str = "nomic",
        size: int = 8,
        provider: str = "ollama",
        locality: Locality = "local",
    ) -> None:
        kind = "ollama" if provider == "ollama" else "openai_compat"
        self.info = ModelInfo(provider, kind, model, locality, "local")
        self.size = size
        self.texts: list[str] = []

    def embed(self, text: str) -> list[float]:
        self.texts.append(text)
        seed = f"{self.info.model.lower().removesuffix(':latest')}|{text}"
        digest = hashlib.sha256(seed.encode()).digest()
        return [byte - 127.5 for byte in digest[: self.size]]


@pytest.fixture(params=[FaissIndexStore, LinearIndexStore], ids=["faiss", "linear"])
def store(request) -> IIndexStore:
    return request.param()


ASK_GIT = rag_service._is_ignored_by_git


@pytest.fixture(autouse=True)
def _nothing_is_ignored(monkeypatch) -> None:
    """Asking git about every file takes longer than all the rest."""
    monkeypatch.setattr(rag_service, "_is_ignored_by_git", lambda path, root: False)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A project with two files, of one chunk each."""
    _write(tmp_path / "a.py", "def a(): return 1")
    _write(tmp_path / "b.py", "def b(): return 2")
    return tmp_path


def _write(path: Path, content: str, mtime: float = 1000.0) -> None:
    path.write_text(content)
    os.utime(path, (mtime, mtime))


def _content(
    store: IIndexStore, root: Path, number: int = 0
) -> list[tuple[str, list[float]]]:
    """Return the files and the vectors of an index, the latest one by default."""
    index, metadata = store.load(str(list_indexes(root)[number].folder))
    vectors = store.reconstruct(index, list(range(len(metadata))))
    return [(entry["file"], vector) for entry, vector in zip(metadata, vectors)]


def _make_old(store: IIndexStore, root: Path, embedder: Embedder) -> Path:
    """Build an index like an older devtool, which had one per project, unlabelled."""
    RAGService(embedder, store).build_index(str(root))
    [index] = list_indexes(root)
    for path in index.folder.iterdir():
        if path.name != MANIFEST_FILE:
            path.rename(root / VECTORSTORE_DIR / path.name)
    (index.folder / MANIFEST_FILE).unlink()
    index.folder.rmdir()
    embedder.texts.clear()
    return root / VECTORSTORE_DIR


# ── Building and searching ───────────────────────────────────────────────────


def test_build_then_search(store, root):
    svc = RAGService(Embedder(), store)
    assert svc.find_index(str(root)) is None
    assert svc.build_index(str(root)) == 2
    best, _ = svc.search("def b(): return 2", target_dir=str(root))
    assert (best["file"], best["text"]) == ("b.py", "def b(): return 2")
    assert float(best["score"]) == pytest.approx(0, abs=1e-4)
    assert svc.indexed_files(str(root)) == ["a.py", "b.py"]


def test_a_chunk_knows_where_it_is_from(store, root):
    svc = RAGService(Embedder(), store)
    svc.build_index(str(root))
    [found] = svc.search("def a(): return 1", target_dir=str(root), top_k=1)
    assert found["symbol_name"] == "a"
    assert {"symbol_type", "parent_class", "chunk_index", "mtime"} <= set(found)


def test_an_index_does_not_contain_itself(store, root):
    svc = RAGService(Embedder(), store)
    assert svc.build_index(str(root)) == svc.build_index(str(root)) == 2
    assert len(list_indexes(root)) == 1


def test_what_git_ignores_is_left_out(root, monkeypatch):
    monkeypatch.setattr(rag_service, "_is_ignored_by_git", ASK_GIT)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root / ".gitignore").write_text("b.py\n")
    svc = RAGService(Embedder(), LinearIndexStore())
    assert svc.build_index(str(root)) == 1
    assert svc.indexed_files(str(root)) == ["a.py"]


def test_a_folder_without_source_files(store, tmp_path):
    svc = RAGService(Embedder(), store)
    assert svc.build_index(str(tmp_path)) == 0
    assert svc.find_index(str(tmp_path)) is None


def test_no_index_yet(store, root):
    svc = RAGService(Embedder(), store)
    with pytest.raises(FileNotFoundError, match="No vector index found"):
        svc.search("query", target_dir=str(root))
    with pytest.raises(FileNotFoundError, match="No vector index found"):
        svc.update_index(str(root))


def test_progress_is_reported(store, root):
    calls: list[tuple[int, int, str]] = []
    svc = RAGService(Embedder(), store)
    svc.build_index(str(root), progress_callback=lambda *call: calls.append(call))
    assert calls == [(1, 2, "a.py"), (2, 2, "b.py")]


# ── What goes to another machine ─────────────────────────────────────────────


@pytest.fixture
def sent(store, root) -> RAGService:
    """The index of a project, for a model on another machine."""
    svc = RAGService(Embedder(), store, is_sent=lambda: True)
    svc.build_index(str(root))
    return svc


def _files(svc: RAGService, root: Path, **options: Any) -> list[str]:
    found = svc.search("def a(): return 1", target_dir=str(root), **options)
    return [chunk["file"] for chunk in found]


def test_only_what_the_files_still_say_is_sent(sent, root):
    """The rules around a file are for what it says now, and not for what it said."""
    assert _files(sent, root) == ["a.py", "b.py"]
    _write(root / "a.py", "# new\n\ndef a(): return 1\n", mtime=2000)
    assert _files(sent, root) == ["a.py", "b.py"]  # it still says that
    assert _files(sent, root, top_k=1) == ["a.py"]
    assert sent.outdated == set()

    _write(root / "a.py", "def a(): return 3", mtime=1000)
    assert _files(sent, root) == ["b.py"]
    assert sent.outdated == {"a.py"}
    assert _files(sent, root, top_k=1) == ["b.py"]  # there are as many as before
    (root / "a.py").unlink()
    assert _files(sent, root) == ["b.py"]
    (root / "b.py").unlink()
    assert _files(sent, root) == []
    assert sent.outdated == {"a.py", "b.py"}


def test_nothing_changes_for_a_model_on_this_machine(store, root):
    svc = RAGService(Embedder(), store)
    svc.build_index(str(root))
    (root / "a.py").unlink()
    assert _files(svc, root) == ["a.py", "b.py"]
    assert svc.indexed_files(str(root)) == ["a.py", "b.py"]
    assert svc.outdated == set()


def test_what_is_too_far_away_is_not_reported(sent, root):
    (root / "b.py").unlink()
    assert _files(sent, root, max_distance=1e-4) == ["a.py"]
    assert sent.outdated == set()


def test_the_names_of_files_that_are_gone_are_not_sent(sent, root):
    (root / "a.py").unlink()
    _write(root / "b.py", "changed = 1")
    assert sent.indexed_files(str(root)) == ["b.py"]
    assert sent.outdated == {"a.py"}


def test_the_closest_distance(sent, root):
    """It is for advice: no rule prevents showing a number."""
    protected = Mock(side_effect=AssertionError("nothing is sent"))
    sent._protect = protected
    folder = str(root)
    assert sent.closest_distance("def a(): return 1", folder) == pytest.approx(
        0, abs=1e-4
    )
    (root / "a.py").unlink()
    assert sent.closest_distance("def a(): return 1", folder) > 0.01
    (root / "b.py").unlink()
    assert sent.closest_distance("def a(): return 1", folder) is None


@pytest.mark.parametrize("locality", ["local", "lan"])
def test_an_old_index_is_not_checked_with_old_text(store, root, locality):
    """Finding out who built it would send that text to the server again."""
    _make_old(store, root, Embedder())
    _write(root / "b.py", "def b(): return 3")
    embedder = Embedder(locality=locality)
    svc = RAGService(embedder, store)
    if locality == "local":
        assert svc.search("query", target_dir=str(root))
        return
    with pytest.raises(IndexMismatchError, match="did not build this index"):
        svc.search("query", target_dir=str(root))
    assert embedder.texts == []
    _write(root / "b.py", "def b(): return 2")
    assert svc.search("query", target_dir=str(root))


# ── Updating ─────────────────────────────────────────────────────────────────


class TestUpdate:
    def test_only_what_changed_is_embedded(self, store, root):
        embedder = Embedder()
        svc = RAGService(embedder, store)
        _write(root / "c.py", "def c(): return 3")
        svc.build_index(str(root))
        before = dict(_content(store, root))
        embedder.texts.clear()

        _write(root / "b.py", "def b(): return 22", mtime=2000)
        (root / "c.py").unlink()
        _write(root / "d.py", "def d(): return 4")
        calls: list[tuple[int, int, str]] = []
        counts = svc.update_index(
            str(root), progress_callback=lambda *call: calls.append(call)
        )

        assert counts == (2, 2, 1)
        assert embedder.texts == ["def b(): return 22", "def d(): return 4"]
        assert calls == [(1, 2, "b.py"), (2, 2, "d.py")]
        after = _content(store, root)
        assert [name for name, _ in after] == ["a.py", "b.py", "d.py"]
        assert after[0][1] == before["a.py"]
        assert after[1][1] == Embedder().embed("def b(): return 22")
        assert svc.indexed_files(str(root)) == ["a.py", "b.py", "d.py"]

    def test_nothing_changed(self, store, root):
        embedder = Embedder()
        svc = RAGService(embedder, store)
        svc.build_index(str(root))
        before = _content(store, root)
        embedder.texts.clear()
        assert svc.update_index(str(root)) == (0, 0, 2)
        assert embedder.texts == []
        assert _content(store, root) == before

    def test_every_file_is_gone(self, store, root):
        svc = RAGService(Embedder(), store)
        svc.build_index(str(root))
        (root / "a.py").unlink()
        (root / "b.py").unlink()
        assert svc.update_index(str(root)) == (0, 2, 0)
        assert list_indexes(root) == []  # what is gone must not be found any more
        assert svc.find_index(str(root)) is None
        with pytest.raises(FileNotFoundError):
            svc.search("query", target_dir=str(root))

    def test_a_file_can_become_older(self, store, root):
        """As when a backup, or an older file with the same name, takes its place."""
        svc = RAGService(Embedder(), store)
        svc.build_index(str(root))
        _write(root / "b.py", "def b(): return 0", mtime=500)
        assert svc.update_index(str(root)) == (1, 1, 1)
        [found] = svc.search("def b(): return 0", target_dir=str(root), top_k=1)
        assert found["text"] == "def b(): return 0"


# ── Several models ───────────────────────────────────────────────────────────


class TestSeveralModels:
    def test_every_model_has_its_index(self, store, root):
        RAGService(Embedder("nomic"), store).build_index(str(root))
        RAGService(Embedder("bge"), store).build_index(str(root))
        assert [i.label for i in list_indexes(root)] == unordered(
            "ollama/nomic:latest", "ollama/bge:latest"
        )
        nomic = Embedder("nomic")
        [found] = RAGService(nomic, store).search(
            "def a(): return 1", target_dir=str(root), top_k=1
        )
        assert found["file"] == "a.py"
        assert len(nomic.texts) == 1  # going back costs nothing

    @pytest.mark.parametrize("call", ["search", "update_index", "find_index"])
    def test_an_index_of_another_model_is_never_used(self, store, root, call):
        RAGService(Embedder("nomic"), store).build_index(str(root))
        svc = RAGService(Embedder("bge"), store)
        arguments = ("query",) if call == "search" else ()
        with pytest.raises(IndexMismatchError) as caught:
            getattr(svc, call)(*arguments, target_dir=str(root))
        message = "There is no index for ollama/bge, only for ollama/nomic:latest."
        assert caught.value.message == message
        assert "devtool index" in caught.value.hint

    def test_all_the_other_models_are_named(self, store, root):
        for name in ("nomic", "bge"):
            RAGService(Embedder(name), store).build_index(str(root))
        with pytest.raises(IndexMismatchError) as caught:
            RAGService(Embedder("mxbai"), store).find_index(str(root))
        for label in ("ollama/nomic:latest", "ollama/bge:latest"):
            assert label in caught.value.message

    @pytest.mark.parametrize("name", ["nomic", "nomic:latest", "Nomic"])
    def test_names_that_are_the_same_for_ollama(self, store, root, name):
        RAGService(Embedder("nomic"), store).build_index(str(root))
        svc = RAGService(Embedder(name), store)
        assert svc.find_index(str(root))
        svc.build_index(str(root))
        assert len(list_indexes(root)) == 1

    @pytest.mark.parametrize(
        "other",
        [
            Embedder("nomic", provider="tei"),
            Embedder("nomic:v2"),
        ],
    )
    def test_names_that_are_not_the_same(self, store, root, other):
        RAGService(Embedder("nomic"), store).build_index(str(root))
        with pytest.raises(IndexMismatchError):
            RAGService(other, store).find_index(str(root))
        RAGService(other, store).build_index(str(root))
        assert len(list_indexes(root)) == 2

    def test_a_model_that_changed(self, store, root):
        """The name is the same, but its vectors have another size since an update."""
        RAGService(Embedder(size=8), store).build_index(str(root))
        _write(root / "a.py", "def a(): return 11", mtime=2000)
        _write(root / "b.py", "def b(): return 22", mtime=2000)
        embedder = Embedder(size=16)
        svc = RAGService(embedder, store)
        with pytest.raises(IndexMismatchError, match="16 numbers now.*have 8"):
            svc.search("query", target_dir=str(root))
        embedder.texts.clear()
        with pytest.raises(IndexMismatchError):
            svc.update_index(str(root))
        assert len(embedder.texts) == 1  # it gives up at once
        svc.build_index(str(root))
        assert len(svc.search("query", target_dir=str(root))) == 2
        assert len(list_indexes(root)) == 1

    def test_every_backend_has_its_index(self, root):
        RAGService(Embedder(), FaissIndexStore()).build_index(str(root))
        svc = RAGService(Embedder(), LinearIndexStore())
        with pytest.raises(IndexMismatchError, match="another index_backend") as caught:
            svc.search("query", target_dir=str(root))
        assert "The other indexes stay" in caught.value.hint
        svc.build_index(str(root))
        for store in (FaissIndexStore(), LinearIndexStore()):
            embedder = Embedder()
            svc = RAGService(embedder, store)
            assert len(svc.search("query", target_dir=str(root))) == 2
            assert embedder.texts == ["query"]  # going back costs nothing
        assert {i.backend for i in list_indexes(root)} == {"faiss", "linear"}

    @pytest.mark.parametrize(
        ("one", "other"),
        [
            ("team/embed", "team-embed"),
            ("BGE-M3", "bge-m3"),  # the same folder on the disk of a Mac
            ("a" * 105 + "-Q4", "a" * 105 + "-Q8"),
            ("模型" * 80, "模型" * 81),
        ],
    )
    def test_names_that_look_the_same(self, store, root, one, other):
        for model in (one, other):
            RAGService(Embedder(model, provider="tei"), store).build_index(str(root))
        for model in (one, other):
            index = RAGService(Embedder(model, provider="tei"), store).find_index(
                str(root)
            )
            assert index and index.label == f"tei/{model}"
            assert len(index.folder.name.encode()) < 200  # the limit is 255
        folders = {index.folder.name.lower() for index in list_indexes(root)}
        assert len(folders) == 2


def unordered(*items: str) -> object:
    """Equal to a list with these items in any order: two builds may share a second."""

    class _Unordered:
        def __eq__(self, other: object) -> bool:
            return isinstance(other, list) and sorted(other) == sorted(items)

    return _Unordered()


# ── An index of an older devtool ─────────────────────────────────────────────


class TestOldIndex:
    def test_the_same_model_can_use_it(self, store, root):
        embedder = Embedder()
        old = _make_old(store, root, embedder)
        before = {path: path.read_bytes() for path in old.iterdir()}
        svc = RAGService(embedder, store)
        for _ in range(3):
            [found] = svc.search("def b(): return 2", target_dir=str(root), top_k=1)
            assert found["file"] == "b.py"
        assert embedder.texts.count("def a(): return 1") == 1  # one check is enough
        assert {path: path.read_bytes() for path in old.iterdir()} == before

    def test_an_update_labels_it(self, store, root):
        embedder = Embedder()
        old = _make_old(store, root, embedder)
        _write(root / "b.py", "def b(): return 22", mtime=2000)
        assert RAGService(embedder, store).update_index(str(root)) == (1, 1, 1)
        [index] = list_indexes(root)
        assert index.label == "ollama/nomic:latest"
        assert [path.name for path in old.iterdir()] == [index.folder.name]

    @pytest.mark.parametrize("other", [Embedder("bge"), Embedder("bge", size=16)])
    def test_another_model_cannot_use_it(self, store, root, other):
        embedder = Embedder()
        _make_old(store, root, embedder)
        svc = RAGService(other, store)
        for call in (
            lambda: svc.search("query", target_dir=str(root)),
            lambda: svc.update_index(str(root)),
        ):
            with pytest.raises(IndexMismatchError, match="did not build this index"):
                call()
        svc.build_index(str(root))
        assert [i.label for i in list_indexes(root)] == [
            "ollama/bge:latest",
            "an unknown model",
        ]
        assert RAGService(embedder, store).search("query", target_dir=str(root))

    def test_a_new_index_of_the_same_model_replaces_it(self, store, root):
        embedder = Embedder()
        old = _make_old(store, root, embedder)
        RAGService(embedder, store).build_index(str(root))
        [index] = list_indexes(root)
        assert index.manifest
        assert [path.name for path in old.iterdir()] == [index.folder.name]

    def test_a_model_that_refuses_its_text(self, store, root):
        """Finding out whose index it is comes last: it must not lose the new one."""

        class _Strict(Embedder):
            def embed(self, text: str) -> list[float]:
                if text == "def a(): return 1":
                    raise ContextLengthExceededError("This text is too long.")
                return super().embed(text)

        old = _make_old(store, root, Embedder())
        before = {path: path.read_bytes() for path in old.iterdir()}
        (root / "a.py").unlink()
        svc = RAGService(_Strict("tiny"), store)
        assert svc.build_index(str(root)) == 1
        assert len(svc.search("query", target_dir=str(root))) == 1
        assert {p: p.read_bytes() for p in old.iterdir() if p.is_file()} == before

    def test_an_update_by_another_model(self, store, root):
        """An older devtool did not notice, and mixed the vectors of two models."""
        texts = ["def a(): return 1", "def b(): return 2"]
        vectors = [Embedder("nomic").embed(texts[0]), Embedder("bge").embed(texts[1])]
        metadata = [{"file": f, "text": t} for f, t in zip(("a.py", "b.py"), texts)]
        store.save(vectors, metadata, str(root / VECTORSTORE_DIR))
        for model in ("nomic", "bge"):
            with pytest.raises(IndexMismatchError, match="did not build this index"):
                RAGService(Embedder(model), store).search("q", target_dir=str(root))

    def test_only_the_same_backend_is_replaced(self, root):
        linear, faiss = LinearIndexStore(), FaissIndexStore()
        old = _make_old(linear, root, Embedder())
        vectors, metadata = linear.load(str(old))
        faiss.save(vectors.tolist(), metadata, str(old))
        assert {i.backend for i in list_indexes(root)} == {"faiss", "linear"}
        RAGService(Embedder(), faiss).build_index(str(root))
        assert [path.name for path in old.iterdir() if path.is_file()] == [
            "vectors.json"
        ]
        assert RAGService(Embedder(), linear).search("q", target_dir=str(root))

    def test_a_damaged_one_does_not_prevent_a_new_one(self, store, root):
        old = _make_old(store, root, Embedder())
        for path in old.iterdir():
            path.write_text("[]")
        svc = RAGService(Embedder(), store)
        assert svc.build_index(str(root)) == 2
        assert len(svc.search("query", target_dir=str(root))) == 2


# ── Damage ───────────────────────────────────────────────────────────────────


def _cut(path: Path) -> None:
    path.write_bytes(path.read_bytes()[:30])


def _change(path: Path, change: Callable[[list[Any]], object]) -> None:
    if path.suffix == ".json":
        entries = json.loads(path.read_text())
        change(entries)
        path.write_text(json.dumps(entries))


def _spoil(entries: list[Any], **changes: object) -> None:
    entries[1].get("metadata", entries[1]).update(changes)


@pytest.mark.parametrize(
    "damage",
    [
        Path.unlink,
        _cut,
        lambda path: path.write_bytes(b""),
        lambda path: path.write_text("5"),
        lambda path: path.write_text("{}"),
        lambda path: _change(path, lambda entries: entries.clear()),
        lambda path: _change(path, lambda entries: entries.insert(0, "x")),
        lambda path: _change(path, lambda entries: _spoil(entries, file=5)),
        lambda path: _change(path, lambda entries: _spoil(entries, text=None)),
        lambda path: _change(path, lambda entries: _spoil(entries, mtime="now")),
    ],
)
def test_a_damaged_index_says_how_to_repair_it(store, root, damage):
    RAGService(Embedder(), store).build_index(str(root))
    [index] = list_indexes(root)
    for path in index.folder.iterdir():
        if path.name != MANIFEST_FILE:
            damage(path)
    svc = RAGService(Embedder(), store)
    for call in (
        lambda: svc.search("query", target_dir=str(root)),
        lambda: svc.update_index(str(root)),
        lambda: svc.indexed_files(str(root)),
    ):
        with pytest.raises(DevtoolError) as caught:
            call()
        message = "The index for ollama/nomic is damaged, or cannot be read."
        assert caught.value.message == message
        assert f"`devtool index {root}`" in caught.value.hint
    assert svc.build_index(str(root)) == 2
    assert len(svc.search("query", target_dir=str(root))) == 2


def test_an_index_that_lacks_a_chunk(root):
    store = FaissIndexStore()
    RAGService(Embedder(), store).build_index(str(root))
    _change(list_indexes(root)[0].folder / "metadata.json", lambda chunks: chunks.pop())
    with pytest.raises(DevtoolError, match="is damaged"):
        RAGService(Embedder(), store).search("query", target_dir=str(root))


# ── Files ────────────────────────────────────────────────────────────────────


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write everywhere")
@pytest.mark.parametrize("folder", [".devtool", VECTORSTORE_DIR])
def test_a_folder_that_cannot_be_written(store, root, folder):
    """This shows before the work starts, and not after hours."""
    embedder = Embedder()
    svc = RAGService(embedder, store)
    if folder == VECTORSTORE_DIR:
        svc.build_index(str(root))
    (root / folder).mkdir(exist_ok=True)
    _write(root / "a.py", "def a(): return 11", mtime=2000)
    embedder.texts.clear()
    runs = [svc.build_index]
    if folder == VECTORSTORE_DIR:
        runs.append(svc.update_index)
    (root / folder).chmod(0o500)
    try:
        for run in runs:
            with pytest.raises(DevtoolError, match="cannot be written: Permission den"):
                run(str(root))
        assert embedder.texts == []
    finally:
        (root / folder).chmod(0o700)


def test_a_disk_that_is_full(store, root, monkeypatch):
    svc = RAGService(Embedder(), store)
    svc.build_index(str(root))
    before = _content(store, root)
    for error, reason in (
        (OSError(errno.ENOSPC, "No space left on device"), "No space left on device"),
        (RuntimeError("write error"), "write error"),  # from FAISS
    ):
        with monkeypatch.context() as patched:
            patched.setattr(store, "save", Mock(side_effect=error))
            with pytest.raises(DevtoolError, match=f"cannot be written: {reason}"):
                svc.build_index(str(root))
        assert _content(store, root) == before


def _write_index(text: str) -> Callable[[str], None]:
    def write(folder: str) -> None:
        Path(folder).mkdir()
        (Path(folder) / "content").write_text(text)

    return write


MANIFEST = Manifest("ollama", "ollama", "nomic", 8, "linear", "cosine", 1, 2)


def test_two_runs_at_the_same_time(tmp_path, monkeypatch):
    """The second one starts and ends while the first one writes."""
    write_first, write_second = _write_index("first"), _write_index("second")
    base = tmp_path / VECTORSTORE_DIR
    base.mkdir(parents=True)

    def write(folder: str) -> None:
        write_first(folder)
        with monkeypatch.context() as patched:
            patched.setattr(os, "getpid", lambda: -1)
            save_index(tmp_path, MANIFEST, write_second)
        [index] = list_indexes(tmp_path)
        assert (index.folder / "content").read_text() == "second"

    save_index(tmp_path, MANIFEST, write)
    [index] = list_indexes(tmp_path)
    assert (index.folder / "content").read_text() == "first"
    assert list(base.iterdir()) == [index.folder]


def test_two_runs_that_end_at_the_same_time(tmp_path, monkeypatch):
    """The other one puts its index in place just after this one has made room."""
    base = tmp_path / VECTORSTORE_DIR
    base.mkdir(parents=True)
    discard, others = index_files._discard, [_write_index("other"), None]

    def _slow_discard(folder: Path) -> None:
        discard(folder)
        other = others.pop(0)
        if other:
            other(str(folder))

    monkeypatch.setattr(index_files, "_discard", _slow_discard)
    save_index(tmp_path, MANIFEST, _write_index("mine"))
    [folder] = base.iterdir()
    assert (folder / "content").read_text() == "mine"


def test_what_a_killed_run_leaves_is_deleted(tmp_path):
    base = tmp_path / VECTORSTORE_DIR
    ages = {"x.1.new": 2, "x.1.old": 2, "x.2.new": 0, "other": 2}
    for name, hours in ages.items():
        (base / name).mkdir(parents=True)
        complete = json.dumps(asdict(MANIFEST))  # but not in its place yet
        _write(base / name / MANIFEST_FILE, "{}" if name == "other" else complete)
        os.utime(base / name, (time.time() - hours * 3600 - 5,) * 2)
    assert list_indexes(tmp_path) == []
    save_index(tmp_path, MANIFEST, _write_index("x"))
    names = {path.name for path in base.iterdir()}
    assert names == {"x.2.new", "other", MANIFEST.folder_name}
    assert len(list_indexes(tmp_path)) == 1


def test_a_link_is_not_followed(store, root, tmp_path_factory):
    """A repository could contain one, to a folder of the user."""
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    svc = RAGService(Embedder(), store)
    svc.build_index(str(root))
    [index] = list_indexes(root)
    index.folder.rename(elsewhere / "index")
    index.folder.symlink_to(elsewhere / "index")
    before = sorted((elsewhere / "index").iterdir())
    assert list_indexes(root) == []
    svc.build_index(str(root))
    assert len(list_indexes(root)) == 1
    assert not index.folder.is_symlink()
    assert sorted((elsewhere / "index").iterdir()) == before
    assert len(list((root / VECTORSTORE_DIR).iterdir())) == 1


def test_an_interruption_loses_nothing(store, root, monkeypatch):
    svc = RAGService(Embedder(), store)
    svc.build_index(str(root))
    before = _content(store, root)
    save = store.save

    def _interrupted(vectors, metadata, path):
        save(vectors, metadata, path)
        raise KeyboardInterrupt

    _write(root / "a.py", "def a(): return 11", mtime=2000)
    with monkeypatch.context() as patched:
        patched.setattr(store, "save", _interrupted)
        for run in (svc.build_index, svc.update_index):
            with pytest.raises(KeyboardInterrupt):
                run(str(root))
            assert _content(store, root) == before
    assert svc.update_index(str(root)) == (1, 1, 1)
    assert len(list((root / VECTORSTORE_DIR).iterdir())) == 1


def test_a_name_never_leads_to_another_folder(store, root):
    odd = Embedder("../..//hf.co/org/My Model:Q4_K_M", provider="..")
    RAGService(odd, store).build_index(str(root))
    [index] = list_indexes(root)
    assert index.folder.parent == root / VECTORSTORE_DIR
    assert RAGService(odd, store).find_index(str(root)) == index


@pytest.mark.parametrize(
    "change",
    [
        lambda text: "{",
        lambda text: "[]",
        lambda text: "{}",
        lambda text: json.dumps({**json.loads(text), "schema": 2}),
        lambda text: json.dumps({**json.loads(text), "updated": "yesterday"}),
        lambda text: json.dumps({**json.loads(text), "updated": 5}),
        lambda text: json.dumps({**json.loads(text), "from_the_future": True}),
        lambda text: json.dumps({**json.loads(text), "model": 5}),
        lambda text: json.dumps({**json.loads(text), "provider": ["ollama"]}),
        lambda text: json.dumps({**json.loads(text), "chunks": "many"}),
        lambda text: json.dumps({**json.loads(text), "dimension": True}),
        lambda text: json.dumps({**json.loads(text), "provider": "a\x1b[2J"}),
        lambda text: json.dumps({**json.loads(text), "model": "a\u202eb"}),
        lambda text: "[" * 100_000,
        lambda text: '{"model": ' + "1" * 5000 + "}",
    ],
)
def test_a_manifest_that_makes_no_sense_is_ignored(root, change):
    svc = RAGService(Embedder(), LinearIndexStore())
    svc.build_index(str(root))
    manifest = list_indexes(root)[0].folder / MANIFEST_FILE
    manifest.write_text(change(manifest.read_text()))
    assert list_indexes(root) == []
    assert svc.build_index(str(root)) == 2
    assert len(list_indexes(root)) == 1


# ── RFC 016: max_distance filtering and confidence thresholds ────────────────


class TestThresholds:
    """The distance of the linear store is 1 - cosine."""

    VECTORS = {
        "query": [1.0, 0.0],
        "x = 1": [1.0, 0.0],  # distance 0
        "x = 2": [1.0, 1.0],  # distance 0.29
        "x = 3": [0.0, 1.0],  # distance 1
    }

    @pytest.fixture
    def svc(self, tmp_path, monkeypatch) -> Iterator[RAGService]:
        embedder = Embedder()
        monkeypatch.setattr(embedder, "embed", self.VECTORS.__getitem__)
        for number in (1, 2, 3):
            _write(tmp_path / f"f{number}.py", f"x = {number}")
        monkeypatch.chdir(tmp_path)
        svc = RAGService(embedder, LinearIndexStore())
        svc.build_index(".")
        return svc

    @pytest.mark.parametrize(
        ("options", "found"),
        [
            ({}, ["f1.py", "f2.py", "f3.py"]),
            ({"top_k": 2}, ["f1.py", "f2.py"]),
            ({"max_distance": 0.5}, ["f1.py", "f2.py"]),
            ({"max_distance": 0.1}, ["f1.py"]),
            ({"max_distance": -1}, []),
        ],
    )
    def test_search(self, svc, options, found):
        assert [r["file"] for r in svc.search("query", **options)] == found

    def test_search_with_confidence_returns_report(self, svc):
        results, report = svc.search_with_confidence("query", confidence_threshold=0.5)
        assert [(r["file"], r["score"]) for r in results] == [
            ("f1.py", "1.0000"),
            ("f2.py", "0.7071"),
        ]
        assert report == {
            "total_evaluated": 3,
            "passed_threshold": 2,
            "threshold": 0.5,
            "min_score": "0.7071",
            "max_score": "1.0000",
        }
