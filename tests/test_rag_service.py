"""Tests for devtool.services.rag_service — RAGService class."""

import hashlib
import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

from devtool.errors import IndexMismatchError
from devtool.interfaces import IEmbeddingModel, IIndexStore, ModelInfo
from devtool.services import rag_service
from devtool.services.faiss_store import FaissIndexStore
from devtool.services.linear_store import LinearIndexStore
from devtool.services.rag_service import RAGService, _chunk_text
from devtool.utils.index_files import MANIFEST_FILE, VECTORSTORE_DIR, list_indexes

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
        self, model: str = "nomic", size: int = 8, provider: str = "ollama"
    ) -> None:
        kind = "ollama" if provider == "ollama" else "openai_compat"
        self.info = ModelInfo(provider, kind, model, "local", "local")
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
        assert len(_content(store, root)) == 2  # an empty index cannot be stored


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

    def test_another_backend_needs_its_own_index(self, root):
        RAGService(Embedder(), FaissIndexStore()).build_index(str(root))
        svc = RAGService(Embedder(), LinearIndexStore())
        with pytest.raises(IndexMismatchError, match="another index_backend"):
            svc.search("query", target_dir=str(root))
        svc.build_index(str(root))
        assert len(svc.search("query", target_dir=str(root))) == 2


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

    def test_a_damaged_one_does_not_prevent_a_new_one(self, store, root):
        old = _make_old(store, root, Embedder())
        for path in old.iterdir():
            path.write_text("[]")
        svc = RAGService(Embedder(), store)
        assert svc.build_index(str(root)) == 2
        assert len(svc.search("query", target_dir=str(root))) == 2


# ── Files ────────────────────────────────────────────────────────────────────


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
