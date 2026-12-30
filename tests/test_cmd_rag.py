"""Tests for devtool.commands.rag — index and ask commands.

This module tests the RAG command suite (index_cmd and ask_cmd) following the
established patterns from test_cmd_commit.py and test_cmd_pre_review.py.

Strategy:
- Mock all external dependencies (git, Ollama, FAISS via container DI)
- Use CliRunner to invoke actual Typer commands (end-to-end UI tests)
- Patch container functions (get_rag_service, get_generation_service)
- Mock the generation service with real stream events
- Use tmp_path fixture for temporary directories

The tests verify:
1. Index building (fresh, update, error cases, progress callbacks)
2. Index searching (with/without index, staleness warnings, top_k parameter)
3. Error handling (FileNotFoundError, ProviderError)
4. End-to-end RAG workflow (search + generation)
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest
from requests import Response
from typer.testing import CliRunner

from devtool.errors import EmptyAnswerError, ProviderUnavailable
from devtool.main import app
from devtool.utils.index_files import (
    MANIFEST_FILE,
    VECTORSTORE_DIR,
    Manifest,
    StoredIndex,
    list_indexes,
    save_index,
)

from .http_fakes import ScriptedAdapter, reply
from .llm_fakes import answer, failing
from .terminal import flat

runner = CliRunner()


def _make_rag_service_mock(
    age_in_hours: float | None = 1,
    build_index_ret: int = 10,
    update_index_ret: tuple[int, int, int] = (2, 1, 7),
    search_ret: list[dict] | None = None,
) -> MagicMock:
    """Create a mock RAGService with configurable returns.

    There is an index, unless its age is None.
    """
    if search_ret is None:
        search_ret = [
            {
                "file": "foo.py",
                "chunk_index": 0,
                "text": "def foo(): return 42",
                "score": "0.1234",
            },
            {
                "file": "bar.py",
                "chunk_index": 1,
                "text": "def bar(): pass",
                "score": "0.2345",
            },
        ]
    mock_svc = MagicMock()
    mock_svc.find_index.return_value = None
    if age_in_hours is not None:
        updated = datetime.now(timezone.utc) - timedelta(hours=age_in_hours)
        mock_svc.find_index.return_value = StoredIndex(Path(), updated, "faiss")
    mock_svc.build_index.return_value = build_index_ret
    mock_svc.update_index.return_value = update_index_ret
    mock_svc.search.return_value = search_ret
    return mock_svc


def _make_gen_service_mock(text: str = "The codebase does X and Y.") -> MagicMock:
    """Create a mock GenerationService."""
    mock_svc = MagicMock()
    mock_svc.rag_ask_stream.return_value = answer(text)
    return mock_svc


class TestIndexCommand:
    """Tests for the `devtool index` command."""

    def test_index_builds_new_index(self, tmp_path, mocker):
        """Test that index_cmd successfully builds a new index."""
        mock_rag = _make_rag_service_mock(age_in_hours=None, build_index_ret=42)

        with patch("devtool.commands.rag.get_rag_service", return_value=mock_rag):
            result = runner.invoke(app, ["index", str(tmp_path)])

        assert result.exit_code == 0
        assert "Index built successfully" in result.output
        assert "42 chunks" in result.output
        mock_rag.build_index.assert_called_once()

    def test_index_update_succeeds(self, tmp_path):
        """Test that --update flag works to incrementally update an index."""
        mock_rag = _make_rag_service_mock(
            update_index_ret=(5, 2, 35),
        )

        with patch("devtool.commands.rag.get_rag_service", return_value=mock_rag):
            result = runner.invoke(app, ["index", str(tmp_path), "--update"])

        assert result.exit_code == 0
        assert "Index updated" in result.output
        assert "+5" in result.output  # added chunks
        assert "-2" in result.output  # removed chunks
        assert "35 unchanged" in result.output
        mock_rag.update_index.assert_called_once()

    def test_index_update_without_existing_index_fails(self, tmp_path):
        """Test that --update fails when no index exists yet."""
        mock_rag = _make_rag_service_mock(age_in_hours=None)

        with patch("devtool.commands.rag.get_rag_service", return_value=mock_rag):
            result = runner.invoke(app, ["index", str(tmp_path), "--update"])

        assert result.exit_code == 1
        assert "No existing index found" in result.output

    def test_index_no_files_found(self, tmp_path):
        """Test that a warning is emitted when no source files match."""
        mock_rag = _make_rag_service_mock(age_in_hours=None, build_index_ret=0)

        with patch("devtool.commands.rag.get_rag_service", return_value=mock_rag):
            result = runner.invoke(app, ["index", str(tmp_path)])

        assert result.exit_code == 0
        assert "No source files found" in result.output

    def test_index_with_target_directory(self, tmp_path):
        """Test that the target argument is respected."""
        mock_rag = _make_rag_service_mock(build_index_ret=15)
        target_dir = str(tmp_path / "subdir")

        with patch("devtool.commands.rag.get_rag_service", return_value=mock_rag):
            result = runner.invoke(app, ["index", target_dir])

        assert result.exit_code == 0
        # Verify build_index was called with the target directory
        call_kwargs = mock_rag.build_index.call_args[1]
        assert "target_dir" in call_kwargs or mock_rag.build_index.call_args[0]

    def test_index_progress_callback_called(self, tmp_path):
        """Test that progress_callback is invoked during indexing."""

        def mock_build_with_progress(target_dir: str, progress_callback=None):
            # Simulate the progress callback being called
            if progress_callback:
                progress_callback(1, 3, "file1.py")
                progress_callback(2, 3, "file2.py")
                progress_callback(3, 3, "file3.py")
            return 9  # 3 chunks per file

        mock_rag = MagicMock()
        mock_rag.find_index.return_value = None
        mock_rag.build_index.side_effect = mock_build_with_progress

        with patch("devtool.commands.rag.get_rag_service", return_value=mock_rag):
            result = runner.invoke(app, ["index", str(tmp_path)])

        assert result.exit_code == 0
        assert mock_rag.build_index.called
        # Verify that build_index was called with progress_callback
        assert "progress_callback" in str(mock_rag.build_index.call_args)

    def test_index_file_not_found_error(self, tmp_path):
        """Test that FileNotFoundError during update is caught gracefully."""
        mock_rag = MagicMock()
        mock_rag.find_index.return_value = StoredIndex(
            Path(), datetime.now(timezone.utc), "faiss"
        )
        mock_rag.update_index.side_effect = FileNotFoundError("Path not found")

        with patch("devtool.commands.rag.get_rag_service", return_value=mock_rag):
            result = runner.invoke(app, ["index", str(tmp_path), "--update"])

        assert result.exit_code == 1
        assert "Path not found" in result.output


class TestAskCommand:
    """Tests for the `devtool ask` command."""

    def test_ask_searches_and_answers(self):
        """Test end-to-end: search + generate answer."""

        mock_rag = _make_rag_service_mock(
            search_ret=[
                {
                    "file": "foo.py",
                    "chunk_index": 0,
                    "text": "def main(): pass",
                    "score": "0.1234",
                }
            ]
        )
        mock_gen = _make_gen_service_mock("The answer is that the code does X.")

        with (
            patch("devtool.commands.rag.get_rag_service", return_value=mock_rag),
            patch("devtool.commands.rag.get_generation_service", return_value=mock_gen),
        ):
            result = runner.invoke(app, ["ask", "What does this code do?"])

        assert result.exit_code == 0
        assert "Searching index" in result.output
        assert "Generating answer" in result.output
        assert "The answer is that the code does X." in result.output
        assert "Done" in result.output
        mock_rag.search.assert_called_once()
        mock_gen.rag_ask_stream.assert_called_once()

    def test_ask_with_no_index_fails(self):
        """Test that ask fails with helpful message when index is missing."""
        mock_rag = _make_rag_service_mock(age_in_hours=None)
        mock_rag.search.side_effect = FileNotFoundError(
            "No vector index found. Run `devtool index` first."
        )

        with patch("devtool.commands.rag.get_rag_service", return_value=mock_rag):
            result = runner.invoke(app, ["ask", "What is the main function?"])

        assert result.exit_code == 1
        assert "No vector index found" in result.output

    @pytest.mark.parametrize(("hours", "warned"), [(48, True), (1, False)])
    def test_ask_warns_if_the_index_is_old(self, hours: int, warned: bool) -> None:
        mock_rag = _make_rag_service_mock(age_in_hours=hours)
        mock_gen = _make_gen_service_mock("The answer is here.")
        with (
            patch("devtool.commands.rag.get_rag_service", return_value=mock_rag),
            patch("devtool.commands.rag.get_generation_service", return_value=mock_gen),
        ):
            result = runner.invoke(app, ["ask", "Question?"])
        assert result.exit_code == 0
        assert ("last updated 48.0 hours ago" in result.output) is warned
        assert ("stale" in result.output) is warned

    def test_ask_respects_top_k_argument(self):
        """Test that --top-k parameter is passed to search."""

        mock_rag = _make_rag_service_mock()
        mock_gen = _make_gen_service_mock("Answer.")

        with (
            patch("devtool.commands.rag.get_rag_service", return_value=mock_rag),
            patch("devtool.commands.rag.get_generation_service", return_value=mock_gen),
        ):
            assert runner.invoke(app, ["ask", "?", "--top-k", "0"]).exit_code == 2
            result = runner.invoke(app, ["ask", "Question?", "--top-k", "10"])

        assert result.exit_code == 0
        # Verify that search was called with top_k=10
        call_kwargs = mock_rag.search.call_args[1]
        assert call_kwargs.get("top_k") == 10

    def test_ask_respects_target_directory(self):
        """Test that --dir parameter is used."""

        mock_rag = _make_rag_service_mock()
        mock_gen = _make_gen_service_mock("Answer.")

        target_dir = "/some/custom/path"

        with (
            patch("devtool.commands.rag.get_rag_service", return_value=mock_rag),
            patch("devtool.commands.rag.get_generation_service", return_value=mock_gen),
        ):
            result = runner.invoke(app, ["ask", "Question?", "--dir", target_dir])

        assert result.exit_code == 0
        # Verify that search was called with correct target_dir
        call_kwargs = mock_rag.search.call_args[1]
        assert call_kwargs.get("target_dir") == target_dir

    def test_ask_no_results_found(self, mocker):
        """Test that ask handles empty search results gracefully."""
        mock_rag = _make_rag_service_mock(search_ret=[])
        mock_rag.closest_distance.return_value = None
        mock_gen = _make_gen_service_mock()

        with (
            patch("devtool.commands.rag.get_rag_service", return_value=mock_rag),
            patch("devtool.commands.rag.get_generation_service", return_value=mock_gen),
        ):
            result = runner.invoke(app, ["ask", "What does this obscure thing do?"])

        assert result.exit_code == 0
        assert "No relevant chunks found" in result.output
        # Generation service should NOT be called
        mock_gen.rag_ask_stream.assert_not_called()

    def test_ask_empty_response_exits_1(self):
        """Test that an empty answer exits with code 1."""
        mock_rag = _make_rag_service_mock()
        mock_gen = _make_gen_service_mock()
        mock_gen.rag_ask_stream.return_value = failing(EmptyAnswerError("No text."))

        with (
            patch("devtool.commands.rag.get_rag_service", return_value=mock_rag),
            patch("devtool.commands.rag.get_generation_service", return_value=mock_gen),
        ):
            result = runner.invoke(app, ["ask", "Question?"])

        assert result.exit_code == 1
        assert "Empty answer" in result.output
        assert "Done." not in result.output

    def test_ask_with_multiple_results(self):
        """Test that ask formats multiple search results correctly."""

        mock_rag = _make_rag_service_mock(
            search_ret=[
                {
                    "file": "foo.py",
                    "chunk_index": 0,
                    "text": "def process(): ...",
                    "score": "0.1234",
                },
                {
                    "file": "bar.py",
                    "chunk_index": 1,
                    "text": "def validate(): ...",
                    "score": "0.2345",
                },
                {
                    "file": "baz.py",
                    "chunk_index": 0,
                    "text": "def transform(): ...",
                    "score": "0.3456",
                },
            ]
        )
        mock_gen = _make_gen_service_mock("The answer uses functions from both files.")

        with (
            patch("devtool.commands.rag.get_rag_service", return_value=mock_rag),
            patch("devtool.commands.rag.get_generation_service", return_value=mock_gen),
        ):
            result = runner.invoke(app, ["ask", "How does the pipeline work?"])

        assert result.exit_code == 0
        # Verify rag_ask_stream was called and received context with all chunks
        call_kwargs = mock_gen.rag_ask_stream.call_args[1]
        context = call_kwargs.get("context_block", "")
        assert "Chunk 1" in context or "foo.py" in context
        assert "Chunk 2" in context or "bar.py" in context
        assert "Chunk 3" in context or "baz.py" in context


class TestAskCommandErrorHandling:
    """Tests for error handling in ask_cmd."""

    def test_ask_embedding_error_handling(self):
        """Test that a failing embedding provider makes the command fail."""
        mock_rag = _make_rag_service_mock()
        mock_rag.search.side_effect = ProviderUnavailable("Connection failed")

        with patch("devtool.commands.rag.get_rag_service", return_value=mock_rag):
            result = runner.invoke(app, ["ask", "Question?"])

        assert result.exit_code == 1
        assert "Provider unavailable" in result.output
        assert "Connection failed" in result.output

    def test_ask_builds_context_from_results(self):
        """Test that context_block is properly constructed from search results."""

        mock_rag = _make_rag_service_mock(
            search_ret=[
                {
                    "file": "utils.py",
                    "chunk_index": 0,
                    "text": "def helper(): return 42",
                    "score": "0.5678",
                }
            ]
        )
        mock_gen = _make_gen_service_mock("Answer.")

        with (
            patch("devtool.commands.rag.get_rag_service", return_value=mock_rag),
            patch("devtool.commands.rag.get_generation_service", return_value=mock_gen),
        ):
            result = runner.invoke(app, ["ask", "How to use helper?"])

        assert result.exit_code == 0
        # Verify context_block was built from results
        call_kwargs = mock_gen.rag_ask_stream.call_args[1]
        context = call_kwargs.get("context_block")
        assert context is not None
        assert "utils.py" in context
        assert "def helper" in context

    def test_ask_with_threshold_filters_results(self):
        """Test: --threshold flag filters results by max_distance (RFC 016)."""

        mock_rag = _make_rag_service_mock(
            search_ret=[
                {
                    "file": "close.py",
                    "text": "close match",
                    "score": "0.2500",
                    "line_start": 1,
                    "line_end": 10,
                }
            ]
        )
        mock_gen = _make_gen_service_mock("Answer.")

        with (
            patch("devtool.commands.rag.get_rag_service", return_value=mock_rag),
            patch("devtool.commands.rag.get_generation_service", return_value=mock_gen),
        ):
            result = runner.invoke(app, ["ask", "Question?", "--threshold", "0.5"])

        assert result.exit_code == 0
        # Verify search was called with max_distance parameter
        mock_rag.search.assert_called_once()
        call_kwargs = mock_rag.search.call_args[1]
        assert "max_distance" in call_kwargs
        assert call_kwargs["max_distance"] == 0.5

    def test_ask_below_threshold_shows_smart_message(self, mocker):
        """Test: below-threshold results show helpful message (RFC 016)."""
        mock_rag = MagicMock()
        mock_rag.find_index.return_value = StoredIndex(
            Path(), datetime.now(timezone.utc), "faiss"
        )

        mock_rag.search.return_value = []  # nothing is as close as 0.3
        mock_rag.closest_distance.return_value = 0.85

        with patch("devtool.commands.rag.get_rag_service", return_value=mock_rag):
            result = runner.invoke(app, ["ask", "Question?", "--threshold", "0.3"])

        assert result.exit_code == 0
        output = flat(result.output)
        assert "(max distance: 0.3). Best match distance: 0.8500." in output
        assert "To accept it, raise the limit: --threshold 0.86" in output

    def test_the_advice_about_the_threshold_works(
        self, server: ScriptedAdapter, project: Path, user_file: Path
    ) -> None:
        """However long the vectors of a model are, one more run gives the answer."""
        user_file.write_text('[rag]\nindex_backend = "faiss"')
        (project / "a.py").write_text("x = 1")
        for length in (1.0, 21.7):
            question = {"embeddings": [[0.6 * length, 0.8 * length]]}
            server.script = [
                reply(body={"embeddings": [[length, 0.0]]}),
                *(reply(body=question) for _ in range(2)),
            ]
            result = runner.invoke(app, ["index"])
            assert result.exit_code == 0
            command = ["ask", "?", "--threshold", "0.3"]
            advice = flat(runner.invoke(app, command).output)
            assert "Best match distance: 0.4000" in advice
            better = advice.partition("raise the limit: --threshold ")[2]
            assert better.startswith("0.41")
            server.script = [
                reply(body=question),
                reply(body=b'{"message":{"content":"found"},"done":true}\n'),
            ]
            result = runner.invoke(app, [*command[:-1], better])
            assert "found" in result.output

    @pytest.mark.parametrize(("cosine", "is_used"), [(0.342, True), (0.242, False)])
    def test_the_usual_threshold(
        self, server: ScriptedAdapter, project: Path, cosine: float, is_used: bool
    ) -> None:
        """What a real model gave for a chunk with the answer, and for one without."""
        (project / "a.py").write_text("x = 1")
        question = {"embeddings": [[cosine, (1 - cosine**2) ** 0.5]]}
        server.script = [
            reply(body={"embeddings": [[1.0, 0.0]]}),
            *(reply(body=question) for _ in range(2)),
        ]
        result = runner.invoke(app, ["index"])
        assert result.exit_code == 0
        if is_used:
            server.script[1:] = [
                reply(body=b'{"message":{"content":"found"},"done":true}\n')
            ]
        result = runner.invoke(app, ["ask", "?"])
        assert ("found" in result.output) is is_used
        assert ("raise the limit" in flat(result.output)) is not is_used

    def test_a_failure_while_looking_for_advice_is_shown(self) -> None:
        mock_rag = _make_rag_service_mock()
        mock_rag.search.return_value = []
        mock_rag.closest_distance.side_effect = ProviderUnavailable("It is gone.")
        with patch("devtool.commands.rag.get_rag_service", return_value=mock_rag):
            result = runner.invoke(app, ["ask", "Question?"])
        assert result.exit_code == 1
        assert "It is gone." in result.stderr


# ── Indexes that cannot be used, or not completely ───────────────────────────


@pytest.fixture
def indexed(server: ScriptedAdapter, project: Path, monkeypatch) -> StoredIndex:
    """A project with one file, and its index."""
    monkeypatch.setenv("COLUMNS", "300")
    (project / "a.py").write_text("x = 1")
    server.script = [reply(body={"embeddings": [[1.0, 0.0]]})]
    result = runner.invoke(app, ["index"])
    assert result.exit_code == 0
    server.sent.clear()
    [index] = list_indexes(project)
    return index


def test_an_index_of_an_older_devtool(
    server: ScriptedAdapter, indexed: StoredIndex
) -> None:
    manifest = indexed.folder / MANIFEST_FILE
    content = {**json.loads(manifest.read_text()), "normalized": False}
    manifest.write_text(json.dumps(content))
    reason = "cannot be used: an older version of devtool made it"
    result = runner.invoke(app, ["ask", "?"])
    assert result.exit_code == 1
    assert reason in flat(result.stderr)
    assert "Run `devtool index`" in flat(result.stderr)
    result = runner.invoke(app, ["index", "--list"])
    assert reason in flat(result.stderr)
    assert server.sent == []

    server.script = [reply(body={"embeddings": [[1.0, 0.0]]})]
    result = runner.invoke(app, ["index", "--update"])
    assert "nothing of it can be kept: devtool builds it again" in flat(result.stderr)
    assert "+1 added" in result.stdout
    for command in (["index", "--list"], ["index", "--update"]):
        result = runner.invoke(app, command)
        assert result.stderr == ""


def test_an_index_that_came_with_the_repository(
    server: ScriptedAdapter, indexed: StoredIndex, monkeypatch
) -> None:
    (indexed.folder / "signature").write_text("0" * 64)
    monkeypatch.setattr("faiss.read_index", Mock(side_effect=AssertionError("read")))
    for command in (["ask", "?"], ["index", "--update"], ["index", "--list"]):
        result = runner.invoke(app, command)
        assert result.exit_code == (0 if "--list" in command else 1)
        assert "came with the repository. " in flat(result.stderr)
        assert "`devtool index`" in flat(result.stderr)
    assert server.sent == []


@pytest.mark.parametrize("options", [[], ["--update"]])
@pytest.mark.parametrize(
    ("count", "named"), [(1, "b0.py."), (4, "b0.py, b1.py, b2.py and 1 more.")]
)
def test_files_that_the_model_cannot_describe(
    server: ScriptedAdapter,
    indexed: StoredIndex,
    options: list[str],
    count: int,
    named: str,
) -> None:
    for number in range(count):
        Path(f"b{number}.py").write_text(f"x = {number}")
    known = [] if options else [[1.0, 0.0]]
    server.script = [reply(body={"embeddings": [*known, *[[0.0, 0.0]] * count]})]
    result = runner.invoke(app, ["index", *options])
    assert result.exit_code == 0
    assert "no usable vector for a part of these files" in flat(result.stderr)
    assert f"searches cannot find it: {named}" in flat(result.stderr)


@pytest.mark.parametrize("options", [[], ["--update"]])
def test_a_model_that_reads_only_short_texts(
    server: ScriptedAdapter, indexed: StoredIndex, options: list[str]
) -> None:

    def answer() -> list[Response]:
        error = {"error": "the input length exceeds the context length"}
        return [reply(400, error), reply(body={"embeddings": [[1.0, 0.0]]})]

    Path("a.py").write_text("x = " + "1" * 400)
    server.script = answer()
    result = runner.invoke(app, ["index", *options])
    assert result.exit_code == 0
    warning = "too long for the embedding model, so searches only know how they start"
    assert f"{warning}: a.py." in flat(result.stderr)
    lengths = [len(server.payload(place)["input"][0]) for place in range(2)]
    assert lengths == [404, 202]

    server.script = [
        *answer(),
        reply(body=b'{"message":{"content":"found"},"done":true}\n'),
    ]
    result = runner.invoke(app, ["ask", "why? " * 100])
    assert result.exit_code == 0
    assert "found" in result.stdout
    assert "too long" not in result.stderr


# ── devtool index --list ─────────────────────────────────────────────────────


def _save(
    root: Path, model: str, chunks: int, backend: str = "faiss", provider: str = ""
) -> None:
    manifest = Manifest(
        provider=provider or "ollama",
        provider_type="openai_compat" if provider else "ollama",
        model=model,
        dimension=3,
        backend=backend,
        metric="cosine",
        chunker=1,
        chunks=chunks,
        updated="2026-05-10T12:00:00+00:00",
    )
    save_index(root, manifest, lambda folder: Path(folder).mkdir(parents=True))


def _rows(root: Path, *options: str) -> dict[str, str]:
    """Return the rows of the list by model, without their borders."""
    result = runner.invoke(app, ["index", str(root), "--list", *options])
    assert result.exit_code == 0
    lines = [line.strip("│ ") for line in result.output.splitlines() if "│" in line]
    return {line.split("│")[0].strip(): line for line in lines}


def test_the_list_shows_every_index(tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "120")
    _save(tmp_path, "nomic-embed-text:latest", 296)
    _save(tmp_path, "bge-m3", 12)
    rows = _rows(tmp_path)
    assert set(rows) == {"ollama/nomic-embed-text:latest", "ollama/bge-m3:latest"}
    assert "296" in rows["ollama/nomic-embed-text:latest"]
    assert "2026-05-1" in rows["ollama/nomic-embed-text:latest"]
    assert "✓" in rows["ollama/nomic-embed-text:latest"]
    assert "✓" not in rows["ollama/bge-m3:latest"]
    rows = _rows(tmp_path, "-m", "embedding=ollama/bge-m3")
    assert "✓" in rows["ollama/bge-m3:latest"]
    assert not any("✓" in row for row in _rows(tmp_path, "-m", "embedding=x").values())


def test_the_list_marks_what_searches_use(
    server: ScriptedAdapter, tmp_path: Path, user_file: Path, monkeypatch
) -> None:
    """Which also depends on the backend, and on what a server has loaded."""
    monkeypatch.setenv("COLUMNS", "120")
    user_file.write_text("""
[rag]
index_backend = "linear"
[providers.box]
type = "openai_compat"
base_url = "http://localhost:9000/v1"
""")
    _save(tmp_path, "nomic-embed-text", 1, "faiss")
    assert "✓" not in _rows(tmp_path)["ollama/nomic-embed-text:latest"]
    _save(tmp_path, "nomic-embed-text", 1, "linear")
    result = runner.invoke(app, ["index", str(tmp_path), "--list"])
    marks = {
        line.split("│")[2].strip(): line.split("│")[-2].strip()
        for line in result.output.splitlines()
        if "ollama/" in line
    }
    assert marks == {"faiss": "", "linear": "✓"}

    _save(tmp_path, "served", 1, "linear", provider="box")
    server.script = [reply(body={"data": [{"id": "served"}]})]
    command = ("-m", "embedding=box/default")
    assert "✓" in _rows(tmp_path, *command)["box/served"]
    server.script = [reply(503)] * 9
    assert "✓" not in _rows(tmp_path, *command)["box/served"]


def test_the_list_shows_an_index_of_an_older_devtool(tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "120")
    _save(tmp_path, "bge-m3", 12)
    (tmp_path / VECTORSTORE_DIR / "metadata.json").write_text("[]")
    assert "an unknown model" not in _rows(tmp_path)  # half of an index is none
    (tmp_path / VECTORSTORE_DIR / "index.faiss").write_text("")
    rows = _rows(tmp_path)
    assert rows["an unknown model"].split("│")[-1].strip() == "?"


def test_the_list_without_an_index(tmp_path):
    result = runner.invoke(app, ["index", str(tmp_path), "--list"])
    assert result.exit_code == 0
    assert "No index yet" in result.output
