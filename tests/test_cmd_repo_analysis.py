"""Tests for devtool.commands.repo_analysis — repo-analysis command."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from devtool.config import Config
from devtool.errors import EmptyAnswerError, ProviderUnavailable
from devtool.main import app

from .llm_fakes import answer, failing

runner = CliRunner()


def _make_config() -> Config:
    """Return a deterministic test Config (no TOML parsing)."""
    return Config(
        ollama_endpoint="http://test:11434",
        ollama_model="test-model",
        show_thoughts=False,
        request_timeout=10,
        num_ctx=4096,
    )


def _make_gen_service_mock(report: str = "# Architecture Report") -> MagicMock:
    """Create a mock GenerationService for repo analysis."""
    mock_svc = MagicMock()
    # File summarization returns a simple summary
    mock_svc.summarize_file.return_value = "- Purpose\n- Key components\n- No debt"
    mock_svc.repo_architect_stream.return_value = answer(report)
    return mock_svc


def _make_rag_service_mock() -> MagicMock:
    """Create a mock RAGService for repo analysis."""
    mock_svc = MagicMock()
    mock_svc.has_index.return_value = False
    # Return list of dicts with 'text' and 'file' keys
    mock_svc.search.return_value = [
        {"text": "core domain logic", "file": "src/domain.py"},
        {"text": "api endpoints", "file": "src/api.py"},
    ]
    return mock_svc


class TestRepoAnalysisCommand:
    """Test suite for repo-analysis command."""

    def test_nonexistent_directory_exits_with_code_1(self, mocker: MagicMock) -> None:
        """Test: nonexistent directory → exits with code 1."""
        with patch(
            "devtool.commands.repo_analysis.get_config", return_value=_make_config()
        ):
            result = runner.invoke(app, ["repo-analysis", "/tmp/nonexistent_xyz_dir"])
        assert result.exit_code == 1
        assert "does not exist" in result.output

    def test_valid_directory_with_files_proceeds(self, tmp_path) -> None:
        """Test: valid directory path → proceeds with analysis."""
        # Create test Python file
        test_file = tmp_path / "test.py"
        test_file.write_text("def foo(): pass")

        mock_gen = _make_gen_service_mock("# Analysis Report\nClean code.")

        with (
            patch(
                "devtool.commands.repo_analysis.get_config", return_value=_make_config()
            ),
            patch(
                "devtool.commands.repo_analysis.get_generation_service",
                return_value=mock_gen,
            ),
            patch(
                "devtool.commands.repo_analysis.get_rag_service",
                return_value=_make_rag_service_mock(),
            ),
        ):
            result = runner.invoke(app, ["repo-analysis", str(tmp_path)], input="n\n")

        assert result.exit_code == 0
        assert "Starting Repository Analysis" in result.output

    def test_brute_force_path_collects_files_and_generates_summaries(
        self, tmp_path
    ) -> None:
        """Test: directory has source files → collects files, generates summaries, produces report."""
        # Create test Python files
        test_file1 = tmp_path / "module1.py"
        test_file1.write_text("class MyClass:\n    pass")
        test_file2 = tmp_path / "module2.py"
        test_file2.write_text("def helper(): pass")

        mock_gen = _make_gen_service_mock("# Repository Architecture\nWell-structured.")
        mock_gen.summarize_file.side_effect = [
            "Module 1 summary",
            "Module 2 summary",
        ]

        with (
            patch(
                "devtool.commands.repo_analysis.get_config", return_value=_make_config()
            ),
            patch(
                "devtool.commands.repo_analysis.get_generation_service",
                return_value=mock_gen,
            ),
            patch(
                "devtool.commands.repo_analysis.get_rag_service",
                return_value=_make_rag_service_mock(),
            ),
        ):
            result = runner.invoke(app, ["repo-analysis", str(tmp_path)], input="n\n")

        assert result.exit_code == 0
        # Verify summarize_file was called for both files
        assert mock_gen.summarize_file.call_count == 2
        # Verify repo_architect_stream was called (reduce phase)
        assert mock_gen.repo_architect_stream.called
        assert "Well-structured." in result.output

    def test_brute_force_path_no_source_files_exits_with_code_0(
        self, mocker: MagicMock, tmp_path
    ) -> None:
        """Test: directory has no source files → exits with code 0, shows yellow message."""
        # Create a non-source file (e.g., .txt)
        txt_file = tmp_path / "readme.txt"
        txt_file.write_text("This is not code")

        with (
            patch(
                "devtool.commands.repo_analysis.get_config", return_value=_make_config()
            ),
            patch(
                "devtool.commands.repo_analysis.get_generation_service",
                return_value=_make_gen_service_mock(),
            ),
            patch(
                "devtool.commands.repo_analysis.get_rag_service",
                return_value=_make_rag_service_mock(),
            ),
        ):
            result = runner.invoke(app, ["repo-analysis", str(tmp_path)])

        assert result.exit_code == 0
        assert "No supported source files" in result.output

    def test_brute_force_path_llm_returns_empty_report_exits_with_code_1(
        self, tmp_path
    ) -> None:
        """Test: LLM returns empty report → exits with code 1."""
        # Create test Python file
        test_file = tmp_path / "module.py"
        test_file.write_text("x = 1")

        mock_gen = _make_gen_service_mock()
        mock_gen.repo_architect_stream.return_value = failing(
            EmptyAnswerError("No text.")
        )

        with (
            patch(
                "devtool.commands.repo_analysis.get_config", return_value=_make_config()
            ),
            patch(
                "devtool.commands.repo_analysis.get_generation_service",
                return_value=mock_gen,
            ),
            patch(
                "devtool.commands.repo_analysis.get_rag_service",
                return_value=_make_rag_service_mock(),
            ),
        ):
            result = runner.invoke(app, ["repo-analysis", str(tmp_path)])

        assert result.exit_code == 1
        assert "Empty answer" in result.output

    def test_rag_path_no_index_falls_back_to_brute_force(self, tmp_path) -> None:
        """Test: --use-rag flag with no index → falls back to brute-force, shows warning."""
        # Create test Python file
        test_file = tmp_path / "module.py"
        test_file.write_text("def func(): pass")

        mock_gen = _make_gen_service_mock("# Report\nAnalysis done.")
        mock_rag = _make_rag_service_mock()
        mock_rag.has_index.return_value = False

        with (
            patch(
                "devtool.commands.repo_analysis.get_config", return_value=_make_config()
            ),
            patch(
                "devtool.commands.repo_analysis.get_generation_service",
                return_value=mock_gen,
            ),
            patch(
                "devtool.commands.repo_analysis.get_rag_service", return_value=mock_rag
            ),
        ):
            result = runner.invoke(
                app, ["repo-analysis", str(tmp_path), "--use-rag"], input="n\n"
            )

        assert result.exit_code == 0
        # Check that warning about fallback is shown
        assert "--use-rag" in result.output or "no index" in result.output.lower()

    def test_rag_path_with_valid_index_samples_chunks(self, tmp_path) -> None:
        """Test: --use-rag flag with valid index → samples chunks from FAISS, generates report."""
        # Create a minimal metadata file
        vectorstore_dir = tmp_path / ".devtool" / "vectorstore"
        vectorstore_dir.mkdir(parents=True)
        metadata_file = vectorstore_dir / "metadata.json"
        metadata_file.write_text('[{"file": "src/main.py"}]')

        mock_gen = _make_gen_service_mock("# Architecture\nFrom RAG index.")
        mock_rag = _make_rag_service_mock()
        mock_rag.has_index.return_value = True
        mock_rag.search.return_value = [
            {"text": "domain logic", "file": "src/core.py"},
            {"text": "api endpoints", "file": "src/api.py"},
            {"text": "database layer", "file": "src/db.py"},
        ]

        with (
            patch(
                "devtool.commands.repo_analysis.get_config", return_value=_make_config()
            ),
            patch(
                "devtool.commands.repo_analysis.get_generation_service",
                return_value=mock_gen,
            ),
            patch(
                "devtool.commands.repo_analysis.get_rag_service", return_value=mock_rag
            ),
        ):
            result = runner.invoke(
                app, ["repo-analysis", str(tmp_path), "--use-rag"], input="n\n"
            )

        assert result.exit_code == 0
        # Verify search was called for each probe
        assert mock_rag.search.call_count == 5
        # Verify repo_architect_stream was called with sampled chunks
        assert mock_gen.repo_architect_stream.called

    def test_save_report_accepted_writes_file(self, tmp_path) -> None:
        """Test: save report accepted → writes REPO_ANALYSIS.md."""
        # Create test Python file
        test_file = tmp_path / "module.py"
        test_file.write_text("# code")

        mock_gen = _make_gen_service_mock("# Comprehensive Report\nSaved to disk.")

        with (
            patch(
                "devtool.commands.repo_analysis.get_config", return_value=_make_config()
            ),
            patch(
                "devtool.commands.repo_analysis.get_generation_service",
                return_value=mock_gen,
            ),
            patch(
                "devtool.commands.repo_analysis.get_rag_service",
                return_value=_make_rag_service_mock(),
            ),
        ):
            result = runner.invoke(app, ["repo-analysis", str(tmp_path)], input="y\n")

        assert result.exit_code == 0
        assert "Report saved" in result.output
        # Check that file was created
        report_file = tmp_path / "REPO_ANALYSIS.md"
        assert report_file.exists()
        assert report_file.read_text() == "# Comprehensive Report\nSaved to disk."

    def test_save_report_declined_shows_message_no_save(self, tmp_path) -> None:
        """Test: save report declined → shows message, does not save."""
        # Create test Python file
        test_file = tmp_path / "module.py"
        test_file.write_text("# code")

        mock_gen = _make_gen_service_mock("# Report\nNot saved.")

        with (
            patch(
                "devtool.commands.repo_analysis.get_config", return_value=_make_config()
            ),
            patch(
                "devtool.commands.repo_analysis.get_generation_service",
                return_value=mock_gen,
            ),
            patch(
                "devtool.commands.repo_analysis.get_rag_service",
                return_value=_make_rag_service_mock(),
            ),
        ):
            result = runner.invoke(app, ["repo-analysis", str(tmp_path)], input="n\n")

        assert result.exit_code == 0
        # Check that file was NOT created
        report_file = tmp_path / "REPO_ANALYSIS.md"
        assert not report_file.exists()

    def test_rag_path_empty_chunks_exits_with_code_1(
        self, mocker: MagicMock, tmp_path
    ) -> None:
        """Test: RAG search returns no chunks → exits with code 1."""
        # Create metadata file
        vectorstore_dir = tmp_path / ".devtool" / "vectorstore"
        vectorstore_dir.mkdir(parents=True)
        metadata_file = vectorstore_dir / "metadata.json"
        metadata_file.write_text("[]")

        mock_gen = _make_gen_service_mock()
        mock_rag = _make_rag_service_mock()
        mock_rag.has_index.return_value = True
        mock_rag.search.return_value = []  # Empty results

        with (
            patch(
                "devtool.commands.repo_analysis.get_config", return_value=_make_config()
            ),
            patch(
                "devtool.commands.repo_analysis.get_generation_service",
                return_value=mock_gen,
            ),
            patch(
                "devtool.commands.repo_analysis.get_rag_service", return_value=mock_rag
            ),
        ):
            result = runner.invoke(app, ["repo-analysis", str(tmp_path), "--use-rag"])

        assert result.exit_code == 1
        assert "returned no chunks" in result.output


class TestFailedSummaries:
    """Summaries are requested one file at a time."""

    def _analyze(self, tmp_path, *summaries):
        for name in ("a.py", "b.py"):
            (tmp_path / name).write_text("x = 1")
        mock_gen = _make_gen_service_mock()
        mock_gen.summarize_file.side_effect = summaries
        module = "devtool.commands.repo_analysis"
        with (
            patch(f"{module}.get_config", return_value=_make_config()),
            patch(f"{module}.get_generation_service", return_value=mock_gen),
            patch(f"{module}.get_rag_service", return_value=_make_rag_service_mock()),
        ):
            result = runner.invoke(app, ["repo-analysis", str(tmp_path)], input="n\n")
        return result, mock_gen

    def test_a_failure_about_one_file_does_not_stop_the_others(self, tmp_path):
        result, mock_gen = self._analyze(
            tmp_path, EmptyAnswerError("No [/text].", hint="Raise it."), "Summary of b"
        )
        assert result.exit_code == 0
        assert "a.py was not summarized: No [/text]." in result.output
        assert "→ Raise it." in result.output
        summaries = mock_gen.repo_architect_stream.call_args.kwargs["summaries"]
        assert summaries == "### a.py\n(Failed to summarize)\n\n### b.py\nSummary of b"

    def test_a_failure_that_every_file_would_have_stops_the_analysis(self, tmp_path):
        result, mock_gen = self._analyze(tmp_path, ProviderUnavailable("down"))
        assert result.exit_code == 1
        assert "Provider unavailable" in result.output
        assert mock_gen.summarize_file.call_count == 1
        mock_gen.repo_architect_stream.assert_not_called()

    def test_an_unreadable_file_does_not_stop_the_others(self, tmp_path, monkeypatch):
        read_text = Path.read_text

        def _read_text(path, *args, **kwargs):
            if path.name == "a.py":
                raise PermissionError("denied")
            return read_text(path, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", _read_text)
        result, mock_gen = self._analyze(tmp_path, "Summary of b")
        assert result.exit_code == 0
        assert "Could not read a.py: denied" in result.output
        assert mock_gen.summarize_file.call_count == 1
