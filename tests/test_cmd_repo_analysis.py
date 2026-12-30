"""Tests for devtool.commands.repo_analysis — repo-analysis command."""

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from devtool.errors import EmptyAnswerError, ProviderUnavailable
from devtool.interfaces import Completion
from devtool.main import app
from devtool.utils.index_files import StoredIndex

from .llm_fakes import answer, failing
from .terminal import flat

runner = CliRunner()
INDEX = StoredIndex(Path(), datetime.now(timezone.utc), "faiss")


def _make_gen_service_mock(report: str = "# Architecture Report") -> MagicMock:
    """Create a mock GenerationService for repo analysis."""
    mock_svc = MagicMock()
    # File summarization returns a simple summary
    summary = Completion("- Purpose\n- Key components\n- No debt")
    mock_svc.summarize_file.return_value = summary
    mock_svc.repo_architect_stream.return_value = answer(report)
    return mock_svc


def _make_rag_service_mock() -> MagicMock:
    """Create a mock RAGService for repo analysis."""
    mock_svc = MagicMock()
    mock_svc.find_index.return_value = None
    mock_svc.indexed_files.return_value = ["src/api.py", "src/main.py"]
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
            Completion("Module 1 summary"),
            Completion("Module 2 summary"),
        ]

        with (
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
        mock_rag.find_index.return_value = None

        with (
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
        mock_gen = _make_gen_service_mock("# Architecture\nFrom RAG index.")
        mock_rag = _make_rag_service_mock()
        mock_rag.find_index.return_value = INDEX
        mock_rag.search.return_value = [
            {"text": "domain logic", "file": "src/core.py"},
            {"text": "api endpoints", "file": "src/api.py"},
            {"text": "database layer", "file": "src/db.py"},
        ]

        with (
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
        arguments = mock_gen.repo_architect_stream.call_args.kwargs
        assert arguments["tree"] == "src/api.py\nsrc/main.py"
        assert "### src/core.py\ndomain logic" in arguments["summaries"]

    def test_save_report_accepted_writes_file(self, tmp_path) -> None:
        """Test: save report accepted → writes REPO_ANALYSIS.md."""
        # Create test Python file
        test_file = tmp_path / "module.py"
        test_file.write_text("# code")

        mock_gen = _make_gen_service_mock("# Comprehensive Report\nSaved to disk.")

        with (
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
        mock_gen = _make_gen_service_mock()
        mock_rag = _make_rag_service_mock()
        mock_rag.find_index.return_value = INDEX
        mock_rag.search.return_value = []  # Empty results

        with (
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

    def _analyze(self, tmp_path, *summaries, report=None):
        for name in ("a.py", "b.py"):
            (tmp_path / name).write_text("x = 1")
        mock_gen = _make_gen_service_mock()
        mock_gen.summarize_file.side_effect = summaries
        if report:
            mock_gen.repo_architect_stream.return_value = report
        module = "devtool.commands.repo_analysis"
        with (
            patch(f"{module}.get_generation_service", return_value=mock_gen),
            patch(f"{module}.get_rag_service", return_value=_make_rag_service_mock()),
        ):
            result = runner.invoke(app, ["repo-analysis", str(tmp_path)], input="n\n")
        return result, mock_gen

    def test_a_failure_about_one_file_does_not_stop_the_others(self, tmp_path):
        result, mock_gen = self._analyze(
            tmp_path,
            EmptyAnswerError("No [/text].", hint="Raise it."),
            Completion("Summary of b"),
        )
        assert result.exit_code == 0
        assert "a.py was not summarized: No [/text]." in result.output
        assert "→ Raise it." in result.output
        summaries = mock_gen.repo_architect_stream.call_args.kwargs["summaries"]
        assert summaries == "### a.py\n(Failed to summarize)\n\n### b.py\nSummary of b"

    def test_summaries_that_were_cut_are_counted(self, tmp_path):
        whole, cut = Completion("a"), Completion("b", stop_reason="length")
        result, mock_gen = self._analyze(tmp_path, whole, cut)
        assert result.exit_code == 0
        warning = flat(result.stderr)
        assert "1 of 2 summaries end too early" in warning
        assert "[options.fast]" in warning
        summaries = mock_gen.repo_architect_stream.call_args.kwargs["summaries"]
        assert summaries == "### a.py\na\n\n### b.py\nb"
        result, _ = self._analyze(tmp_path, whole, whole)
        assert "too early" not in result.stderr

    def test_each_reason_for_a_cut_summary_is_named(self, tmp_path):
        reasons = ("content_filter", "length")
        halves = [Completion("a", stop_reason=reason) for reason in reasons]
        result, _ = self._analyze(tmp_path, *halves)
        warnings = flat(result.stderr)
        for cause in ("ran into a content filter", "reached the output limit"):
            assert f"1 of 2 summaries end too early: they {cause}" in warnings
        assert warnings.count("[options.fast]") == 1

    def test_the_question_says_that_the_report_is_not_complete(self, tmp_path):
        for reason, is_named in (("end", False), ("window", True)):
            report = answer("# Report", stop_reason=reason)
            result, _ = self._analyze(tmp_path, *[Completion("a")] * 2, report=report)
            assert result.exit_code == 0
            question = "The report is not complete. Do you want to save this report"
            assert (question in flat(result.output)) is is_named

    def test_a_failure_that_every_file_would_have_stops_the_analysis(self, tmp_path):
        result, mock_gen = self._analyze(tmp_path, ProviderUnavailable("down"))
        assert result.exit_code == 1
        assert "Provider unavailable" in result.output
        assert mock_gen.summarize_file.call_count == 1
        mock_gen.repo_architect_stream.assert_not_called()

    def test_an_unreadable_file_does_not_stop_the_others(self, tmp_path, monkeypatch):
        read_bytes = Path.read_bytes

        def _read_bytes(path):
            if path.name == "a.py":
                raise PermissionError("denied")
            return read_bytes(path)

        monkeypatch.setattr(Path, "read_bytes", _read_bytes)
        result, mock_gen = self._analyze(tmp_path, Completion("Summary of b"))
        assert result.exit_code == 0
        assert "Warning: Error reading" in result.output
        assert "a.py: denied." in result.output.replace("\n", "")
        assert mock_gen.summarize_file.call_count == 1
