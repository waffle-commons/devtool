"""Tests for devtool.commands.testgen — testgen command."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from devtool.config import Config
from devtool.errors import EmptyAnswerError, ProviderUnavailable
from devtool.main import app

from .llm_fakes import answer, failing

runner = CliRunner()


def _make_config() -> Config:
    """Create a test Config instance."""
    return Config(
        ollama_endpoint="http://test:11434",
        ollama_model="test-model",
        show_thoughts=False,
        request_timeout=10,
    )


def _make_gen_service_mock(
    tests: str = "def test_example():\n    assert True",
) -> MagicMock:
    """Create a mock GenerationService that answers every request with *tests*."""
    mock_svc = MagicMock()
    mock_svc.testgen_stream.side_effect = lambda **_: answer(tests)
    return mock_svc


class TestTestgenCommand:
    """Tests for the testgen CLI command."""

    # ── Single file mode (file_path argument) ────────────────────────────

    def test_nonexistent_file_exits_with_code_1(self, mocker: MagicMock) -> None:
        """Test: nonexistent file → exits with code 1."""
        with (
            patch("devtool.commands.testgen.get_config", return_value=_make_config()),
            patch(
                "devtool.commands.testgen.get_generation_service",
                return_value=_make_gen_service_mock(),
            ),
        ):
            result = runner.invoke(app, ["testgen", "/tmp/nonexistent_file_xyz.py"])
        assert result.exit_code == 1
        assert "does not exist" in result.output.lower()

    def test_valid_python_file_generates_tests(self, tmp_path: Path) -> None:
        """Test: valid Python file → generates tests, detects language/framework."""
        src = tmp_path / "example.py"
        src.write_text("def add(a, b):\n    return a + b\n")

        with (
            patch("devtool.commands.testgen.get_config", return_value=_make_config()),
            patch(
                "devtool.commands.testgen.get_generation_service",
                return_value=_make_gen_service_mock(
                    "def test_add():\n    assert add(1, 2) == 3"
                ),
            ),
        ):
            result = runner.invoke(app, ["testgen", str(src)], input="N\n")

        assert result.exit_code == 0
        assert "using Python and pytest" in result.output
        assert "assert add(1, 2) == 3" in result.output

    def test_save_accepted_writes_to_destination(self, tmp_path: Path) -> None:
        """Test: save accepted → writes to destination path."""
        src = tmp_path / "example.py"
        src.write_text("def foo():\n    pass\n")
        dest = tmp_path / "test_example.py"

        with (
            patch("devtool.commands.testgen.get_config", return_value=_make_config()),
            patch(
                "devtool.commands.testgen.get_generation_service",
                return_value=_make_gen_service_mock("def test_foo():\n    assert True"),
            ),
        ):
            # User accepts save and uses default destination
            result = runner.invoke(app, ["testgen", str(src)], input="y\n\n")

        assert result.exit_code == 0
        assert "Successfully saved" in result.output
        assert dest.exists()

    def test_existing_test_file_triggers_update_mode(self, tmp_path: Path) -> None:
        """Test: existing test file found → triggers UPDATE mode, shows message."""
        src = tmp_path / "example.py"
        src.write_text("def bar():\n    pass\n")

        test_dest = tmp_path / "test_example.py"
        test_dest.write_text("def test_bar():\n    assert True\n")

        with (
            patch("devtool.commands.testgen.get_config", return_value=_make_config()),
            patch(
                "devtool.commands.testgen.get_generation_service",
                return_value=_make_gen_service_mock(
                    "def test_bar_updated():\n    assert True"
                ),
            ),
        ):
            result = runner.invoke(app, ["testgen", str(src)], input="N\n")

        assert "UPDATE mode" in result.output or "existing test file" in result.output

    # ── Batch mode (no file_path, modified files from git) ────────────────

    def test_batch_mode_no_modified_files_exits_0(self, mock_git: MagicMock) -> None:
        """Test: no modified files from git → exits with code 0."""
        mock_git.get_modified_files.return_value = []

        with (
            patch("devtool.commands.testgen.git_utils", mock_git),
            patch("devtool.commands.testgen.get_config", return_value=_make_config()),
            patch(
                "devtool.commands.testgen.get_generation_service",
                return_value=_make_gen_service_mock(),
            ),
        ):
            result = runner.invoke(app, ["testgen"])

        assert result.exit_code == 0
        assert "No modified files" in result.output

    def test_batch_mode_with_mappable_files(
        self, mock_git: MagicMock, tmp_path: Path
    ) -> None:
        """Test: modified files exist, some are mappable → generates tests for each."""
        py_file = tmp_path / "service.py"
        py_file.write_text("def service_method():\n    pass\n")

        mock_git.get_modified_files.return_value = [str(py_file)]

        with (
            patch("devtool.commands.testgen.git_utils", mock_git),
            patch("devtool.commands.testgen.get_config", return_value=_make_config()),
            patch(
                "devtool.commands.testgen.get_generation_service",
                return_value=_make_gen_service_mock(
                    "def test_service_method():\n    assert True"
                ),
            ),
        ):
            result = runner.invoke(app, ["testgen"], input="N\n")

        assert result.exit_code == 0
        assert "Batch mode" in result.output or "Discovered" in result.output

    def test_batch_mode_no_mappable_files_exits_0(self, mock_git: MagicMock) -> None:
        """Test: no mappable files in diff → exits with code 0."""
        # Return files with unmappable extensions
        mock_git.get_modified_files.return_value = ["README.md", "config.json"]

        with (
            patch("devtool.commands.testgen.git_utils", mock_git),
            patch("devtool.commands.testgen.get_config", return_value=_make_config()),
            patch(
                "devtool.commands.testgen.get_generation_service",
                return_value=_make_gen_service_mock(),
            ),
        ):
            result = runner.invoke(app, ["testgen"])

        assert result.exit_code == 0
        assert "No valid mappable source files" in result.output

    # ── Framework detection ──────────────────────────────────────────────

    def test_framework_detection_from_language_mapping(self, tmp_path: Path) -> None:
        """Test: no --framework flag → detects from language mapping."""
        py_file = tmp_path / "script.py"
        py_file.write_text("x = 1\n")

        with (
            patch("devtool.commands.testgen.get_config", return_value=_make_config()),
            patch(
                "devtool.commands.testgen.get_generation_service",
                return_value=_make_gen_service_mock("def test_x():\n    assert True"),
            ),
        ):
            result = runner.invoke(app, ["testgen", str(py_file)], input="N\n")

        # Should detect pytest for .py files
        assert result.exit_code == 0
        assert "pytest" in result.output

    def test_framework_flag_overrides_language_mapping(self, tmp_path: Path) -> None:
        """Test: --framework flag provided → overrides language mapping default."""
        py_file = tmp_path / "script.py"
        py_file.write_text("x = 1\n")

        with (
            patch("devtool.commands.testgen.get_config", return_value=_make_config()),
            patch(
                "devtool.commands.testgen.get_generation_service",
                return_value=_make_gen_service_mock("def test_x():\n    assert True"),
            ),
        ):
            result = runner.invoke(
                app,
                ["testgen", str(py_file), "--framework", "unittest"],
                input="N\n",
            )

        # Should use unittest instead of pytest
        assert result.exit_code == 0
        assert "unittest" in result.output

    # ── RAG injection ────────────────────────────────────────────────────

    def test_use_rag_flag_calls_fetch_rag_context(
        self, mocker: MagicMock, tmp_path: Path
    ) -> None:
        """Test: --use-rag flag → calls fetch_rag_context and injects into testgen_stream."""
        py_file = tmp_path / "example.py"
        py_file.write_text("def example():\n    pass\n")

        mock_fetch_rag = mocker.patch(
            "devtool.commands.testgen.fetch_rag_context",
            return_value="dependency context here",
        )

        with (
            patch("devtool.commands.testgen.get_config", return_value=_make_config()),
            patch(
                "devtool.commands.testgen.get_generation_service",
                return_value=_make_gen_service_mock(
                    "def test_example():\n    assert True"
                ),
            ),
        ):
            result = runner.invoke(
                app, ["testgen", str(py_file), "--use-rag"], input="N\n"
            )

        assert result.exit_code == 0
        mock_fetch_rag.assert_called_once()

    def test_without_use_rag_does_not_call_fetch_rag_context(
        self, mocker: MagicMock, tmp_path: Path
    ) -> None:
        """Test: without --use-rag → does not call fetch_rag_context."""
        py_file = tmp_path / "example.py"
        py_file.write_text("def example():\n    pass\n")

        mock_fetch_rag = mocker.patch("devtool.commands.testgen.fetch_rag_context")

        with (
            patch("devtool.commands.testgen.get_config", return_value=_make_config()),
            patch(
                "devtool.commands.testgen.get_generation_service",
                return_value=_make_gen_service_mock(
                    "def test_example():\n    assert True"
                ),
            ),
        ):
            result = runner.invoke(app, ["testgen", str(py_file)], input="N\n")

        assert result.exit_code == 0
        mock_fetch_rag.assert_not_called()

    # ── Error handling ───────────────────────────────────────────────────

    @staticmethod
    def _run_batch(
        mock_git: MagicMock, tmp_path: Path, *streams, answers: str, a: bytes = b"x = 1"
    ):
        """Run on a.py then b.py. Each of *streams* answers one request, in order."""
        (tmp_path / "a.py").write_bytes(a)
        (tmp_path / "b.py").write_text("x = 1\n")
        mock_git.get_modified_files.return_value = [
            str(tmp_path / "a.py"),
            str(tmp_path / "b.py"),
        ]
        mock_svc = MagicMock()
        mock_svc.testgen_stream.side_effect = streams
        with (
            patch("devtool.commands.testgen.git_utils", mock_git),
            patch("devtool.commands.testgen.get_config", return_value=_make_config()),
            patch(
                "devtool.commands.testgen.get_generation_service",
                return_value=mock_svc,
            ),
        ):
            return runner.invoke(app, ["testgen"], input=answers), mock_svc

    def test_a_failure_about_one_file_does_not_stop_the_others(
        self, mock_git: MagicMock, tmp_path: Path
    ) -> None:
        """Test: a.py gets an empty answer → b.py is still done, and the exit code tells."""
        result, _ = self._run_batch(
            mock_git,
            tmp_path,
            failing(EmptyAnswerError("No text.")),
            answer("def test_b(): ..."),
            answers="y\n\n",
        )
        assert result.exit_code == 1
        assert "Empty answer" in result.output
        assert not (tmp_path / "test_a.py").exists()
        assert (tmp_path / "test_b.py").read_text() == "def test_b(): ..."

    def test_an_unreadable_file_does_not_stop_the_others(
        self, mock_git: MagicMock, tmp_path: Path
    ) -> None:
        """Test: a.py is not text → b.py is still done, and the exit code tells."""
        result, mock_svc = self._run_batch(
            mock_git, tmp_path, answer("def test_b(): ..."), answers="y\n\n", a=b"\xff"
        )
        assert result.exit_code == 1
        assert "Error reading" in result.output
        assert mock_svc.testgen_stream.call_count == 1
        assert (tmp_path / "test_b.py").exists()

    def test_a_file_that_cannot_be_saved_does_not_stop_the_others(
        self, mock_git: MagicMock, tmp_path: Path
    ) -> None:
        """Test: the first destination is impossible → the second one is saved."""
        impossible = tmp_path / "a.py" / "test_a.py"
        result, _ = self._run_batch(
            mock_git,
            tmp_path,
            answer("def test_a(): ..."),
            answer("def test_b(): ..."),
            answers=f"y\n{impossible}\ny\n\n",
        )
        assert result.exit_code == 1
        assert "Error saving file" in result.output
        assert (tmp_path / "test_b.py").exists()

    def test_a_failure_that_every_file_would_have_stops_the_batch(
        self, mock_git: MagicMock, tmp_path: Path
    ) -> None:
        """Test: the server is down → one error, and no request for b.py."""
        result, mock_svc = self._run_batch(
            mock_git,
            tmp_path,
            failing(ProviderUnavailable("Nobody is listening.")),
            answer("def test_b(): ..."),
            answers="",
        )
        assert result.exit_code == 1
        assert result.output.count("Provider unavailable") == 1
        assert mock_svc.testgen_stream.call_count == 1

    def test_file_read_error_continues_to_next(
        self, tmp_path: Path, mock_git: MagicMock
    ) -> None:
        """Test: file read error in batch mode → continues to next file gracefully."""
        py_file = tmp_path / "readable.py"
        py_file.write_text("def foo():\n    pass\n")

        # Simulate a file in git diff that doesn't exist or is unreadable
        unreadable_file = tmp_path / "unreadable.py"

        mock_git.get_modified_files.return_value = [
            str(unreadable_file),
            str(py_file),
        ]

        with (
            patch("devtool.commands.testgen.git_utils", mock_git),
            patch("devtool.commands.testgen.get_config", return_value=_make_config()),
            patch(
                "devtool.commands.testgen.get_generation_service",
                return_value=_make_gen_service_mock("def test_foo():\n    assert True"),
            ),
        ):
            result = runner.invoke(app, ["testgen"], input="N\n")

        # Should gracefully skip the unreadable file and continue
        assert result.exit_code == 0

    def test_user_rejects_save(self, tmp_path: Path) -> None:
        """Test: user rejects save → outputs 'Discarded' and continues."""
        py_file = tmp_path / "example.py"
        py_file.write_text("def example():\n    pass\n")

        with (
            patch("devtool.commands.testgen.get_config", return_value=_make_config()),
            patch(
                "devtool.commands.testgen.get_generation_service",
                return_value=_make_gen_service_mock(
                    "def test_example():\n    assert True"
                ),
            ),
        ):
            result = runner.invoke(app, ["testgen", str(py_file)], input="N\n")

        assert result.exit_code == 0
        assert "Discarded" in result.output

    def test_user_overrides_destination_path(self, tmp_path: Path) -> None:
        """Test: user provides custom destination path → saves to that location."""
        src = tmp_path / "example.py"
        src.write_text("def example():\n    pass\n")
        custom_dest = tmp_path / "custom_test_path.py"

        with (
            patch("devtool.commands.testgen.get_config", return_value=_make_config()),
            patch(
                "devtool.commands.testgen.get_generation_service",
                return_value=_make_gen_service_mock(
                    "def test_example():\n    assert True"
                ),
            ),
        ):
            result = runner.invoke(
                app, ["testgen", str(src)], input=f"y\n{custom_dest}\n"
            )

        assert result.exit_code == 0
        assert "Successfully saved" in result.output
        assert custom_dest.exists()

    def test_code_fence_stripping_from_response(self, tmp_path: Path) -> None:
        """Test: LLM response with code fences → strips them before saving."""
        src = tmp_path / "example.py"
        src.write_text("def example():\n    pass\n")
        dest = tmp_path / "test_example.py"

        # Response with code fences (common from LLM)
        response_with_fences = "```python\ndef test_example():\n    assert True\n```"

        with (
            patch("devtool.commands.testgen.get_config", return_value=_make_config()),
            patch(
                "devtool.commands.testgen.get_generation_service",
                return_value=_make_gen_service_mock(response_with_fences),
            ),
        ):
            result = runner.invoke(app, ["testgen", str(src)], input="y\n\n")

        assert result.exit_code == 0
        assert dest.exists()
        # Verify fences were stripped
        content = dest.read_text()
        assert not content.startswith("```")
        assert not content.endswith("```")
