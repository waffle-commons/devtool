"""Tests for devtool.commands.docgen — documentation generation command."""

from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from devtool.main import app
from devtool.services.generation_service import GenerationService

from .http_fakes import ScriptedAdapter, reply
from .llm_fakes import FakeLanguageModel, answer
from .terminal import flat

runner = CliRunner()


@pytest.fixture(autouse=True)
def _in_a_temporary_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Docs go to ./docs by default: keep them out of the repository."""
    monkeypatch.chdir(tmp_path)


class TestDocgenCommand:
    """Tests for docgen_cmd function."""

    def test_nonexistent_path_exits_1(self, tmp_path: Path) -> None:
        """Test that nonexistent path exits with code 1."""
        nonexistent = tmp_path / "does_not_exist.py"
        result = runner.invoke(app, ["docgen", str(nonexistent)])
        assert result.exit_code == 1
        assert "Error" in result.output or "does not exist" in result.output

    def test_target_is_file_reads_content_and_generates_doc(
        self, tmp_path: Path, mocker
    ) -> None:
        """Test that a file target is read and documentation is generated."""
        source_file = tmp_path / "example.py"
        source_file.write_text("def hello():\n    return 'world'\n")

        mock_service = mocker.patch(
            "devtool.commands.docgen.get_generation_service"
        ).return_value
        mock_service.docgen_stream.return_value = answer(
            "# Documentation\nThis is a module."
        )

        result = runner.invoke(
            app,
            ["docgen", str(source_file), "--type", "tutorial"],
            input="y\n\n",  # confirm save + accept default path
        )

        assert result.exit_code == 0
        assert "Tutorial" in result.output
        assert "This is a module." in result.output

    def test_target_is_directory_collects_source_files(
        self, tmp_path: Path, mocker
    ) -> None:
        """Test that a directory target collects source files."""
        src_dir = tmp_path / "src"
        src_dir.mkdir()
        (src_dir / "module.py").write_text("x = 1")
        (src_dir / "module2.py").write_text("y = 2")

        mock_service = mocker.patch(
            "devtool.commands.docgen.get_generation_service"
        ).return_value
        mock_service.docgen_stream.return_value = answer("# Tutorial\nWelcome!")

        result = runner.invoke(
            app,
            ["docgen", str(src_dir), "--type", "tutorial"],
            input="y\n\n",  # confirm save + accept default path
        )

        assert result.exit_code == 0
        assert "Collecting source files" in result.output

    def test_directory_no_source_files_exits_0(self, tmp_path: Path) -> None:
        """Test that a directory with no source files exits with code 0."""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        (empty_dir / "readme.txt").write_text("Not source code")

        result = runner.invoke(app, ["docgen", str(empty_dir)])

        assert result.exit_code == 0
        assert "No source files" in result.output or "yellow" in result.output

    def test_code_that_does_not_fit_is_shortened(
        self, tmp_path: Path, mocker, server: ScriptedAdapter
    ) -> None:
        """Only the start of a large file is sent, and the user is told."""
        server.script = [
            reply(body={})
        ]  # Ollama does not know how much the model reads
        source_file = tmp_path / "large.py"
        source_file.write_text("x = 1\n" * 20000)

        mock_service = mocker.patch(
            "devtool.commands.docgen.get_generation_service"
        ).return_value
        mock_service.docgen_stream.return_value = answer("# Reference\nAPI docs")
        result = runner.invoke(
            app,
            ["docgen", str(source_file), "--type", "reference"],
            input="y\n\n",  # confirm save + accept default path
        )

        assert "The source code does not fit" in flat(result.output)
        assert result.exit_code == 0
        sent = mock_service.docgen_stream.call_args.kwargs["source_code"]
        assert sent.startswith("x = 1\n") and len(sent) < 15000

    def test_single_doc_type_tutorial_generates_and_prompts_save(
        self, tmp_path: Path, mocker
    ) -> None:
        """Test that --type tutorial generates and prompts to save."""
        source_file = tmp_path / "service.py"
        source_file.write_text("class Service:\n    pass")

        mock_service = mocker.patch(
            "devtool.commands.docgen.get_generation_service"
        ).return_value
        mock_service.docgen_stream.return_value = answer(
            "# Tutorial\nStep-by-step guide..."
        )

        result = runner.invoke(
            app,
            ["docgen", str(source_file), "--type", "tutorial"],
            input="y\n\n",  # confirm save + accept default path
        )

        assert result.exit_code == 0
        assert "Tutorial" in result.output
        assert "generated" in result.output or "save" in result.output.lower()

    def test_save_accepted_writes_to_output_dir(self, tmp_path: Path, mocker) -> None:
        """Test that accepting save writes documentation to output_dir."""
        source_file = tmp_path / "module.py"
        source_file.write_text("def foo(): pass")
        output_dir = tmp_path / "docs"

        mock_service = mocker.patch(
            "devtool.commands.docgen.get_generation_service"
        ).return_value
        mock_service.docgen_stream.return_value = answer("# How-to\nDo this...")

        result = runner.invoke(
            app,
            [
                "docgen",
                str(source_file),
                "--type",
                "howto",
                "--output-dir",
                str(output_dir),
            ],
            input="y\n\n",  # confirm save + accept default path
        )

        assert result.exit_code == 0
        assert "Saved" in result.output or "green" in result.output

    def test_save_declined_shows_discarded_message(
        self, tmp_path: Path, mocker
    ) -> None:
        """Test that declining save shows 'discarded' message."""
        source_file = tmp_path / "code.py"
        source_file.write_text("x = 1")

        mock_service = mocker.patch(
            "devtool.commands.docgen.get_generation_service"
        ).return_value
        mock_service.docgen_stream.return_value = answer("# Explanation\nWhy it works")

        result = runner.invoke(
            app,
            ["docgen", str(source_file), "--type", "explanation"],
            input="n\n",  # decline save
        )

        assert result.exit_code == 0
        assert "discarded" in result.output or "yellow" in result.output

    @pytest.mark.parametrize("before", ["Old content", None])
    @pytest.mark.parametrize("said", ["\n", "y\n\n"])
    def test_half_a_document_is_only_saved_on_request(
        self, tmp_path: Path, mocker, before: str | None, said: str
    ) -> None:
        """Test that the question names the problem, and that Enter means no."""
        (tmp_path / "a.py").write_text("x = 1")
        path = tmp_path / "docs" / "howto" / "a.md"
        if before:
            path.parent.mkdir(parents=True)
            path.write_text(before)
        service = mocker.patch("devtool.commands.docgen.get_generation_service")
        half = answer("# How-to\nDo th", stop_reason="length")
        service.return_value.docgen_stream.return_value = half
        arguments = ["docgen", str(tmp_path / "a.py"), "--type", "howto"]
        arguments += ["--output-dir", str(tmp_path / "docs")]
        result = runner.invoke(app, arguments, input=said)
        assert result.exit_code == 0
        question = "Overwrite" if before else "Save to"
        assert f"The document is not complete. {question}" in flat(result.output)
        expected = "# How-to\nDo th" if said.startswith("y") else before
        assert (path.read_text() if path.exists() else None) == expected

    def test_existing_doc_found_triggers_update_mode(
        self, tmp_path: Path, mocker
    ) -> None:
        """Test that existing doc triggers UPDATE mode."""
        source_file = tmp_path / "existing.py"
        source_file.write_text("class Model: pass")

        output_dir = tmp_path / "docs"
        tutorial_dir = output_dir / "tutorial"
        tutorial_dir.mkdir(parents=True)
        doc_path = tutorial_dir / "existing.md"
        doc_path.write_text("# Old Tutorial\nOldContent")

        mock_service = mocker.patch(
            "devtool.commands.docgen.get_generation_service"
        ).return_value
        mock_service.docgen_stream.return_value = answer(
            "# Updated Tutorial\nNew content"
        )

        result = runner.invoke(
            app,
            [
                "docgen",
                str(source_file),
                "--type",
                "tutorial",
                "--output-dir",
                str(output_dir),
            ],
            input="y\n\n",  # confirm save + accept default path
        )

        assert result.exit_code == 0
        assert "UPDATE" in result.output or "update" in result.output

    def test_leaves_a_document_alone_that_it_cannot_read(
        self, tmp_path: Path, mocker
    ) -> None:
        """An unreadable document is not a new one: saving would destroy it."""
        source_file = tmp_path / "existing.py"
        source_file.write_text("class Model: pass")
        doc_path = tmp_path / "docs" / "tutorial" / "existing.md"
        doc_path.parent.mkdir(parents=True)
        doc_path.write_bytes(b"R\xe9sum\xe9")  # Latin-1
        service = mocker.patch(
            "devtool.commands.docgen.get_generation_service"
        ).return_value

        result = runner.invoke(
            app, ["docgen", str(source_file), "--type", "tutorial"], input="y\n\n"
        )

        assert result.exit_code == 1
        assert "Error reading" in result.output
        assert doc_path.read_bytes() == b"R\xe9sum\xe9"
        service.docgen_stream.assert_not_called()

    def test_complete_mode_no_type_flag_runs_all_four_types(
        self, tmp_path: Path, mocker
    ) -> None:
        """Test that omitting --type runs Complete Mode with all four Diataxis types."""
        source_file = tmp_path / "app.py"
        source_file.write_text("def main(): pass")

        # Mock run_single_docgen to return results for each type
        mock_run_single = mocker.patch("devtool.commands.docgen.run_single_docgen")
        mock_run_single.side_effect = [
            {"type": "Tutorial", "path": "docs/tutorial/app.md", "status": "created"},
            {"type": "How-to Guide", "path": "docs/howto/app.md", "status": "created"},
            {
                "type": "Reference",
                "path": "docs/reference/app.md",
                "status": "created",
            },
            {
                "type": "Explanation",
                "path": "docs/explanation/app.md",
                "status": "created",
            },
        ]

        result = runner.invoke(
            app,
            ["docgen", str(source_file)],  # No --type flag
        )

        assert result.exit_code == 0
        assert "Complete Mode" in result.output
        assert "Summary" in result.output or "Table" in result.output

    def test_complete_mode_shows_summary_table(self, tmp_path: Path, mocker) -> None:
        """Test that Complete Mode displays summary table with all types and statuses."""
        source_file = tmp_path / "lib.py"
        source_file.write_text("# library code")

        mock_run_single = mocker.patch("devtool.commands.docgen.run_single_docgen")
        mock_run_single.side_effect = [
            {"type": "Tutorial", "path": "docs/tutorial/lib.md", "status": "created"},
            {"type": "How-to Guide", "path": "docs/howto/lib.md", "status": "created"},
            {
                "type": "Reference",
                "path": "docs/reference/lib.md",
                "status": "created",
            },
            {
                "type": "Explanation",
                "path": "docs/explanation/lib.md",
                "status": "created",
            },
        ]

        result = runner.invoke(
            app,
            ["docgen", str(source_file)],
        )

        assert result.exit_code == 0
        # Table should contain all four types
        assert "Tutorial" in result.output
        assert "How-to Guide" in result.output
        assert "Reference" in result.output
        assert "Explanation" in result.output

    def test_file_read_error_exits_1(self, tmp_path: Path) -> None:
        """Test that file read error exits with code 1."""
        source_file = tmp_path / "unreadable.py"
        source_file.write_text("content")

        read_bytes = Path.read_bytes

        def _read_bytes(path: Path) -> bytes:
            if path.name == source_file.name:
                raise PermissionError("denied")
            return read_bytes(path)

        with patch.object(Path, "read_bytes", _read_bytes):
            result = runner.invoke(
                app,
                ["docgen", str(source_file), "--type", "tutorial"],
            )

        assert result.exit_code == 1
        assert "Error reading" in result.output

    def test_empty_llm_response_exits_1(self, tmp_path: Path, mocker) -> None:
        """Test that empty LLM response exits with code 1."""
        source_file = tmp_path / "empty_response.py"
        source_file.write_text("code here")

        service = GenerationService(lambda purpose: FakeLanguageModel("m", ""))
        mocker.patch(
            "devtool.commands.docgen.get_generation_service", return_value=service
        )

        result = runner.invoke(
            app,
            ["docgen", str(source_file), "--type", "tutorial"],
        )

        assert result.exit_code == 1
        assert "m returned an empty answer." in result.output

    def test_file_save_error_exits_1(self, tmp_path: Path, mocker) -> None:
        """Test that file save error exits with code 1."""
        source_file = tmp_path / "save_error.py"
        source_file.write_text("def func(): pass")

        output_dir = tmp_path / "readonly_docs"
        output_dir.mkdir()

        mock_service = mocker.patch(
            "devtool.commands.docgen.get_generation_service"
        ).return_value
        mock_service.docgen_stream.return_value = answer("# Tutorial\nContent")

        with patch.object(
            Path, "write_text", side_effect=PermissionError("write denied")
        ):
            result = runner.invoke(
                app,
                [
                    "docgen",
                    str(source_file),
                    "--type",
                    "tutorial",
                    "--output-dir",
                    str(output_dir),
                ],
                input="y\n\n",  # confirm save + accept default path
            )

        assert result.exit_code == 1
        assert "Error" in result.output or "saving" in result.output

    def test_context_hint_passed_to_ollama(self, tmp_path: Path, mocker) -> None:
        """Test that --context hint is passed to the generation service."""
        source_file = tmp_path / "service.py"
        source_file.write_text("class Service: pass")

        mock_service = mocker.patch(
            "devtool.commands.docgen.get_generation_service"
        ).return_value
        mock_service.docgen_stream.return_value = answer("# Reference\nAPI Reference")

        result = runner.invoke(
            app,
            [
                "docgen",
                str(source_file),
                "--type",
                "reference",
                "--context",
                "Payment processing library",
            ],
            input="y\n\n",  # confirm save + accept default path
        )

        assert result.exit_code == 0
        # Verify context_hint was passed
        call_args = mock_service.docgen_stream.call_args
        assert call_args is not None
        assert call_args.kwargs.get("context_hint") == "Payment processing library"

    @pytest.mark.parametrize(
        ("status", "exit_code"),
        [("created", 0), ("error", 1), ("save error", 1)],
    )
    def test_the_exit_code_of_complete_mode_tells_if_one_failed(
        self, tmp_path: Path, mocker, status: str, exit_code: int
    ) -> None:
        """Test that the summary is shown in every case."""
        source_file = tmp_path / "lib.py"
        source_file.write_text("x = 1")
        done = {"type": "Any", "path": "docs/any.md", "status": "updated"}
        run = mocker.patch(
            "devtool.commands.docgen.run_single_docgen",
            side_effect=[done, {**done, "status": status}, done, done],
        )
        result = runner.invoke(app, ["docgen", str(source_file)])
        assert result.exit_code == exit_code
        assert run.call_count == 4
        assert "Summary" in result.output
