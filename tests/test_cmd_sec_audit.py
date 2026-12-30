"""Tests for devtool.commands.sec_audit — sec-audit command."""

from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from devtool.config import Config
from devtool.errors import EmptyAnswerError, ModelNotFoundError
from devtool.main import app

from .llm_fakes import answer, failing

runner = CliRunner()


def _make_config():
    return Config(
        ollama_endpoint="http://test:11434",
        ollama_model="test-model",
        show_thoughts=False,
        request_timeout=10,
    )


def _make_gen_service_mock(report="NO_VULNERABILITIES_FOUND"):
    mock_svc = MagicMock()
    mock_svc.sec_audit_stream.return_value = answer(report)
    return mock_svc


class TestSecAuditCommand:
    def test_staged_no_changes(self, mock_git):
        mock_git.has_staged_changes.return_value = False
        with patch("devtool.commands.sec_audit.git_utils", mock_git):
            result = runner.invoke(app, ["sec-audit", "--staged"])
        assert result.exit_code == 0
        assert "No staged changes" in result.output

    def test_no_vulnerabilities_exit_0(self, mock_git, tmp_path):
        mock_svc = _make_gen_service_mock("NO_VULNERABILITIES_FOUND")

        src = tmp_path / "safe.py"
        src.write_text("x = 1")

        with (
            patch("devtool.commands.sec_audit.git_utils", mock_git),
            patch(
                "devtool.commands.sec_audit.get_generation_service",
                return_value=mock_svc,
            ),
            patch("devtool.commands.sec_audit.get_config", return_value=_make_config()),
        ):
            result = runner.invoke(app, ["sec-audit", str(src)])

        assert result.exit_code == 0
        assert (
            "secure" in result.output.lower() or "No vulnerabilities" in result.output
        )

    def test_vulnerabilities_exit_1(self, mock_git, tmp_path):
        mock_svc = _make_gen_service_mock("[Critical] - SQL Injection in line 5")

        src = tmp_path / "vuln.py"
        src.write_text("query = f'SELECT * FROM users WHERE id={user_id}'")

        with (
            patch("devtool.commands.sec_audit.git_utils", mock_git),
            patch(
                "devtool.commands.sec_audit.get_generation_service",
                return_value=mock_svc,
            ),
            patch("devtool.commands.sec_audit.get_config", return_value=_make_config()),
        ):
            result = runner.invoke(app, ["sec-audit", str(src)])

        assert result.exit_code == 1
        assert "vulnerabilities detected" in result.output
        assert "SQL Injection in line 5" in result.output

    def test_nonexistent_path(self, mocker):
        with (
            patch("devtool.commands.sec_audit.get_config", return_value=_make_config()),
            patch(
                "devtool.commands.sec_audit.get_generation_service",
                return_value=MagicMock(),
            ),
        ):
            result = runner.invoke(app, ["sec-audit", "/tmp/nonexistent_file_xyz.py"])
        assert result.exit_code == 1
        assert "does not exist" in result.output

    def test_use_rag_calls_identify_external_then_fetch_rag(
        self, mock_git, mocker, tmp_path
    ):
        """Test: --use-rag → calls identify_external_calls, then fetches RAG context."""

        mock_svc = _make_gen_service_mock("NO_VULNERABILITIES_FOUND")
        # Mock identify_external_calls to return a list of function names
        mock_svc.identify_external_calls.return_value = [
            "sanitize_input",
            "validate_token",
        ]

        # Mock fetch_rag_context
        mock_fetch_rag = mocker.patch("devtool.commands.sec_audit.fetch_rag_context")
        mock_fetch_rag.return_value = "def sanitize_input(x): return x.strip()"

        src = tmp_path / "audit.py"
        src.write_text("result = sanitize_input(user_input)")

        with (
            patch("devtool.commands.sec_audit.git_utils", mock_git),
            patch(
                "devtool.commands.sec_audit.get_generation_service",
                return_value=mock_svc,
            ),
            patch("devtool.commands.sec_audit.get_config", return_value=_make_config()),
        ):
            runner.invoke(app, ["sec-audit", str(src), "--use-rag"])

        # Verify identify_external_calls was called
        mock_svc.identify_external_calls.assert_called_once()

        # Verify fetch_rag_context was called for each external call
        assert mock_fetch_rag.call_count == 2

        # Verify the queries contain the function names
        calls = mock_fetch_rag.call_args_list
        assert "sanitize_input" in calls[0][0][0]
        assert "validate_token" in calls[1][0][0]

        # Verify sec_audit_stream was called with rag_context
        assert mock_svc.sec_audit_stream.called
        call_kwargs = mock_svc.sec_audit_stream.call_args[1]
        assert call_kwargs["rag_context"] is not None

    def test_without_use_rag_does_not_call_identify_external(self, mock_git, tmp_path):
        """Test: without --use-rag → does not call identify_external_calls."""
        mock_svc = _make_gen_service_mock("NO_VULNERABILITIES_FOUND")

        src = tmp_path / "audit.py"
        src.write_text("x = 1")

        with (
            patch("devtool.commands.sec_audit.git_utils", mock_git),
            patch(
                "devtool.commands.sec_audit.get_generation_service",
                return_value=mock_svc,
            ),
            patch("devtool.commands.sec_audit.get_config", return_value=_make_config()),
        ):
            runner.invoke(app, ["sec-audit", str(src)])

        # Verify identify_external_calls was NOT called
        mock_svc.identify_external_calls.assert_not_called()

        # Verify sec_audit_stream was called with rag_context=None
        assert mock_svc.sec_audit_stream.called
        call_kwargs = mock_svc.sec_audit_stream.call_args[1]
        assert call_kwargs["rag_context"] is None

    def test_use_rag_empty_external_calls_skips_rag(self, mock_git, mocker, tmp_path):
        """Test: --use-rag with no external calls → skips RAG gracefully."""

        mock_svc = _make_gen_service_mock("NO_VULNERABILITIES_FOUND")
        # Mock identify_external_calls to return empty list
        mock_svc.identify_external_calls.return_value = []

        # Mock fetch_rag_context (should not be called)
        mock_fetch_rag = mocker.patch("devtool.commands.sec_audit.fetch_rag_context")

        src = tmp_path / "audit.py"
        src.write_text("x = 1")

        with (
            patch("devtool.commands.sec_audit.git_utils", mock_git),
            patch(
                "devtool.commands.sec_audit.get_generation_service",
                return_value=mock_svc,
            ),
            patch("devtool.commands.sec_audit.get_config", return_value=_make_config()),
        ):
            runner.invoke(app, ["sec-audit", str(src), "--use-rag"])

        # Verify identify_external_calls was called
        mock_svc.identify_external_calls.assert_called_once()

        # Verify fetch_rag_context was NOT called (no external calls found)
        mock_fetch_rag.assert_not_called()

        # Verify sec_audit_stream was called with rag_context=None
        assert mock_svc.sec_audit_stream.called
        call_kwargs = mock_svc.sec_audit_stream.call_args[1]
        assert call_kwargs["rag_context"] is None


class TestVerdict:
    """The exit code is a security gate: only a clean report may give 0."""

    def _audit(self, tmp_path, events, *options, calls=()):
        src = tmp_path / "app.py"
        src.write_text("x = 1")
        mock_svc = MagicMock()
        mock_svc.sec_audit_stream.return_value = events
        mock_svc.identify_external_calls.side_effect = calls
        with (
            patch(
                "devtool.commands.sec_audit.get_generation_service",
                return_value=mock_svc,
            ),
            patch("devtool.commands.sec_audit.get_config", return_value=_make_config()),
        ):
            return runner.invoke(app, ["sec-audit", str(src), *options])

    @pytest.mark.parametrize(
        "report",
        [
            "NO_VULNERABILITIES_FOUND",
            "NO_VULNERABILIITIES_FOUND\n",  # what gemma3n:e4b really answers
            "**NO_VULNERABILITIES_FOUND**\n\nHigher-level checks passed too.",
            "The code follows best practices.\nNO_VULNERABILITIES_FOUND",
            "NO_VULNERABILITIES_FOUND\n\n- Critical: 0\n- High: 0\n- **Low**: none",
            "| Severity | Count |\n|---|---|\n| High | 0 |\n\nNO_VULNERABILITIES_FOUND",
            "[Critical] - None\n[High] - N/A\nNO_VULNERABILITIES_FOUND",
            "NO_VULNERABILITIES_FOUND\nHigh-level summary: it adds two numbers.",
            "NO_VULNERABILITIES_FOUND\nLow risk: no user input.",
        ],
    )
    def test_clean(self, tmp_path, report):
        result = self._audit(tmp_path, answer(report, thinking="[High] maybe?"))
        assert result.exit_code == 0
        assert "Code is secure" in result.output

    @pytest.mark.parametrize(
        "report",
        [
            "[High] - app.py:3 - SQL injection - Bind the parameters",
            "[High] - app.py:3 - see `# NO_VULNERABILITIES_FOUND` - Remove it",
            "NO_VULNERABILITIES_FOUND\n\n1. **Critical**: SQL injection",
            "[Severity (Low)] - app.py:1 - NO_VULNERABILITIES_FOUND is a lie - Fix",
            "- critical - app.py:3 - NO_VULNERABILITIES_FOUND",
            "[High] - 0.0.0.0:80 - Open to all - Bind\nNO_VULNERABILITIES_FOUND",
            "NO_VULNERABILITIES_FOUND\n| **Medium** | app.py | XSS |",
            "[High] app.py:3 SQL injection\nNO_VULNERABILITIES_FOUND",
            "I could not analyze this code.",
        ],
    )
    def test_not_clean(self, tmp_path, report):
        result = self._audit(tmp_path, answer(report))
        assert result.exit_code == 1
        assert "Code is secure" not in result.output

    def test_reasoning_does_not_count(self, tmp_path):
        thinking = "If it were safe I would answer NO_VULNERABILITIES_FOUND."
        result = self._audit(tmp_path, answer("SQL injection!", thinking=thinking))
        assert result.exit_code == 1
        assert "Code is secure" not in result.output

    def test_no_answer_is_no_verdict(self, tmp_path):
        result = self._audit(tmp_path, failing(EmptyAnswerError("No text.")))
        assert result.exit_code == 1
        assert "Empty answer" in result.output
        assert "vulnerabilities" not in result.output.lower()

    def test_the_audit_runs_even_if_the_first_pass_fails(self, tmp_path):
        result = self._audit(
            tmp_path,
            answer("NO_VULNERABILITIES_FOUND"),
            "--use-rag",
            calls=ModelNotFoundError("m-fast is missing."),
        )
        assert result.exit_code == 0
        assert "m-fast is missing." in result.output
        assert "could not be identified. Skipping RAG" in result.output

    def test_fix_offers_the_patches_of_the_report(self, tmp_path):
        report = "[High] - app.py:1 - SQL injection - Bind the parameters"
        with patch("devtool.fix_ui.review_and_apply_patches") as offer:
            result = self._audit(tmp_path, answer(report), "--fix")
        assert result.exit_code == 1
        assert offer.call_args.args[0] == report
