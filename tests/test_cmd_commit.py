"""Tests for devtool.commands.commit — commit command."""

from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from devtool.errors import EmptyAnswerError
from devtool.interfaces import CUTS, Completion
from devtool.main import app

from .terminal import flat

runner = CliRunner()


def _make_gen_service_mock(commit_msg="feat: add new feature", stop_reason="end"):
    """Create a mock GenerationService."""
    mock_svc = MagicMock()
    message = Completion(commit_msg, stop_reason=stop_reason)
    mock_svc.generate_commit_message.return_value = message
    return mock_svc


class TestCommitCommand:
    def test_no_staged_changes(self, mock_git):
        mock_git.has_staged_changes.return_value = False
        with patch("devtool.commands.commit.git_utils", mock_git):
            result = runner.invoke(app, ["commit"])
        assert result.exit_code == 1
        assert "No staged changes" in result.output

    def test_empty_diff(self, mock_git):
        mock_git.get_staged_diff.return_value = ""
        with patch("devtool.commands.commit.git_utils", mock_git):
            result = runner.invoke(app, ["commit"])
        # Empty diff should fail
        assert result.exit_code == 1

    def test_successful_generation_abort(self, mock_git):
        mock_svc = _make_gen_service_mock()
        with (
            patch("devtool.commands.commit.git_utils", mock_git),
            patch(
                "devtool.commands.commit.get_generation_service", return_value=mock_svc
            ),
        ):
            result = runner.invoke(app, ["commit"], input="N\n")
        assert result.exit_code == 0
        assert "feat: add new feature" in result.output
        assert "Commit aborted" in result.output

    def test_successful_generation_accept(self, mock_git):
        mock_svc = _make_gen_service_mock()
        with (
            patch("devtool.commands.commit.git_utils", mock_git),
            patch(
                "devtool.commands.commit.get_generation_service", return_value=mock_svc
            ),
        ):
            result = runner.invoke(app, ["commit"], input="y\n")
        assert result.exit_code == 0
        assert "Commit applied successfully" in result.output

    @pytest.mark.parametrize("reason", ["content_filter", "error", "window"])
    def test_another_reason_for_a_cut_message_is_named(self, mock_git, reason):
        mock_svc = _make_gen_service_mock("feat: add a", stop_reason=reason)
        with (
            patch("devtool.commands.commit.git_utils", mock_git),
            patch(
                "devtool.commands.commit.get_generation_service", return_value=mock_svc
            ),
        ):
            result = runner.invoke(app, ["commit"], input="N\n")
        cause = CUTS[reason].cause
        assert f"The message stops here because it {cause}." in flat(result.stderr)
        assert "[options.fast]" not in result.stderr

    @pytest.mark.parametrize(("reason", "warned"), [("length", True), ("end", False)])
    def test_a_message_that_was_cut_is_reported(self, mock_git, reason, warned):
        mock_svc = _make_gen_service_mock("feat: add a", stop_reason=reason)
        with (
            patch("devtool.commands.commit.git_utils", mock_git),
            patch(
                "devtool.commands.commit.get_generation_service", return_value=mock_svc
            ),
        ):
            result = runner.invoke(app, ["commit"], input="N\n")
        assert "feat: add a" in result.stdout
        assert ("reached the output limit" in result.stderr) is warned
        assert ("[options.fast]" in result.stderr) is warned

    def test_a_failure_shows_its_hint_and_commits_nothing(self, mock_git):
        mock_svc = _make_gen_service_mock()
        mock_svc.generate_commit_message.side_effect = EmptyAnswerError(
            "m1 reached its limit.", hint="Raise num_predict_fast."
        )
        with (
            patch("devtool.commands.commit.git_utils", mock_git),
            patch(
                "devtool.commands.commit.get_generation_service", return_value=mock_svc
            ),
        ):
            result = runner.invoke(app, ["commit"])
        assert result.exit_code == 1
        assert "m1 reached its limit." in result.output
        assert "→ Raise num_predict_fast." in result.output
        mock_git.apply_commit.assert_not_called()
