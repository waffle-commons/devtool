"""Tests for devtool.commands.pre_review — review command."""

from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from devtool.config import Config
from devtool.errors import EmptyAnswerError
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


def _make_gen_service_mock(review="Review: looks good"):
    mock_svc = MagicMock()
    mock_svc.pre_review_stream.return_value = answer(review)
    return mock_svc


class TestPreReviewCommand:
    def test_no_diff_found(self, mock_git):
        mock_git.get_branch_diff.return_value = (None, "main")
        with patch("devtool.commands.pre_review.git_utils", mock_git):
            result = runner.invoke(app, ["review"])
        assert result.exit_code == 1
        assert "Error" in result.output or "Failed" in result.output

    def test_empty_diff(self, mock_git):
        mock_git.get_branch_diff.return_value = ("", "main")
        with patch("devtool.commands.pre_review.git_utils", mock_git):
            result = runner.invoke(app, ["review"])
        assert result.exit_code == 0
        assert "No differences" in result.output

    def test_successful_review(self, mock_git):
        mock_svc = _make_gen_service_mock("## Review\nLooks good, minor SOLID issue.")

        with (
            patch("devtool.commands.pre_review.git_utils", mock_git),
            patch(
                "devtool.commands.pre_review.get_generation_service",
                return_value=mock_svc,
            ),
            patch(
                "devtool.commands.pre_review.get_config", return_value=_make_config()
            ),
        ):
            result = runner.invoke(app, ["review"])

        assert result.exit_code == 0
        assert "Looks good, minor SOLID issue." in result.output
        assert "Review Complete" in result.output

    def test_compare_flag(self, mock_git):
        mock_svc = _make_gen_service_mock("Review done")

        with (
            patch("devtool.commands.pre_review.git_utils", mock_git),
            patch(
                "devtool.commands.pre_review.get_generation_service",
                return_value=mock_svc,
            ),
            patch(
                "devtool.commands.pre_review.get_config", return_value=_make_config()
            ),
        ):
            result = runner.invoke(app, ["review", "--compare", "develop"])

        assert result.exit_code == 0
        mock_git.get_branch_diff.assert_called_with("develop")

    def test_empty_response_exits_1(self, mock_git):
        mock_svc = _make_gen_service_mock()
        mock_svc.pre_review_stream.return_value = failing(EmptyAnswerError("No text."))

        with (
            patch("devtool.commands.pre_review.git_utils", mock_git),
            patch(
                "devtool.commands.pre_review.get_generation_service",
                return_value=mock_svc,
            ),
            patch(
                "devtool.commands.pre_review.get_config", return_value=_make_config()
            ),
        ):
            result = runner.invoke(app, ["review"])

        assert result.exit_code == 1
        assert "Empty answer" in result.output
        assert "Review Complete" not in result.output

    def test_fix_offers_the_patches_of_the_review(self, mock_git):
        mock_svc = _make_gen_service_mock("A patch")

        with (
            patch("devtool.commands.pre_review.git_utils", mock_git),
            patch(
                "devtool.commands.pre_review.get_generation_service",
                return_value=mock_svc,
            ),
            patch(
                "devtool.commands.pre_review.get_config", return_value=_make_config()
            ),
            patch("devtool.fix_ui.review_and_apply_patches") as offer,
        ):
            result = runner.invoke(app, ["review", "--fix"])

        assert result.exit_code == 0
        assert mock_svc.pre_review_stream.call_args.kwargs["fix_mode"] is True
        assert offer.call_args.args[0] == "A patch"
