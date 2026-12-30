"""Tests for devtool.commands._errors — how commands report expected failures."""

import pytest
import typer
from typer.testing import CliRunner

from devtool.commands._errors import handle_errors, show_error, show_warning
from devtool.errors import DevtoolError, ModelNotFoundError
from devtool.main import app


@pytest.fixture
def printed(capsys):
    """Return what went to stdout and to stderr, without line breaks and borders."""

    def _read() -> tuple[str, str]:
        out, err = capsys.readouterr()
        return out, " ".join(err.translate({ord(c): " " for c in "│─╭╮╰╯"}).split())

    return _read


def test_shows_the_title_the_message_the_hint_and_the_source(printed):
    show_error(
        ModelNotFoundError(
            "m1 is missing.", hint="Run `x`.", provider_name="ollama", model="m1"
        )
    )
    out, err = printed()
    assert err == "✗ Model not found m1 is missing. → Run `x`. ollama · m1"
    assert out == ""


def test_shows_only_what_is_known(printed):
    show_error(DevtoolError("It broke."))
    assert printed()[1] == "✗ Error It broke."


def test_server_text_is_not_read_as_markup(printed):
    show_error(DevtoolError("unexpected [/INST] in [red]template", hint="[b]"))
    assert "unexpected [/INST] in [red]template → [b]" in printed()[1]


def test_control_characters_cannot_disguise_a_message(printed):
    """A repository chooses some names, and a server some texts."""
    hidden = "a\x1b[2Jb\x07\tc\u202ed"
    show_error(DevtoolError(hidden, hint=hidden, provider_name=hidden, model="m"))
    shown = printed()[1]
    assert shown == "✗ Error a�[2Jb� c�d → a�[2Jb� c�d a�[2Jb� c�d · m"
    show_warning(f"{hidden}\nsecond line")
    assert printed()[1] == "⚠ a�[2Jb� c�d second line"


class TestHandleErrors:
    def test_an_expected_failure_exits_with_1(self, printed):
        @handle_errors
        def command() -> None:
            raise DevtoolError("It broke.")

        with pytest.raises(typer.Exit) as caught:
            command()
        assert caught.value.exit_code == 1
        assert "It broke." in printed()[1]

    def test_a_bug_is_not_hidden(self):
        @handle_errors
        def command() -> None:
            raise ZeroDivisionError

        with pytest.raises(ZeroDivisionError):
            command()

    def test_a_normal_exit_keeps_its_code(self):
        @handle_errors
        def command() -> None:
            raise typer.Exit(code=3)

        with pytest.raises(typer.Exit) as caught:
            command()
        assert caught.value.exit_code == 3

    def test_arguments_and_options_still_work(self):
        cli = typer.Typer()

        @cli.command()
        @handle_errors
        def command(name: str, times: int = typer.Option(1, "--times")) -> None:
            """Say it."""
            typer.echo(name * times)

        runner = CliRunner()
        assert runner.invoke(cli, ["ab", "--times", "2"]).output == "abab\n"
        assert "Say it." in runner.invoke(cli, ["--help"]).output


@pytest.mark.parametrize("command", app.registered_commands, ids=lambda c: c.name)
def test_every_command_handles_errors(command):
    module = command.callback.__wrapped__.__globals__
    assert module["handle_errors"] is handle_errors
