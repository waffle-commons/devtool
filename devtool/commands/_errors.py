"""How every command reports an expected failure (RFC 028 §4.2)."""

from functools import wraps
from typing import Callable

import typer
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from ..errors import DevtoolError
from ._suggestions import suggest_model

err_console = Console(stderr=True)


def make_visible(text: str) -> str:
    """Replace control characters: a repository could use them to disguise a message."""
    return "".join(
        char if char.isprintable() or char == "\n" else " " if char.isspace() else "�"
        for char in text
    )


def show_error(error: DevtoolError) -> None:
    """Print what went wrong, then what the user can do about it."""
    body = Text(make_visible(error.message))
    if error.hint:
        body.append(make_visible(f"\n→ {error.hint}"), style="yellow")
    source = " · ".join(filter(None, (error.provider_name, error.model)))
    err_console.print(
        Panel(
            body,
            title=Text(f"✗ {error.title}"),
            title_align="left",
            subtitle=Text(make_visible(source)) if source else None,
            subtitle_align="right",
            border_style="red",
        )
    )


def show_warning(message: str) -> None:
    """Print something that the user should know, but that stops nothing."""
    err_console.print(Text(f"⚠ {make_visible(message)}", style="yellow"))


def show_detail(message: str) -> None:
    """Print something for those who look for the cause of a problem."""
    err_console.print(Text(make_visible(message), style="dim"))


def handle_errors[**P](command: Callable[P, None]) -> Callable[P, None]:
    """Make a command show an expected failure and exit with 1, without a traceback."""

    @wraps(command)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:
        try:
            command(*args, **kwargs)
        except DevtoolError as error:
            suggest_model(error)
            show_error(error)
            raise typer.Exit(code=1) from None

    return wrapper
