"""Steps shared by the commands that ask a model."""

from collections.abc import Iterable

from rich.console import Console
from rich.markup import escape
from rich.text import Text

from ..container import (
    get_config,
    get_embedding_model,
    get_language_model,
    get_route,
    get_selections,
)
from ..interfaces import StreamEvent
from ..services.routing import find_unused
from ..stream import StreamProcessor
from ..view import ReviewRenderer
from ._errors import show_warning

PLACES = {"local": "", "lan": " (network)", "cloud": " ☁"}


def show_routes(console: Console, *purposes: str, scanned: bool = False) -> None:
    """Show which model does each kind of work, and what chose it.

    Commands call this first: a route that cannot be used stops them before they change
    anything.

    Args:
        console: Where to print.
        purposes: What the command asks models for.
        scanned: Whether the command looks for secrets in what it sends.

    Raises:
        DevtoolError: If a route cannot be used, or if the privacy rules forbid it.
    """
    routes = [get_route(purpose) for purpose in purposes]
    for flag in find_unused(get_selections()[0], purposes, get_config()):
        listed = " and ".join(purposes)
        show_warning(f"{flag} changes nothing here: this command uses {listed}.")
    for route in routes:
        line = Text(f"{route.purpose} → {route.label}", style="cyan")
        line.append(PLACES[route.provider.locality])
        line.append(f" ({route.origin})", style="dim")
        console.print(line)
    if any(route.provider.locality == "cloud" for route in routes) and not scanned:
        show_warning(
            "What this command sends leaves your machine, and this version does not look "
            "for secrets in it first."
        )
    for purpose in purposes:  # a missing API key shows now, not after an hour of work
        if purpose == "embedding":
            get_embedding_model()
        else:
            get_language_model(purpose)


def model_label(purpose: str) -> str:
    """Return the name of the model for *purpose*, safe to print with markup."""
    return escape(get_route(purpose).label)


def render_answer(events: Iterable[StreamEvent], console: Console, purpose: str) -> str:
    """Show an answer while it streams, then return it without its reasoning."""
    renderer = ReviewRenderer(get_config(), console)
    answer = renderer.render_live_stream(StreamProcessor().process(events))
    if answer.stop_reason == "length":
        renderer.end_line()
        warn_about_limit("The answer stops here because it", purpose)
    return answer.final


def warn_about_limit(what: str, purpose: str) -> None:
    """Say that *what* reached the output limit, and where to raise it."""
    show_warning(
        f"{what} reached the output limit. To raise it, set max_output_tokens under "
        f"[options.{purpose}] in .devtool.toml."
    )
