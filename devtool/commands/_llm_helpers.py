"""Steps shared by the commands that ask a model."""

import sys
import time
from collections.abc import Callable, Iterable, Mapping

import typer
from rich.console import Console
from rich.markup import escape
from rich.text import Text

from ..container import (
    confirm_egress,
    get_budget,
    get_config,
    get_egress_guard,
    get_embedding_model,
    get_language_model,
    get_route,
    get_selections,
)
from ..errors import ConfigError, ContextLengthExceededError
from ..interfaces import Completion, StreamEvent, Usage
from ..services.budget import INSTRUCTIONS, estimate_tokens, fit_payload
from ..services.egress_guard import Outgoing
from ..services.routing import Route, find_unused
from ..stream import StreamProcessor
from ..utils import bridge_usage
from ..view import ReviewRenderer
from ._errors import show_warning
from ._options import show_timings

PLACES = {"local": "", "lan": " (network)", "cloud": " ☁"}


def show_routes(console: Console, *purposes: str, exact: bool = False) -> None:
    """Show which model does each kind of work, and what chose it.

    Commands call this first: a route that cannot be used stops them before they change
    anything.

    Args:
        console: Where to print.
        purposes: What the command asks models for.
        exact: Whether the answer has to fit the code as it is, as for ``--fix``.

    Raises:
        DevtoolError: If a route cannot be used, or if the privacy rules forbid it.
    """
    routes = [get_route(purpose) for purpose in purposes]
    for flag in find_unused(get_selections()[0], purposes, get_config()):
        listed = " and ".join(purposes)
        show_warning(f"{flag} changes nothing here: this command uses {listed}.")
    for route in routes:
        line = Text(f"{route.purpose} → {route.label}", style="cyan")
        line.append(PLACES[route.locality])
        line.append(" auto-routed" if route.is_auto_routed else "")
        line.append(f" ({route.origin})", style="dim")
        console.print(line)
    introduce_bridges(routes)
    if exact and get_config().privacy.anonymize:
        leaving = [route.label for route in routes if route.locality != "local"]
        if leaving:
            raise ConfigError(
                f"--fix does not work with anonymized code: the patches of {leaving[0]} "
                "would contain placeholders.",
                hint="Leave out --fix, or the option or setting anonymize, or use a "
                "model on this machine.",
            )
    for purpose in purposes:  # a missing API key shows now, not after an hour of work
        if purpose == "embedding":
            get_embedding_model()
        else:
            get_language_model(purpose)


def fit(
    console: Console,
    purpose: str,
    what: str,
    *texts: str,
    whole: Mapping[str, str | None] | None = None,
) -> list[str]:
    """Shorten texts so that the model can read them all, and say so.

    Args:
        console: Where to print.
        purpose: What the model is asked for.
        what: The name of the first text, for the message.
        texts: What will be sent. The first one gets the most room.
        whole: Texts that go with them and must not be shortened, by name: if a model
            rewrites a document of which it only saw the start, the rest is lost. If there
            are several, each has a request of its own.

    Raises:
        ContextLengthExceededError: If one of those leaves too little room for the rest.
    """
    sizes = {name: estimate_tokens(text or "") for name, text in (whole or {}).items()}
    longest = max(sizes, key=lambda name: sizes[name], default="")
    taken, needed = sizes.get(longest, 0), sum(map(estimate_tokens, texts))
    budget = get_budget(purpose, taken + needed)
    room = budget.room - taken
    limit = f"a context window of {budget.window:,} tokens"
    setting = f"context_window under [options.{purpose}]"
    if needed > room and room < budget.room // 4:
        route = get_route(purpose)
        raise ContextLengthExceededError(
            f"{longest} is too long to be rewritten as a whole: it takes about "
            f"{taken:,} tokens, and {limit} has room for {budget.room:,} in all.",
            provider_name=route.provider.name,
            model=route.model,
            hint=f"Raise {setting}, use a model with a larger window, or split the file.",
        )
    shortened = fit_payload(texts, room)
    if shortened != [*texts]:
        sent, length = (sum(map(len, parts)) for parts in (shortened, texts))
        message = (
            f"{what} does not fit: {sent:,} of {length:,} characters are sent, because "
            f"of {limit}. To send more, raise {setting}."
        )
        console.print(Text(message, style="bold yellow"))
    return shortened


def introduce_bridges(routes: Iterable[Route]) -> None:
    """Explain, the first time, what a program that works on a plan of the user means."""
    bridge_usage.listen(show_warning)
    for route in routes:
        notice = bridge_usage.find_notice(route.provider)
        if notice:
            show_warning(notice)
            bridge_usage.remember_notice(route.provider)


def preflight(
    console: Console,
    purpose: str,
    texts: Mapping[str, str | None],
    *,
    requests: int = 1,
    exact: bool = False,
) -> None:
    """Show what is about to leave this machine, and ask first if it is a lot.

    Commands call this as soon as they know what they send, and before a live display
    starts. For a model on this machine, it does nothing. The guard in front of the model
    applies the same rules again: this is for the user, not for safety.

    Args:
        console: Where to print.
        purpose: What the model is asked for.
        texts: What each text is, for the messages, and the text itself.
        requests: How often they are sent.
        exact: See ``show_routes``.

    Raises:
        PolicyError: If the texts may not be sent.
        typer.Exit: If the user does not want to send them.
    """
    route = get_route(purpose)
    if route.locality == "local":
        return
    guard = get_egress_guard()
    outgoing = guard.screen(texts, route.label, requests=requests, exact=exact)
    console.print(_describe(route, outgoing))
    if not guard.needs_confirmation(outgoing, INSTRUCTIONS):
        return
    if not _can_ask():
        raise guard.ask_for_consent(outgoing, route.label)
    if not typer.confirm(f"Send about {outgoing.tokens:,} tokens to {route.label}?"):
        console.print("[yellow]Nothing was sent.[/yellow]")
        raise typer.Exit(code=1)
    confirm_egress()


def _can_ask() -> bool:
    return sys.stdin.isatty()


def _describe(route: Route, outgoing: Outgoing) -> Text:
    """Say in one line what goes where."""
    times = f"{outgoing.requests} × " if outgoing.requests > 1 else ""
    size = outgoing.size
    details = [f"{times}{size / 1000:,.1f} KB" if size >= 1000 else f"{times}{size} B"]
    left_out = f"{outgoing.secrets} secret{'s' if outgoing.secrets > 1 else ''} removed"
    details.append(left_out if outgoing.secrets else "secrets ✓")
    if outgoing.anonymized:
        details.append("anonymized")
    is_in_cloud = route.locality == "cloud"
    line = Text("☁ " if is_in_cloud else "", style="cyan")
    line.append(f"{route.purpose} → {route.label}")
    line.append("" if is_in_cloud else PLACES[route.locality])
    return line.append(f" · {' · '.join(details)}")


def model_label(purpose: str) -> str:
    """Return the name of the model for *purpose*, safe to print with markup."""
    return escape(get_route(purpose).label)


def render_answer(events: Iterable[StreamEvent], console: Console, purpose: str) -> str:
    """Show an answer while it streams, then return it without its reasoning."""
    renderer = ReviewRenderer(get_config(), console)
    started = time.monotonic()
    answer = renderer.render_live_stream(StreamProcessor().process(events))
    seconds = time.monotonic() - started
    renderer.end_line()
    if answer.stop_reason == "length":
        warn_about_limit("The answer stops here because it", purpose)
    show_usage(console, purpose, answer.usage, seconds)
    return answer.final


def wait_for_answer(
    console: Console, purpose: str, what_for: str, ask: Callable[[], Completion]
) -> Completion:
    """Show that a model works, until its whole answer is there.

    Args:
        console: Where to print.
        purpose: What the model is asked for.
        what_for: The end of the sentence "Waiting for the model to …".
        ask: Returns the answer.
    """
    started = time.monotonic()
    message = f"[dim]Waiting for the model to {what_for}...[/dim]"
    with console.status(message, spinner="dots"):
        answer = ask()
    show_usage(console, purpose, answer.usage, time.monotonic() - started)
    return answer


def show_usage(
    console: Console, purpose: str, usage: Usage | None, seconds: float
) -> None:
    """Show how many tokens an answer took, if the provider says so, and how long.

    With ``--verbose``, the details of each request follow.
    """
    parts = [get_route(purpose).label]
    if usage:
        parts.append(
            f"{_shorten(usage.input_tokens)} in / {_shorten(usage.output_tokens)} out"
        )
    parts.append(f"{seconds:.1f}s")
    console.print(Text(" · ".join(parts), style="dim"))
    show_timings()


def _shorten(count: int) -> str:
    return f"{count / 1000:.1f}k" if count >= 1000 else str(count)


def warn_about_limit(what: str, purpose: str) -> None:
    """Say that *what* reached the output limit, and where to raise it."""
    show_warning(
        f"{what} reached the output limit. To raise it, set max_output_tokens under "
        f"[options.{purpose}] in .devtool.toml."
    )
