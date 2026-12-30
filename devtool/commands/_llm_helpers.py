"""Steps shared by the commands that ask a model."""

import sys
import time
from collections.abc import Callable, Generator, Iterable, Mapping
from dataclasses import replace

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
from ..errors import ConfigError, ContextLengthExceededError, PlaceholderError
from ..interfaces import Completion, Cut, StreamEvent, Usage
from ..services.budget import INSTRUCTIONS, Budget, estimate_tokens, fit_payload
from ..services.egress_guard import Outgoing
from ..services.routing import Route, find_unused
from ..stream import StreamProcessor
from ..utils import bridge_usage
from ..view import ReviewRenderer
from ._errors import show_warning
from ._options import show_timings

PLACES = {"local": "", "lan": " (network)", "cloud": " ☁"}


def show_routes(console: Console, *purposes: str) -> None:
    """Show which model does each kind of work, and what chose it.

    Commands call this first: a route that cannot be used stops them before they change
    anything.

    Args:
        console: Where to print.
        purposes: What the command asks models for.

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
    rewritten: bool = True,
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
        rewritten: Whether the answer is a new version of these, and about as long.

    Raises:
        ContextLengthExceededError: If one of those leaves too little room for the rest.
    """
    sizes = {name: estimate_tokens(text or "") for name, text in (whole or {}).items()}
    longest = max(sizes, key=lambda name: sizes[name], default="")
    taken, needed = sizes.get(longest, 0), sum(map(estimate_tokens, texts))
    budget = get_budget(purpose, taken + needed)
    room = budget.room - taken
    if needed > room and room < budget.room // 4:
        route = get_route(purpose)
        is_cut = rewritten and 0 < (route.options.max_output_tokens or 0) < taken
        limit, advice = explain_window(budget, purpose, with_output=is_cut)
        as_whole = " to be rewritten as a whole" if rewritten else ""
        raise ContextLengthExceededError(
            f"{longest} is too long{as_whole}: it takes about {taken:,} tokens, and "
            f"{limit} has room for {budget.room:,} in all.",
            provider_name=route.provider.name,
            model=route.model,
            hint=f"{advice[0].upper()}{advice[1:]}, or "
            + ("split the file." if rewritten else "make it shorter."),
        )
    shortened = fit_payload(texts, room)
    if shortened != [*texts]:
        sent, length = (sum(map(len, parts)) for parts in (shortened, texts))
        limit, advice = explain_window(budget, purpose)
        message = (
            f"{what} does not fit: {sent:,} of {length:,} characters are sent, because "
            f"of {limit}. To send more, {advice}."
        )
        console.print(Text(message, style="bold yellow"))
    return shortened


def explain_window(
    budget: Budget, purpose: str, *, with_output: bool = False
) -> tuple[str, str]:
    """Name the context window of *budget*, and say what helps if it is too small.

    Args:
        budget: What fits into a request.
        purpose: What the model is asked for.
        with_output: Whether the output limit is too low as well.
    """
    settings = "context_window" + (" and max_output_tokens" if with_output else "")
    settings += f" under [options.{purpose}]"
    size = f"context window of {budget.window:,} tokens"
    if budget.source == "setting":
        return f"a {size}", f"raise {settings}"
    if budget.source == "model":
        return "the context window of the model", "use a model with a larger one"
    label = get_route(purpose).label
    return (
        f"the {size} that devtool assumes for {label}",
        f"set {settings} if the model reads more",
    )


def introduce_bridges(routes: Iterable[Route]) -> None:
    """Explain, the first time, what a program that works on a plan of the user means."""
    bridge_usage.listen(show_warning)
    for route in routes:
        notice = bridge_usage.find_notice(route.provider)
        if notice:
            show_warning(notice)
            bridge_usage.remember_notice(route.provider)


def require_exact(purpose: str) -> None:
    """Refuse ``--fix`` if the model for *purpose* would not see the code as it is.

    Commands call this once they know which files they work on, because the folders around
    these can have rules of their own, and before they send anything.

    Raises:
        ConfigError: If names in the code are replaced.
    """
    route = get_route(purpose)
    if route.locality != "local" and get_config().privacy.anonymize:
        raise ConfigError(
            f"--fix does not work with anonymized code: the patches of {route.label} "
            "would contain placeholders.",
            hint="Leave out --fix, or the option or setting anonymize, or use a model on "
            "this machine.",
        )


def find_refused(
    purpose: str, documents: Mapping[str, str | None]
) -> dict[str, PlaceholderError]:
    """Return an error for each file that the model for *purpose* cannot update.

    That is one in which a name or a secret would be replaced on the way to the model.
    """
    route = get_route(purpose)
    if route.locality == "local":
        return {}
    return get_egress_guard().find_changes(documents, route.label)


def preflight(
    console: Console,
    purpose: str,
    texts: Mapping[str, str | None],
    *,
    documents: Mapping[str, str | None] | None = None,
    requests: int = 1,
    exact: bool = False,
) -> None:
    """Show what is about to leave this machine, and ask first if it is a lot.

    Commands call this as soon as they know what they send, and before a live display
    starts. For a model on this machine, it does nothing. The guard in front of the model
    applies the rules again, but it does not know that an answer goes into a file of the
    user. So nothing else keeps placeholders out of there.

    Args:
        console: Where to print.
        purpose: What the model is asked for.
        texts: What each text is, for the messages, and the text itself.
        documents: The files that the model updates, and what is in them. If there are
            several, each has a request of its own, together with all *texts*.
        requests: How many requests there are.
        exact: Whether the answer has to fit the code as it is, as for ``--fix``.

    Raises:
        ConfigError: If it has to, but names in the code are replaced.
        PolicyError: If something may not be sent, or if a file cannot be updated.
        typer.Exit: If the user does not want to send it.
    """
    route = get_route(purpose)
    if route.locality == "local" or not requests:
        return
    if exact:
        require_exact(purpose)
    guard, files = get_egress_guard(), documents or {}
    outgoing = guard.screen(
        {**texts, **files}, route.label, requests=requests, exact=exact
    )
    refused = find_refused(purpose, files)
    if refused:
        raise next(iter(refused.values()))
    outgoing = replace(outgoing, once=frozenset(files), added=INSTRUCTIONS)
    console.print(_describe(route, outgoing))
    _ask_first(console, route, outgoing)


def ask_beforehand(console: Console, purpose: str, why: str, tokens: int) -> None:
    """Ask about a large text before the work that it takes to make it.

    Args:
        console: Where to print.
        purpose: What the model is asked for.
        why: What the text is for, as a sentence.
        tokens: About how many it will have. The model gets no more than it can read.

    Raises:
        ConfirmationRequired: If nobody can be asked.
        typer.Exit: If the user does not want to send it.
    """
    route = get_route(purpose)
    if route.locality == "local":
        return
    tokens = min(tokens, get_budget(purpose, tokens).room)
    outgoing = Outgoing({}, added=tokens + INSTRUCTIONS)
    if get_egress_guard().needs_confirmation(outgoing):
        console.print(Text(why, style="blue"))
        _ask_first(console, route, outgoing)


def _ask_first(console: Console, route: Route, outgoing: Outgoing) -> None:
    """Let the user decide about a large text."""
    guard = get_egress_guard()
    if not guard.needs_confirmation(outgoing):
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
    size = outgoing.size
    details = [f"{size / 1000:,.1f} KB" if size >= 1000 else f"{size} B"]
    if outgoing.requests > 1:
        details[0] += f" in {outgoing.requests} requests"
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


def show_answer(
    events: Iterable[StreamEvent], console: Console, purpose: str
) -> Completion:
    """Show an answer while it streams, then return it. It may be cut."""
    renderer = ReviewRenderer(get_config(), console)
    started = time.monotonic()
    try:
        shown = renderer.render_live_stream(StreamProcessor().process(events))
    finally:
        if isinstance(events, Generator):  # the user may stop it while it is drawn
            events.close()
    seconds = time.monotonic() - started
    renderer.end_line()
    answer = Completion(shown.final, shown.thinking, shown.usage, shown.stop_reason)
    if answer.cut:
        warn_about_cut("The answer stops here because it", answer.cut, purpose)
    show_usage(console, purpose, answer.usage, seconds)
    return answer


def render_answer(events: Iterable[StreamEvent], console: Console, purpose: str) -> str:
    """Show an answer while it streams, then return it without its reasoning."""
    return show_answer(events, console, purpose).text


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


def warn_about_cut(what: str, cut: Cut, purpose: str) -> None:
    """Say why *what* is not complete, and what the user can do about it."""
    show_warning(f"{what} {cut.cause}. {cut.advice.format(purpose=purpose)}")
