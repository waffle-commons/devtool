"""providers commands — see, test and find the places where models run (RFC 028 §8)."""

import time
from collections.abc import Iterator, Sequence
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from .. import container
from ..config import ProviderConfig
from ..config.additions import describe_servers, extend_user_file
from ..config.files import user_config_path
from ..config.loader import load_user_config
from ..config.providers import PRESETS, SERVED_MODEL
from ..config.references import find_provider
from ..errors import ConfigError, DevtoolError, PolicyError
from ..interfaces import Completion, StreamEvent
from ..services.diagnosis import (
    Finding,
    is_missing,
    judge_failure,
    judge_models,
    judge_privacy,
)
from ..services.generation_service import TEST_QUESTION
from ..services.routing import Route
from ..utils.discovery import find_servers, list_ports
from ..utils.path_utils import short_path
from ..utils.providers.catalog import tell_place, tell_presence
from ._checks import (
    PLACES,
    ask_for_models,
    find_obstacle,
    find_routes,
    list_own,
    list_used,
    show_finding,
)
from ._completion import complete_provider
from ._errors import handle_errors, show_warning
from ._llm_helpers import introduce_bridges, preflight, show_usage, wait_for_answer
from ._options import show_config_warnings, uses_models
from ._suggestions import suggest_model

app = typer.Typer(
    help="See, test and find the places where models run.", no_args_is_help=True
)
console = Console()

_ACCESS = {"local": "free", "api": "API key", "subscription": "subscription"}


# ── providers list ───────────────────────────────────────────────────────────


@app.command("list")
@handle_errors
def list_cmd(
    everything: bool = typer.Option(
        False, "--all", help="Also show those that work without being declared."
    ),
) -> None:
    """Show where models can run. This asks none of them."""
    show_config_warnings()
    config = container.get_config()
    shown = {provider.name: provider for provider in list_own(config)}
    own = [*shown]
    if everything:
        found = (config.provider(name) for name in PRESETS)
        shown |= {p.name: p for p in found if p and p.name not in own and not p.problem}

    table = Table(box=None, pad_edge=False, padding=(0, 2, 0, 0))
    for title in ("provider", "type", "where", "access", "state", "address"):
        table.add_column(title, header_style="dim", overflow="fold")
    reasons, are_presets_refused = [], False
    for name, provider in shown.items():
        obstacle = find_obstacle(provider, gets_code=True)
        if obstacle and name in own:
            reason = Finding.from_error(obstacle)
            reasons.append(f"{reason.text} {reason.advice}".strip())
        elif isinstance(obstacle, PolicyError):
            are_presets_refused = True
        table.add_row(
            Text(name, style="cyan"),
            provider.type,
            PLACES[provider.locality],
            _ACCESS[provider.access_mode],
            _name_state(provider, obstacle),
            Text(tell_place(provider)),
        )
    console.print(table)
    console.print()
    for text in reasons:
        show_warning(text)
    if are_presets_refused:  # all for the same reason
        show_warning(judge_privacy(config).text)
    console.print(
        "[dim]“ready” means that nothing is missing in your settings. "
        "`devtool providers test NAME` asks the provider itself.[/dim]"
    )


def _name_state(provider: ProviderConfig, obstacle: DevtoolError | None) -> Text:
    if obstacle is None:
        return Text("ready", style="green")
    if isinstance(obstacle, PolicyError):
        return Text("not allowed", style="yellow")
    lacks_key = isinstance(obstacle, ConfigError) and not provider.problem
    return Text("no key" if lacks_key else "not usable", style="yellow")


# ── providers test ───────────────────────────────────────────────────────────


@app.command("test")
@uses_models()
def check_cmd(
    name: Optional[str] = typer.Argument(
        None,
        metavar="NAME",
        help="The provider to test. Without a name, devtool tests all that it uses.",
        show_default=False,
        autocompletion=complete_provider,
    ),
) -> None:
    """Find out whether a provider works, with a tiny question to it."""
    routes = find_routes()
    providers = list_used(routes)
    if name:
        providers = [find_provider(name, container.get_config())]
        routes = _choose_routes(providers[0], routes)
    works = bool(providers)
    for provider in providers:
        title = Text(provider.name, style="bold")
        title.append(f"  {tell_place(provider)}", style="dim")
        console.print(title)
        needed = [route for route in routes if route.provider.name == provider.name]
        for finding in _test(provider, needed):
            show_finding(console, finding)
            works = works and finding.mark != "wrong"
    if not works:
        raise typer.Exit(code=1)


def _choose_routes(provider: ProviderConfig, routes: list[Route]) -> list[Route]:
    """Return what to test: the models in use, or else those that the provider picks."""
    if provider.name in {route.provider.name for route in routes}:
        return routes
    picks = [
        purpose for purpose in ("fast", "embedding") if provider.model_for(purpose)
    ]
    if not picks:
        show_warning(
            f"{provider.name} has no model in your config, so none can be tested. To name "
            f"one, add -m {provider.name}/<model>."
        )
    container.apply_overrides(models=[f"{pick}={provider.name}" for pick in picks])
    return [container.find_route(pick) for pick in picks]


def _test(provider: ProviderConfig, routes: Sequence[Route]) -> Iterator[Finding]:
    """Test a provider step by step, and stop where the next steps cannot work."""
    obstacle = find_obstacle(provider, gets_code=True)
    if obstacle:
        yield Finding.from_error(obstacle)
        return
    to_try = list(routes)
    try:
        models = ask_for_models(provider)
    except DevtoolError as error:
        failure = judge_failure(provider, error)
        yield failure
        if failure.mark == "wrong":
            return
    else:
        count = f"{len(models)} model" + ("" if len(models) == 1 else "s")
        yield Finding("good", f"{tell_presence(provider)}, and has {count}.")
        yield from judge_models(routes, models)
        to_try = [route for route in routes if not is_missing(route, models)]
    writers = [route.purpose for route in to_try if route.purpose != "embedding"]
    if writers:  # "fast" has the smallest limits, so it is the quickest one
        yield _try_answer(provider, "fast" if "fast" in writers else writers[0])
    if len(writers) < len(to_try):
        yield _try_vectors()


def _try_answer(provider: ProviderConfig, purpose: str) -> Finding:
    """Let a model write a few letters, and tell what came."""
    events: list[StreamEvent] = []

    def _ask() -> Completion:
        events.extend(container.get_generation_service().try_out(purpose))
        return Completion.from_events(events)

    try:
        if provider.access_mode == "subscription":
            introduce_bridges([container.get_route(purpose)])
            show_warning("The next test is a question to the model. It uses your plan.")
        preflight(console, purpose, {"the question": TEST_QUESTION})
        wait_for_answer(console, purpose, "answer", _ask)
        model = container.get_language_model(purpose).info.model
    except DevtoolError as error:
        suggest_model(error)
        return Finding.from_error(error)
    who = "Its default model" if model == SERVED_MODEL else model
    seen = ", ".join(_list_features(events))
    return Finding("good", f"{who} writes answers" + (f" ({seen})." if seen else "."))


def _list_features(events: Sequence[StreamEvent]) -> list[str]:
    """List what an answer shows about the abilities of a provider."""
    kinds = [event.kind for event in events]
    shown = {
        "streaming": kinds.count("text") + kinds.count("thinking") > 1,
        "reasoning": "thinking" in kinds or "text_was_thinking" in kinds,
        "token counts": any(event.usage for event in events),
    }
    return [feature for feature, is_there in shown.items() if is_there]


def _try_vectors() -> Finding:
    """Let a model compute the embedding of a few letters."""
    started = time.monotonic()
    try:
        with console.status("[dim]Waiting for an embedding...[/dim]"):
            model = container.get_embedding_model()
            size = len(model.embed("OK"))
    except DevtoolError as error:
        suggest_model(error)
        return Finding.from_error(error)
    show_usage(console, "embedding", None, time.monotonic() - started)
    text = f"{model.info.model} computes embeddings ({size} numbers each)."
    return Finding("good", text)


# ── providers discover ───────────────────────────────────────────────────────


@app.command("discover")
@handle_errors
def discover_cmd(
    write: bool = typer.Option(
        False, "--write", help="Add what is new to your own config, after a question."
    ),
) -> None:
    """Find servers with models on this machine, and show how to use them.

    This looks at the usual ports of 127.0.0.1 only, and never at your network.
    """
    user = load_user_config()
    mine, new = list_own(user), []
    for server in find_servers():
        count = f"{len(server.models)} model" + ("" if len(server.models) == 1 else "s")
        text = f"{server.title} answers at {server.base_url}, with {count}."
        if server.is_one_of(mine):
            text += " You have it already."
        else:
            new.append(server)
        show_finding(console, Finding("good", text))
    if not new:
        ports = ", ".join(map(str, list_ports()))
        console.print(f"There is nothing to add. devtool looked at the ports {ports}.")
        return

    label, addition = short_path(user_config_path()), describe_servers(new, user)
    console.print(Text(f"\nTo use what is new, {label} needs:\n", style="bold"))
    console.print(Text(addition), soft_wrap=True)
    extend_user_file(addition)  # what cannot work is said before any question
    if not write:
        console.print("Add it yourself, or run `devtool providers discover --write`.")
        return
    if not typer.confirm(f"Add it to {label}?"):
        console.print("Nothing has changed.")
        raise typer.Exit(code=1)
    extend_user_file(addition).write()  # with what was changed in it since
    console.print("✓ Done. `devtool providers test NAME` tries one.", style="green")
