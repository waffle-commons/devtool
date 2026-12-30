"""use command — choose the models to use from now on (RFC 028 §5.1)."""

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from .. import container
from ..config import PURPOSES, Config, Selection
from ..config.loader import load_user_config
from ..config.model import Source
from ..config.selections import make_selection
from ..errors import CloudConsentRequired, ConfigError, DevtoolError
from ..services.routing import (
    SAVED,
    Route,
    amend,
    check_route,
    find_covered,
    refuse_foreign_names,
    resolve_route,
)
from ..utils.path_utils import find_repo_root
from ..utils.state_store import read_selection, write_selection
from ._checks import PLACES
from ._completion import complete_choice
from ._errors import handle_errors, show_warning
from ._options import show_config_warnings

console = Console()


@handle_errors
def use_cmd(
    choices: Optional[list[str]] = typer.Argument(
        None,
        metavar="NAME|PURPOSE=MODEL",
        help="A provider, profile, alias or model to use for everything except "
        "embedding. Or PURPOSE=MODEL for one of default, fast, coding, review and "
        "embedding.",
        show_default=False,
        autocompletion=complete_choice,
    ),
    here: bool = typer.Option(
        False, "--here", help="Only in this git repository, instead of everywhere."
    ),
    reset: bool = typer.Option(
        False, "--reset", help="Forget the choice: the config decides again."
    ),
) -> None:
    """Choose the models to use from now on, or show those in use."""
    repo = find_repo_root(Path.cwd()) if here else None
    if here and repo is None:
        raise ConfigError(
            "This folder is not in a git repository.",
            hint="Without --here, a choice applies everywhere.",
        )
    if reset and choices:
        raise ConfigError("--reset forgets the choice, so it takes no name.")
    source: Source = "repo" if repo else "global"
    decided: Iterable[str] = ()
    if reset:
        write_selection(Selection(source), repo)
        console.print("[green]✓ Forgotten.[/green]")
    elif choices:
        decided = _remember(make_selection(source, choices), repo)
        console.print("[green]✓ Saved.[/green]")
    container.apply_overrides()  # so that what was just written is read again

    show_config_warnings()
    origins = _show_routes(container.get_config())
    stronger = {origins[p] for p in decided if p in origins} - {SAVED[source]}
    if reset and not here:
        stronger = {SAVED["repo"]} & set(origins.values())
    if stronger:
        hint = ""
        if SAVED["repo"] in stronger:
            hint = (
                " `devtool use --reset --here` forgets the choice of this repository."
            )
        listed = " and ".join(sorted(stronger))
        show_warning(f"In this folder, something else comes first: {listed}.{hint}")


def _remember(asked: Selection, repo: Path | None) -> list[str]:
    """Save a choice once it is clear that it can work.

    Returns:
        The purposes that the user has just decided about.
    """
    config = container.get_config()
    if repo is None:
        user = load_user_config()
        refuse_foreign_names(asked, user, config)
        config = user
    before = read_selection(repo)
    chosen = amend(before, asked, config)
    # Only what is asked now has to work. An earlier choice may be broken, and like a
    # flag, there is nothing to undo yet.
    new = replace(amend(Selection("flags"), asked, config), source="flags")
    decided = find_covered(new, config)
    routes = [resolve_route(purpose, config, (new,)) for purpose in decided]
    _confirm_cloud(routes, before, config)
    write_selection(chosen, repo)
    return decided


def _confirm_cloud(routes: list[Route], before: Selection, config: Config) -> None:
    """Ask before work goes to the cloud, unless it was already chosen to go there.

    Raises:
        DevtoolError: If a route cannot work, or is forbidden whatever the user says.
        Exit: If the user refuses.
    """
    refusal = ""
    for route in routes:
        try:
            check_route(route, config)
        except CloudConsentRequired as error:
            refusal = error.hint
    new = [
        route
        for route in routes
        if route.locality == "cloud" and not _is_chosen(route, before, config)
    ]
    if not new:
        return
    purposes = ", ".join(route.purpose for route in new)
    hosts = " and ".join(dict.fromkeys(route.host for route in new))
    show_warning(f"Your code would leave this machine, for {hosts} ({purposes}).")
    if refusal:
        show_warning(f"Until you allow it, devtool refuses to send it. {refusal}")
    if not typer.confirm("Use it?"):
        console.print("Nothing has changed.")
        raise typer.Exit(code=1)


def _is_chosen(route: Route, before: Selection, config: Config) -> bool:
    """Tell whether an earlier choice sends this work to the same model."""
    try:
        earlier = resolve_route(route.purpose, config, (before,))
    except ConfigError:  # it names something that does not exist anymore
        return False
    return (earlier.label, earlier.origin) == (route.label, SAVED[before.source])


def _show_routes(config: Config) -> dict[str, str]:
    """Show the model of each purpose, then what prevents using them.

    Returns:
        What decides for each purpose that has a model.

    Raises:
        ConfigError: If the saved choices cannot be read.
    """
    table = Table(box=None, pad_edge=False, padding=(0, 3, 0, 0))
    for title in ("purpose", "model", "where", "set by"):
        table.add_column(title, header_style="dim", overflow="fold")
    container.get_selections()  # a file that is damaged stops everything
    origins: dict[str, str] = {}
    problems: dict[tuple[str, str], DevtoolError] = {}
    for purpose in PURPOSES:
        try:
            route = container.find_route(purpose)
        except ConfigError as error:
            problems.setdefault((error.title, error.message), error)
            table.add_row(purpose, "none")
            continue
        origins[purpose] = route.origin
        where = PLACES[route.locality]
        try:
            check_route(route, config)
        except DevtoolError as error:  # the first one of a provider explains the others
            problems.setdefault((error.title, route.provider.name), error)
            where += ", refused"
        table.add_row(purpose, Text(route.label, style="cyan"), where, route.origin)
    console.print()
    console.print(table)
    console.print()
    for problem in problems.values():
        show_warning(f"{problem.message} {problem.hint}".strip())
    return origins
