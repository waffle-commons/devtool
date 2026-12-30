"""models commands — the models that every provider has, and those that devtool runs."""

from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Optional

import typer
from rich.console import Console
from rich.measure import Measurement
from rich.table import Table
from rich.text import Text
from typer.core import TyperGroup

from .. import container
from ..config import ProviderConfig
from ..config.model_cache import find_model_cache
from ..config.references import find_provider
from ..errors import ConfigError, DevtoolError
from ..services.diagnosis import Finding, judge_failure, judge_models
from ..services.routing import Route
from ..utils.model_lists import read_lists
from ..utils.path_utils import short_path
from ..utils.providers.catalog import ListedModel, find_model, is_open_choice
from ..utils.providers.inprocess import describe, download, measure
from ._checks import (
    PLACES,
    ask_for_models,
    find_obstacle,
    find_routes,
    list_used,
    show_finding,
)
from ._completion import complete_provider
from ._errors import handle_errors
from ._options import show_config_warnings


class _NameOrCommand(TyperGroup):
    """Reads the word after ``models`` as a command if it is one, or else as a name."""

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        """Leave the name out if there is a command in its place.

        Without a command, options can also be behind the name.
        """
        is_command = bool(args) and args[0] in self.commands
        ctx.allow_interspersed_args = not is_command
        rest: list[str] = super().parse_args(ctx, ["", *args] if is_command else args)
        return rest

    def get_params(self, ctx: Any) -> list[Any]:
        """Leave the name out of the usage line of a command: it cannot be in front."""
        params: list[Any] = super().get_params(ctx)
        return params if ctx.command is self else []


app = typer.Typer(cls=_NameOrCommand)
console = Console()


@app.callback(invoke_without_command=True)
@handle_errors
def models_cmd(
    context: typer.Context,
    name: Optional[str] = typer.Argument(
        None,
        metavar="PROVIDER",
        help="Only show the models of this provider.",
        show_default=False,
        autocompletion=complete_provider,
    ),
    refresh: bool = typer.Option(
        False, "--refresh", help="Ask again, instead of showing the lists of last time."
    ),
) -> None:
    """Show the models that you can use, and where they run."""
    if context.invoked_subcommand:
        return
    show_config_warnings()
    config, routes = container.get_config(), find_routes()
    if name:
        providers = [find_provider(name, config)]
    else:
        used = {provider.name: provider for provider in list_used(routes)}
        providers = list({**config.providers, **used}.values())

    table = Table(box=None, pad_edge=False, padding=(0, 3, 0, 0))
    table.add_column("model", header_style="dim", no_wrap=True, overflow="fold")
    table.add_column("where", header_style="dim", no_wrap=True)
    table.add_column("size", header_style="dim", no_wrap=True, justify="right")
    table.add_column("used for", header_style="dim")
    kept = {} if refresh else read_lists(providers)
    dates, findings = [], []
    for provider in providers:
        known = kept.get(provider.name)
        obstacle = None if known else find_obstacle(provider, gets_code=False)
        try:
            if obstacle:
                raise obstacle
            models = known.models if known else ask_for_models(provider)
        except DevtoolError as error:
            if name:
                raise
            if obstacle:  # so it was not even asked
                reason = Finding.from_error(obstacle)
            else:
                reason = judge_failure(provider, error)
            findings.append(replace(reason, mark="doubtful"))  # the others are there
            continue
        if known:
            dates.append(known.updated)
        needed = [route for route in routes if route.provider.name == provider.name]
        _add_rows(table, provider, models, needed)
        findings += [f for f in judge_models(needed, models) if f.mark != "good"]
        if not models:
            findings.append(Finding("doubtful", f"{provider.name} has no models yet."))

    if table.row_count:
        endless = console.options.update(max_width=1000)
        width = Measurement.get(console, endless, table).minimum
        # If there is no room for a whole name, it is better on two lines than cut.
        table.columns[0].no_wrap = width <= console.width
        console.print(table)
    for finding in findings:
        show_finding(console, finding)
    if dates:
        console.print(
            f"[dim]Some of this is from {min(dates).astimezone():%Y-%m-%d %H:%M}. "
            "`devtool models --refresh` asks again.[/dim]"
        )


def _add_rows(
    table: Table,
    provider: ProviderConfig,
    models: Sequence[ListedModel],
    routes: Sequence[Route],
) -> None:
    """Show the models of one provider, and what each one is used for."""
    choices = {r.model for r in routes if is_open_choice(provider, r.model)}
    models = [*map(ListedModel, choices), *models]
    uses: dict[str, list[str]] = {}
    for route in routes:
        found = find_model(provider, route.model, models)
        if found:
            uses.setdefault(found.name, []).append(route.purpose)
    for model in sorted(models, key=lambda model: model.name.lower()):
        is_elsewhere = provider.forwards(model.name)
        purposes = ", ".join(uses.get(model.name, []))
        table.add_row(
            Text(f"{provider.name}/{model.name}", style="cyan" if purposes else ""),
            PLACES["cloud" if is_elsewhere else provider.locality],
            f"{model.size / 1e9:.1f} GB" if model.size and not is_elsewhere else "",
            f"✓ {purposes}" if purposes else "",
        )


@app.command("fetch")
@handle_errors
def fetch_cmd(
    name: str = typer.Argument(
        ..., metavar="PROVIDER", help='A provider of yours, of the type "inprocess".'
    ),
    force: bool = typer.Option(
        False, "--force", help="Download it again, for example if a file is damaged."
    ),
) -> None:
    """Download the model of a provider that runs inside of devtool."""
    show_config_warnings()
    provider = find_provider(name, container.get_config())
    if provider.type != "inprocess":
        raise ConfigError(
            f"{name} is a server, which has its own models.",
            hint='This command is for providers with type = "inprocess".',
        )
    files = describe(provider)
    folder = files.find_folder()
    if folder and not force:
        console.print(Text(f"✓ {files.model} is already in {short_path(folder)}."))
        return

    write_down = container.admit_download(files)
    sizes = measure(files, write_down)
    megabytes = sum(sizes.values()) / 1e6
    for title, value in (
        ("Model", f"{files.model} (license: {files.license})"),
        ("From", files.address),
        ("Revision", files.revision),
        ("Files", ", ".join(sizes)),
        ("Size", f"{megabytes:,.0f} MB"),
        ("To", short_path(find_model_cache())),
    ):
        console.print(Text(f"{title:<9} {value}"), soft_wrap=True)
    if not typer.confirm("Download it?"):
        console.print("Nothing has changed.")
        raise typer.Exit(code=1)
    download(files, write_down, again=force)
    console.print(Text(f"✓ {files.model} is ready.", style="green"))
