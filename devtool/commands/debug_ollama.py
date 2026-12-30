"""debug-ollama command — check the Ollama servers and the models that they need."""

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from ..config import PURPOSES
from ..container import find_route, list_models
from ..services.routing import Route
from ._options import uses_models

console = Console()


@uses_models()
def debug_ollama_cmd() -> None:
    """Check that Ollama answers, and that the models in use are installed."""
    servers: dict[str, list[Route]] = {}
    for purpose in PURPOSES:
        route = find_route(purpose)
        if route.provider.type == "ollama":
            servers.setdefault(route.provider.name, []).append(route)
    if not servers:
        console.print("[yellow]No kind of work uses Ollama. Nothing to check.[/yellow]")
        return

    missing = [model for routes in servers.values() for model in _check(routes)]
    if missing:
        console.print(
            "\n[bold red]Some models are missing. Install them with:[/bold red]"
        )
        for model in missing:
            console.print(f"  [bold]ollama pull {escape(model)}[/bold]")
        raise typer.Exit(code=1)
    console.print("\n[bold green]All configured models are available.[/bold green]")


def _check(routes: list[Route]) -> list[str]:
    """Show one server, and return the models that *routes* need but it does not have."""
    provider = routes[0].provider
    lines = [f"Endpoint: [cyan]{escape(provider.base_url)}[/cyan]"]
    lines += [f"{r.purpose}: [bold]{escape(r.model)}[/bold]" for r in routes]
    title = f"[bold blue]Ollama Configuration ({escape(provider.name)})[/bold blue]"
    console.print(Panel.fit("\n".join(lines), title=title))

    console.print(
        "\n[blue]Connecting to Ollama and fetching installed models...[/blue]"
    )
    models = list_models(provider)
    if not models:
        console.print(
            "[yellow]Ollama is reachable but has no models installed.[/yellow]"
        )
        return list(dict.fromkeys(route.model for route in routes))

    table = Table(title="Installed Models", show_lines=True)
    table.add_column("Name", style="cyan")
    table.add_column("Size", justify="right")
    table.add_column("Modified", justify="right")
    for m in models:
        size = m.get("size", 0)
        table.add_row(
            escape(m.get("name", "?")),
            f"{size / 1e9:.2f} GB" if size else "?",
            m.get("modified_at", "")[:10],
        )
    console.print(table)

    installed = {_full_name(m.get("name", "")) for m in models}
    missing: dict[str, None] = {}
    for route in routes:
        line = f"[bold]{route.purpose}[/bold] → {escape(route.model)}"
        if _full_name(route.model) in installed:
            console.print(f"  [green]✓[/green] {line}")
        else:
            console.print(f"  [red]✗[/red] {line} [red]NOT INSTALLED[/red]")
            missing[route.model] = None
    return list(missing)


def _full_name(model: str) -> str:
    """Return the name that Ollama looks up: it ignores case, and has a default tag."""
    name = model.lower()
    return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"
