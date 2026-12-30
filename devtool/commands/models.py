"""models commands — the models that devtool runs itself (RFC 028 §6.6)."""

import typer
from rich.console import Console
from rich.text import Text

from ..config.model_cache import find_model_cache
from ..config.references import find_provider
from ..container import admit_download, get_config
from ..errors import ConfigError
from ..utils.path_utils import short_path
from ..utils.providers.inprocess import describe, download, measure
from ._errors import handle_errors
from ._options import show_config_warnings

app = typer.Typer(
    help="Download the models that devtool runs itself, without a server.",
    no_args_is_help=True,
)
console = Console()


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
    provider = find_provider(name, get_config())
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

    write_down = admit_download(files)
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
