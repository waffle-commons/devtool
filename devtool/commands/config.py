"""config commands — show, convert and trust the config files (RFC 028 §5)."""

import typer
from rich.console import Console
from rich.text import Text

from .. import container
from ..config.files import (
    find_project_files,
    raise_problems,
    read_project_file,
)
from ..config.loader import load_user_config
from ..config.migration import adds_consent, convert, find_old_files, write_converted
from ..config.projects import (
    find_written_keys,
    is_trusted,
    list_sensitive,
    restrict,
    use_own_names,
)
from ..config.summary import hide_secrets, list_settings
from ..utils.path_utils import short_path
from ..utils.toml_writer import dumps, format_value
from ..utils.trust_store import read_trusted, write_trusted
from ._errors import handle_errors, show_warning
from ._options import show_config_warnings

app = typer.Typer(
    help="Show the settings in effect, convert old files, or trust a project.",
    no_args_is_help=True,
)
console = Console()

# Longer settings do not push the origins of the others to the right.
_MAX_WIDTH = 72


@app.command("show")
@handle_errors
def show_cmd() -> None:
    """Show every setting in effect, and the file that it comes from."""
    show_config_warnings()
    settings = [
        (f"{setting.name} = {format_value(setting.value)}", setting.origin)
        for setting in list_settings(container.get_config())
    ]
    width = min(_MAX_WIDTH, max(len(setting) for setting, _ in settings))
    for setting, origin in settings:
        line = Text(setting.ljust(width))
        line.append(f"  # {origin}", style="dim")
        console.print(line, soft_wrap=True)


@app.command("migrate")
@handle_errors
def migrate_cmd(
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Only show the result, without keys and passwords."
    ),
) -> None:
    """Convert config files that were written for an older devtool.

    Each one is replaced, and your version is kept in ~/.devtool/backups.
    """
    files = find_old_files()
    if not files:
        console.print("Nothing to convert: no config file here is in the old format.")
    for file in files:
        if dry_run:
            console.print(Text(f"{file.label} would become:\n", style="bold"))
            console.print(Text(convert(file, hidden=True)), soft_wrap=True)
        elif file.of_project and not typer.confirm(
            f"{file.label} belongs to a project, and older versions of devtool cannot "
            "read the new format. Convert it?"
        ):
            continue
        else:
            backup = write_converted(file)
            console.print(Text(f"✓ {file.label} is converted.", style="green"))
            console.print(Text(f"Your version, with its comments, is in {backup}."))
        for note in file.ignored:
            show_warning(note)
        if adds_consent(file):
            show_warning(
                "The new file says allow_cloud = true, because your settings already "
                "send code to a cloud provider. Remove that line to forbid it."
            )


@app.command("trust")
@handle_errors
def trust_cmd(
    revoke: bool = typer.Option(
        False, "--revoke", help="Stop trusting the config of this project."
    ),
) -> None:
    """Let the config of this project choose providers, addresses and keys."""
    paths = find_project_files()
    if not paths:
        console.print("There is no project config here.")
        return
    trusted = read_trusted()
    if revoke:
        for path in paths:
            known = trusted.pop(str(path.resolve()), "")
            state = "is not trusted anymore" if known else "was not trusted"
            console.print(Text(f"{short_path(path)} {state}."))
        write_trusted(trusted)
        return

    user = load_user_config()
    for path in paths:
        file = read_project_file(path)
        _, refused = restrict(use_own_names(file.data, user), user)
        if is_trusted(file, trusted):
            console.print(Text(f"{file.label} is already trusted."))
            continue
        if not refused:
            console.print(Text(f"{file.label} works without being trusted."))
            continue
        raise_problems(find_written_keys(file), file.locate)
        console.print(Text(f"{file.label} contains:\n", style="bold"))
        sensitive = hide_secrets(list_sensitive(file))
        console.print(Text(dumps(sensitive)), soft_wrap=True)
        show_warning(
            "If you trust it, it decides where your code goes, and which of your keys "
            "go there too. devtool asks again if the file changes."
        )
        if not typer.confirm("Do you trust it?"):
            console.print("Nothing has changed.")
            raise typer.Exit(code=1)
        trusted[str(path.resolve())] = file.digest
        write_trusted(trusted)
        console.print("[green]✓ Trusted.[/green]")
