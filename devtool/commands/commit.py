"""commit command — stage all changes, and generate a commit message for them."""

import click
import typer
from rich.console import Console

from ..container import get_generation_service, protect
from ..utils import git_utils
from ..utils.secrets_scanner import SecretsScanner
from ._llm_helpers import (
    model_label,
    preflight,
    show_routes,
    wait_for_answer,
    warn_about_limit,
)
from ._options import uses_models

console = Console()


@uses_models()
def commit_cmd() -> None:
    """Stage all changes (git add .), and generate a commit message for them."""
    show_routes(console, "fast")
    gen_service = get_generation_service()

    console.print("[blue]Staging all changes (git add .)...[/blue]")
    if not git_utils.stage_all():
        console.print("[red]Failed to stage changes.[/red]")
        raise typer.Exit(code=1)

    if not git_utils.has_staged_changes():
        console.print(
            "[yellow]No staged changes found. Please run `git add` to stage your files first.[/yellow]"
        )
        raise typer.Exit(code=1)

    diff = git_utils.get_staged_diff()
    if not diff:
        console.print("[red]Failed to extract staged diff.[/red]")
        raise typer.Exit(code=1)
    protect(git_utils.get_staged_files())

    # RFC 014: Pre-LLM secrets scanner
    console.print("[blue]Scanning for exposed secrets...[/blue]")
    scanner = SecretsScanner()
    secrets = scanner.scan(diff)
    if secrets:
        console.print(
            "[bold red]✗ FATAL: Secrets detected in staged changes![/bold red]"
        )
        for secret in secrets:
            console.print(
                f"  Line {secret.line_number}: {secret.pattern_name} detected "
                f"(value: {secret.value}...)"
            )
        console.print(
            "[yellow]Tip: Add patterns to .devtool-ignore-secrets to bypass false positives.[/yellow]"
        )
        raise typer.Exit(code=1)

    console.print(
        f"[blue]Analyzing staged changes with {model_label('fast')}...[/blue]"
    )

    diff, was_truncated = git_utils.truncate_diff(diff)
    if was_truncated:
        console.print(
            "[bold yellow]Diff was truncated before sending (too large for context window).[/bold yellow]"
        )

    preflight(console, "fast", {"the diff": diff})
    answer = wait_for_answer(
        console,
        "fast",
        "answer (this may take a while if it is loading)",
        lambda: gen_service.generate_commit_message(diff),
    )
    commit_msg = answer.text

    console.print("\n[bold green]Generated Commit Message:[/bold green]")
    console.print(f"[bold]{commit_msg}[/bold]\n")
    if answer.is_cut:
        warn_about_limit("The message stops here because it", "fast")

    choice = typer.prompt(
        "Do you want to apply this commit? [y/N/edit]", default="N", show_default=False
    )
    choice = choice.lower()

    if choice == "y":
        if git_utils.apply_commit(commit_msg):
            console.print("[green]Commit applied successfully![/green]")
        else:
            console.print("[red]Failed to apply commit.[/red]")
            raise typer.Exit(code=1)
    elif choice == "edit":
        edited_msg = click.edit(commit_msg)
        if edited_msg:
            edited_msg = edited_msg.strip()
            if git_utils.apply_commit(edited_msg):
                console.print("[green]Edited commit applied successfully![/green]")
            else:
                console.print("[red]Failed to apply commit.[/red]")
                raise typer.Exit(code=1)
        else:
            console.print("[yellow]Edit cancelled. Commit aborted.[/yellow]")
    else:
        console.print("[yellow]Commit aborted.[/yellow]")
