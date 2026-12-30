"""pre-review command — AI code review against a target branch."""

from typing import Optional

import typer
from rich.console import Console

from ..container import get_generation_service, protect
from ..services.budget import cut
from ..utils import git_utils
from ._llm_helpers import (
    fit,
    model_label,
    preflight,
    render_answer,
    require_exact,
    show_routes,
)
from ._options import uses_models
from ._rag_helpers import fetch_rag_context

console = Console()


@uses_models()
def pre_review_cmd(
    target_branch: Optional[str] = typer.Option(
        None,
        "--compare",
        "-c",
        help="Target branch to diff against (e.g., origin/main or develop)",
    ),
    use_rag: bool = typer.Option(
        False,
        "--use-rag",
        help="Use RAG index to inject architectural context from the codebase into the review prompt",
    ),
    fix: bool = typer.Option(
        False,
        "--fix",
        help="Ask the AI to output structured patches and interactively apply them (RFC 011)",
    ),
) -> None:
    """Analyze the current branch against a target branch for code smells and SOLID violations."""
    show_routes(console, "review", *(["embedding"] if use_rag else []))
    gen_service = get_generation_service()

    if target_branch:
        console.print(
            f"[blue]Extracting diff against branch '{target_branch}'...[/blue]"
        )
    else:
        console.print(
            "[blue]No target branch provided. Intelligently inferring base branch...[/blue]"
        )

    diff, resolved_branch = git_utils.get_branch_diff(target_branch)

    if diff is None:
        if resolved_branch:
            console.print(
                f"[red]Error: Failed to retrieve diff for '{resolved_branch}'. Does the branch exist?[/red]"
            )
        else:
            console.print(
                "[red]Error: Could not determine a base branch (main/master) to diff against.[/red]"
            )
        raise typer.Exit(code=1)

    if not diff.strip():
        console.print(
            f"[yellow]No differences found compared to '{resolved_branch}'.[/yellow]"
        )
        raise typer.Exit(code=0)
    base = resolved_branch or "HEAD"
    protect(git_utils.get_branch_files(base), base=base)
    if fix:
        require_exact("review")

    console.print(
        f"[blue]Requesting AI code review from {model_label('review')}"
        + (" [bold][--fix mode][/bold]" if fix else "")
        + "...[/blue]"
    )
    console.print("[dim]This may take a while if the model is cold-starting.[/dim]\n")

    # ── RAG context injection ────────────────────────────────────────────
    rag_context: Optional[str] = None
    if use_rag:
        query = f"Classes, interfaces, and modules related to: {cut(diff, 500)}"
        rag_context = fetch_rag_context(query, console, label="architectural context")

    diff, rag_context = fit(console, "review", "The diff", diff, rag_context or "")
    texts = {"the diff": diff, "the context from the index": rag_context}
    preflight(console, "review", texts, exact=fix)
    console.print("\n[bold magenta]Code Review Results:[/bold magenta]\n")

    events = gen_service.pre_review_stream(
        diff,
        rag_context=rag_context or None,
        fix_mode=fix,
    )
    review = render_answer(events, console, "review")

    console.print("\n[bold green]Review Complete![/bold green]")

    # ── Auto-Fix patch application (RFC 011) ─────────────────────────────
    if fix:
        from ..fix_ui import review_and_apply_patches

        review_and_apply_patches(review, console)
