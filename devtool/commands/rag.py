"""RAG commands: index the codebase and ask semantic questions."""

import math
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
)
from rich.table import Table

from ..container import get_generation_service, get_rag_service
from ..errors import DevtoolError
from ..utils.index_files import StoredIndex, list_indexes
from ._errors import show_warning
from ._llm_helpers import fit, model_label, preflight, render_answer, show_routes
from ._options import uses_models
from ._rag_helpers import index_command, warn_about_gaps, warn_about_outdated

console = Console()

# How far a chunk may be from the question. Measured with nomic-embed-text, embeddinggemma,
# qwen3-embedding and bge-small-en-v1.5: the best chunk was at 0.13 to 0.66 for questions
# about the code, and at 0.33 to 0.76 for others. No limit separates them for every model,
# so this one keeps all that is related, and only leaves out what is clearly something else.
MAX_DISTANCE = 0.7


def _check_index_staleness(
    index: StoredIndex, target: str = ".", stale_hours: int = 24
) -> None:
    """Warn if the index was not updated for a while.

    Args:
        index: The index that the command searches.
        target: The folder that it describes.
        stale_hours: Number of hours after which to consider it stale (default 24).
    """
    if index.age_in_hours > stale_hours:
        console.print(
            f"[yellow]⚠ Index may be stale[/yellow] "
            f"(last updated {index.age_in_hours:.1f} hours ago).\n"
            f"To refresh it, run [bold]{escape(index_command(target, '--update'))}[/bold]."
        )


def _show_indexes(target: str) -> None:
    """List the indexes of a project, and mark the one that searches use."""
    indexes = list_indexes(Path(target).resolve())
    if not indexes:
        command = escape(index_command(target))
        console.print(f"[yellow]No index yet. Build one with `{command}`.[/yellow]")
        return
    try:
        in_use = get_rag_service().find_index(target)
    except DevtoolError:  # there is none for this model, or its server does not answer
        in_use = None
    table = Table(title="Indexes")
    table.add_column("Built by", style="cyan", overflow="fold")
    table.add_column("Backend")
    table.add_column("Chunks", justify="right")
    table.add_column("Updated")
    table.add_column("In use", justify="center")
    for index in indexes:
        table.add_row(
            escape(index.label),
            index.backend,
            str(index.manifest.chunks) if index.manifest else "?",
            f"{index.updated.astimezone():%Y-%m-%d %H:%M}",
            ("✓" if index.manifest else "?") if index == in_use else "",
        )
    console.print(table)
    problem = in_use.find_problem() if in_use else ""
    if problem:
        show_warning(
            f"The marked index cannot be used: {problem}. To build it again, run "
            f"`{index_command(target)}`."
        )


@uses_models(target="target")
def index_cmd(
    target: str = typer.Argument(
        default=".",
        help="Root directory to index (defaults to current directory).",
    ),
    update: bool = typer.Option(
        False,
        "--update",
        "-u",
        help="Incrementally update the existing index (only re-embed changed/new files).",
    ),
    list_all: bool = typer.Option(
        False,
        "--list",
        "-l",
        help="Show the indexes that exist: there is one per embedding model.",
    ),
) -> None:
    """Build (or rebuild) a local FAISS vector index of the codebase."""
    if list_all:
        _show_indexes(target)
        return

    show_routes(console, "embedding")
    rag_svc = get_rag_service()

    if update:
        # ── Incremental update path ──────────────────────────────────────
        index = rag_svc.find_index(target)
        if not index:
            console.print(
                "[red]No existing index found. Build it first: "
                f"`{escape(index_command(target))}`[/red]"
            )
            raise typer.Exit(code=1)

        if index.is_old:
            show_warning(
                "An older version of devtool made this index, and nothing of it can be "
                "kept: devtool builds it again."
            )
        console.print(
            f"[blue]Incrementally updating index under [bold]{target}[/bold] "
            f"using embedding model [cyan]{model_label('embedding')}[/cyan]...[/blue]\n"
        )

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            console=console,
        ) as progress:
            task_id = progress.add_task("Embedding new/changed chunks...", total=None)

            def _on_update_progress(current: int, total: int, filename: str) -> None:
                progress.update(
                    task_id,
                    total=total,
                    completed=current,
                    description=f"Embedding [cyan]{filename}[/cyan]",
                )

            try:
                added, removed, unchanged = rag_svc.update_index(
                    target_dir=target,
                    progress_callback=_on_update_progress,
                )
            except FileNotFoundError as exc:
                console.print(f"[red]{exc}[/red]")
                raise typer.Exit(code=1)

        console.print(
            f"\n[bold green]Index updated![/bold green] "
            f"[green]+{added}[/green] added, "
            f"[red]-{removed}[/red] removed, "
            f"[dim]{unchanged} unchanged[/dim] chunks."
        )
        warn_about_gaps(rag_svc)
        return

    # ── Full rebuild path ────────────────────────────────────────────────
    console.print(
        f"[blue]Indexing source files under [bold]{target}[/bold] "
        f"using embedding model [cyan]{model_label('embedding')}[/cyan]...[/blue]\n"
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("Embedding chunks...", total=None)

        def _on_progress(current: int, total: int, filename: str) -> None:
            progress.update(
                task_id,
                total=total,
                completed=current,
                description=f"Embedding [cyan]{filename}[/cyan]",
            )

        total_chunks = rag_svc.build_index(
            target_dir=target,
            progress_callback=_on_progress,
        )

    if total_chunks == 0:
        console.print("[yellow]No source files found to index.[/yellow]")
        raise typer.Exit(code=0)

    console.print(
        f"\n[bold green]Index built successfully![/bold green] "
        f"{total_chunks} chunks stored in [dim].devtool/vectorstore/[/dim]"
    )
    warn_about_gaps(rag_svc)


@uses_models(target="target")
def ask_cmd(
    question: str = typer.Argument(
        ...,
        help="Natural-language question about the codebase.",
    ),
    top_k: int = typer.Option(
        5,
        "--top-k",
        "-k",
        min=1,
        help="Number of relevant code chunks to retrieve.",
    ),
    target: str = typer.Option(
        ".",
        "--dir",
        "-d",
        help="Root directory where the .devtool/vectorstore lives.",
    ),
    threshold: float = typer.Option(
        MAX_DISTANCE,
        "--threshold",
        help="Leave out chunks that are farther from the question than this. The distance "
        "is 1 - cosine similarity: 0 for the same meaning, 1 for nothing in common. Each "
        "model has its own range: for nomic-embed-text, 0.33 is a stricter choice.",
    ),
) -> None:
    """Ask a semantic question against the indexed codebase (RFC 016)."""
    show_routes(console, "embedding", "default")
    rag_svc = get_rag_service()
    gen_service = get_generation_service()

    console.print(f"[blue]Searching index for: [bold]{question}[/bold][/blue]\n")

    # Check if index is stale and warn user
    index = rag_svc.find_index(target)
    if index:
        _check_index_staleness(index, target)

    try:
        results = rag_svc.search(
            query=question,
            target_dir=target,
            top_k=top_k,
            max_distance=threshold,
        )
    except FileNotFoundError:
        console.print(
            f"[red]No vector index found. Run `{escape(index_command(target))}` first "
            "to build one.[/red]"
        )
        raise typer.Exit(code=1)

    warn_about_outdated(rag_svc, target)
    if not results:
        best_distance = rag_svc.closest_distance(question, target)
        if best_distance is None:
            console.print("[yellow]No relevant chunks found.[/yellow]")
            raise typer.Exit(code=0)
        enough = math.floor(best_distance * 100 + 1) / 100
        console.print(
            f"[yellow]No chunks met confidence threshold (max distance: {threshold}). "
            f"Best match distance: {best_distance:.4f}. "
            f"To accept it, raise the limit: --threshold {enough}[/yellow]"
        )
        raise typer.Exit(code=0)

    # Build context block from retrieved chunks
    context_parts: list[str] = []
    for i, r in enumerate(results, 1):
        context_parts.append(
            f"--- Chunk {i} (file: {r['file']}, score: {r['score']}) ---\n{r['text']}"
        )
    asked = {"the question": question}
    [context_block] = fit(
        console,
        "default",
        "The text from the index",
        "\n\n".join(context_parts),
        whole=asked,
        rewritten=False,
    )
    texts = {**asked, "the text from the index": context_block}
    preflight(console, "default", texts)

    console.print(f"[blue]Generating answer from {model_label('default')}...[/blue]\n")

    events = gen_service.rag_ask_stream(
        question=question,
        context_block=context_block,
    )
    render_answer(events, console, "default")

    console.print("\n[bold green]Done.[/bold green]")
