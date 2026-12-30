"""docgen command — Diataxis documentation generation."""

from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ..container import get_generation_service, protect
from ..errors import UnreadableFileError
from ..utils.docgen_utils import ALL_DOC_TYPES, DOC_TYPE_LABELS, DocType
from ..utils.language_utils import LANGUAGE_MAPPING, detect_language_from_dir
from ..utils.path_utils import join_source_files, list_source_files
from ..utils.text_files import read_document, read_source
from ._docgen_helpers import run_single_docgen
from ._files import keep_inside
from ._llm_helpers import find_refused, fit, preflight, show_answer, show_routes
from ._options import uses_models

console = Console()


def _read_documents(paths: Iterable[Path]) -> dict[str, str]:
    """Return the documents that can be updated. The others are reported later."""
    existing = [path for path in paths if path.is_file()]
    protect(existing)
    found: dict[str, str] = {}
    for path in existing:
        with suppress(UnreadableFileError):
            found[str(path)] = read_document(path)
    for name in find_refused("coding", found):
        del found[name]
    return found


@uses_models(target="target")
def docgen_cmd(
    target: Optional[Path] = typer.Argument(
        None, help="File or directory to document (default: current directory)"
    ),
    doc_type: Optional[DocType] = typer.Option(
        None,
        "--type",
        help="Diataxis type (omit for Complete Mode: all four types)",
        case_sensitive=False,
    ),
    output_dir: Path = typer.Option(
        Path("./docs"), "--output-dir", help="Root output directory for generated docs"
    ),
    context: Optional[str] = typer.Option(
        None,
        "--context",
        help="Extra context hint for the AI (e.g. 'This is a payment library')",
    ),
) -> None:
    """Generate Diataxis-structured Markdown documentation from source code.

    Omit --type to run in Complete Mode and generate all four quadrants at once.
    """
    show_routes(console, "coding")

    # ── 1. Collect source code ───────────────────────────────────────────────
    root = target or Path(".")
    if not root.exists():
        console.print(f"[red]Error: Path '{root}' does not exist.[/red]")
        raise typer.Exit(code=1)

    if root.is_file():
        source_code = read_source(root)
        ext = root.suffix.lower()
        language = LANGUAGE_MAPPING.get(ext, {}).get("language", "Generic")
        stem = root.stem
    else:
        console.print(
            f"[blue]Collecting source files from [bold]{root}[/bold]...[/blue]"
        )
        files = keep_inside(list_source_files(root), root)
        protect(files)
        source_code = join_source_files(files)
        if not source_code.strip():
            console.print(
                "[yellow]No source files found in the specified directory.[/yellow]"
            )
            raise typer.Exit(code=0)
        language = detect_language_from_dir(root)
        stem = root.resolve().name

    context_hint = context or ""

    # ── 2. Determine which types to run ─────────────────────────────────────
    if doc_type is not None:
        type_key = doc_type.value
        dest_path = output_dir / type_key / f"{stem}.md"
        doc_label = DOC_TYPE_LABELS[type_key]

        existing_doc: Optional[str] = None
        if dest_path.exists():
            protect([dest_path])
            existing_doc = read_document(dest_path)
            console.print(
                f"[blue]Found existing doc at [bold]{dest_path}[/bold]. "
                "Running in [bold]UPDATE[/bold] mode.[/blue]"
            )
        is_update = existing_doc is not None

        console.print(
            f"\n[bold blue]Generating {doc_label} for {language} code[/bold blue]"
            + (" [update]" if is_update else " [new]")
        )
        console.print(
            "[dim]This may take a while if the model is cold-starting.[/dim]\n"
        )
        document = {str(dest_path): existing_doc}
        source_code, context_hint = fit(
            console,
            "coding",
            "The source code",
            source_code,
            context_hint,
            whole=document,
        )
        texts = {"the source code": source_code, "the context": context_hint}
        preflight(console, "coding", texts, documents=document)
        console.print(f"[bold magenta]{doc_label} Output:[/bold magenta]\n")

        events = get_generation_service().docgen_stream(
            source_code=source_code,
            doc_type=type_key,
            language=language,
            context_hint=context_hint,
            existing_doc=existing_doc,
        )
        answer = show_answer(events, console, "coding")

        console.print(f"\n[bold green]{doc_label} generated![/bold green]")
        confirm_msg = (
            f"Overwrite '{dest_path}'?" if is_update else f"Save to '{dest_path}'?"
        )
        if answer.is_cut:
            confirm_msg = f"The document is not complete. {confirm_msg}"
        if typer.confirm(confirm_msg, default=not answer.is_cut):
            alt = typer.prompt("Destination path", default=str(dest_path))
            dest_path = Path(alt)
            try:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                dest_path.write_text(answer.text.strip())
                console.print(f"[green]Saved -> {dest_path}[/green]")
            except Exception as e:
                console.print(f"[red]Error saving file: {e}[/red]")
                raise typer.Exit(code=1)
        else:
            console.print("[yellow]Documentation discarded.[/yellow]")

    else:
        # ── Complete Mode: all four Diataxis types ───────────────────────────
        console.print(
            Panel.fit(
                f"[bold]Target:[/bold] {root}\n"
                f"[bold]Language:[/bold] {language}\n"
                f"[bold]Output:[/bold] {output_dir}\n"
                f"[bold]Quadrants:[/bold] tutorial -> howto -> reference -> explanation",
                title="[bold blue]Diataxis Complete Mode[/bold blue]",
            )
        )

        paths = [output_dir / t / f"{stem}.md" for t in ALL_DOC_TYPES]
        documents = _read_documents(paths)
        source_code, context_hint = fit(
            console,
            "coding",
            "The source code",
            source_code,
            context_hint,
            whole=documents,
        )
        texts = {"the source code": source_code, "the context": context_hint}
        preflight(
            console,
            "coding",
            texts,
            documents=documents,
            requests=sum(str(p) in documents or not p.exists() for p in paths),
        )

        results: list[dict[str, str]] = []
        for t in ALL_DOC_TYPES:
            result = run_single_docgen(
                type_key=t,
                source_code=source_code,
                language=language,
                stem=stem,
                output_dir=output_dir,
                context_hint=context_hint,
            )
            results.append(result)

        console.print()
        summary = Table(title="Diataxis Complete Mode — Summary", show_lines=True)
        summary.add_column("Type", style="bold cyan")
        summary.add_column("Status", justify="center")
        summary.add_column("Path", style="dim")
        for r in results:
            summary.add_row(r["type"], r["status"], r["path"])
        console.print(summary)
        if any(r["status"] not in ("created", "updated") for r in results):
            raise typer.Exit(code=1)
