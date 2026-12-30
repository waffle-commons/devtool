"""repo-analysis command — holistic architectural audit."""

import fnmatch
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
)
from rich.text import Text

from ..container import get_generation_service, get_rag_service, get_route, protect
from ..errors import REQUEST_SPECIFIC_ERRORS
from ..interfaces import Usage
from ..utils.language_utils import LANGUAGE_MAPPING
from ..utils.path_utils import is_ignored_path
from ._llm_helpers import (
    preflight,
    render_answer,
    show_routes,
    show_usage,
    warn_about_limit,
)
from ._options import uses_models
from ._rag_helpers import index_command, warn_about_outdated

console = Console()


@uses_models(target="target_dir")
def repo_analysis_cmd(
    target_dir: str = typer.Argument(
        ".", help="Directory to analyze (default: current directory)"
    ),
    use_rag: bool = typer.Option(
        False,
        "--use-rag",
        help="Use the FAISS index to sample core domain chunks instead of brute-force Map-Reduce",
    ),
) -> None:
    """Run a holistic architectural audit of the entire repository."""
    target = Path(target_dir).resolve()

    if not target.exists() or not target.is_dir():
        console.print(f"[red]Error: Directory '{target}' does not exist.[/red]")
        raise typer.Exit(code=1)

    if use_rag and not get_rag_service().find_index(target_dir):
        console.print(
            "[yellow]--use-rag was set but no index found. Run "
            f"`{escape(index_command(target_dir))}` first. "
            "Falling back to brute-force Map-Reduce.[/yellow]\n"
        )
        use_rag = False

    show_routes(console, "embedding" if use_rag else "fast", "default")
    gen_service = get_generation_service()
    console.print(f"[bold blue]Starting Repository Analysis on {target}[/bold blue]")

    # ── RAG-accelerated path ─────────────────────────────────────────────
    if use_rag:
        rag_svc = get_rag_service()
        console.print(
            "[cyan]Using FAISS index for accelerated analysis (skipping per-file summarisation).[/cyan]\n"
        )
        _PROBES: list[str] = [
            "Core domain logic, business rules, and service layer",
            "API endpoints, controllers, and route handlers",
            "Database models, repositories, and data access layer",
            "Configuration, dependency injection, and bootstrapping",
            "Error handling, validation, and exception management",
        ]

        sampled_chunks: list[str] = []
        seen_texts: set[str] = set()

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(
                "[cyan]Sampling domain chunks...", total=len(_PROBES)
            )
            for probe in _PROBES:
                progress.update(task, description=f"[cyan]Probing: {probe[:50]}...")
                results = rag_svc.search(probe, target_dir=target_dir, top_k=5)
                for r in results:
                    text_key = r["text"][:100]
                    if text_key not in seen_texts:
                        seen_texts.add(text_key)
                        sampled_chunks.append(f"### {r['file']}\n{r['text']}")
                progress.advance(task)

        tree_structure = "\n".join(rag_svc.indexed_files(target_dir))
        warn_about_outdated(rag_svc, target_dir)
        if not sampled_chunks:
            console.print(
                "[red]RAG index returned no chunks. Is the index empty?[/red]"
            )
            raise typer.Exit(code=1)

        all_summaries = "\n\n".join(sampled_chunks)

    else:
        # ── Brute-force Map-Reduce path ──────────────────────────────────
        gitignore_patterns: list[str] = []
        gitignore_path = target / ".gitignore"
        if gitignore_path.exists():
            for line in gitignore_path.read_text(errors="replace").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    gitignore_patterns.append(line)

        def is_ignored(path: Path) -> bool:
            if is_ignored_path(path, target):
                return True
            try:
                rel_path = path.relative_to(target).as_posix()
            except ValueError:
                return False
            for pattern in gitignore_patterns:
                if (
                    fnmatch.fnmatch(rel_path, pattern)
                    or fnmatch.fnmatch(path.name, pattern)
                    or fnmatch.fnmatch(rel_path + "/", pattern)
                ):
                    return True
            return False

        valid_files: list[Path] = []
        for item in sorted(target.rglob("*")):
            if item.is_file() and item.suffix.lower() in LANGUAGE_MAPPING:
                if not is_ignored(item):
                    valid_files.append(item)

        if not valid_files:
            console.print(
                "[yellow]No supported source files found for analysis.[/yellow]"
            )
            raise typer.Exit(code=0)
        protect(valid_files)

        contents: dict[str, str] = {}
        for filepath in valid_files:
            rel_path = filepath.relative_to(target).as_posix()
            try:
                content = filepath.read_text(errors="replace")
            except OSError as e:
                console.print(
                    f"[yellow]Warning: Could not read {rel_path}: {e}[/yellow]"
                )
                continue
            if len(content) > 30000:
                content = content[:30000] + "\n...[truncated]"
            if content.strip():
                contents[rel_path] = content
        preflight(console, "fast", contents)

        file_summaries: list[str] = []
        cut = 0
        used: list[Usage] = []
        started = time.monotonic()

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(
                "[cyan]Scanning and summarizing files...", total=len(contents)
            )

            for rel_path, content in contents.items():
                progress.update(task, description=f"[cyan]Summarizing {rel_path}...")

                try:
                    summary = gen_service.summarize_file(content)
                    file_summaries.append(f"### {rel_path}\n{summary.text}")
                    cut += summary.is_cut
                    used += [summary.usage] if summary.usage else []
                except REQUEST_SPECIFIC_ERRORS as error:
                    file_summaries.append(f"### {rel_path}\n(Failed to summarize)")
                    warning = f"Warning: {rel_path} was not summarized: {error.message}"
                    if error.hint:
                        warning += f"\n→ {error.hint}"
                    console.print(Text(warning, style="yellow"))
                progress.advance(task)

        total = Usage(
            sum(usage.input_tokens for usage in used),
            sum(usage.output_tokens for usage in used),
        )
        show_usage(console, "fast", total if used else None, time.monotonic() - started)
        if cut:
            warn_about_limit(
                f"{cut} of {len(file_summaries)} summaries end too early: they", "fast"
            )
        if not file_summaries:
            console.print("[red]Failed to generate any file summaries.[/red]")
            raise typer.Exit(code=1)

        tree_lines: list[str] = []
        for file_path in valid_files:
            tree_lines.append(file_path.relative_to(target).as_posix())
        tree_structure = "\n".join(tree_lines)

        all_summaries = "\n\n".join(file_summaries)

    # ── Reduce Phase: Architect Analysis ─────────────────────────────────
    console.print(
        "\n[bold magenta]Generating Global Architecture Report...[/bold magenta]\n"
    )

    # Safety: truncate to stay within the context window
    context_window = get_route("default").options.context_window or 8192
    max_prompt_chars = context_window * 3  # ~3 chars per token as heuristic
    combined_len = len(tree_structure) + len(all_summaries)
    if combined_len > max_prompt_chars:
        budget_tree = min(len(tree_structure), max_prompt_chars // 4)
        budget_summaries = max_prompt_chars - budget_tree
        tree_structure = tree_structure[:budget_tree] + "\n...[truncated]"
        all_summaries = all_summaries[:budget_summaries] + "\n...[truncated]"
        console.print(
            f"[bold yellow]Payload truncated to ~{max_prompt_chars} chars to fit context window "
            f"({context_window} tokens).[/bold yellow]\n"
        )

    texts = {"the list of files": tree_structure, "the summaries": all_summaries}
    preflight(console, "default", texts)
    events = gen_service.repo_architect_stream(
        tree=tree_structure,
        summaries=all_summaries,
    )
    report_content = render_answer(events, console, "default").strip()

    console.print("\n[bold green]Report generation complete![/bold green]")

    if typer.confirm("Do you want to save this report as REPO_ANALYSIS.md?"):
        out_path = target / "REPO_ANALYSIS.md"
        try:
            out_path.write_text(report_content)
            console.print(f"[green]Report saved to {out_path}[/green]")
        except Exception as e:
            console.print(f"[red]Failed to write file: {e}[/red]")
