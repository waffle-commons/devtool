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

from ..container import (
    get_budget,
    get_egress_guard,
    get_generation_service,
    get_rag_service,
    get_route,
    protect,
)
from ..errors import REQUEST_SPECIFIC_ERRORS, DevtoolError, UnreadableFileError
from ..interfaces import Cut, Usage
from ..services.budget import estimate_tokens, shorten
from ..utils.language_utils import LANGUAGE_MAPPING
from ..utils.path_utils import is_ignored_path, short_path
from ..utils.private_files import write_private
from ..utils.text_files import read_source
from ._files import keep_inside
from ._llm_helpers import (
    ask_beforehand,
    explain_window,
    fit,
    preflight,
    show_answer,
    show_routes,
    show_usage,
    warn_about_cut,
)
from ._options import uses_models
from ._rag_helpers import index_command, warn_about_outdated

console = Console()

_SUMMARY = 150  # tokens: about what a model writes about one file


def _keep(summaries: str, folder: Path) -> str:
    """Save the summaries, which can be the work of an hour, and say where they are."""
    path = folder / ".devtool" / "summaries.md"
    try:
        write_private(path, summaries)
    except (OSError, UnicodeError) as error:
        return f"The summaries of the files could not be saved: {error}."
    return f"The summaries of the files are in {short_path(path)}."


def _shorten_files(contents: dict[str, str]) -> dict[str, str]:
    """Shorten the files that the model cannot read as a whole, and say so."""
    longest = max(map(len, contents.values()), default=0)
    budget = get_budget("fast", longest)  # a token has at least one character
    fitting = {name: shorten(text, budget.room) for name, text in contents.items()}
    cut = sum(fitting[name] != text for name, text in contents.items())
    if cut:
        limit, advice = explain_window(budget, "fast")
        message = (
            f"{cut} of {len(contents)} files take more than {budget.room:,} tokens: "
            f"only their start is read, because of {limit}. To send more, {advice}."
        )
        console.print(Text(message, style="bold yellow"))
    return fitting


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

    # The summaries, once they are done. Nobody wants to wait for them twice.
    finished = ""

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
        valid_files = keep_inside(valid_files, target)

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
                content = read_source(filepath)
            except UnreadableFileError as error:
                console.print(Text(f"Warning: {error}", style="yellow"))
                continue
            if content.strip():
                contents[rel_path] = content
        contents = _shorten_files(contents)
        preflight(console, "fast", contents)
        tree_structure = "\n".join(
            file_path.relative_to(target).as_posix() for file_path in valid_files
        )
        ask_beforehand(
            console,
            "default",
            f"The report needs the summaries of {len(contents)} files.",
            estimate_tokens(tree_structure) + _SUMMARY * len(contents),
        )

        file_summaries: list[str] = []
        cuts: list[Cut] = []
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
                    cuts += [summary.cut] if summary.cut else []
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
        for cut in dict.fromkeys(cuts):
            count = f"{cuts.count(cut)} of {len(file_summaries)}"
            warn_about_cut(f"{count} summaries end too early: they", cut, "fast")
        if not file_summaries:
            console.print("[red]Failed to generate any file summaries.[/red]")
            raise typer.Exit(code=1)

        all_summaries = "\n\n".join(file_summaries)
        if get_route("default").locality != "local":
            # Nobody needs a secret in them word by word, and the work is done.
            guard = get_egress_guard()
            all_summaries = guard.clean(all_summaries)
            tree_structure = guard.clean(tree_structure)
        finished = all_summaries

    # ── Reduce Phase: Architect Analysis ─────────────────────────────────
    console.print(
        "\n[bold magenta]Generating Global Architecture Report...[/bold magenta]\n"
    )

    try:
        all_summaries, tree_structure = fit(
            console, "default", "The analysis", all_summaries, tree_structure
        )
        texts = {"the list of files": tree_structure, "the summaries": all_summaries}
        preflight(console, "default", texts)
        events = gen_service.repo_architect_stream(
            tree=tree_structure,
            summaries=all_summaries,
        )
        report = show_answer(events, console, "default")
    except DevtoolError as error:
        if finished:
            error.message += f" {_keep(finished, target)}"
        raise
    except typer.Exit:  # the user does not want to send them
        if finished:
            console.print(Text(_keep(finished, target), style="yellow"))
        raise

    console.print("\n[bold green]Report generation complete![/bold green]")

    question = "Do you want to save this report as REPO_ANALYSIS.md?"
    if report.is_cut:
        question = f"The report is not complete. {question}"
    if typer.confirm(question):
        out_path = target / "REPO_ANALYSIS.md"
        try:
            out_path.write_text(report.text.strip())
            console.print(f"[green]Report saved to {out_path}[/green]")
        except Exception as e:
            console.print(f"[red]Failed to write file: {e}[/red]")
