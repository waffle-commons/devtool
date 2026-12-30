"""testgen command — AI-powered unit test generation."""

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from ..container import get_generation_service, protect
from ..errors import (
    REQUEST_SPECIFIC_ERRORS,
    TEXT_SPECIFIC_ERRORS,
    UnreadableFileError,
)
from ..utils import git_utils
from ..utils.language_utils import LANGUAGE_MAPPING
from ..utils.text_files import read_document, read_source
from ._errors import show_error
from ._llm_helpers import fit, model_label, preflight, show_answer, show_routes
from ._options import uses_models
from ._rag_helpers import fetch_rag_context

console = Console()


@uses_models(target="file_path")
def testgen_cmd(
    file_path: Optional[Path] = typer.Argument(
        None,
        help="Path to the source code file (leave empty to batch detect modified git files)",
    ),
    framework: Optional[str] = typer.Option(
        None, help="Testing framework to target (e.g. phpunit, pytest)"
    ),
    use_rag: bool = typer.Option(
        False,
        "--use-rag",
        help="Use RAG index to inject dependency/interface context into the prompt",
    ),
) -> None:
    """Generate or update unit tests for a specific file or batch process modified files."""
    show_routes(console, "coding", *(["embedding"] if use_rag else []))
    gen_service = get_generation_service()

    target_files: list[Path] = []
    if file_path:
        if not file_path.exists() or not file_path.is_file():
            console.print(
                f"[red]Error: File '{file_path}' does not exist or is not a valid file.[/red]"
            )
            raise typer.Exit(code=1)
        target_files.append(file_path)
    else:
        modified_files = git_utils.get_modified_files()
        if not modified_files:
            console.print(
                "[yellow]No modified files detected in git. Please specify a file path.[/yellow]"
            )
            raise typer.Exit(code=0)

        for f in modified_files:
            p = Path(f)
            if p.suffix.lower() in LANGUAGE_MAPPING and p.exists():
                target_files.append(p)

        if not target_files:
            console.print(
                "[yellow]No valid mappable source files found in git diff.[/yellow]"
            )
            raise typer.Exit(code=0)

        console.print(
            f"[cyan]Batch mode: Discovered {len(target_files)} modified target(s) for test generation.[/cyan]"
        )

    protect(target_files)
    failed = False
    for current_file in target_files:
        console.rule(f"[bold cyan]Processing {current_file}[/bold cyan]")

        ext = current_file.suffix.lower()
        mapping = LANGUAGE_MAPPING.get(ext)

        if mapping:
            detected_language = mapping["language"]
            detected_framework = framework or mapping["framework"]
        else:
            detected_language = "Generic"
            if not framework:
                detected_framework = typer.prompt(
                    f"Could not infer framework for {current_file}. Enter target framework:",
                    default="generic",
                )
            else:
                detected_framework = framework

        try:
            source_code = read_source(current_file)
        except UnreadableFileError as error:
            show_error(error)
            failed = True
            continue

        # Detect destination path and existing tests
        str_path = str(current_file)
        if "src/" in str_path:
            str_path = str_path.replace("src/", "tests/")

        default_dest = Path(str_path)
        if mapping:
            new_name = f"{mapping['prefix']}{default_dest.stem}{mapping['suffix']}"
            default_dest = default_dest.with_name(new_name)
        else:
            default_dest = default_dest.with_name(
                f"{default_dest.stem}Test{default_dest.suffix}"
            )

        existing_test_content: Optional[str] = None
        is_update = False
        if default_dest.exists():
            protect([default_dest])
            try:
                existing_test_content = read_document(default_dest)
            except UnreadableFileError as error:  # as a new file, it would be lost
                show_error(error)
                failed = True
                continue
            is_update = True
            console.print(
                f"[blue]Found existing test file at {default_dest}! Launching in UPDATE mode.[/blue]"
            )

        console.print(
            f"[blue]Requesting tests from {model_label('coding')} "
            f"using {detected_language} and {detected_framework}...[/blue]"
        )

        # ── RAG context injection ────────────────────────────────────────
        rag_context: Optional[str] = None
        if use_rag:
            query = f"Dependencies, interfaces, or traits used by {current_file.name}"
            rag_context = fetch_rag_context(query, console, label="dependency context")

        existing = {str(default_dest): existing_test_content}
        try:
            source_code, rag_context = fit(
                console,
                "coding",
                str(current_file),
                source_code,
                rag_context or "",
                whole=existing,
            )
            texts = {
                str(current_file): source_code,
                "the context from the index": rag_context,
            }
            preflight(console, "coding", texts, documents=existing)
            events = gen_service.testgen_stream(
                source_code=source_code,
                language=detected_language,
                framework=detected_framework,
                existing_test_content=existing_test_content,
                rag_context=rag_context or None,
            )
            answer = show_answer(events, console, "coding")
        except (*REQUEST_SPECIFIC_ERRORS, *TEXT_SPECIFIC_ERRORS) as error:
            show_error(error)
            failed = True
            continue
        except typer.Exit:  # the user does not want to send this file
            failed = True
            continue

        if is_update:
            confirm_msg = f"Do you want to overwrite the existing test file for {current_file.name} with these updates?"
        else:
            confirm_msg = (
                f"Do you want to save this new test file for {current_file.name}?"
            )

        if answer.is_cut:
            confirm_msg = f"The tests are not complete. {confirm_msg}"
        if typer.confirm(confirm_msg):
            dest_input = typer.prompt(
                "Enter destination path:", default=str(default_dest)
            )
            dest_path = Path(dest_input)

            if dest_path.exists() and not is_update:
                if not typer.confirm(
                    f"File {dest_path} already exists. Force OVERWRITE?"
                ):
                    console.print("[yellow]Save cancelled.[/yellow]")
                    continue

            try:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                final_content = answer.text.strip()
                if final_content.startswith("```"):
                    lines = final_content.splitlines()
                    if len(lines) >= 2 and lines[-1].startswith("```"):
                        final_content = "\n".join(lines[1:-1])

                dest_path.write_text(final_content)
                console.print(f"[green]Successfully saved to {dest_path}[/green]")
            except Exception as e:
                console.print(f"[red]Error saving file: {e}[/red]")
                failed = True
        else:
            console.print("[yellow]Discarded.[/yellow]")

    if failed:
        raise typer.Exit(code=1)
