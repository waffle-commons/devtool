"""Generation of one Diátaxis document in Complete Mode."""

from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.text import Text

from ..config import Config
from ..container import get_config
from ..errors import REQUEST_SPECIFIC_ERRORS
from ..utils import llm_client
from ..utils.docgen_utils import DOC_TYPE_LABELS
from ._errors import show_error
from ._llm_helpers import render_answer

console = Console()


def run_single_docgen(
    *,
    type_key: str,
    source_code: str,
    language: str,
    stem: str,
    output_dir: Path,
    context_hint: str,
    config: Config | None = None,
) -> dict:
    """Generate (or update) a single Diataxis document and auto-save it.

    Returns a result dict: {type, path, status} for the summary table.
    """
    if config is None:
        config = get_config()

    doc_label = DOC_TYPE_LABELS[type_key]
    dest_path = output_dir / type_key / f"{stem}.md"

    existing_doc: Optional[str] = None
    if dest_path.exists():
        try:
            existing_doc = dest_path.read_text()
        except (OSError, UnicodeError) as e:  # as a new document, it would be lost
            console.print(Text(f"Error reading {dest_path}: {e}", style="red"))
            return {"type": doc_label, "path": str(dest_path), "status": "error"}
    is_update = existing_doc is not None

    mode_tag = (
        "[dim cyan][update][/dim cyan]" if is_update else "[dim green][new][/dim green]"
    )
    console.rule(f"[bold blue]{doc_label}[/bold blue] {mode_tag}")

    if is_update:
        console.print(f"[dim]Existing doc found at {dest_path} — merging.[/dim]\n")

    events = llm_client.docgen_stream(
        source_code=source_code,
        doc_type=type_key,
        language=language,
        config=config,
        context_hint=context_hint,
        existing_doc=existing_doc,
    )
    try:
        doc_content = render_answer(events, config, console).strip()
    except REQUEST_SPECIFIC_ERRORS as error:
        show_error(error)
        return {"type": doc_label, "path": str(dest_path), "status": "error"}

    if not doc_content:
        console.print(f"[yellow]{doc_label} returned empty — skipping save.[/yellow]")
        return {"type": doc_label, "path": str(dest_path), "status": "empty"}

    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_text(doc_content)
        status = "updated" if is_update else "created"
        console.print(f"[green]Saved -> {dest_path}[/green]\n")
    except Exception as e:
        console.print(f"[red]Error saving {dest_path}: {e}[/red]")
        status = "save error"

    return {"type": doc_label, "path": str(dest_path), "status": status}
