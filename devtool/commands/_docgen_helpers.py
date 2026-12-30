"""Generation of one Diátaxis document in Complete Mode."""

from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.text import Text

from ..container import get_generation_service, protect
from ..errors import REQUEST_SPECIFIC_ERRORS, UnreadableFileError
from ..utils.docgen_utils import DOC_TYPE_LABELS
from ..utils.text_files import read_document
from ._errors import show_error
from ._llm_helpers import find_refused, show_answer

console = Console()


def run_single_docgen(
    *,
    type_key: str,
    source_code: str,
    language: str,
    stem: str,
    output_dir: Path,
    context_hint: str,
) -> dict[str, str]:
    """Generate (or update) a single Diataxis document and auto-save it.

    Returns a result dict: {type, path, status} for the summary table.
    """
    doc_label = DOC_TYPE_LABELS[type_key]
    dest_path = output_dir / type_key / f"{stem}.md"

    existing_doc: Optional[str] = None
    if dest_path.exists():
        protect([dest_path])
        try:
            existing_doc = read_document(dest_path)
        except UnreadableFileError as error:  # as a new document, it would be lost
            show_error(error)
            return {"type": doc_label, "path": str(dest_path), "status": "error"}
    is_update = existing_doc is not None

    mode_tag = (
        "[dim cyan][update][/dim cyan]" if is_update else "[dim green][new][/dim green]"
    )
    console.rule(f"[bold blue]{doc_label}[/bold blue] {mode_tag}")

    if is_update:
        console.print(f"[dim]Existing doc found at {dest_path} — merging.[/dim]\n")
        refused = find_refused("coding", {str(dest_path): existing_doc})
        if refused:
            show_error(refused[str(dest_path)])
            return {"type": doc_label, "path": str(dest_path), "status": "error"}

    events = get_generation_service().docgen_stream(
        source_code=source_code,
        doc_type=type_key,
        language=language,
        context_hint=context_hint,
        existing_doc=existing_doc,
    )
    try:
        answer = show_answer(events, console, "coding")
    except REQUEST_SPECIFIC_ERRORS as error:
        show_error(error)
        return {"type": doc_label, "path": str(dest_path), "status": "error"}
    if answer.is_cut:
        lost = f"{dest_path} was not written: it would be incomplete."
        console.print(Text(lost, style="red"))
        return {"type": doc_label, "path": str(dest_path), "status": "error"}

    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_text(answer.text.strip())
        status = "updated" if is_update else "created"
        console.print(f"[green]Saved -> {dest_path}[/green]\n")
    except Exception as e:
        console.print(f"[red]Error saving {dest_path}: {e}[/red]")
        status = "save error"

    return {"type": doc_label, "path": str(dest_path), "status": status}
