"""Shared helpers for RAG context injection across commands.

Eliminates the duplicated RAG pattern that was repeated in
pre_review.py, sec_audit.py, testgen.py, and repo_analysis.py.
"""

from typing import TYPE_CHECKING, Optional

from rich.console import Console
from rich.markup import escape

from ..container import find_route, get_config, get_rag_service, get_selections
from ..services.routing import find_covered
from ..utils import index_files
from ._errors import show_warning

if TYPE_CHECKING:
    from ..services.rag_service import RAGService


def index_command(target_dir: str, *options: str) -> str:
    """Return the command that builds the index which this run needs, for a hint.

    It has the same model for embeddings, if that was chosen on the command line.
    """
    flags = get_selections()[0]
    if "embedding" in find_covered(flags, get_config()):
        options = (*options, "-m", f"embedding={find_route('embedding').label}")
    return index_files.index_command(target_dir, *options)


def warn_about_outdated(rag_service: "RAGService", target_dir: str) -> None:
    """Say what searches left out, because the files do not contain it anymore."""
    files = sorted(rag_service.outdated)
    if not files:
        return
    rag_service.outdated.clear()
    show_warning(
        f"The index also has text that is not in the files anymore, so devtool does not "
        f"send it: {_name_some(files)}. To update the index, run "
        f"`{index_command(target_dir, '--update')}`."
    )


def warn_about_gaps(rag_service: "RAGService") -> None:
    """Say what the new index lacks, because the model could not describe it."""
    skipped, shortened = sorted(rag_service.skipped), sorted(rag_service.shortened)
    if skipped:
        show_warning(
            "The embedding model gave no usable vector for a part of these files, so "
            f"searches cannot find it: {_name_some(skipped)}."
        )
    if shortened:
        show_warning(
            "Some chunks of these files are too long for the embedding model, so searches "
            f"only know how they start: {_name_some(shortened)}."
        )


def _name_some(files: list[str]) -> str:
    more = f" and {len(files) - 3} more" if len(files) > 3 else ""
    return f"{', '.join(files[:3])}{more}"


def fetch_rag_context(
    query: str,
    console: Console,
    *,
    top_k: int = 5,
    target_dir: str = ".",
    label: str = "context",
    max_distance: float = float("inf"),
) -> Optional[str]:
    """Fetch RAG context if an index exists, with standardized UI feedback (RFC 016).

    Args:
        query: Natural language query or code snippet.
        console: Rich console for output.
        top_k: Number of chunks to retrieve (default 5).
        target_dir: Root directory with the index (default ".").
        label: Description label for output messages (default "context").
        max_distance: Confidence threshold; exclude chunks beyond this (default inf, no filtering).

    Returns:
        The formatted context string, or None if unavailable.
    """
    rag_service = get_rag_service()

    if not rag_service.find_index(target_dir):
        console.print(
            "[yellow]--use-rag was set but no index found. Run "
            f"`{escape(index_command(target_dir))}` first. Continuing without RAG.[/yellow]"
        )
        return None

    console.print(f"[dim cyan]Fetching {label} from RAG index...[/dim cyan]")
    results = rag_service.search(
        query, target_dir=target_dir, top_k=top_k, max_distance=max_distance
    )
    rag_context = rag_service.format_rag_context(results)
    warn_about_outdated(rag_service, target_dir)

    if rag_context:
        console.print(
            f"[dim cyan]Injected {len(results)} {label} chunk(s) from the RAG index.[/dim cyan]"
        )
    else:
        # Check if this is due to threshold filtering (only if max_distance is not infinity)
        if max_distance != float("inf"):
            try:
                best_distance = rag_service.closest_distance(query, target_dir)
                if best_distance is not None:
                    console.print(
                        f"[yellow]No {label} chunks met confidence threshold (max distance: {max_distance}). "
                        f"Best match distance: {best_distance:.4f}.[/yellow]"
                    )
                else:
                    console.print(
                        f"[yellow]RAG search returned no relevant {label} chunks.[/yellow]"
                    )
            except Exception:
                console.print(
                    f"[yellow]RAG search returned no relevant {label} chunks.[/yellow]"
                )
        else:
            console.print(
                f"[yellow]RAG search returned no relevant {label} chunks.[/yellow]"
            )

    return rag_context
