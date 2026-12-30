"""What commands do with the files of a folder before they send them."""

from collections.abc import Iterable, Sequence
from pathlib import Path

from ..utils.path_utils import short_path, split_strays
from ._errors import show_warning


def keep_inside(files: Iterable[Path], root: Path) -> list[Path]:
    """Leave out the links that lead out of the repository around *root*, and say so."""
    inside, strays = split_strays(files, root)
    warn_about_strays(map(short_path, strays))
    return inside


def warn_about_strays(links: Iterable[str]) -> None:
    """Say which links are left out, if there are any."""
    names = sorted(links)
    if names:
        show_warning(
            "These links lead out of the repository, so devtool does not read them: "
            f"{name_some(names)}."
        )


def name_some(files: Sequence[str]) -> str:
    """List the first files, and say how many more there are."""
    more = f" and {len(files) - 3} more" if len(files) > 3 else ""
    return f"{', '.join(files[:3])}{more}"
