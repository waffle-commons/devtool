"""Architecture rules that a linter does not check."""

import re
from pathlib import Path

import pytest

UTILS = Path(__file__).parents[1] / "devtool" / "utils"


@pytest.mark.parametrize("path", sorted(UTILS.rglob("*.py")), ids=lambda p: p.name)
def test_utils_never_print(path: Path) -> None:
    """Infrastructure raises typed errors; only commands talk to the user (RFC 028)."""
    assert not re.search(r"\bprint\(|\bConsole\b|sys\.std(out|err)", path.read_text())
