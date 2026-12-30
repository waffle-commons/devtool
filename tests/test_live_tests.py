"""Makes sure that the tests in ``live/`` never ask a real service by accident.

They cost money, and they would send something from every machine that has a key.
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    ("options", "found"),
    [
        ([], pytest.ExitCode.NO_TESTS_COLLECTED),
        (["-m", "not slow"], pytest.ExitCode.NO_TESTS_COLLECTED),
        (["-m", "live"], pytest.ExitCode.OK),
    ],
)
def test_live_tests_run_only_on_request(
    options: list[str], found: pytest.ExitCode
) -> None:
    command = [sys.executable, "-m", "pytest", "--collect-only", "tests/live"]
    listed = subprocess.run(
        [*command, "-p", "no:cacheprovider", *options], cwd=ROOT, capture_output=True
    )
    assert listed.returncode == found
