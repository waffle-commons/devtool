"""Programs that stand in for the command line tools of a vendor.

The real ones would use the account of whoever runs the tests. These note what they get,
then do what the test says. All of them are links to one script: macOS examines every new
program before its first start, which takes a second each time.
"""

import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

RECORDINGS = Path(__file__).parent / "fixtures" / "providers"

_LAUNCHER = """\
#!{python} -IS
import sys

with open(sys.argv[0] + ".py", encoding="utf-8") as file:
    exec(compile(file.read(), sys.argv[0], "exec"))
"""
_PROGRAM = """\
import json, os, stat, subprocess, sys, time

arguments = sys.argv[1:]
calls = sys.argv[0] + "-calls"
place = os.path.join(calls, f"{{len(os.listdir(calls)):03}}.json")
call = {{
    "arguments": arguments,
    "environment": dict(os.environ),
    "folder": os.getcwd(),
    "mode": stat.S_IMODE(os.stat(".").st_mode),
    "files": {{
        os.path.relpath(os.path.join(folder, name)): open(os.path.join(folder, name)).read()
        for folder, _, names in os.walk(".") for name in names
    }},
    "pids": [os.getpid()],
    "text": None,
}}

def note():
    with open(place, "w") as file:
        json.dump(call, file)

def read():
    call["text"] = sys.stdin.buffer.read().decode("utf-8", "replace")
    note()

def say(*lines):
    for line in lines:
        data = line if isinstance(line, bytes) else line.encode() + b"\\n"
        while data:
            data = data[os.write(1, data):]

def start_helper(**options):
    helper = subprocess.Popen(["/bin/sleep", "60"], **options)
    call["pids"].append(helper.pid)
    note()

def stall():
    time.sleep(60)

note()
{body}
"""


class FakeProgram:
    """A program whose behavior a test writes in Python.

    The code can use ``arguments``, and ``read()``, ``say(…)``, ``start_helper()`` and
    ``stall()``.
    """

    def __init__(self, path: Path, launcher: Path) -> None:
        self.path = path
        self._calls = Path(f"{path}-calls")
        self._calls.mkdir(parents=True)
        path.symlink_to(launcher)
        self.does("")

    def does(self, body: str) -> None:
        """Say what the program does from now on."""
        Path(f"{self.path}.py").write_text(_PROGRAM.format(body=body), encoding="utf-8")

    @property
    def calls(self) -> list[dict[str, Any]]:
        """What the program got each time, the first call first."""
        return [json.loads(p.read_text()) for p in sorted(self._calls.iterdir())]

    def is_gone(self) -> bool:
        """Tell whether all its processes end within a moment, helpers included."""
        pids = {pid for call in self.calls for pid in call["pids"]}
        assert pids, "it has never started"
        until = time.monotonic() + 5
        while any(map(_is_alive, pids)) and time.monotonic() < until:
            time.sleep(0.005)
        return not any(map(_is_alive, pids))


class Clock:
    """The time as a program's limits see it. It can run fast, so that no test waits."""

    def __init__(self) -> None:
        self.speed = 0.0  # seconds that pass each time somebody looks
        self._ahead = 0.0
        self._looks = 0
        self._jumps: dict[int, float] = {}

    def monotonic(self) -> float:
        self._looks += 1
        self._ahead += self.speed + self._jumps.pop(self._looks, 0)
        return time.monotonic() + self._ahead

    def skip(self, seconds: float, *, after: int = 1) -> None:
        """Let *seconds* pass at once, when somebody has looked *after* times more."""
        self._jumps[self._looks + after] = seconds


def write_launcher(path: Path) -> Path:
    """Write the script that all these programs are links to."""
    path.write_text(_LAUNCHER.format(python=sys.executable), encoding="utf-8")
    path.chmod(0o755)
    return path


def _is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def kill(pid: int) -> None:
    """End a process that a test left behind on purpose."""
    os.kill(pid, signal.SIGKILL)


def recording(name: str) -> list[str]:
    """Return the lines that the real program wrote once, such as ``claude_code/ok``."""
    return (RECORDINGS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()


def replay(lines: list[str], *, stderr: str = "", exit_code: int = 0) -> str:
    """Return the code that reads the text, then writes *lines* and ends."""
    return (
        f"read()\nsay(*{lines!r})\nos.write(2, {stderr.encode()!r})\n"
        f"sys.exit({exit_code})\n"
    )
