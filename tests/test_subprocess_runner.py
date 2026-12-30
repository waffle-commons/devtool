"""Tests for devtool.utils.subprocess_runner — starting a program that asks a model.

What matters: the program gets nothing that it does not need, nothing makes devtool wait
forever, and neither the program nor its helpers outlive the call.
"""

import hashlib
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from devtool.errors import (
    ConfigError,
    PolicyError,
    ProviderResponseError,
    ProviderTimeout,
    ProviderUnavailable,
)
from devtool.utils import subprocess_runner
from devtool.utils.http_transport import EgressRecord
from devtool.utils.subprocess_runner import SubprocessRunner

from .program_fakes import Clock, FakeProgram, kill

pytestmark = pytest.mark.skipif(os.name != "posix", reason="not on Windows")

FOREIGN = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDECODE",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "AWS_SECRET_ACCESS_KEY",
    "NODE_OPTIONS",
    "PYTHONPATH",
)


@pytest.fixture
def program(make_program: Callable[[str], FakeProgram]) -> FakeProgram:
    return make_program("tool")


@pytest.fixture(autouse=True)
def temporary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The folder for temporary files, which every test leaves empty."""
    folder = tmp_path / "temporary"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    yield folder
    assert list(folder.iterdir()) == []


def _runner(program: FakeProgram, **settings: Any) -> SubprocessRunner:
    return SubprocessRunner(
        str(program.path),
        **{"provider_name": "plan", "model": "m", "silence_limit": 20, **settings},
    )


def _run(runner: SubprocessRunner, *arguments: str, text: str = "") -> list[str]:
    with runner.start(arguments, text) as run:
        return list(run.lines())


# ── What the program gets ────────────────────────────────────────────────────


def test_the_program_gets_only_what_it_needs(
    program: FakeProgram, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in FOREIGN:
        monkeypatch.setenv(name, "not-a-real-key")
    program.does('read()\nsay("héllo", "last")')
    runner = _runner(program, variables={"SPECIAL": "1"})
    files = {"a/b/notes.md": "be brief é"}
    with runner.start(["--flag", "two words"], "the code é\n", files=files) as run:
        assert list(run.lines()) == ["héllo", "last"]
        assert run.exit_code == 0
    [call] = program.calls
    assert call["arguments"] == ["--flag", "two words"]
    assert call["text"] == "the code é\n"
    assert call["files"] == {"a/b/notes.md": "be brief é"}
    assert call["mode"] == 0o700
    assert Path(call["folder"]).name.startswith("devtool-")
    assert not Path(call["folder"]).is_relative_to(project)
    assert not Path(call["folder"]).exists()
    environment = call["environment"]
    assert not {*FOREIGN} & {*environment}
    assert "not-a-real-key" not in str(environment)
    assert (environment["SPECIAL"], environment["HOME"]) == ("1", str(Path.home()))


def test_each_call_has_a_folder_of_its_own(program: FakeProgram) -> None:
    program.does('open("left", "w").write("x")\nos.mkdir("sub")')
    _run(_runner(program))
    _run(_runner(program))
    first, second = program.calls
    assert first["folder"] != second["folder"]
    assert second["files"] == {}


def test_text_that_is_not_valid_arrives(program: FakeProgram) -> None:
    program.does('read()\nsay(b"\\xff\\xfe ok\\r\\nno end")')
    assert _run(_runner(program), text="a\udcffb") == ["\ufffd\ufffd ok", "no end"]
    assert program.calls[0]["text"] == "a?b"


# ── Nothing makes devtool wait forever ───────────────────────────────────────


def test_a_large_text_while_the_program_writes(program: FakeProgram) -> None:
    """Both sides would wait for each other if devtool waited until its text fits."""
    program.does("""
os.read(0, 1000)
line = "x" * 1023
for _ in range(500):
    say(line)
    os.write(2, b"y" * 1000)
read()
say("done")
""")
    lines = _run(_runner(program), text="z" * 3_000_000)
    assert len(lines) == 501 and lines[-1] == "done"
    assert len(program.calls[0]["text"]) == 3_000_000 - 1000


def test_errors_are_kept_in_part(program: FakeProgram) -> None:
    program.does('os.write(2, b"x" * 300_000 + b" the reason")\nsay("out")')
    with _runner(program).start([]) as run:
        assert list(run.lines()) == ["out"]
        assert run.stderr.endswith("x the reason")
        assert len(run.stderr) == 8 * 1024


def test_a_quick_program_is_heard_too(program: FakeProgram) -> None:
    """It has ended before devtool looks for the first time."""
    program.does('say("one", "two")\nos.write(2, b"the reason")\nsys.exit(2)')
    with _runner(program).start([]) as run:
        run._process.wait()
        assert list(run.lines()) == ["one", "two"]
        assert (run.exit_code, run.stderr) == (2, "the reason")


def test_a_program_that_does_not_read_its_text(program: FakeProgram) -> None:
    program.does('os.close(0)\nsay("no thanks")\nsys.exit(3)')
    with _runner(program).start([], "z" * 3_000_000) as run:
        assert list(run.lines()) == ["no thanks"]
        assert run.exit_code == 3


@pytest.mark.parametrize(
    "then", ["", "os.close(1)\nos.close(2)\n"], ids=["silent", "closed"]
)
def test_a_program_that_says_nothing_anymore(
    program: FakeProgram, clock: Clock, then: str
) -> None:
    program.does(f'start_helper()\nsay("one")\n{then}stall()')
    with pytest.raises(ProviderTimeout, match="wrote nothing for 20 sec") as caught:
        with _runner(program).start([], "z" * 200_000) as run:
            lines = run.lines()
            assert next(lines) == "one"
            clock.speed = 5
            next(lines)
    assert "under [providers.plan]" in caught.value.hint
    assert (caught.value.provider_name, caught.value.model) == ("plan", "m")
    assert program.is_gone()


@pytest.mark.parametrize(("is_local", "limit"), [(False, 50), (True, 30)])
def test_a_program_that_is_never_done(
    program: FakeProgram, clock: Clock, is_local: bool, limit: int
) -> None:
    program.does('start_helper()\nwhile True:\n    say("on")\n    time.sleep(0.001)')
    runner = _runner(program, time_limit=50)
    with pytest.raises(ProviderTimeout, match=f"was not done after {limit} seconds"):
        with runner.start([], is_local=is_local) as run:
            for _ in run.lines():
                clock.speed = 0.5
    assert program.is_gone()


def test_the_limit_for_silence_can_be_the_longer_one(program: FakeProgram) -> None:
    assert _runner(program, silence_limit=9000).time_limit == 9000


def test_the_time_that_the_reader_takes_is_not_silence(
    program: FakeProgram, clock: Clock
) -> None:
    program.does('say("one")\nread()\nsay("two")')
    with _runner(program).start([]) as run:
        lines = run.lines()
        assert next(lines) == "one"
        clock.skip(1000)
        assert list(lines) == ["two"]


def test_a_program_that_writes_without_end(
    program: FakeProgram, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess_runner, "_MAX_OUTPUT", 100_000)
    program.does('while True:\n    say(b"y" * 1000)')
    with pytest.raises(ProviderResponseError, match="without end"):
        _run(_runner(program))
    assert program.is_gone()


# ── Nothing outlives the call ────────────────────────────────────────────────


def test_a_helper_does_not_outlive_the_program(program: FakeProgram) -> None:
    """It also holds the pipes open, which must not delay the end."""
    program.does('start_helper()\nsay("done")')
    assert _run(_runner(program)) == ["done"]
    assert program.is_gone()


def test_a_helper_that_leaves_the_group_delays_nothing(program: FakeProgram) -> None:
    program.does('start_helper(start_new_session=True)\nsay("done")')
    assert _run(_runner(program)) == ["done"]
    kill(program.calls[0]["pids"][1])


def test_the_reader_can_stop_early(program: FakeProgram) -> None:
    program.does('start_helper()\nsay("one", "two")\nstall()')
    with _runner(program).start([]) as run:
        assert next(run.lines()) == "one"
    assert program.is_gone()


@pytest.mark.parametrize("error", [KeyboardInterrupt, ValueError])
def test_an_interruption_ends_the_program(
    program: FakeProgram, error: type[BaseException]
) -> None:
    program.does('start_helper()\nsay("one")\nstall()')
    with pytest.raises(error):
        with _runner(program).start([]) as run:
            for _ in run.lines():
                raise error
    assert program.is_gone()


def test_a_run_that_nobody_closes_ends_too(program: FakeProgram) -> None:
    program.does('start_helper()\nsay("one")\nstall()')
    run = _runner(program).start([])
    assert next(run.lines()) == "one"
    del run
    assert program.is_gone()


@pytest.fixture
def start_devtool(
    program: FakeProgram, temporary: Path
) -> Iterator[Callable[..., subprocess.Popen[str]]]:
    """Start another Python that starts the program, and then does what a test says."""
    started: list[subprocess.Popen[str]] = []

    def start(end: str, *, before: str = "") -> subprocess.Popen[str]:
        program.does('start_helper()\nsay("one")\nstall()')
        code = f"""
import signal, tempfile
from devtool.utils.subprocess_runner import SubprocessRunner
tempfile.tempdir = {str(temporary)!r}
{before}
kept = SubprocessRunner({str(program.path)!r}).start([])
lines = kept.lines()
assert next(lines) == "one"
print("ready", flush=True)
{end}
"""
        command = [sys.executable, "-c", code]
        root = Path(__file__).parents[1]
        process = subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE, text=True)
        started.append(process)
        assert process.stdout and process.stdout.readline() == "ready\n"
        return process

    yield start
    for process in started:
        process.kill()
        process.communicate()


def test_the_program_ends_with_devtool(
    program: FakeProgram, start_devtool: Callable[..., subprocess.Popen[str]]
) -> None:
    assert start_devtool("raise SystemExit(7)").wait(60) == 7
    assert program.is_gone()


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGHUP])
def test_a_signal_that_ends_devtool_ends_the_program_too(
    program: FakeProgram,
    start_devtool: Callable[..., subprocess.Popen[str]],
    number: signal.Signals,
) -> None:
    """A closed terminal sends one, and then another one that must not stop the rest."""
    slow = "import time"
    end = "try:\n    list(lines)\nfinally:\n    kept.close()\n    time.sleep(0.3)\n"
    process = start_devtool(end + '    print("in order", flush=True)', before=slow)
    process.send_signal(number)
    time.sleep(0.1)
    process.send_signal(number)
    output, _ = process.communicate(timeout=60)
    assert (process.returncode, output) == (128 + number, "in order\n")
    assert program.is_gone()


def test_a_signal_that_is_ignored_stays_so(
    program: FakeProgram, start_devtool: Callable[..., subprocess.Popen[str]]
) -> None:
    """With nohup, devtool goes on when the terminal is closed."""
    ignore = "signal.signal(signal.SIGHUP, signal.SIG_IGN)"
    process = start_devtool("list(lines)", before=ignore)
    process.send_signal(signal.SIGHUP)
    with pytest.raises(subprocess.TimeoutExpired):
        process.wait(0.3)
    process.send_signal(signal.SIGTERM)
    assert process.wait(60) == 128 + signal.SIGTERM
    assert program.is_gone()


def test_signals_mean_the_same_again_afterwards(program: FakeProgram) -> None:
    numbers = (signal.SIGTERM, signal.SIGHUP)
    before = [signal.getsignal(number) for number in numbers]
    with _runner(program).start([]) as run:
        assert [signal.getsignal(number) for number in numbers] != before
        list(run.lines())
    assert [signal.getsignal(number) for number in numbers] == before


def test_the_program_may_finish(program: FakeProgram) -> None:
    program.does('say("result")\nsay("x" * 300_000)\nsys.exit(4)')
    with _runner(program).start([]) as run:
        assert next(run.lines()) == "result"
        run.finish()
        assert run.exit_code == 4


def test_the_last_words_are_kept(program: FakeProgram) -> None:
    """It can end between two looks of devtool, and the reason comes last."""
    program.does('say("failed")\nos.write(2, b"the reason")\nsys.exit(2)')
    with _runner(program).start([]) as run:
        run._process.wait()
        run.finish()
        assert (run.exit_code, run.stderr) == (2, "the reason")


def test_the_program_may_not_finish_forever(program: FakeProgram, clock: Clock) -> None:
    program.does('start_helper()\nsay("result")\nstall()')
    with _runner(program).start([]) as run:
        assert next(run.lines()) == "result"
        clock.speed = 1
        run.finish()
        assert run.exit_code is None
    assert program.is_gone()


def test_one_program_at_a_time(program: FakeProgram) -> None:
    program.does('say("one")\nread()')
    runner = _runner(program)
    with runner.start([]):
        with pytest.raises(ProviderUnavailable, match="still busy"):
            runner.start([])
    assert _run(runner) == ["one"]
    assert len(program.calls) <= 2


# ── A program that cannot start ──────────────────────────────────────────────


def test_a_program_that_is_missing(
    program: FakeProgram, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one that comes with a repository does not count, whatever the PATH says."""
    monkeypatch.setenv("PATH", ".:tools")
    (project / "tools").mkdir()
    for place in (project / "tool", project / "tools" / "tool"):
        place.symlink_to(program.path)
    runner = SubprocessRunner("tool", provider_name="plan", install_hint="Get it.")
    with pytest.raises(ProviderUnavailable, match="tool was not found") as caught:
        runner.start([])
    assert caught.value.hint == "Get it."
    monkeypatch.setenv("PATH", f".:{program.path.parent}")
    assert SubprocessRunner("tool").find_program() == str(program.path)


def test_no_test_can_start_a_real_program() -> None:
    """It would use the account of whoever runs the tests."""
    with pytest.raises(AssertionError, match="was not made by a test"):
        SubprocessRunner("ls").find_program()


def test_a_file_that_is_no_program(tmp_path: Path) -> None:
    path = tmp_path / "broken"
    path.write_bytes(b"\x00\x01 nothing that can run")
    path.chmod(0o755)
    with pytest.raises(ProviderUnavailable, match="could not be started: ") as caught:
        SubprocessRunner(str(path)).start([])
    assert str(tmp_path) not in caught.value.message.split(": ", 1)[1]
    path.chmod(0o644)
    with pytest.raises(ProviderUnavailable, match="was not found"):
        SubprocessRunner(str(path)).start([])


def test_an_argument_that_cannot_be_passed_on(program: FakeProgram) -> None:
    with pytest.raises(ProviderUnavailable, match="could not be started: ValueError"):
        _runner(program).start(["a\0b"])
    assert program.calls == []


def test_there_are_no_such_programs_on_windows(
    program: FakeProgram, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = _runner(program)
    with monkeypatch.context() as patch:
        patch.setattr(subprocess_runner.os, "name", "nt")
        with pytest.raises(ProviderUnavailable) as caught:
            runner.find_program()
    assert "macOS and Linux" in caught.value.message


@pytest.mark.parametrize("name", [".git", ".agents", "_agents"])
def test_the_folder_must_not_be_inside_a_project(
    program: FakeProgram, temporary: Path, name: str
) -> None:
    (temporary.parent / name).mkdir()
    with pytest.raises(ConfigError, match=f"contains {name}") as caught:
        _runner(program).start([])
    assert "TMPDIR" in caught.value.hint
    assert program.calls == []


# ── What devtool writes down about it ────────────────────────────────────────


def test_what_leaves_is_reported_first(program: FakeProgram) -> None:
    program.does("read()")
    seen: list[tuple[EgressRecord, int]] = []
    runner = _runner(
        program,
        host="model.example",
        on_egress=lambda record: seen.append((record, len(program.calls))),
    )
    _run(runner, text="the code é")
    data = "the code é".encode()
    digest = hashlib.sha256(data).hexdigest()
    assert seen == [(EgressRecord("model.example", len(data), digest), 0)]
    with runner.start(["--version"], is_local=True) as run:
        assert list(run.lines()) == []
    assert len(seen) == 1


def test_nothing_starts_if_it_may_not_leave(program: FakeProgram) -> None:
    def refuse(record: EgressRecord) -> None:
        raise PolicyError("no")

    with pytest.raises(PolicyError):
        _runner(program, on_egress=refuse).start([], "code")
    assert program.calls == []
    _run(_runner(program))  # the next one does not have to wait
