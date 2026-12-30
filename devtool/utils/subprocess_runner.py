"""The only way devtool starts a program that asks a model (RFC 028 §4.4).

One choke point for what such a program gets: the text through standard input, a few
environment variables, and an empty folder of its own. It never outlives the call:
however that ends, the program and its helpers are killed, and the folder is removed.
The same goes for a signal that ends devtool, such as when the terminal is closed.
This module raises typed errors and never prints.
"""

import hashlib
import os
import selectors
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import IO, Any, Self, cast

from ..config.environment import program_environment
from ..errors import (
    ConfigError,
    DevtoolError,
    ProviderResponseError,
    ProviderTimeout,
    ProviderUnavailable,
)
from .http_transport import EgressRecord
from .sse import iter_lines

TIME_LIMIT = 1800.0  # seconds for one answer, however much the program writes
_LOCAL_TIME_LIMIT = 30.0  # the same for what needs no model, such as --version
_GRACE = 5.0  # seconds for a program to end after its last word, or once it is killed
_TICK = 0.05  # seconds between two looks at a program that writes nothing
_CHUNK_SIZE = 64 * 1024
_MAX_OUTPUT = 64 * 1024 * 1024
_MAX_STDERR = 8 * 1024
# Windows has no SIGHUP. There, no program is started at all.
_ENDING_SIGNALS = (signal.SIGTERM, getattr(signal, "SIGHUP", signal.SIGTERM))
# Programs for developers follow the instructions that they find in the folders above.
_SIGNS_OF_A_PROJECT = (".git", ".agents", ".agent", "_agents", "_agent")

_turn = threading.Lock()  # one program at a time


class SubprocessRunner:
    """Starts one command line tool, always in the same conditions.

    Args:
        binary: Its name, or its absolute path.
        provider_name: Name used in errors, as given in the config.
        model: Model used in errors.
        host: The service that the program sends the text to, for ``on_egress``.
        variables: Environment variables for this program, besides the usual ones.
        install_hint: What to do if the program is missing.
        silence_limit: Seconds that it may write nothing.
        time_limit: Seconds that it may take in all.
        on_egress: Called before the program gets a text. If it raises, nothing is sent.
    """

    def __init__(
        self,
        binary: str,
        *,
        provider_name: str = "",
        model: str = "",
        host: str = "",
        variables: Mapping[str, str] | None = None,
        install_hint: str = "",
        silence_limit: float = 300,
        time_limit: float = TIME_LIMIT,
        on_egress: Callable[[EgressRecord], None] | None = None,
    ) -> None:
        self.binary = binary
        self.provider_name = provider_name
        self.time_limit = max(time_limit, silence_limit)
        self._model = model
        self._host = host
        self._environment = {**program_environment(), **(variables or {})}
        self._install_hint = install_hint
        self._silence_limit = silence_limit
        self._on_egress = on_egress

    def find_program(self) -> str:
        """Return the path of the program.

        Raises:
            ProviderUnavailable: If it is not installed, or cannot be used here.
        """
        if os.name != "posix":
            raise self.error(
                ProviderUnavailable,
                "devtool can only use such a program on macOS and Linux.",
                "Choose another provider.",
            )
        path = shutil.which(self.binary, path=self._environment["PATH"])
        if path is None:
            raise self.error(
                ProviderUnavailable,
                f"The program {self.binary} was not found.",
                self._install_hint,
            )
        return path

    def start(
        self,
        arguments: Sequence[str],
        text: str = "",
        *,
        files: Mapping[str, str] | None = None,
        is_local: bool = False,
    ) -> "Run":
        """Start the program in a new folder, and give it *text* through standard input.

        Args:
            arguments: What follows the name of the program. The other users of this
                machine can see them, so they never contain code.
            text: What the program sends to the model.
            files: What its folder contains: relative paths, each with a text.
            is_local: Whether nothing leaves the machine, as with ``--version``.

        Returns:
            The running program, to be used in a ``with`` block.

        Raises:
            DevtoolError: If it cannot be started.
        """
        program = self.find_program()
        data = text.encode("utf-8", errors="replace")
        with ExitStack() as cleanup:
            if not _turn.acquire(blocking=False):  # waiting for it could take forever
                raise self.error(
                    ProviderUnavailable,
                    f"{self.binary} is still busy with another answer.",
                    "devtool asks such a program one thing at a time. Try again.",
                )
            cleanup.callback(_turn.release)
            cleanup.callback(_listen_to_signals())
            try:
                folder = Path(
                    cleanup.enter_context(
                        tempfile.TemporaryDirectory(
                            prefix="devtool-", ignore_cleanup_errors=True
                        )
                    )
                )
                self._refuse_project_around(folder)
                _write_files(folder, files or {})
                if self._on_egress and not is_local:
                    digest = hashlib.sha256(data).hexdigest()
                    self._on_egress(EgressRecord(self._host, len(data), digest))
                process = subprocess.Popen(
                    [program, *arguments],
                    bufsize=0,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=folder,
                    env=self._environment,
                    start_new_session=True,  # its helpers can then be killed with it
                )
            except (OSError, ValueError) as exc:
                raise self.error(
                    ProviderUnavailable,
                    f"{self.binary} could not be started: {_describe(exc)}.",
                    self._install_hint,
                ) from exc
            cleanup.callback(_end, process)
            time_limit = _LOCAL_TIME_LIMIT if is_local else self.time_limit
            run = Run(self, process, data, self._silence_limit, time_limit)
            # This also happens if nobody closes it, and when devtool itself ends.
            run.close = weakref.finalize(run, cleanup.pop_all().close)
            return run

    def error(self, kind: type[DevtoolError], message: str, hint: str) -> DevtoolError:
        """Build an error that names the provider and the model."""
        return kind(
            message, provider_name=self.provider_name, model=self._model, hint=hint
        )

    def _refuse_project_around(self, folder: Path) -> None:
        """Refuse a folder where the program could find the instructions of a project."""
        for above in folder.resolve().parents:
            for name in _SIGNS_OF_A_PROJECT:
                if (above / name).exists():
                    raise self.error(
                        ConfigError,
                        f"The folder for temporary files is inside a project: {above} "
                        f"contains {name}. {self.binary} could follow instructions from "
                        "there.",
                        "Set the variable TMPDIR to a folder outside of any project.",
                    )


class Run:
    """A program at work. Leaving the ``with`` block ends it, whatever it is doing."""

    close: Callable[[], object]

    def __init__(
        self,
        runner: SubprocessRunner,
        process: subprocess.Popen[bytes],
        data: bytes,
        silence_limit: float,
        time_limit: float,
    ) -> None:
        self._runner = runner
        self._process = process
        self._unsent = memoryview(data)
        self._silence_limit = silence_limit
        self._time_limit = time_limit
        self._started = time.monotonic()
        self._received = 0
        self._stderr = b""
        self._stdin = cast(IO[bytes], process.stdin)
        self._pipes = selectors.PollSelector()
        self._pipes.register(self._stdin, selectors.EVENT_WRITE)
        for pipe in (process.stdout, process.stderr):
            self._pipes.register(cast(IO[bytes], pipe), selectors.EVENT_READ)
        os.set_blocking(self._stdin.fileno(), False)  # it takes only what fits

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def exit_code(self) -> int | None:
        """How the program ended, or None while it runs."""
        return self._process.returncode

    @property
    def stderr(self) -> str:
        """The end of what the program wrote to standard error so far."""
        return self._stderr.decode("utf-8", errors="replace")

    def lines(self) -> Iterator[str]:
        """Yield what the program writes, line by line, until it ends.

        Raises:
            ProviderTimeout: If it takes too long, or writes nothing for too long.
            ProviderResponseError: If it writes far more than an answer.
        """
        return iter_lines(self._chunks())

    def finish(self) -> None:
        """Let the program end by itself after its last word, for a few seconds."""
        until = time.monotonic() + _GRACE
        while not _has_ended(self._process) and time.monotonic() < until:
            self._exchange(_TICK)  # it could not end while a pipe is full
        self._exchange(0)  # what it wrote just before its end

    def _chunks(self) -> Iterator[bytes]:
        heard = time.monotonic()
        while not _has_ended(self._process):
            chunks = self._exchange(_TICK)
            if chunks:
                yield from chunks
                heard = time.monotonic()
            self._check_time(heard)
        # Its helpers are dead too. If a pipe is still open, somebody else holds it, so
        # this takes what is there and does not wait for more.
        until = time.monotonic() + _GRACE
        while (chunks := self._exchange(0)) and time.monotonic() < until:
            yield from chunks

    def _exchange(self, wait: float) -> list[bytes]:
        """Give the program more of its text, and return what it has written."""
        chunks = []
        for key, _ in self._pipes.select(wait):
            if key.fileobj is self._stdin:
                self._feed()
                continue
            chunk = os.read(key.fd, _CHUNK_SIZE)
            if not chunk:
                self._pipes.unregister(key.fileobj)
            elif key.fileobj is self._process.stdout:
                chunks.append(chunk)
                self._count(chunk)
            else:
                self._stderr = (self._stderr + chunk)[-_MAX_STDERR:]
        return chunks

    def _feed(self) -> None:
        """Write what fits into the pipe, and close it after the last part."""
        try:
            written = os.write(self._stdin.fileno(), self._unsent[:_CHUNK_SIZE])
        except BrokenPipeError:  # it wants no more; its answer or its end will say why
            written = len(self._unsent)
        self._unsent = self._unsent[written:]
        if not self._unsent:
            self._pipes.unregister(self._stdin)
            self._stdin.close()

    def _count(self, chunk: bytes) -> None:
        self._received += len(chunk)
        if self._received > _MAX_OUTPUT:
            raise self._runner.error(
                ProviderResponseError,
                f"{self._runner.binary} writes without end, so devtool stopped it.",
                "Check that this is the right program: the setting is called binary.",
            )

    def _check_time(self, heard: float) -> None:
        now = time.monotonic()
        name = self._runner.provider_name
        if now - heard > self._silence_limit:
            raise self._runner.error(
                ProviderTimeout,
                f"{self._runner.binary} wrote nothing for {self._silence_limit:g} "
                "seconds.",
                "The model may still be reasoning, or the input is too large. Raise "
                "request_timeout in .devtool.toml, under [general] or, for this "
                f"provider only, under [providers.{name}].",
            )
        if now - self._started > self._time_limit:
            raise self._runner.error(
                ProviderTimeout,
                f"{self._runner.binary} was not done after {self._time_limit:g} seconds.",
                "Send less code at once, or try again.",
            )


def _listen_to_signals() -> Callable[[], None]:
    """Let the signals that end devtool raise an exception, so that it cleans up first.

    Returns:
        What puts everything back as it was.
    """
    previous: dict[int, Any] = {}

    def restore() -> None:
        with suppress(ValueError):  # by now, this may be another thread
            for number, handler in previous.items():
                if signal.getsignal(number) is _stop:
                    signal.signal(number, handler)

    if threading.current_thread() is threading.main_thread():  # no other one may do it
        for number in _ENDING_SIGNALS:
            # One that is ignored, as with nohup, must stay so.
            if signal.getsignal(number) is signal.SIG_DFL:
                previous[number] = signal.signal(number, _stop)
    return restore


def _stop(number: int, _: object) -> None:
    """End devtool with the exit code that a shell gives to this signal."""
    for each in _ENDING_SIGNALS:  # a terminal sends two when it is closed
        signal.signal(each, signal.SIG_IGN)
    raise SystemExit(128 + number)


def _write_files(folder: Path, files: Mapping[str, str]) -> None:
    for name, content in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def _describe(exc: Exception) -> str:
    """Say why a program did not start, without the paths that Python adds."""
    reason = exc.strerror if isinstance(exc, OSError) else None
    return reason or type(exc).__name__


def _has_ended(process: subprocess.Popen[bytes]) -> bool:
    """Tell whether the program has ended. Its helpers then have to end as well."""
    if process.returncode is None and process.poll() is not None:
        # Only now: once the last member is gone, this number can be given to others.
        _kill_group(process)
    return process.returncode is not None


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    # There may be nobody left. macOS then says that it is not permitted.
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)


def _end(process: subprocess.Popen[bytes]) -> None:
    """Kill the program and its helpers, unless they have ended, and forget them."""
    if process.returncode is None:
        _kill_group(process)
    for pipe in (process.stdin, process.stdout, process.stderr):
        if pipe:
            pipe.close()
    with suppress(subprocess.TimeoutExpired):
        process.wait(_GRACE)
