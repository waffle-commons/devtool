"""What the adapters for command line tools have in common (RFC 028 §6.4, §6.5).

Such a tool is made to work on files and to run commands. Here it only writes text: the
adapter takes its tools away, checks that they are gone, and stops it at the first sign of
one. How the tool signs in is its own business, and devtool never looks at it.
"""

import re
from abc import abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Protocol

from ...config.providers import SERVED_MODEL
from ...errors import (
    ConfigError,
    DevtoolError,
    PolicyError,
    ProviderResponseError,
    ProviderUnavailable,
)
from ...interfaces import (
    Capabilities,
    ChatRequest,
    GenerationOptions,
    ILanguageModel,
    ModelInfo,
    StreamEvent,
)
from ..bridge_usage import count_call
from ..sse import parse_ndjson
from ..subprocess_runner import Run, SubprocessRunner

MAX_DETAIL = 500  # characters of what a program says
_HIDDEN = "[hidden]"
_PRIVATE = re.compile(
    # E-mail addresses. It only looks at the start of a word, and only once: a very long
    # one would take minutes otherwise.
    r"(?<![\w.+-])[\w.+-]++@[\w-]+(\.[\w-]+)+"
    r"|\b(sk-|ya29\.|AIza|eyJ|gh[pousr]_)[\w.~+/=-]{8,}"  # keys and tokens
    r"|(?<=\bbearer )\S+",
    re.IGNORECASE,
)

_versions: dict[str, tuple[int, ...]] = {}  # of the programs that this run has checked


class Failure(Exception):
    """The program says that a call failed.

    ``category`` is its own name for the kind of failure, if it gives one, and ``limit``
    what it says about the limits of the plan.
    """

    def __init__(
        self,
        message: str = "",
        category: str = "",
        limit: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.category = category
        self.limit = limit or {}


class Reader(Protocol):
    """Follows what a program writes during one call."""

    def read(self, part: dict[str, Any]) -> list[StreamEvent]:
        """Return what *part* adds to the answer. ``done`` comes with its last part.

        Raises:
            Failure: If the program says that the call failed.
            DevtoolError: If the program must not go on.
        """


@dataclass(frozen=True)
class Outcome:
    """What a program wrote until it ended."""

    exit_code: int | None
    output: str
    stderr: str


class BridgeLanguageModel(ILanguageModel):
    """Text generation with a command line tool that the user has signed in to.

    Args:
        runner: Starts the program.
        model: One of its models, or ``default`` to leave the choice to the program.
        options: Used for the options that a request leaves unset.
    """

    provider_type: ClassVar[str]
    title: ClassVar[str]
    minimum_version: ClassVar[tuple[int, int, int]]
    install_hint: ClassVar[str]
    variables: ClassVar[Mapping[str, str]]
    capabilities: ClassVar[Capabilities]

    def __init__(
        self,
        runner: SubprocessRunner,
        model: str,
        *,
        options: GenerationOptions = GenerationOptions(),
    ) -> None:
        if model.startswith("-"):  # the program would take it for one of its flags
            raise runner.error(
                ConfigError,
                f"{model} is not the name of a model.",
                f"Write {runner.provider_name}/<model>.",
            )
        self.info = ModelInfo(
            provider_name=runner.provider_name,
            provider_type=self.provider_type,
            model=model,
            locality="cloud",
            access_mode="subscription",
            capabilities=self.capabilities,
        )
        self.error = runner.error
        self._runner = runner
        self._options = options

    def stream_events(self, request: ChatRequest) -> Iterator[StreamEvent]:
        """Answer step by step, as the model writes."""
        [message] = request.messages
        options = request.options.with_defaults(self._options)
        count_call(self.title)
        yield from self._answer(request.system, message.content, options)

    @abstractmethod
    def list_models(self) -> list[dict[str, Any]]:
        """Return the models of the plan, each with an ``id``."""

    @abstractmethod
    def _answer(
        self, system: str, text: str, options: GenerationOptions
    ) -> Iterator[StreamEvent]:
        """Start the program, and yield the events of its answer."""

    @abstractmethod
    def _explain(self, failure: Failure, stderr: str) -> DevtoolError:
        """Turn a failure that the program reports into one of our errors."""

    def check_version(self) -> None:
        """Make sure that the program knows the flags that take its tools away.

        Each program is asked once, however many models are built.

        Raises:
            ProviderUnavailable: If it is missing, or too old.
        """
        program = self._runner.find_program()
        if program not in _versions:
            outcome = self._run(["--version"], is_local=True)
            found = re.search(r"(\d+)\.(\d+)\.(\d+)", outcome.output)
            if not found:
                raise self.error(
                    ProviderUnavailable,
                    f"{self._runner.binary} does not tell its version.",
                    f"Check that it is {self.title}. {self.install_hint}",
                )
            _versions[program] = tuple(map(int, found.groups()))
        if _versions[program] < self.minimum_version:
            wanted, present = (
                ".".join(map(str, version))
                for version in (self.minimum_version, _versions[program])
            )
            raise self.error(
                ProviderUnavailable,
                f"{self.title} {present} is too old: devtool needs {wanted} or later.",
                f"Update it. {self.install_hint}",
            )

    def _model_flag(self) -> list[str]:
        model = self.info.model
        return [] if model == SERVED_MODEL else ["--model", model]

    def _run(self, arguments: Sequence[str], *, is_local: bool = False) -> Outcome:
        """Run the program without a text, and wait until it ends."""
        with self._runner.start(arguments, is_local=is_local) as run:
            output = "\n".join(run.lines())
            return Outcome(run.exit_code, output, run.stderr)

    def _follow(self, run: Run, reader: Reader) -> Iterator[StreamEvent]:
        """Yield the events of an answer, up to the last word of the program.

        Raises:
            DevtoolError: If the call failed, or if there is no last word.
        """
        try:
            for part in parse_ndjson(run.lines()):
                events = self._read(reader, part)
                is_last = any(event.kind == "done" for event in events)
                if is_last:
                    run.finish()
                yield from events
                if is_last:
                    return
            raise Failure()
        except Failure as failure:
            run.finish()  # what it writes to stderr comes last
            raise self._explain(failure, run.stderr) from None

    def _read(self, reader: Reader, part: dict[str, Any]) -> list[StreamEvent]:
        try:
            events = reader.read(part)
        except (AttributeError, KeyError, TypeError) as exc:
            raise self._malformed() from exc
        if not all(isinstance(event.text, str) for event in events):
            raise self._malformed()
        return events

    def _malformed(self) -> DevtoolError:
        return self.error(
            ProviderResponseError,
            f"{self.title} answered in an unexpected format.",
            "A new version may have changed it. Look for an update of devtool.",
        )

    def refuse(self, reason: str) -> DevtoolError:
        """Build the error for a program that must not go on."""
        return self.error(
            PolicyError,
            f"devtool stopped {self.title}: {reason}",
            "It may only write text here. Look for an update of devtool, or choose "
            "another model.",
        )

    def _failed(self, failure: Failure, stderr: str) -> DevtoolError:
        """Build the error for a failure without a better name."""
        detail = clean(failure.message)[:MAX_DETAIL] or clean(stderr)[-MAX_DETAIL:]
        return self.error(
            ProviderResponseError,
            (
                f"{self.title} failed: {detail}"
                if detail
                else f"{self.title} ended without an answer."
            ),
            f"Try again. If it keeps happening, try {self._runner.binary} by itself.",
        )


def clean(text: str) -> str:
    """Return what a program says, safe to show, and without what is private.

    An error may be copied into a public place, with the name or the address in it.
    """
    text = "".join(c if c.isprintable() or c == "\n" else " " for c in text)
    for home in (Path.home().resolve(), Path.home()):
        text = text.replace(str(home), "~")
    return _PRIVATE.sub(_HIDDEN, text).strip()
