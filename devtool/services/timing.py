"""Measures how each request to a model goes, for ``--verbose`` (RFC 028 §7).

It never keeps anything of what is asked or answered.
"""

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from ..errors import DevtoolError
from ..interfaces import (
    ChatRequest,
    Completion,
    ILanguageModel,
    StreamEvent,
    Usage,
)


@dataclass(frozen=True)
class Timing:
    """How one request went.

    ``first_event`` is the number of seconds until the model began to write, if the answer
    was streamed. ``outcome`` is why the answer ended, or the title of the error.
    """

    seconds: float
    outcome: str
    first_event: float | None = None
    usage: Usage | None = None


class TimedLanguageModel(ILanguageModel):
    """A model whose requests are measured.

    Args:
        model: The model itself.
        report: Gets the result of each request, once it is over.
        clock: Returns the time in seconds.
    """

    def __init__(
        self,
        model: ILanguageModel,
        report: Callable[[Timing], None],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.info = model.info
        self._model = model
        self._report = report
        self._clock = clock

    def stream_events(self, request: ChatRequest) -> Iterator[StreamEvent]:
        """Answer step by step. Time counts from the moment when the answer is read."""
        return self._watch(self._model.stream_events(request))

    def _watch(self, events: Iterator[StreamEvent]) -> Iterator[StreamEvent]:
        started, first, usage, outcome = self._clock(), None, None, "interrupted"
        try:
            for event in events:
                if first is None and event.text:
                    first = self._clock() - started
                usage = event.usage or usage
                if event.kind == "done":
                    outcome = event.stop_reason or "end"
                yield event
        except DevtoolError as error:
            outcome = error.title
            raise
        finally:
            self._report(Timing(self._clock() - started, outcome, first, usage))

    def complete(self, request: ChatRequest) -> Completion:
        """Answer in one piece."""
        started, outcome, usage = self._clock(), "interrupted", None
        try:
            answer = self._model.complete(request)
            outcome, usage = answer.stop_reason or "end", answer.usage
            return answer
        except DevtoolError as error:
            outcome = error.title
            raise
        finally:
            seconds = self._clock() - started
            self._report(Timing(seconds, outcome, usage=usage))
