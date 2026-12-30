"""Models and answers for tests, as the event streams that real ones produce."""

from __future__ import annotations

from typing import Iterator

from devtool.errors import DevtoolError
from devtool.interfaces import ChatRequest, ILanguageModel, ModelInfo, StreamEvent


def answer(
    text: str, thinking: str = "", stop_reason: str = "end"
) -> Iterator[StreamEvent]:
    """Stream *text* in two chunks, after some reasoning if there is any."""
    if thinking:
        yield StreamEvent("thinking", thinking)
    middle = len(text) // 2
    yield StreamEvent("text", text[:middle])
    yield StreamEvent("text", text[middle:])
    yield StreamEvent("done", stop_reason=stop_reason)


def failing(error: DevtoolError) -> Iterator[StreamEvent]:
    """Return a stream that fails as soon as it is read."""
    raise error
    yield


class FakeLanguageModel(ILanguageModel):
    """Gives the same answer to every request, and remembers the requests."""

    def __init__(self, name: str, text: str = "ok", **how: str) -> None:
        self.info = ModelInfo("fake", "fake", name, "local", "local")
        self.requests: list[ChatRequest] = []
        self._text, self._how = text, how

    def stream_events(self, request: ChatRequest) -> Iterator[StreamEvent]:
        self.requests.append(request)
        return answer(self._text, **self._how)
