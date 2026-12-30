"""Turns model output into display state, keeping reasoning apart from the answer."""

import re
from dataclasses import dataclass, replace
from typing import Iterable, Iterator, Literal

from .interfaces import StreamEvent, Usage

_THINK_TAG = re.compile(r"</?think>")
_THINK_TAGS = ("<think>", "</think>")


@dataclass
class ReviewState:
    thinking: str = ""
    final: str = ""
    is_thinking_block: bool = False
    usage: Usage | None = None
    stop_reason: str | None = None


class ThinkTagSplitter:
    """Separates inline ``<think>`` blocks from the answer, however the text is chunked.

    Text that could still turn into a tag is held back until the next chunk settles it:
    at most ``len("</think>") - 1`` characters.

    Only the tags around the reasoning count, and those are never emitted. Once the
    answer has started, a tag is something the answer talks about: it stays in the text.

    Some models open the block in their prompt template and only send ``</think>``. When
    that is the first tag seen, the text before it is declared to be reasoning.
    """

    def __init__(self) -> None:
        self._held = ""
        self._thinking = False
        self._answering = False
        self._seen_tag = False

    def feed(self, chunk: str) -> list[StreamEvent]:
        """Return the events that *chunk* settles."""
        buffer = self._held + chunk
        events: list[StreamEvent] = []
        position = 0
        for tag in _THINK_TAG.finditer(buffer):
            text = buffer[position : tag.start()]
            opens = tag.group() == "<think>"
            if opens:
                quoted = self._thinking or self._answering or bool(text.strip())
            else:
                quoted = self._seen_tag and not self._thinking
            self._seen_tag = True
            if quoted:
                continue
            events += self._event(text)
            if not opens and not self._thinking:
                events.append(StreamEvent("text_was_thinking"))
            self._thinking, self._answering = opens, False
            position = tag.end()
        rest = buffer[position:]
        keep = self._possible_tag_length(rest)
        self._held = rest[len(rest) - keep :]
        return events + self._event(rest[: len(rest) - keep])

    def flush(self) -> list[StreamEvent]:
        """Return what was held back: the stream ended, so it was not a tag."""
        held, self._held = self._held, ""
        return self._event(held)

    def _event(self, text: str) -> list[StreamEvent]:
        kind: Literal["text", "thinking"] = "thinking" if self._thinking else "text"
        if kind == "text" and text.strip():
            self._answering = True
        return [StreamEvent(kind, text)] if text else []

    @staticmethod
    def _possible_tag_length(text: str) -> int:
        start = text.rfind("<")
        if start == -1:
            return 0
        tail = text[start:]
        unfinished = any(t.startswith(tail) and t != tail for t in _THINK_TAGS)
        return len(tail) if unfinished else 0


def split_thinking(events: Iterable[StreamEvent]) -> Iterator[StreamEvent]:
    """Re-label inline ``<think>`` blocks found in text events as thinking events."""
    splitter = ThinkTagSplitter()
    for event in events:
        if event.kind == "text":
            yield from splitter.feed(event.text)
            if event.usage or event.stop_reason:
                yield replace(event, text="")
            continue
        if event.kind == "done":
            yield from splitter.flush()
        yield event
    yield from splitter.flush()


class StreamProcessor:
    """Accumulates stream events into the state that the terminal view renders."""

    def __init__(self) -> None:
        self.state = ReviewState()

    def process(self, events: Iterable[StreamEvent]) -> Iterator[ReviewState]:
        """Consume events and yield the (same, updated) state after each one."""
        for event in events:
            if event.kind == "thinking":
                self.state.thinking += event.text
                self.state.is_thinking_block = True
            elif event.kind == "text":
                self.state.final += event.text
                self.state.is_thinking_block = False
            else:
                if event.kind == "text_was_thinking":
                    self.state.thinking += self.state.final
                    self.state.final = ""
                self.state.is_thinking_block = False
            self.state.usage = event.usage or self.state.usage
            self.state.stop_reason = event.stop_reason or self.state.stop_reason
            yield self.state


class OllamaStreamProcessor:
    """Deprecated: reads text chunks. Use ``StreamProcessor``, which reads events."""

    def __init__(self) -> None:
        self.state = ReviewState()

    def process(self, stream: Iterator[str]) -> Iterator[ReviewState]:
        """Consumes a raw string stream and emits updated structural ReviewState."""
        for chunk in stream:
            # Detect opening tags
            if "<think>" in chunk:
                self.state.is_thinking_block = True
                chunk = chunk.replace("<think>", "")

            # Detect closing tags
            if "</think>" in chunk:
                self.state.is_thinking_block = False
                parts = chunk.split("</think>")
                self.state.thinking += parts[0]
                self.state.final += parts[1] if len(parts) > 1 else ""
                yield self.state
                continue

            # Accumulate buffer based on internal state
            if self.state.is_thinking_block:
                self.state.thinking += chunk
            else:
                self.state.final += chunk

            yield self.state
