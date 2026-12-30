"""The stream of an answer from Claude, the same in its API and in Claude Code."""

from typing import Any, Literal, Mapping

from ...interfaces import StreamEvent, Usage

# The start of a block and its deltas both keep their text in a field that is named after
# what it is. All other kinds, such as signatures, have nothing to show.
_TEXT_FIELDS: Mapping[str, Literal["text", "thinking"]] = {
    "text": "text",
    "text_delta": "text",
    "thinking": "thinking",
    "thinking_delta": "thinking",
}
_STOP_REASONS = {
    "end_turn": "end",
    "stop_sequence": "end",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
}
_INPUT_COUNTS = (
    "input_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)


class ClaudeEvents:
    """Converts the stream of one answer.

    Every answer needs its own instance: the tokens of the request are counted at the
    start of the stream, and those of the answer at its end.
    """

    def __init__(self) -> None:
        self._counts: dict[str, int] = {}

    def convert(self, part: dict[str, Any]) -> list[StreamEvent] | None:
        """Return what one event of the stream adds to the answer.

        Stop reasons without a name of our own keep theirs, such as ``refusal``: Claude
        declined to answer, and what it wrote before that is not an answer.

        Args:
            part: The decoded JSON of the event.

        Returns:
            Nothing for the kinds of events that are not known, because the API may add
            some at any time. None if *part* is not an event at all.
        """
        kind = part.get("type")
        if not isinstance(kind, str):
            return None
        if kind == "message_start":
            self._count(part["message"].get("usage"))
        elif kind == "content_block_start":
            return _read(part["content_block"])
        elif kind == "content_block_delta":
            return _read(part["delta"])
        elif kind == "message_delta":
            self._count(part.get("usage"))
            return [*self._usage(), *_stop(part["delta"].get("stop_reason"))]
        return []

    def _count(self, counts: dict[str, Any] | None) -> None:
        """Remember the counts that are given. Later ones replace those before them."""
        for name in (*_INPUT_COUNTS, "output_tokens"):
            count = (counts or {}).get(name)
            if count is not None:
                self._counts[name] = count

    def _usage(self) -> list[StreamEvent]:
        if not self._counts:
            return []
        sent = sum(self._counts.get(name, 0) for name in _INPUT_COUNTS)
        usage = Usage(sent, self._counts.get("output_tokens", 0))
        return [StreamEvent("usage", usage=usage)]


def _read(piece: dict[str, Any]) -> list[StreamEvent]:
    kind = _TEXT_FIELDS.get(piece["type"])
    if kind is None or not piece[kind]:
        return []
    return [StreamEvent(kind, piece[kind])]


def _stop(reason: str | None) -> list[StreamEvent]:
    if not reason:
        return []
    return [StreamEvent("done", stop_reason=_STOP_REASONS.get(reason, reason))]
