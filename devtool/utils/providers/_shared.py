"""What every HTTP adapter does the same way."""

from typing import Any, Callable, Iterable, Iterator

from ...interfaces import StreamEvent
from ...stream import split_thinking
from ..http_transport import HttpTransport

Convert = Callable[[dict[str, Any]], list[StreamEvent] | None]


def given(**fields: Any) -> dict[str, Any]:
    """Keep the fields that have a value: an unset option must not be sent."""
    return {name: value for name, value in fields.items() if value is not None}


def to_events(
    http: HttpTransport,
    parts: Iterable[Any],
    convert: Convert,
    *,
    inline_thinking: bool = True,
) -> Iterator[StreamEvent]:
    """Convert the JSON of one answer into events.

    Inline ``<think>`` blocks come out as thinking events. ``done`` always comes last and
    only once, wherever the server puts its end marker, and even if it sends none.

    Args:
        http: The transport the answer came through. It builds the errors.
        parts: The decoded JSON values: one per streamed chunk, or a single one.
        convert: Returns the events of one part, or None if it is not part of an answer.
        inline_thinking: Whether a model may put its reasoning into the text. If not, a
            ``<think>`` tag is something that the answer talks about.

    Yields:
        The events, in the order the model produced them.

    Raises:
        ProviderError: If the server reports a failure, or if no part is usable.
    """
    events = _convert_all(http, parts, convert)
    return split_thinking(events) if inline_thinking else events


def to_vector(http: HttpTransport, value: Any) -> list[float]:
    """Return an embedding, or raise if there is none: it would break the index."""
    if not isinstance(value, list) or not value:
        raise http.malformed_answer()
    return value


def _convert_all(
    http: HttpTransport, parts: Iterable[Any], convert: Convert
) -> Iterator[StreamEvent]:
    recognized = False
    done = StreamEvent("done")
    for part in parts:
        answer = http.check_answer(part)
        try:
            events = convert(answer)
        except (AttributeError, KeyError, TypeError) as exc:
            raise http.malformed_answer() from exc
        if events is None:
            continue
        recognized = True
        for event in events:
            if not isinstance(event.text, str):
                raise http.malformed_answer()
            if event.kind == "done":
                done = event
            else:
                yield event
    if not recognized:
        raise http.malformed_answer()
    yield done
