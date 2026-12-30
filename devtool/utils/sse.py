"""Incremental parsers for the two streaming formats LLM servers use: SSE and NDJSON.

They take byte chunks of any size, so nothing depends on how the network cuts the data.
"""

import json
from dataclasses import dataclass
from typing import Any, Iterable, Iterator

SSE_DONE = "[DONE]"


def iter_lines(chunks: Iterable[bytes]) -> Iterator[str]:
    r"""Split a byte stream into decoded lines, without their terminator.

    ``\n``, ``\r\n`` and ``\r`` all end a line, even when a chunk boundary falls inside
    ``\r\n``. Lines are decoded only once complete, so a multi-byte character cut in two
    is safe. An unterminated last line is returned too.

    Args:
        chunks: Raw bytes, in chunks of any size.

    Yields:
        Each line, decoded as UTF-8; invalid bytes are replaced.
    """
    parts: list[bytes] = []
    after_cr = False
    for chunk in chunks:
        if after_cr and chunk:
            chunk = chunk.removeprefix(b"\n")
            after_cr = False
        if not chunk:
            continue
        for piece in chunk.splitlines(keepends=True):
            content = piece.rstrip(b"\r\n")
            parts.append(content)
            if len(content) < len(piece):
                yield b"".join(parts).decode("utf-8", errors="replace")
                parts = []
        after_cr = chunk.endswith(b"\r")
    if parts:
        yield b"".join(parts).decode("utf-8", errors="replace")


@dataclass(frozen=True)
class SSEEvent:
    """One server-sent event."""

    data: str
    event: str = "message"


def parse_sse(lines: Iterable[str]) -> Iterator[SSEEvent]:
    """Parse server-sent events, stopping at the ``[DONE]`` marker.

    Follows the SSE format (multi-line ``data``, comments, one optional space after the
    colon), except that a last event without its closing blank line is still returned,
    because some servers leave the blank line out.

    Args:
        lines: Decoded lines, without terminators.

    Yields:
        Each event that carries data.
    """
    data: list[str] = []
    name = ""
    for index, line in enumerate(lines):
        if index == 0:
            line = line.removeprefix("\ufeff")
        if not line:
            if data:
                yield SSEEvent("\n".join(data), name or "message")
            data, name = [], ""
            continue
        key, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if key == "data":
            if value.strip() == SSE_DONE:
                break
            data.append(value)
        elif key == "event":
            name = value
    if data:
        yield SSEEvent("\n".join(data), name or "message")


def parse_ndjson(lines: Iterable[str]) -> Iterator[dict[str, Any]]:
    """Parse one JSON object per line, skipping blank and malformed lines.

    Args:
        lines: Decoded lines, without terminators.

    Yields:
        Each JSON object.
    """
    for line in lines:
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            yield value
