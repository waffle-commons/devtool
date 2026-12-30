"""Tests for the stream events of Claude, one at a time."""

from typing import Any

import pytest

from devtool.interfaces import StreamEvent, Usage
from devtool.utils.providers._claude_events import ClaudeEvents


def _start(**usage: int) -> dict[str, Any]:
    return {"type": "message_start", "message": {"usage": usage}}


def _delta(**piece: Any) -> dict[str, Any]:
    return {"type": "content_block_delta", "delta": piece}


def _end(reason: str | None = "end_turn", **usage: int | None) -> dict[str, Any]:
    return {"type": "message_delta", "delta": {"stop_reason": reason}, "usage": usage}


@pytest.mark.parametrize(
    ("part", "events"),
    [
        (_delta(type="text_delta", text="Hi"), [StreamEvent("text", "Hi")]),
        (_delta(type="thinking_delta", thinking="Hm"), [StreamEvent("thinking", "Hm")]),
        (_delta(type="text_delta", text=""), []),
        (_delta(type="thinking_delta", thinking=""), []),
        (_delta(type="signature_delta", signature="abc"), []),
        (_delta(type="input_json_delta", partial_json="{}"), []),
        (_delta(type="something_new", text="Hi"), []),
        ({"type": "ping"}, []),
        ({"type": "content_block_stop", "index": 0}, []),
        ({"type": "message_stop"}, []),
        ({"type": "something_new", "delta": 1}, []),
    ],
)
def test_one_event(part: dict[str, Any], events: list[StreamEvent]) -> None:
    assert ClaudeEvents().convert(part) == events


@pytest.mark.parametrize(
    ("block", "events"),
    [
        ({"type": "text", "text": ""}, []),
        ({"type": "text", "text": "Hi"}, [StreamEvent("text", "Hi")]),
        ({"type": "thinking", "thinking": "Hm"}, [StreamEvent("thinking", "Hm")]),
        ({"type": "redacted_thinking", "data": "abc"}, []),
    ],
)
def test_the_start_of_a_block(block: dict[str, Any], events: list[StreamEvent]) -> None:
    part = {"type": "content_block_start", "index": 0, "content_block": block}
    assert ClaudeEvents().convert(part) == events


@pytest.mark.parametrize("part", [{}, {"type": None}, {"type": 3}, {"choices": []}])
def test_something_else_is_not_an_event(part: dict[str, Any]) -> None:
    assert ClaudeEvents().convert(part) is None


@pytest.mark.parametrize(
    ("reason", "ours"),
    [
        ("end_turn", "end"),
        ("stop_sequence", "end"),
        ("max_tokens", "length"),
        ("model_context_window_exceeded", "length"),
        ("refusal", "refusal"),
        ("pause_turn", "pause_turn"),
        ("something_new", "something_new"),
    ],
)
def test_stop_reasons(reason: str, ours: str) -> None:
    done = StreamEvent("done", stop_reason=ours)
    assert ClaudeEvents().convert(_end(reason)) == [done]


@pytest.mark.parametrize(
    ("start", "end", "usage"),
    [
        ({"input_tokens": 12, "output_tokens": 1}, {"output_tokens": 9}, Usage(12, 9)),
        (
            {
                "input_tokens": 12,
                "cache_creation_input_tokens": 100,
                "cache_read_input_tokens": 2000,
            },
            {"output_tokens": 9},
            Usage(2112, 9),
        ),
        # The counts at the end replace the first ones, unless they are missing.
        (
            {"input_tokens": 12, "cache_read_input_tokens": 2000},
            {
                "input_tokens": 20,
                "cache_read_input_tokens": None,
                "output_tokens": 9,
            },
            Usage(2020, 9),
        ),
        ({"input_tokens": 12, "output_tokens": 1}, {}, Usage(12, 1)),
        ({}, {"output_tokens": 0}, Usage(0, 0)),
    ],
)
def test_usage_comes_in_two_parts(
    start: dict[str, int], end: dict[str, int | None], usage: Usage
) -> None:
    claude = ClaudeEvents()
    assert claude.convert(_start(**start)) == []
    assert claude.convert(_end(None, **end)) == [StreamEvent("usage", usage=usage)]


def test_an_answer_without_usage() -> None:
    claude = ClaudeEvents()
    assert claude.convert({"type": "message_start", "message": {}}) == []
    end = {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}
    assert claude.convert(end) == [StreamEvent("done", stop_reason="end")]


def test_answers_do_not_share_their_usage() -> None:
    ClaudeEvents().convert(_start(input_tokens=12))
    assert ClaudeEvents().convert(_end(None, output_tokens=9)) == [
        StreamEvent("usage", usage=Usage(0, 9))
    ]
