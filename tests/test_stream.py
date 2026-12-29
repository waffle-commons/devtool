"""Tests for devtool.stream — OllamaStreamProcessor and ReviewState."""

import pytest

from devtool.interfaces import Completion, StreamEvent, Usage
from devtool.stream import (
    OllamaStreamProcessor,
    ReviewState,
    StreamProcessor,
    ThinkTagSplitter,
    split_thinking,
)


class TestReviewState:
    def test_defaults(self):
        s = ReviewState()
        assert s.thinking == ""
        assert s.final == ""
        assert s.is_thinking_block is False


class TestStreamProcessor:
    def test_plain_text(self):
        proc = OllamaStreamProcessor()
        chunks = ["Hello ", "World"]
        states = list(proc.process(iter(chunks)))
        assert states[-1].final == "Hello World"
        assert states[-1].thinking == ""

    def test_think_block_extraction(self):
        proc = OllamaStreamProcessor()
        chunks = ["<think>", "reasoning here", "</think>", "final answer"]
        states = list(proc.process(iter(chunks)))
        last = states[-1]
        assert "reasoning here" in last.thinking
        assert "final answer" in last.final
        assert last.is_thinking_block is False

    def test_think_inline_open_and_close(self):
        proc = OllamaStreamProcessor()
        chunks = ["<think>I am thinking</think>done"]
        states = list(proc.process(iter(chunks)))
        last = states[-1]
        assert "I am thinking" in last.thinking
        assert "done" in last.final

    def test_no_think_tags(self):
        proc = OllamaStreamProcessor()
        chunks = ["just ", "text"]
        states = list(proc.process(iter(chunks)))
        assert states[-1].final == "just text"
        assert states[-1].thinking == ""

    def test_empty_stream(self):
        proc = OllamaStreamProcessor()
        states = list(proc.process(iter([])))
        assert states == []

    def test_multiple_think_blocks(self):
        proc = OllamaStreamProcessor()
        chunks = ["<think>first</think>answer1 ", "<think>second</think>answer2"]
        states = list(proc.process(iter(chunks)))
        last = states[-1]
        assert "first" in last.thinking
        assert "second" in last.thinking
        assert "answer1" in last.final
        assert "answer2" in last.final


def _split(chunks: list[str]) -> tuple[str, str]:
    """Return (thinking, answer) after splitting *chunks*."""
    done = Completion.from_events(
        split_thinking(StreamEvent("text", c) for c in chunks)
    )
    return done.thinking, done.text


class TestThinkTagSplitter:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("<think>why</think>answer", ("why", "answer")),
            ("<think>a</think>\n<think>b</think>c", ("ab", "\nc")),
            ("a < b and <b>bold</b> <thin", ("", "a < b and <b>bold</b> <thin")),
            ("\n<think>x</</think>y<", ("x</", "\ny<")),
            ("<think>never closed", ("never closed", "")),
            ("plan</think>feat: x", ("plan", "feat: x")),
            # Tags that the text only talks about.
            ("fix: drop <think> blocks", ("", "fix: drop <think> blocks")),
            ("a <think>b</think> c</think>", ("", "a <think>b</think> c</think>")),
            ("<think>a</think>b <think>c</think>", ("a", "b <think>c</think>")),
            ("plan</think>b</think>c", ("plan", "b</think>c")),
            ("<think>why <think>?</think>b", ("why <think>?", "b")),
        ],
    )
    def test_every_split_point_gives_the_same_result(self, text, expected):
        assert _split(list(text)) == expected
        for i in range(len(text) + 1):
            for j in range(i, len(text) + 1):
                assert _split([text[:i], text[i:j], text[j:]]) == expected

    def test_holds_back_only_what_could_be_a_tag(self):
        splitter = ThinkTagSplitter()
        assert splitter.feed("x < y </thin") == [StreamEvent("text", "x < y ")]
        assert splitter.feed("g>") == [StreamEvent("text", "</thing>")]
        assert splitter.feed("a <think>") == [StreamEvent("text", "a <think>")]
        assert splitter.flush() == []

    def test_held_text_comes_before_done(self):
        events = [StreamEvent("text", "a<"), StreamEvent("done", stop_reason="end")]
        assert [e.kind for e in split_thinking(events)] == ["text", "text", "done"]

    def test_metadata_on_a_text_event_is_kept(self):
        usage = Usage(1, 2)
        events = [StreamEvent("text", "hi", usage=usage, stop_reason="length")]
        done = Completion.from_events(split_thinking(events))
        assert done == Completion("hi", "", usage, "length")


class TestEventStreamProcessor:
    def test_text_before_a_lone_closing_tag_becomes_reasoning(self):
        chunks = ["pl", "an", "</think>", "answer"]
        processor = StreamProcessor()
        events = split_thinking(StreamEvent("text", c) for c in chunks)
        list(processor.process(events))
        assert (processor.state.thinking, processor.state.final) == ("plan", "answer")

    def test_accumulates_events(self):
        usage = Usage(input_tokens=3, output_tokens=2)
        events = [
            StreamEvent("thinking", "hmm"),
            StreamEvent("text", "ans"),
            StreamEvent("text", "wer"),
            StreamEvent("usage", usage=usage),
            StreamEvent("done", stop_reason="length"),
        ]
        processor = StreamProcessor()
        flags = [s.is_thinking_block for s in processor.process(events)]
        assert flags == [True, False, False, False, False]
        assert processor.state == ReviewState("hmm", "answer", False, usage, "length")

    def test_no_events(self):
        assert list(StreamProcessor().process([])) == []


def test_completion_keeps_reasoning_out_of_the_text():
    usage = Usage(1, 2)
    events = [
        StreamEvent("text", "<think>secret plan</think>feat: add"),
        StreamEvent("usage", usage=usage),
        StreamEvent("done", stop_reason="end"),
    ]
    done = Completion.from_events(split_thinking(events))
    assert done == Completion("feat: add", "secret plan", usage, "end")
