"""Tests for devtool.utils.sse — SSE and NDJSON parsing at any chunk boundary."""

import pytest

from devtool.utils.sse import SSEEvent, iter_lines, parse_ndjson, parse_sse


class TestIterLines:
    def test_every_split_point_gives_the_same_lines(self):
        raw = "a\r\nb\n\ncafé ☁\rlast".encode()
        expected = ["a", "b", "", "café ☁", "last"]
        for i in range(len(raw) + 1):
            for j in range(i, len(raw) + 1):
                assert list(iter_lines([raw[:i], raw[i:j], raw[j:]])) == expected

    def test_a_line_is_available_before_the_next_chunk(self):
        def chunks():
            yield b"first\r"
            raise AssertionError("read ahead")

        assert next(iter_lines(chunks())) == "first"

    def test_blank_line_after_split_crlf_is_kept(self):
        assert list(iter_lines([b"a\r", b"\n\r", b"\nb"])) == ["a", "", "b"]

    def test_unicode_separators_inside_json_do_not_split(self):
        raw = '{"t": "a\u2028b\x85c"}\n'.encode()
        assert list(iter_lines([raw])) == ['{"t": "a\u2028b\x85c"}']

    def test_invalid_utf8_is_replaced(self):
        assert list(iter_lines([b"\xff\n"])) == ["\ufffd"]

    def test_empty_stream(self):
        assert list(iter_lines([])) == list(iter_lines([b""])) == []


class TestParseSSE:
    @pytest.mark.parametrize(
        ("lines", "expected"),
        [
            (["data: a", ""], [SSEEvent("a")]),
            (["data:a", ""], [SSEEvent("a")]),
            (["data:  a", ""], [SSEEvent(" a")]),
            (["data: a", "data: b", ""], [SSEEvent("a\nb")]),
            (["event: ping", "data: {}", ""], [SSEEvent("{}", "ping")]),
            ([": comment", "data: a", ": more", ""], [SSEEvent("a")]),
            (["event: ping", "", "data: a", ""], [SSEEvent("a")]),
            (["id: 1", "retry: 5", "data: a", ""], [SSEEvent("a")]),
            (["data: http://x:1", ""], [SSEEvent("http://x:1")]),
            (["data: a"], [SSEEvent("a")]),
            (["\ufeffdata: a", ""], [SSEEvent("a")]),
            (["", "", ""], []),
            ([], []),
        ],
    )
    def test_format(self, lines, expected):
        assert list(parse_sse(lines)) == expected

    def test_done_ends_the_stream(self):
        lines = ["data: a", "", "data: [DONE]", "", "data: late", ""]
        assert list(parse_sse(lines)) == [SSEEvent("a")]

    def test_done_keeps_an_event_that_was_not_closed(self):
        assert list(parse_sse(["data: a", "data: [DONE]"])) == [SSEEvent("a")]


def test_ndjson_skips_blank_malformed_and_non_object_lines():
    lines = ['{"a": 1}', "", "oops", "[1]", '{"b": 2}', '{"cut']
    assert list(parse_ndjson(lines)) == [{"a": 1}, {"b": 2}]
