"""Tests for the OpenAI-compatible adapter, through the real transport."""

from __future__ import annotations

import json
from typing import Any

import pytest

from devtool.errors import (
    AuthenticationError,
    ModelNotFoundError,
    ProviderResponseError,
)
from devtool.interfaces import (
    ChatRequest,
    Completion,
    GenerationOptions,
    Message,
    StreamEvent,
    Usage,
)
from devtool.utils.providers.openai_compat import (
    OpenAICompatEmbeddingModel,
    OpenAICompatLanguageModel,
)

from .http_fakes import make, reply

ASK = ChatRequest("be brief", (Message("user", "hello"),))
URL = "http://localhost:8000/v1"


def delta(content: Any, reason: str | None = None) -> dict[str, Any]:
    return {"choices": [{"delta": {"content": content}, "finish_reason": reason}]}


def sse(*parts: Any, end: str = "\n\n") -> bytes:
    lines = (p if isinstance(p, str) else f"data: {json.dumps(p)}" for p in parts)
    return "".join(line + end for line in lines).encode()


def model(*script: Any, url: str = URL, **kwargs: Any):
    http, adapter, _ = make(*script, url=url)
    return OpenAICompatLanguageModel(http, "gpt", **kwargs), adapter


def text(llm: OpenAICompatLanguageModel) -> str:
    return "".join(e.text for e in llm.stream_events(ASK) if e.kind == "text")


class TestRequest:
    @pytest.mark.parametrize("stream", [True, False])
    def test_payload_without_options(self, stream):
        body = sse(delta("ok")) if stream else {"choices": []}
        llm, adapter = model(reply(body=body))
        list(llm.stream_events(ASK)) if stream else llm.complete(ASK)
        assert adapter.sent[0][0].url == f"{URL}/chat/completions"
        assert adapter.payload() == {
            "model": "gpt",
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hello"},
            ],
            "stream": stream,
        }

    def test_options(self):
        defaults = GenerationOptions(max_output_tokens=500, context_window=4000)
        llm, adapter = model(reply(body={"choices": []}), options=defaults)
        options = GenerationOptions(temperature=0.2, extra={"top_p": 0.5})
        llm.complete(ChatRequest("s", ASK.messages, options))
        sent = adapter.payload()
        assert (sent["max_tokens"], sent["temperature"], sent["top_p"]) == (
            500,
            0.2,
            0.5,
        )
        assert "context_window" not in sent

    def test_a_conversation_keeps_its_turns(self):
        turns = (Message("user", "a"), Message("assistant", "b"), Message("user", "c"))
        llm, adapter = model(reply(body={"choices": []}))
        llm.complete(ChatRequest("s", turns))
        roles = [m["role"] for m in adapter.payload()["messages"]]
        assert roles == ["system", "user", "assistant", "user"]

    @pytest.mark.parametrize(
        ("url", "locality", "access"),
        [(URL, "local", "local"), ("https://api.example.com/v1", "cloud", "api")],
    )
    def test_info(self, url, locality, access):
        llm, _ = model(url=url)
        assert llm.info.provider_type == "openai_compat"
        assert (llm.info.locality, llm.info.access_mode) == (locality, access)


class TestAnswer:
    def test_events_end_with_done_even_when_usage_comes_later(self):
        counts = {"prompt_tokens": 12, "completion_tokens": 3}
        body = sse(
            {"choices": [{"delta": {"role": "assistant"}}]},
            delta("Hel"),
            delta("lo"),
            delta(None, "stop"),
            {"choices": [], "usage": counts},
            "data: [DONE]",
        )
        llm, _ = model(reply(body=body))
        assert list(llm.stream_events(ASK)) == [
            StreamEvent("text", "Hel"),
            StreamEvent("text", "lo"),
            StreamEvent("usage", usage=Usage(12, 3)),
            StreamEvent("done", stop_reason="end"),
        ]

    def test_complete(self):
        answer = {
            "choices": [
                {
                    "message": {"content": "<think>plan</think>Hello"},
                    "finish_reason": "length",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3},
        }
        llm, _ = model(reply(body=answer))
        assert llm.complete(ASK) == Completion("Hello", "plan", Usage(12, 3), "length")

    @pytest.mark.parametrize("end", ["\n\n", "\n", "\r\n\r\n", "\r\n", "\r"])
    def test_any_line_ending_with_or_without_blank_lines(self, end):
        body = sse(
            delta("a"), ": ping", "event: x", delta("b"), "data: [DONE]", end=end
        )
        llm, _ = model(reply(body=body))
        assert text(llm) == "ab"

    def test_events_are_live_without_blank_lines(self):
        read: list[int] = []

        response = reply(body=sse(delta("a"), delta("b"), end="\n"))
        whole = response.raw.getvalue()

        def one_by_one(amount: int, decode_content: bool = False):
            for index in range(len(whole)):
                read.append(index)
                yield whole[index : index + 1]

        response.raw.stream = one_by_one
        llm, _ = model(response)
        assert next(llm.stream_events(ASK)).text == "a"
        assert len(read) < len(whole)

    @pytest.mark.parametrize("space", ["", " "])
    def test_the_space_after_data_is_optional(self, space):
        body = f"data:{space}{json.dumps(delta('ok'))}\n\ndata:{space}[DONE]\n\n"
        llm, _ = model(reply(body=body.encode()))
        assert text(llm) == "ok"

    def test_nothing_is_read_after_the_end_marker(self):
        llm, _ = model(reply(body=sse(delta("a"), "data: [DONE]", delta("b"))))
        assert text(llm) == "a"

    def test_unusable_events_are_skipped(self):
        parts = ("data: oops", {"id": "x"}, {"choices": None}, delta("ok"))
        llm, _ = model(reply(body=sse(*parts)))
        assert text(llm) == "ok"

    def test_a_null_answer_is_empty(self):
        answer = {"choices": [{"message": {"content": None}, "finish_reason": "stop"}]}
        llm, _ = model(reply(body=answer))
        assert llm.complete(ASK) == Completion("", stop_reason="end")

    @pytest.mark.parametrize(
        "body",
        [
            {},
            {"choices": ["text"]},
            {"choices": {"0": {}}},
            {"choices": [{"message": "text"}]},
            {"choices": [{"message": {"content": [{"text": "part"}]}}]},
            {"choices": [], "usage": "many"},
        ],
    )
    @pytest.mark.parametrize("stream", [True, False])
    def test_an_unknown_format_is_a_typed_error(self, body, stream):
        llm, _ = model(reply(body=sse(body) if stream else body))
        with pytest.raises(ProviderResponseError, match="unexpected format"):
            list(llm.stream_events(ASK)) if stream else llm.complete(ASK)

    def test_a_failure_in_the_middle_of_a_stream(self):
        failure = {"error": {"message": "upstream is gone", "code": 502}}
        llm, _ = model(reply(body=sse(delta("Hel"), "event: error", failure)))
        events = llm.stream_events(ASK)
        assert next(events).text == "Hel"
        with pytest.raises(ProviderResponseError, match="upstream is gone"):
            next(events)

    def test_a_missing_model(self):
        failure = {"error": {"message": "The model `gpt` does not exist"}}
        llm, _ = model(reply(404, failure))
        with pytest.raises(ModelNotFoundError):
            llm.complete(ASK)


class TestListModels:
    def test_available_models(self):
        llm, adapter = model(reply(body={"data": [{"id": "gpt"}]}))
        assert llm.list_models() == [{"id": "gpt"}]
        assert adapter.sent[0][0].url == f"{URL}/models"

    def test_a_refused_key(self):
        llm, _ = model(reply(401, {"error": {"message": "bad key"}}))
        with pytest.raises(AuthenticationError):
            llm.list_models()

    def test_another_kind_of_server(self):
        llm, _ = model(reply(body={"ok": True}))
        with pytest.raises(ProviderResponseError):
            llm.list_models()


class TestEmbeddings:
    def test_embed(self):
        http, adapter, _ = make(
            reply(body={"data": [{"embedding": [0.1, 0.2]}]}), url=URL
        )
        embedder = OpenAICompatEmbeddingModel(http, "embed-small")
        assert embedder.embed("text") == [0.1, 0.2]
        assert adapter.sent[0][0].url == f"{URL}/embeddings"
        assert adapter.payload() == {"model": "embed-small", "input": "text"}
        assert embedder.info.capabilities.embeddings

    @pytest.mark.parametrize(
        "body",
        [
            {},
            {"data": []},
            {"data": None},
            {"data": [{}]},
            {"data": [{"embedding": []}]},
        ],
    )
    def test_no_vector(self, body):
        http, _, _ = make(reply(body=body), url=URL)
        with pytest.raises(ProviderResponseError):
            OpenAICompatEmbeddingModel(http, "embed-small").embed("text")
