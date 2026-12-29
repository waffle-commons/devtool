"""Tests for the Ollama adapter, through the real transport."""

from __future__ import annotations

import json
from typing import Any

import pytest

from devtool.errors import (
    ModelNotFoundError,
    ProviderResponseError,
    ProviderUnavailable,
)
from devtool.interfaces import (
    ChatRequest,
    Completion,
    GenerationOptions,
    Message,
    StreamEvent,
    Usage,
)
from devtool.utils.providers.ollama import OllamaEmbeddingModel, OllamaLanguageModel

from .http_fakes import make, refused, reply

ASK = ChatRequest("be brief", (Message("user", "hello"),))
LAST = {"response": "", "done": True, "done_reason": "stop"}


def ndjson(*parts: Any) -> bytes:
    lines = (p if isinstance(p, bytes) else json.dumps(p).encode() for p in parts)
    return b"\n".join(lines) + b"\n"


def model(*script: Any, **kwargs: Any):
    http, adapter, _ = make(*script)
    return OllamaLanguageModel(http, "gemma4", **kwargs), adapter


class TestRequest:
    def test_streaming_payload(self):
        options = GenerationOptions(max_output_tokens=500, context_window=4000)
        llm, adapter = model(reply(body=ndjson(LAST)), options=options, keep_alive="7m")
        list(llm.stream_events(ASK))
        assert adapter.sent[0][0].url == "http://localhost:11434/api/generate"
        assert adapter.payload() == {
            "model": "gemma4",
            "prompt": "hello",
            "system": "be brief",
            "stream": True,
            "options": {"num_ctx": 4000, "num_predict": 500},
            "keep_alive": "7m",
        }

    def test_complete_does_not_stream(self):
        llm, adapter = model(reply(body=LAST))
        llm.complete(ASK)
        assert adapter.payload() == {
            "model": "gemma4",
            "prompt": "hello",
            "system": "be brief",
            "stream": False,
            "options": {},
        }

    def test_options_of_the_request_win_one_by_one(self):
        defaults = GenerationOptions(
            max_output_tokens=500, context_window=4000, extra={"seed": 1, "top_k": 2}
        )
        llm, adapter = model(reply(body=LAST), options=defaults)
        options = GenerationOptions(
            max_output_tokens=9, temperature=0.0, extra={"seed": 7}
        )
        llm.complete(ChatRequest("s", ASK.messages, options))
        assert adapter.payload()["options"] == {
            "num_ctx": 4000,
            "num_predict": 9,
            "temperature": 0.0,
            "seed": 7,
            "top_k": 2,
        }

    def test_info(self):
        llm, _ = model()
        info = llm.info
        assert (info.provider_name, info.provider_type) == ("work", "ollama")
        assert (info.model, info.locality) == ("gemma4", "local")
        assert info.capabilities.list_models


class TestAnswer:
    def test_events(self):
        end = {**LAST, "prompt_eval_count": 12, "eval_count": 3}
        body = ndjson({"response": "Hel", "done": False}, {"response": "lo"}, end)
        llm, _ = model(reply(body=body))
        assert list(llm.stream_events(ASK)) == [
            StreamEvent("text", "Hel"),
            StreamEvent("text", "lo"),
            StreamEvent("usage", usage=Usage(12, 3)),
            StreamEvent("done", stop_reason="end"),
        ]

    def test_complete(self):
        answer = {
            "response": "<think>plan</think>Hello",
            "done": True,
            "done_reason": "length",
            "prompt_eval_count": None,
            "eval_count": 3,
        }
        llm, _ = model(reply(body=answer))
        assert llm.complete(ASK) == Completion("Hello", "plan", Usage(0, 3), "length")

    def test_a_think_tag_cut_in_two(self):
        body = ndjson(*({"response": c} for c in ("<thi", "nk>plan</th", "ink>ok")))
        llm, _ = model(reply(body=body))
        kinds = [(e.kind, e.text) for e in llm.stream_events(ASK)]
        assert kinds == [("thinking", "plan"), ("text", "ok"), ("done", "")]

    def test_unusable_lines_are_skipped(self):
        body = ndjson(b"oops", {"status": "loading"}, {"response": "ok"}, LAST)
        llm, _ = model(reply(body=body))
        assert "".join(e.text for e in llm.stream_events(ASK)) == "ok"

    def test_an_empty_answer_is_not_a_failure(self):
        llm, _ = model(reply(body=ndjson(LAST)))
        assert list(llm.stream_events(ASK)) == [StreamEvent("done", stop_reason="end")]

    @pytest.mark.parametrize(
        "body", [b"", b"<html>", {"status": "ok"}, {"response": ["not", "text"]}]
    )
    @pytest.mark.parametrize("stream", [True, False])
    def test_something_else_than_ollama_answers(self, body, stream):
        llm, _ = model(reply(body=body))
        with pytest.raises(ProviderResponseError, match="unexpected format"):
            list(llm.stream_events(ASK)) if stream else llm.complete(ASK)

    def test_a_failure_in_the_middle_of_a_stream(self):
        body = ndjson({"response": "Hel"}, {"error": "model runner has stopped"})
        llm, adapter = model(reply(body=body))
        events = llm.stream_events(ASK)
        assert next(events).text == "Hel"
        with pytest.raises(ProviderResponseError, match="model runner has stopped"):
            next(events)
        assert len(adapter.sent) == 1

    @pytest.mark.parametrize("stream", [True, False])
    def test_a_missing_model_comes_with_the_pull_command(self, stream):
        llm, _ = model(reply(404, {"error": "model 'gemma4' not found"}))
        with pytest.raises(ModelNotFoundError) as caught:
            list(llm.stream_events(ASK)) if stream else llm.complete(ASK)
        assert "ollama pull gemma4" in caught.value.hint


class TestListModels:
    @pytest.mark.parametrize(
        ("models", "expected"),
        [([{"name": "a"}], [{"name": "a"}]), ([], []), (None, [])],
    )
    def test_installed_models(self, models, expected):
        llm, adapter = model(reply(body={"models": models}))
        assert llm.list_models() == expected
        assert adapter.sent[0][0].url == "http://localhost:11434/api/tags"

    def test_another_kind_of_server(self):
        llm, _ = model(reply(body={"ok": True}))
        with pytest.raises(ProviderResponseError):
            llm.list_models()


class TestEmbeddings:
    def test_embed(self):
        http, adapter, _ = make(reply(body={"embedding": [0.1, 0.2]}))
        embedder = OllamaEmbeddingModel(http, "nomic", keep_alive="7m")
        assert embedder.embed("text") == [0.1, 0.2]
        assert adapter.sent[0][0].url == "http://localhost:11434/api/embeddings"
        assert adapter.payload() == {
            "model": "nomic",
            "prompt": "text",
            "keep_alive": "7m",
        }
        assert embedder.info.capabilities.embeddings

    def test_embed_batch_keeps_the_order(self):
        http, adapter, _ = make(*(reply(body={"embedding": [i]}) for i in (1, 2)))
        embedder = OllamaEmbeddingModel(http, "nomic")
        assert embedder.embed_batch(["a", "b"]) == [[1], [2]]
        assert [adapter.payload(i)["prompt"] for i in (0, 1)] == ["a", "b"]

    @pytest.mark.parametrize("body", [{}, {"embedding": []}, {"embedding": "abc"}])
    def test_no_vector(self, body):
        http, _, _ = make(reply(body=body))
        with pytest.raises(ProviderResponseError):
            OllamaEmbeddingModel(http, "nomic").embed("text")

    def test_a_missing_model_comes_with_the_pull_command(self):
        http, _, _ = make(reply(404, {"error": 'model "nomic" not found'}))
        with pytest.raises(ModelNotFoundError) as caught:
            OllamaEmbeddingModel(http, "nomic").embed("text")
        assert "ollama pull nomic" in caught.value.hint

    def test_server_down(self):
        http, _, _ = make(*(refused() for _ in range(3)))
        with pytest.raises(ProviderUnavailable):
            OllamaEmbeddingModel(http, "nomic").embed("text")
