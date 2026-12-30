"""Tests for the Ollama adapter, through the real transport."""

from __future__ import annotations

import json
from typing import Any

import pytest

from devtool.errors import (
    ModelNotFoundError,
    ProviderResponseError,
    ProviderUnavailable,
    RequestRefusedError,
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

from .http_fakes import make, refused, reply, send

ASK = ChatRequest("be brief", (Message("user", "hello"),))
LAST = {"message": {"content": ""}, "done": True, "done_reason": "stop"}
CANNOT_THINK = {"error": '"gemma4" does not support thinking'}


def said(content: Any, **more: Any) -> dict[str, Any]:
    """One part of an answer."""
    return {"message": {"role": "assistant", "content": content}, "done": False, **more}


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
        assert adapter.sent[0][0].url == "http://localhost:11434/api/chat"
        assert adapter.payload() == {
            "model": "gemma4",
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hello"},
            ],
            "stream": True,
            "options": {"num_ctx": 4000, "num_predict": 500},
            "keep_alive": "7m",
        }

    def test_complete_does_not_stream(self):
        llm, adapter = model(reply(body=LAST))
        llm.complete(ASK)
        assert adapter.payload()["stream"] is False
        assert adapter.payload()["options"] == {}

    def test_a_conversation_keeps_its_turns(self):
        turns = (Message("user", "a"), Message("assistant", "b"), Message("user", "c"))
        llm, adapter = model(reply(body=LAST))
        llm.complete(ChatRequest("s", turns))
        roles = [m["role"] for m in adapter.payload()["messages"]]
        assert roles == ["system", "user", "assistant", "user"]

    def test_without_instructions_the_model_keeps_its_own(self):
        llm, adapter = model(reply(body=LAST))
        llm.complete(ChatRequest("", ASK.messages))
        assert adapter.payload()["messages"] == [{"role": "user", "content": "hello"}]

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
        body = ndjson(said("Hel"), said("lo"), end)
        llm, _ = model(reply(body=body))
        assert list(llm.stream_events(ASK)) == [
            StreamEvent("text", "Hel"),
            StreamEvent("text", "lo"),
            StreamEvent("usage", usage=Usage(12, 3)),
            StreamEvent("done", stop_reason="end"),
        ]

    def test_complete(self):
        answer = {
            **said("<think>plan</think>Hello"),
            "done": True,
            "done_reason": "length",
            "prompt_eval_count": None,
            "eval_count": 3,
        }
        llm, _ = model(reply(body=answer))
        assert llm.complete(ASK) == Completion("Hello", "plan", Usage(0, 3), "length")

    def test_a_think_tag_cut_in_two(self):
        body = ndjson(*map(said, ("<thi", "nk>plan</th", "ink>ok")))
        llm, _ = model(reply(body=body))
        kinds = [(e.kind, e.text) for e in llm.stream_events(ASK)]
        assert kinds == [("thinking", "plan"), ("text", "ok"), ("done", "")]

    def test_unusable_lines_are_skipped(self):
        body = ndjson(b"oops", {"status": "loading"}, said("ok"), LAST)
        llm, _ = model(reply(body=body))
        assert "".join(e.text for e in llm.stream_events(ASK)) == "ok"

    def test_an_empty_answer_is_not_a_failure(self):
        llm, _ = model(reply(body=ndjson(LAST)))
        assert list(llm.stream_events(ASK)) == [StreamEvent("done", stop_reason="end")]

    @pytest.mark.parametrize(
        "body",
        [b"", b"<html>", {"status": "ok"}, {"message": "text"}, said(["not", "text"])],
    )
    @pytest.mark.parametrize("stream", [True, False])
    def test_something_else_than_ollama_answers(self, body, stream):
        llm, _ = model(reply(body=body))
        with pytest.raises(ProviderResponseError, match="unexpected format"):
            send(llm, ASK, stream)

    def test_a_failure_in_the_middle_of_a_stream(self):
        body = ndjson(said("Hel"), {"error": "model runner has stopped"})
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
            send(llm, ASK, stream)
        assert "ollama pull gemma4" in caught.value.hint


def shown(**facts: Any):
    """What /api/show answers about the model."""
    return reply(body=facts)


class TestReasoning:
    @staticmethod
    def ask(level: str | None) -> ChatRequest:
        return ChatRequest("s", ASK.messages, GenerationOptions(reasoning=level))

    def test_it_comes_apart_from_the_answer(self):
        body = {**LAST, "message": {"content": "Hello", "thinking": "plan"}}
        llm, _ = model(reply(body=body))
        assert llm.complete(ASK) == Completion("Hello", "plan", stop_reason="end")

    def test_it_is_streamed(self):
        parts = ({"content": "", "thinking": "plan"}, {"content": "ok"})
        body = ndjson(*({"message": part} for part in parts), LAST)
        llm, _ = model(reply(body=body))
        kinds = [(e.kind, e.text) for e in llm.stream_events(ASK)]
        assert kinds == [("thinking", "plan"), ("text", "ok"), ("done", "")]

    @pytest.mark.parametrize(("level", "sent"), [(None, None), ("off", False)])
    def test_what_every_model_understands(self, level, sent):
        llm, adapter = model(reply(body=LAST))
        llm.complete(self.ask(level))
        assert adapter.payload().get("think") is sent
        assert len(adapter.sent) == 1

    @pytest.mark.parametrize(
        ("level", "values", "sent"),
        [
            ("low", ["low", "medium", "high"], "low"),
            ("max", ["low", "medium", "high"], "high"),
            ("max", [False, "high", "max"], "max"),
            ("high", [False, True], True),
            ("max", [False, True], True),
        ],
    )
    def test_levels_only_go_to_models_that_have_them(self, level, values, sent):
        llm, adapter = model(
            shown(thinking={"values": values}), reply(body=LAST), reply(body=LAST)
        )
        for _ in range(2):
            llm.complete(self.ask(level))
            assert adapter.payload()["think"] == sent
        assert [r.url.rpartition("/")[2] for r, _ in adapter.sent] == [
            "show",
            "chat",
            "chat",
        ]
        assert adapter.payload(0) == {"model": "gemma4"}

    @pytest.mark.parametrize("answer", [shown(), reply(404, {"error": "no route"})])
    def test_an_ollama_that_does_not_tell_the_levels(self, answer):
        llm, adapter = model(answer, reply(body=LAST))
        llm.complete(self.ask("medium"))
        assert adapter.payload()["think"] == "medium"

    @pytest.mark.parametrize("stream", [True, False])
    def test_a_model_that_cannot_reason_answers_without(self, stream):
        llm, adapter = model(
            shown(), reply(400, CANNOT_THINK), reply(body=LAST), reply(body=LAST)
        )
        for _ in range(2):
            request = self.ask("high")
            send(llm, request, stream)
        thinks = [adapter.payload(i).get("think") for i in (1, 2, 3)]
        assert thinks == ["high", None, None]  # and it is not asked again

    @pytest.mark.parametrize(
        ("level", "error"), [("off", "invalid options"), (None, CANNOT_THINK["error"])]
    )
    def test_other_refusals_are_shown(self, level, error):
        llm, adapter = model(reply(400, {"error": error}))
        with pytest.raises(RequestRefusedError, match=error):
            llm.complete(self.ask(level))
        assert len(adapter.sent) == 1


class TestContextWindow:
    FACTS = {"general.architecture": "gemma3n", "gemma3n.context_length": 32768}

    def test_ollama_is_asked_once_and_only_when_somebody_wants_to_know(self):
        llm, adapter = model(shown(model_info=self.FACTS))
        assert "max_context" not in repr(llm.info)
        assert adapter.sent == []
        assert llm.info.capabilities.max_context == 32768
        assert llm.info.capabilities.max_context == 32768
        [(request, _)] = adapter.sent
        assert request.url == "http://localhost:11434/api/show"

    @pytest.mark.parametrize(
        "answer",
        [
            shown(),
            shown(model_info={"general.architecture": "gemma3n"}),
            shown(model_info={**FACTS, "gemma3n.context_length": "many"}),
            reply(404, {"error": "model 'gemma4' not found"}),
        ],
    )
    def test_nobody_knows(self, answer):
        llm, _ = model(answer)
        assert llm.info.capabilities.max_context is None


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
