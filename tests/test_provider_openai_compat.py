"""Tests for the OpenAI-compatible adapter, through the real transport."""

from __future__ import annotations

import json
from typing import Any

import pytest

from devtool.config.providers import OPTIONAL_FIELDS
from devtool.errors import (
    AuthenticationError,
    ContextLengthExceededError,
    ModelNotFoundError,
    ProviderResponseError,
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
from devtool.utils.providers.openai_compat import (
    OpenAICompatEmbeddingModel,
    OpenAICompatLanguageModel,
    find_context_window,
)

from .http_fakes import make, reply, send

ASK = ChatRequest("be brief", (Message("user", "hello"),))
URL = "http://localhost:8000/v1"


def delta(content: Any, reason: str | None = None) -> dict[str, Any]:
    return {"choices": [{"delta": {"content": content}, "finish_reason": reason}]}


def sse(*parts: Any, end: str = "\n\n", marker: str = "data: [DONE]") -> bytes:
    lines = [p if isinstance(p, str) else f"data: {json.dumps(p)}" for p in parts]
    return "".join(line + end for line in (*lines, marker)).encode()


def model(*script: Any, url: str = URL, **kwargs: Any):
    http, adapter, _ = make(*script, url=url)
    return OpenAICompatLanguageModel(http, "gpt", **kwargs), adapter


def answer(content: Any = "ok", **more: Any):
    """A whole answer, as a reply of the server."""
    return reply(body={"choices": [{"message": {"content": content, **more}}]})


def refusal(message: str):
    return reply(400, {"error": {"message": message, "type": "invalid_request_error"}})


def ask(llm: OpenAICompatLanguageModel, **options: Any) -> Completion:
    request = ChatRequest("s", ASK.messages, GenerationOptions(**options))
    return llm.complete(request)


def text(llm: OpenAICompatLanguageModel) -> str:
    return "".join(e.text for e in llm.stream_events(ASK) if e.kind == "text")


class TestRequest:
    @pytest.mark.parametrize("stream", [True, False])
    def test_payload_without_options(self, stream):
        body = sse(delta("ok")) if stream else {"choices": []}
        llm, adapter = model(reply(body=body))
        send(llm, ASK, stream)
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

    def test_a_stream_without_any_end_has_broken_off(self):
        """Some servers close the connection after each answer, and also if they fail."""
        llm, _ = model(reply(body=sse(delta("INSERT INTO t VAL"), marker="")))
        events = llm.stream_events(ASK)
        assert next(events).text == "INSERT INTO t VAL"
        with pytest.raises(ProviderResponseError, match="in the middle of the answer"):
            next(events)

    @pytest.mark.parametrize("reason", ["stop", "eos_token"])
    def test_the_reason_is_enough_of_an_end(self, reason):
        llm, _ = model(reply(body=sse(delta("ok"), delta(None, reason), marker="")))
        assert text(llm) == "ok"

    def test_unusable_events_are_skipped(self):
        parts = ("data: oops", {"id": "x"}, {"choices": None}, delta("ok"))
        llm, _ = model(reply(body=sse(*parts)))
        assert text(llm) == "ok"

    @pytest.mark.parametrize(
        ("theirs", "ours"),
        [
            ("stop", "end"),
            ("length", "length"),
            ("content_filter", "content_filter"),
            ("model_length", "window"),  # Mistral
            ("abort", "aborted"),  # SGLang
            ("eos_token", "eos_token"),  # Text Generation Inference
        ],
    )
    def test_why_an_answer_ends(self, theirs, ours):
        choice = {"message": {"content": "Hi"}, "finish_reason": theirs}
        llm, _ = model(reply(body={"choices": [choice]}))
        assert llm.complete(ASK).stop_reason == ours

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
            send(llm, ASK, stream)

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


class TestReasoning:
    @pytest.mark.parametrize(
        "parts",
        [
            [{"reasoning_content": "plan"}, {"content": "ok"}],
            [{"reasoning": "plan"}, {"content": "ok"}],
            [{"reasoning": "plan", "reasoning_content": "plan"}, {"content": "ok"}],
            [
                {"content": [{"type": "thinking", "thinking": [{"text": "plan"}]}]},
                {"content": [{"type": "text", "text": "ok"}, {"type": "reference"}]},
            ],
        ],
    )
    def test_it_comes_apart_from_the_answer(self, parts):
        expected = [("thinking", "plan"), ("text", "ok"), ("done", "")]
        body = sse(*({"choices": [{"delta": part}]} for part in parts))
        llm, _ = model(reply(body=body))
        assert [(e.kind, e.text) for e in llm.stream_events(ASK)] == expected
        for part in parts:
            if isinstance(part.get("content"), str):
                llm, _ = model(answer(**{**parts[0], **part}))
                assert llm.complete(ASK) == Completion("ok", "plan")

    def test_a_list_can_hold_the_whole_answer(self):
        thinking = {"type": "thinking", "thinking": [{"type": "text", "text": "plan"}]}
        llm, _ = model(answer([thinking, {"type": "text", "text": "ok"}]))
        assert llm.complete(ASK) == Completion("ok", "plan")


class TestOptionalFields:
    """Some servers refuse a request that has a field they do not know."""

    @pytest.mark.parametrize(
        ("supports", "stream", "sent"),
        [
            ((), True, set()),
            (("stream_options",), True, {"stream_options"}),
            (("reasoning_effort",), True, {"reasoning_effort"}),
            (OPTIONAL_FIELDS, True, set(OPTIONAL_FIELDS)),
            (OPTIONAL_FIELDS, False, {"reasoning_effort"}),
        ],
    )
    def test_they_only_go_to_servers_that_know_them(self, supports, stream, sent):
        options = GenerationOptions(reasoning="low")
        llm, adapter = model(
            reply(body=sse(delta("ok"))) if stream else answer(),
            options=options,
            supports=supports,
        )
        send(llm, ASK, stream)
        found = {k: v for k, v in adapter.payload().items() if k in OPTIONAL_FIELDS}
        values = {"stream_options": {"include_usage": True}, "reasoning_effort": "low"}
        assert found == {name: values[name] for name in sent}

    def test_reasoning_is_not_mentioned_unless_it_is_set(self):
        llm, adapter = model(answer(), supports=OPTIONAL_FIELDS)
        llm.complete(ASK)
        assert "reasoning_effort" not in adapter.payload()

    @pytest.mark.parametrize(
        ("level", "tried"),
        [("off", ["none", "low"]), ("medium", ["medium"]), ("max", ["max", "high"])],
    )
    def test_the_next_best_level_of_reasoning(self, level, tried):
        """The model decides which levels exist, or that there are none."""
        complaints = [
            refusal(f"reasoning_effort does not support '{x}'") for x in tried
        ]
        llm, adapter = model(*complaints, answer(), supports=OPTIONAL_FIELDS)
        assert ask(llm, reasoning=level).text == "ok"
        sent = [adapter.payload(i).get("reasoning_effort") for i in range(len(tried))]
        assert sent == tried
        assert "reasoning_effort" not in adapter.payload()


class TestRefusedFields:
    """What the API has, but not this model. The messages are those of OpenAI."""

    LIMIT = (
        "Unsupported parameter: 'max_tokens' is not supported with this model. "
        "Use 'max_completion_tokens' instead."
    )
    TEMPERATURE = (
        "Unsupported value: 'temperature' does not support 0.2 with this model. "
        "Only the default (1) value is supported."
    )

    def test_the_other_name_of_the_limit(self):
        llm, adapter = model(refusal(self.LIMIT), answer(), answer())
        for _ in range(2):
            assert ask(llm, max_output_tokens=9).text == "ok"
        limits = [
            {k: v for k, v in adapter.payload(i).items() if k.startswith("max_")}
            for i in range(3)
        ]
        assert limits == [
            {"max_tokens": 9},
            {"max_completion_tokens": 9},
            {"max_completion_tokens": 9},  # it remembers
        ]

    def test_the_older_name_of_the_limit(self):
        complaint = refusal("Unknown field: max_completion_tokens")
        llm, adapter = model(
            complaint, answer(), max_tokens_field="max_completion_tokens"
        )
        ask(llm, max_output_tokens=9)
        assert adapter.payload()["max_tokens"] == 9
        assert "max_completion_tokens" not in adapter.payload()

    def test_no_limit_if_both_names_are_refused(self):
        names = ("max_tokens", "max_completion_tokens")
        llm, adapter = model(*(refusal(f"{n} is unknown") for n in names), answer())
        assert ask(llm, max_output_tokens=9).text == "ok"
        assert not {*names} & {*adapter.payload()}

    def test_several_fields_one_after_the_other(self):
        llm, adapter = model(refusal(self.TEMPERATURE), refusal(self.LIMIT), answer())
        assert ask(llm, temperature=0.2, max_output_tokens=9).text == "ok"
        assert "temperature" in adapter.payload(0)
        assert "temperature" not in adapter.payload()
        assert adapter.payload()["max_completion_tokens"] == 9

    def test_a_server_that_cannot_stream(self):
        """GPT4All, for example."""
        complaint = refusal("'stream' is not supported")
        llm, adapter = model(complaint, answer("all"), supports=OPTIONAL_FIELDS)
        assert text(llm) == "all"
        assert not {"stream", "stream_options"} & {*adapter.payload()}

    @pytest.mark.parametrize(
        "message", ["content is refused", "the temperature_unit is wrong"]
    )
    def test_other_refusals_are_shown(self, message):
        llm, adapter = model(refusal(message))
        with pytest.raises(RequestRefusedError, match=message):
            ask(llm, temperature=0.2)
        assert len(adapter.sent) == 1

    def test_a_refusal_after_a_part_of_the_answer(self):
        """Asking again would show that part twice."""
        error = {"message": self.TEMPERATURE, "type": "invalid_request_error"}
        llm, adapter = model(reply(body=sse(delta("half"), {"error": error})))
        request = ChatRequest("s", ASK.messages, GenerationOptions(temperature=0.2))
        events = llm.stream_events(request)
        first = next(events)
        assert first.text == "half"
        with pytest.raises(RequestRefusedError, match="temperature"):
            next(events)
        assert len(adapter.sent) == 1

    WINDOW = (
        "This model's maximum context length is 4096 tokens. However, you requested 4337 "
        "tokens (241 in the messages, 4096 in the completion)."
    )
    MODELS = {"data": [{"id": "gpt", "max_model_len": 4096}]}

    def test_a_limit_that_takes_the_whole_window(self):
        """vLLM wants the text and the longest answer to fit together."""
        llm, adapter = model(
            refusal(self.WINDOW), reply(body=self.MODELS), answer(), answer()
        )
        for _ in range(2):
            assert ask(llm, max_output_tokens=4096).text == "ok"
        asked = [request.url for request, _ in adapter.sent]
        chat = f"{URL}/chat/completions"
        assert asked == [chat, f"{URL}/models", chat, chat]
        limits = [adapter.payload(number)["max_tokens"] for number in (0, 2, 3)]
        assert limits == [4096, 2048, 2048]  # it remembers

    @pytest.mark.parametrize(
        ("options", "chats"),
        [
            ({"max_output_tokens": 4096}, 2),
            ({"max_output_tokens": 2048}, 1),
            ({"max_output_tokens": -1}, 1),
            ({}, 1),
            ({"max_output_tokens": 4096, "extra": {"max_tokens": 4000}}, 2),
        ],
    )
    def test_a_text_that_is_too_long_by_itself(self, options, chats):
        script = [refusal(self.WINDOW), reply(body=self.MODELS), refusal(self.WINDOW)]
        llm, adapter = model(*script)
        with pytest.raises(ContextLengthExceededError, match="4337 tokens"):
            ask(llm, **options)
        urls = [request.url for request, _ in adapter.sent]
        assert urls.count(f"{URL}/chat/completions") == chats

    def test_a_window_that_nobody_knows(self):
        nothing = [reply(body={"data": []}), reply(404), reply(404)]
        llm, adapter = model(refusal(self.WINDOW), *nothing)
        with pytest.raises(ContextLengthExceededError, match="4337 tokens"):
            ask(llm, max_output_tokens=4096)

    def test_a_field_that_cannot_be_left_out(self):
        complaint = refusal(self.TEMPERATURE)
        llm, adapter = model(complaint, refusal(self.TEMPERATURE))
        with pytest.raises(RequestRefusedError, match="temperature"):
            ask(llm, extra={"temperature": 0.2})
        assert len(adapter.sent) == 2


class TestContextWindow:
    """There is no standard way to tell it. These are real shapes of answers."""

    LMSTUDIO = {
        "models": [
            {"key": "other", "loaded_instances": [], "max_context_length": 1},
            {
                "key": "gpt",
                "loaded_instances": [
                    {"id": "gpt:2", "config": {"context_length": 4096}}
                ],
                "max_context_length": 131072,
            },
        ]
    }
    NOTHING = {"data": [{"id": "gpt"}]}

    @pytest.mark.parametrize(
        ("entry", "size"),
        [
            ({"max_model_len": 4096}, 4096),  # vLLM, SGLang
            ({"context_length": 8192}, 8192),  # OpenRouter, xAI
            ({"context_window": 131072}, 131072),  # Groq, DeepSeek
            ({"max_context_length": 32768}, 32768),  # Mistral
            ({"meta": {"n_ctx": 1024, "n_ctx_train": 32768}}, 1024),  # llama.cpp
        ],
    )
    def test_the_list_of_models_tells_it(self, entry, size):
        listed = [{"id": "other"}, {"id": "gpt", **entry}]
        llm, adapter = model(reply(body={"data": listed}))
        assert adapter.sent == []
        for _ in range(2):
            assert llm.info.capabilities.max_context == size
        assert [request.url for request, _ in adapter.sent] == [f"{URL}/models"]

    def test_nobody_is_asked_if_the_api_does_not_tell_it(self):
        llm, adapter = model(least_context=128_000)
        known = llm.info.capabilities
        assert (known.max_context, known.least_context) == (None, 128_000)
        assert adapter.sent == []

    def test_another_name_of_a_model(self):
        listed = [{"id": "a", "aliases": None}, {"id": "b", "aliases": ["gpt"]}]
        listed[1]["context_length"] = 8192
        llm, _ = model(reply(body={"data": listed}))
        assert llm.info.capabilities.max_context == 8192

    @pytest.mark.parametrize(
        ("name", "size"),
        [
            ("org/m", 24000),  # any of them may get it
            ("org/m:cheapest", 24000),
            ("org/m:groq", 131072),
            ("org/m:unclear", 24000),
            ("org/other", None),
            ("org/unknown", None),
        ],
    )
    def test_each_company_has_its_own_limit(self, name, size):
        """The router of Hugging Face lists the companies that run a model."""
        companies = [
            {"provider": "groq", "context_length": 131072},
            {"provider": "cheap", "context_length": 24000},
            {"provider": "unclear"},
        ]
        listed = [
            {"id": "org/m", "providers": companies},
            {"id": "org/other", "providers": [{"provider": "unclear"}]},
        ]
        http, _, _ = make(reply(body={"data": listed}), url="https://hub.example/v1")
        assert find_context_window(http, name) == size

    def test_a_server_with_one_model_answers_to_any_name(self):
        listed = [{"id": "/models/x.gguf", "max_model_len": 4096}]
        llm, _ = model(reply(body={"data": listed}))
        assert llm.info.capabilities.max_context == 4096

    def test_llamacpp_has_a_page_for_it(self):
        props = {"default_generation_settings": {"n_ctx": 1024}}
        llm, adapter = model(reply(body=self.NOTHING), reply(body=props))
        assert llm.info.capabilities.max_context == 1024
        assert adapter.sent[-1][0].url == "http://localhost:8000/props"

    @pytest.mark.parametrize(
        ("name", "size"), [("gpt", 4096), ("gpt:2", 4096), ("nope", None)]
    )
    def test_lmstudio_has_an_api_for_it(self, name, size):
        http, adapter, _ = make(
            reply(body={"data": []}), reply(404), reply(body=self.LMSTUDIO), url=URL
        )
        assert find_context_window(http, name) == size
        assert adapter.sent[-1][0].url == "http://localhost:8000/api/v1/models"

    def test_a_model_that_is_not_loaded_yet(self):
        entry = {"key": "gpt", "loaded_instances": [], "max_context_length": 131072}
        http, _, _ = make(
            reply(404), reply(404), reply(body={"models": [entry]}), url=URL
        )
        assert find_context_window(http, "gpt") == 131072

    @pytest.mark.parametrize(
        "answers",
        [
            [reply(404), reply(404), reply(404)],
            [reply(body=b"<html>"), reply(body={}), reply(body={"models": [{}]})],
            [
                reply(body={"data": [{"id": "a"}, {"id": "b"}]}),
                reply(body={"default_generation_settings": {"n_ctx": 0}}),
                reply(body={"models": None}),
            ],
            [reply(body={"data": ["text"]}), reply(401), reply(400)],
        ],
    )
    def test_nobody_knows(self, answers):
        http, _, _ = make(*answers, url=URL)
        assert find_context_window(http, "gpt") is None

    def test_the_cloud_is_only_asked_for_its_list(self):
        http, adapter, _ = make(
            reply(body=self.NOTHING), url="https://api.example.com/v1"
        )
        assert find_context_window(http, "gpt") is None
        assert len(adapter.sent) == 1


class TestListModels:
    def test_available_models(self):
        llm, adapter = model(reply(body={"data": [{"id": "gpt"}]}))
        assert llm.list_models() == [{"id": "gpt"}]
        assert adapter.sent[0][0].url == f"{URL}/models"

    def test_a_list_without_an_object_around_it(self):
        """Together answers like that. The window of a model is in there too."""
        listed = [{"id": "gpt", "context_length": 131072}]
        llm, _ = model(reply(body=listed), reply(body=listed))
        assert llm.list_models() == listed
        assert llm.info.capabilities.max_context == 131072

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
        assert adapter.payload() == {"model": "embed-small", "input": ["text"]}
        assert embedder.info.capabilities.embeddings

    @pytest.mark.parametrize(
        ("numbers", "order"),
        [
            ((0, 1, 2), (0, 1, 2)),
            ((2, 0, 1), (1, 2, 0)),  # nothing guarantees the order of the answer
            ((None, None, None), (0, 1, 2)),
        ],
    )
    def test_every_text_gets_its_own_vector(self, numbers, order):
        data = [
            {"embedding": [float(place)], **({} if n is None else {"index": n})}
            for place, n in enumerate(numbers)
        ]
        http, adapter, _ = make(reply(body={"data": data}), url=URL)
        embedder = OpenAICompatEmbeddingModel(http, "embed-small")
        vectors = embedder.embed_batch(["a", "b", "c"])
        assert vectors == [[float(place)] for place in order]
        assert adapter.payload()["input"] == ["a", "b", "c"]

    @pytest.mark.parametrize(
        "body",
        [
            {},
            {"data": []},
            {"data": None},
            {"data": [{}]},
            {"data": ["a"]},
            {"data": [{"embedding": []}]},
            {"data": [{"embedding": ["a"]}]},
            {"data": [{"embedding": [1]}] * 2},
            {"data": [{"embedding": [1], "index": "a"}, {"embedding": [1]}]},
        ],
    )
    def test_no_vector(self, body):
        http, _, _ = make(reply(body=body), url=URL)
        with pytest.raises(ProviderResponseError):
            OpenAICompatEmbeddingModel(http, "embed-small").embed("text")
