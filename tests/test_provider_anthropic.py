"""Tests for the adapter of the Claude API, through the real transport.

The streams in ``fixtures/providers/anthropic`` are made up. They have the format that the
documentation of the API shows.
"""

from pathlib import Path
from typing import Any

import pytest
import urllib3

from devtool.errors import (
    AuthenticationError,
    ContextLengthExceededError,
    ModelNotFoundError,
    ProviderError,
    ProviderResponseError,
    QuotaExceededError,
    RateLimitedError,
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
from devtool.services.budget import INSTRUCTIONS, estimate_tokens, make_budget
from devtool.utils.providers.anthropic import AnthropicLanguageModel

from .http_fakes import make, reply

ASK = ChatRequest("be brief", (Message("user", "hello"),))
URL = "https://claude.example"
KEY = "not-a-real-key"
FIXTURES = Path(__file__).parent / "fixtures/providers/anthropic"
VISIBLE = {"type": "adaptive", "display": "summarized"}


def _stream(name: str) -> bytes:
    return (FIXTURES / f"{name}.sse").read_bytes()


def _model(
    *script: Any, name: str = "claude-sonnet-5-6", url: str = URL, **kwargs: Any
):
    http, adapter, _ = make(*script, url=url, headers={"x-api-key": KEY})
    return AnthropicLanguageModel(http, name, **kwargs), adapter


def _sent(name: str, **options: Any) -> dict[str, Any]:
    """Return the settings in a request to the model *name*."""
    llm, adapter = _model(reply(body=_stream("text")), name=name)
    llm.complete(ChatRequest("", ASK.messages, GenerationOptions(**options)))
    known = {"model", "max_tokens", "messages", "stream"}
    return {key: v for key, v in adapter.payload().items() if key not in known}


def _failure(kind: str, message: str, **details: str) -> dict[str, Any]:
    error = {"type": kind, "message": message, "details": details or None}
    return {"type": "error", "error": error, "request_id": "req_made_up"}


# ── The request ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("url", [URL, f"{URL}/", f"{URL}/v1", f"{URL}/v1/"])
def test_the_request(url: str) -> None:
    llm, adapter = _model(reply(body=_stream("text")), url=url)
    llm.complete(ASK)
    assert adapter.sent[0][0].url == f"{URL}/v1/messages"
    assert adapter.payload() == {
        "model": "claude-sonnet-5-6",
        "max_tokens": 32_000,
        "system": "be brief",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": True,
        "thinking": VISIBLE,
    }


def test_a_conversation_without_a_system_prompt() -> None:
    turns = (Message("user", "a"), Message("assistant", "b"), Message("user", "c"))
    llm, adapter = _model(reply(body=_stream("text")))
    llm.complete(ChatRequest("", turns))
    assert "system" not in adapter.payload()
    roles = [message["role"] for message in adapter.payload()["messages"]]
    assert roles == ["user", "assistant", "user"]


@pytest.mark.parametrize(
    ("limit", "sent"), [(None, 32_000), (-1, 32_000), (-2, 32_000), (500, 500)]
)
def test_the_api_always_needs_a_limit(limit: int | None, sent: int) -> None:
    llm, adapter = _model(
        reply(body=_stream("text")), options=GenerationOptions(max_output_tokens=limit)
    )
    llm.complete(ASK)
    assert adapter.payload()["max_tokens"] == sent


def test_the_options_of_the_request_come_first() -> None:
    defaults = GenerationOptions(max_output_tokens=500, context_window=4000)
    options = GenerationOptions(max_output_tokens=9, extra={"service_tier": "auto"})
    llm, adapter = _model(reply(body=_stream("text")), options=defaults)
    llm.complete(ChatRequest("", ASK.messages, options))
    payload = adapter.payload()
    assert (payload["max_tokens"], payload["service_tier"]) == (9, "auto")
    assert "context_window" not in payload


@pytest.mark.parametrize(
    ("name", "level", "sent"),
    [
        # It reasons unasked. Nothing stops it, so "off" is the least that it can do.
        ("claude-opus-5-6", None, {"thinking": VISIBLE}),
        (
            "claude-opus-5-6",
            "off",
            {"thinking": VISIBLE, "output_config": {"effort": "low"}},
        ),
        (
            "claude-opus-5-6",
            "max",
            {"thinking": VISIBLE, "output_config": {"effort": "max"}},
        ),
        # These two reason unasked as well, but each has a way to stop it.
        ("claude-haiku-5-5", None, {"thinking": VISIBLE}),
        ("claude-haiku-5-5", "off", {"thinking": {"type": "disabled"}}),
        ("claude-sonnet-5-5", "off", {"thinking": {"type": "between_tools"}}),
        # The older ones reason when they are asked to.
        ("claude-opus-4-8", None, {}),
        ("claude-opus-4-8", "off", {}),
        (
            "claude-opus-4-8",
            "medium",
            {"thinking": VISIBLE, "output_config": {"effort": "medium"}},
        ),
        # The oldest ones do not know adaptive reasoning, nor every level.
        ("claude-opus-4-5", "medium", {"output_config": {"effort": "medium"}}),
        ("claude-opus-4-5", "max", {"output_config": {"effort": "high"}}),
        ("claude-haiku-4-5", "high", {}),
        # What nobody knows gets nothing that it could reject.
        ("claude-opus-9", "high", {}),
        ("claude-opus-9", None, {}),
        ("some-other-model", "high", {}),
    ],
)
def test_how_much_a_model_reasons(
    name: str, level: str | None, sent: dict[str, Any]
) -> None:
    assert _sent(name, reasoning=level) == sent


@pytest.mark.parametrize(
    ("name", "short"),
    [
        ("claude-haiku-4-5-20251001", "haiku 4.5"),
        ("anthropic/claude-haiku-4.5", "haiku 4.5"),
        ("us.anthropic.claude-haiku-4-5-20251001-v1:0", "haiku 4.5"),
        ("claude-haiku-4-5@20251001", "haiku 4.5"),
        ("anthropic/claude-haiku-5-5", "haiku 5.5"),
        ("claude-sonnet-5-20260630", "sonnet 5"),
        ("claude-opus-4-20250514", "unknown"),
        ("claude-3-5-haiku-20241022", "unknown"),
        ("claude-haiku-5-50", "unknown"),
    ],
)
def test_the_other_names_of_a_model(name: str, short: str) -> None:
    expected = {
        "haiku 4.5": {"temperature": 0.2},
        "haiku 5.5": {"thinking": VISIBLE},
        "sonnet 5": {"thinking": VISIBLE},
        "unknown": {},
    }
    assert _sent(name, temperature=0.2) == expected[short]


@pytest.mark.parametrize(
    ("name", "options", "sent"),
    [
        ("claude-opus-4-6", {"temperature": 0.2}, 0.2),
        ("claude-opus-4-6", {"temperature": 0}, 0),
        ("claude-opus-4-6", {"temperature": 1.5}, 1),
        ("claude-opus-4-6", {}, None),
        ("claude-opus-4-6", {"temperature": 0.2, "reasoning": "off"}, 0.2),
        ("claude-opus-4-6", {"temperature": 0.2, "reasoning": "low"}, None),
        ("claude-opus-4-8", {"temperature": 0.2}, None),
        ("claude-sonnet-5-6", {"temperature": 0.2}, None),
        ("some-other-model", {"temperature": 0.2}, 0.2),
    ],
)
def test_a_temperature_is_for_the_models_that_accept_one(
    name: str, options: dict[str, Any], sent: float | None
) -> None:
    assert _sent(name, **options).get("temperature") == sent


@pytest.mark.parametrize(
    ("url", "locality", "access"),
    [(URL, "cloud", "api"), ("http://localhost:4000", "local", "local")],
)
def test_info(url: str, locality: str, access: str) -> None:
    info = _model(url=url)[0].info
    assert (info.provider_name, info.provider_type) == ("work", "anthropic")
    assert (info.locality, info.access_mode) == (locality, access)
    assert info.capabilities.reasoning_stream and info.capabilities.list_models


@pytest.mark.parametrize(
    ("model", "window", "least"),
    [
        ("claude-sonnet-5-6", 650_000, 130_000),
        ("claude-haiku-5-5", 650_000, 130_000),
        ("anthropic/claude-opus-4.6", 850_000, 130_000),
        ("claude-haiku-4-5-20251001", 170_000, 130_000),
        ("us.anthropic.claude-x", None, 130_000),  # one that nobody knows yet
        ("qwen3", None, None),
    ],
)
def test_how_much_a_model_can_read(
    model: str, window: int | None, least: int | None
) -> None:
    known = AnthropicLanguageModel(make()[0], model).info.capabilities
    assert (known.max_context, known.least_context) == (window, least)


@pytest.mark.parametrize(
    ("model", "window", "characters"),
    [
        ("claude-opus-5-6", 1_000_000, 2.5),
        ("claude-opus-4-6", 1_000_000, 3.4),
        ("claude-haiku-4-5", 200_000, 3.4),
    ],
)
def test_a_full_request_really_fits(model: str, window: int, characters: float) -> None:
    """With the numbers of the documentation: a token of Claude is shorter than others."""
    options = GenerationOptions(max_output_tokens=32_000)
    known = AnthropicLanguageModel(make()[0], model).info.capabilities
    room = make_budget(options, lambda: known.max_context, 10**9).room
    prose = "Reads the settings of the user, and checks that they are right. "
    sent = room * len(prose) / estimate_tokens(prose)
    assert 0.8 * window < sent / characters + INSTRUCTIONS + 32_000 < window


# ── The answer ───────────────────────────────────────────────────────────────


def test_an_answer_arrives_in_steps() -> None:
    llm, _ = _model(reply(body=_stream("text")))
    assert list(llm.stream_events(ASK)) == [
        StreamEvent("text", "Hello"),
        StreamEvent("text", " there"),
        StreamEvent("usage", usage=Usage(25, 15)),
        StreamEvent("done", stop_reason="end"),
    ]


@pytest.mark.parametrize(
    ("name", "answer"),
    [
        ("text", Completion("Hello there", "", Usage(25, 15), "end")),
        (
            "thinking",
            Completion("Hello", "A greeting. I answer it.", Usage(25, 40), "end"),
        ),
        ("usage", Completion("Hello", "", Usage(2120, 9), "end")),
        ("max_tokens", Completion("Hello th", "", Usage(25, 4), "length")),
        ("unknown", Completion("Hello", "", Usage(25, 2), "end")),
    ],
)
def test_a_whole_answer(name: str, answer: Completion) -> None:
    llm, _ = _model(reply(body=_stream(name)))
    assert llm.complete(ASK) == answer
    assert answer.is_cut == (name == "max_tokens")


def test_two_answers_of_one_model_do_not_mix() -> None:
    llm, _ = _model(reply(body=_stream("usage")), reply(body=_stream("text")))
    assert llm.complete(ASK).usage == Usage(2120, 9)
    assert llm.complete(ASK).usage == Usage(25, 15)


def test_an_answer_that_talks_about_think_tags() -> None:
    """Claude never puts its reasoning into the text, so a tag there is only a word."""
    body = _stream("text").replace(b" there", b" </think> there")
    llm, _ = _model(reply(body=body))
    assert llm.complete(ASK).text == "Hello </think> there"


def test_a_refusal_is_not_an_answer() -> None:
    body = _stream("refusal").replace(b"an attack", f"{KEY}\\u001b[2J".encode())
    llm, _ = _model(reply(body=body))
    events = llm.stream_events(ASK)
    assert next(events).text == "Here is"
    with pytest.raises(RequestRefusedError, match="declined to answer: This req") as e:
        list(events)
    assert e.value.message.isprintable()
    assert KEY not in e.value.message
    assert "another model" in e.value.hint
    assert (e.value.provider_name, e.value.model) == ("work", "m1")


@pytest.mark.parametrize("details", [b"null", b'{"type": "refusal"}'])
def test_a_refusal_without_an_explanation(details: bytes) -> None:
    start, _, rest = _stream("refusal").partition(b'"stop_details": {')
    body = start + b'"stop_details": ' + details + rest[rest.index(b"}") + 1 :]
    llm, _ = _model(reply(body=body))
    with pytest.raises(RequestRefusedError, match=r"declined to answer\.$"):
        llm.complete(ASK)


# ── Failures ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("status", "kind", "message", "expected"),
    [
        (400, "invalid_request_error", "max_tokens: too large", RequestRefusedError),
        (
            400,
            "invalid_request_error",
            "prompt is too long: 1200000 tokens > 1000000 maximum",
            ContextLengthExceededError,
        ),
        (
            400,
            "invalid_request_error",
            "Your credit balance is too low to access the Anthropic API.",
            QuotaExceededError,
        ),
        (
            400,
            "invalid_request_error",
            "You have reached your specified workspace API usage limits.",
            QuotaExceededError,
        ),
        (401, "authentication_error", "invalid x-api-key", AuthenticationError),
        (402, "billing_error", "Check your payment details.", QuotaExceededError),
        (403, "permission_error", "Not for this key.", AuthenticationError),
        (404, "not_found_error", "model: claude-opus-0", ModelNotFoundError),
        (413, "request_too_large", "Too many bytes.", ContextLengthExceededError),
    ],
)
def test_a_refused_request(
    status: int, kind: str, message: str, expected: type[ProviderError]
) -> None:
    llm, adapter = _model(reply(status, _failure(kind, message)))
    with pytest.raises(expected) as caught:
        list(llm.stream_events(ASK))
    assert type(caught.value) is expected
    assert message in caught.value.message
    assert caught.value.status_code == status
    assert len(adapter.sent) == 1


@pytest.mark.parametrize(
    ("status", "kind", "expected"),
    [
        (429, "rate_limit_error", RateLimitedError),
        (500, "api_error", ProviderResponseError),
        (529, "overloaded_error", ProviderResponseError),
    ],
)
def test_a_busy_server_is_asked_again(
    status: int, kind: str, expected: type[ProviderError]
) -> None:
    busy = _failure(kind, "Not now")
    llm, adapter = _model(reply(status, busy), reply(body=_stream("text")))
    assert llm.complete(ASK).text == "Hello there"
    assert len(adapter.sent) == 2
    llm, adapter = _model(*(reply(status, busy) for _ in range(3)))
    with pytest.raises(expected, match="Not now"):
        llm.complete(ASK)
    assert len(adapter.sent) == 3


def test_how_long_to_wait() -> None:
    limited = reply(
        429, _failure("rate_limit_error", "Slow down"), {"retry-after": "7"}
    )
    http, _, waits = make(limited, reply(body=_stream("text")), url=URL)
    assert AnthropicLanguageModel(http, "claude-haiku-5-5").complete(ASK).text
    assert waits == [7]


def test_a_spend_limit_is_not_worth_another_try() -> None:
    """It has the status of a rate limit, but no time after which it works again."""
    code = "enforced_spend_limit_reached"
    failure = _failure("rate_limit_error", "Limit of your tier", error_code=code)
    llm, adapter = _model(reply(429, failure))
    with pytest.raises(QuotaExceededError, match="Limit of your tier"):
        llm.complete(ASK)
    assert len(adapter.sent) == 1


def test_a_failure_in_the_middle_of_a_stream() -> None:
    llm, _ = _model(reply(body=_stream("overloaded")))
    events = llm.stream_events(ASK)
    assert next(events).text == "Hello"
    with pytest.raises(ProviderResponseError, match="Overloaded") as caught:
        next(events)
    assert "too busy" in caught.value.hint


@pytest.mark.parametrize("closed_cleanly", [True, False])
def test_a_lost_connection(closed_cleanly: bool) -> None:
    """Some servers and proxies close a broken stream as if it was complete."""
    half = _stream("text").partition(b"event: message_delta")[0]
    lost = None if closed_cleanly else urllib3.exceptions.ProtocolError("reset")
    llm, _ = _model(reply(body=half, error=lost))
    events = llm.stream_events(ASK)
    assert next(events).text + next(events).text == "Hello there"
    with pytest.raises(ProviderResponseError, match="in the middle of the answer"):
        next(events)


@pytest.mark.parametrize(
    "body",
    [
        b"<html>",
        b'{"content": [{"type": "text", "text": "not a stream"}]}',
        b'data: {"choices": []}\n\n',
        b'data: {"type": "message_start"}\n\n',
        b'data: {"type": "content_block_delta", "delta": "text"}\n\n',
        b'data: {"type": "content_block_delta", "delta": {"type": "text_delta"}}\n\n',
        b'data: {"type": "message_delta", "usage": 3, "delta": {}}\n\n',
    ],
)
def test_another_kind_of_server(body: bytes) -> None:
    llm, _ = _model(reply(body=body))
    with pytest.raises(ProviderResponseError, match="unexpected format"):
        llm.complete(ASK)


# ── The list of models ───────────────────────────────────────────────────────


def _page(*names: str, **paging: Any) -> dict[str, Any]:
    return {"data": [{"id": name} for name in names], **paging}


@pytest.mark.parametrize("url", [URL, f"{URL}/v1"])
def test_all_pages_of_the_list(url: str) -> None:
    llm, adapter = _model(
        reply(body=_page("a", "b", has_more=True, last_id="b/2")),
        reply(body=_page("c", has_more=False, last_id="c")),
        url=url,
    )
    assert [model["id"] for model in llm.list_models()] == ["a", "b", "c"]
    assert [request.url for request, _ in adapter.sent] == [
        f"{URL}/v1/models?limit=1000",
        f"{URL}/v1/models?limit=1000&after_id=b%2F2",
    ]


@pytest.mark.parametrize("paging", [{}, {"has_more": True}])
def test_a_gateway_that_knows_no_pages(paging: dict[str, Any]) -> None:
    llm, adapter = _model(reply(body=_page("a", **paging)))
    assert llm.list_models() == [{"id": "a"}]
    assert len(adapter.sent) == 1


def test_a_gateway_that_always_sends_the_same_page() -> None:
    page = _page("a", has_more=True, last_id="a")
    llm, adapter = _model(reply(body=page), reply(body=page))
    assert llm.list_models()[0] == {"id": "a"}
    assert len(adapter.sent) == 2


@pytest.mark.parametrize("body", [{"ok": True}, {"data": None}, {"data": "a"}])
def test_a_list_in_another_format(body: dict[str, Any]) -> None:
    llm, _ = _model(reply(body=body))
    with pytest.raises(ProviderResponseError, match="unexpected format"):
        llm.list_models()


def test_a_list_for_another_key() -> None:
    llm, _ = _model(reply(401, _failure("authentication_error", f"invalid: {KEY}")))
    with pytest.raises(AuthenticationError) as caught:
        llm.list_models()
    assert KEY not in caught.value.message
