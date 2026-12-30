"""Tests for ``--verbose`` — where each request goes, and how long it takes."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from devtool.errors import DevtoolError, ProviderTimeout
from devtool.interfaces import ChatRequest, ILanguageModel, StreamEvent, Usage
from devtool.main import app
from devtool.services.timing import TimedLanguageModel, Timing

from .http_fakes import ScriptedAdapter, reply
from .llm_fakes import FakeLanguageModel, failing

ASK = ChatRequest.single_turn("rules", "question")


class _Slow(ILanguageModel):
    """Needs one second for each step."""

    def __init__(self, *events: StreamEvent, error: DevtoolError | None = None) -> None:
        self.info = FakeLanguageModel("m").info
        self.now = 0.0
        self._events, self._error = events, error

    def stream_events(self, request: ChatRequest) -> Iterator[StreamEvent]:
        for event in self._events:
            self.now += 1
            yield event
        self.now += 1
        if self._error:
            raise self._error


def _timed(model: _Slow) -> tuple[TimedLanguageModel, list[Timing]]:
    found: list[Timing] = []
    return TimedLanguageModel(model, found.append, clock=lambda: model.now), found


TEXT = StreamEvent("text", "ok")
DONE = StreamEvent("done", stop_reason="length", usage=Usage(3, 4))


def test_a_streamed_answer() -> None:
    model = _Slow(StreamEvent("usage", usage=Usage(3, 0)), TEXT, TEXT, DONE)
    timed, found = _timed(model)
    events = timed.stream_events(ASK)
    assert found == []
    assert list(events) == [*model._events]
    assert found == [Timing(5, "length", 2, Usage(3, 4))]
    assert timed.info is model.info


def test_a_whole_answer() -> None:
    timed, found = _timed(_Slow(TEXT, DONE))
    assert timed.complete(ASK).text == "ok"
    assert found == [Timing(3, "length", None, Usage(3, 4))]


def test_an_answer_that_fails_or_is_not_read_to_its_end() -> None:
    timed, found = _timed(_Slow(TEXT, error=ProviderTimeout("late")))
    for ask in (lambda: timed.complete(ASK), lambda: list(timed.stream_events(ASK))):
        with pytest.raises(ProviderTimeout):
            ask()
    assert found == [
        Timing(2, "Provider timeout"),
        Timing(2, "Provider timeout", 1),
    ]
    timed, found = _timed(_Slow(TEXT, TEXT))
    events = timed.stream_events(ASK)
    next(events)
    events.close()  # type: ignore[attr-defined]
    assert found == [Timing(1, "interrupted", 1)]
    timed, found = _timed(_Slow(TEXT))
    list(timed.stream_events(ASK))
    assert found == [Timing(2, "interrupted", 1)]


def test_a_refusal_is_not_a_request() -> None:
    class _Refusing(FakeLanguageModel):
        def stream_events(self, request: ChatRequest) -> Iterator[StreamEvent]:
            return next(failing(DevtoolError("no")))  # type: ignore[return-value]

    found: list[Timing] = []
    with pytest.raises(DevtoolError):
        TimedLanguageModel(_Refusing("m"), found.append).stream_events(ASK)
    assert found == []


CONFIG = """
[routing]
default_provider = "shop"
[privacy]
allow_cloud = true
[providers.shop]
type = "openai_compat"
base_url = "https://api.shop.example/v1"
models = { default = "m" }
"""


@pytest.mark.parametrize(
    ("before", "after", "variable", "shown"),
    [
        ((), ("--verbose",), "", True),
        (("--verbose",), (), "", True),
        ((), (), "1", True),
        ((), (), "0", False),
        ((), (), "", False),
    ],
)
def test_the_details_of_a_run(
    server: ScriptedAdapter,
    project: Path,
    user_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    before: tuple[str, ...],
    after: tuple[str, ...],
    variable: str,
    shown: bool,
) -> None:
    monkeypatch.setenv("COLUMNS", "300")
    monkeypatch.setenv("DEVTOOL_DEBUG", variable)
    user_file.write_text(CONFIG)
    Path("schema.sql").write_text("CREATE TABLE canary (id INT);")
    Path("a.py").write_text("canary = 1\n")
    answer = {"message": {"content": "canary"}, "finish_reason": "stop"}
    usage = {"prompt_tokens": 1234, "completion_tokens": 5}
    server.script = [reply(body={"choices": [answer], "usage": usage})]
    arguments = [*before, "mock-data", "schema.sql", *after]
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0
    details = [line for line in result.stderr.splitlines() if "at api.shop" in line]
    assert len(details) == shown
    if shown:
        lines = result.output.splitlines()
        [answered] = [n for n, line in enumerate(lines) if line.startswith("shop/m · ")]
        assert lines[answered + 1] == details[0]  # it belongs to this answer
        assert details[0].startswith("default → shop/m at api.shop.example · 0.0s")
        assert details[0].endswith("s in all · 1234 in / 5 out · end")
        assert "canary" not in result.stderr

    delta = {"choices": [{"delta": {"content": "canary"}}]}
    server.script = [
        reply(body=f"data: {json.dumps(delta)}\n\ndata: [DONE]\n\n".encode())
    ]
    arguments = [*before, "docgen", "a.py", "--type", "reference", *after]
    result = CliRunner().invoke(app, arguments, input="n\n")
    assert result.exit_code == 0
    assert ("first word after 0.0s" in result.stderr) is shown

    server.script = [reply(status=401)]
    result = CliRunner().invoke(app, [*before, "mock-data", "schema.sql", *after])
    assert result.exit_code == 1
    assert ("· Authentication failed" in result.stderr) is shown
