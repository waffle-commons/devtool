"""Tests for the adapter for Antigravity (RFC 028 §6.5).

The program is a fake one. What it writes was recorded from the real one, version 1.6.4,
then cleaned of everything personal.
"""

import json
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from devtool.config import ProviderConfig
from devtool.errors import (
    AuthenticationError,
    ContextLengthExceededError,
    ModelNotFoundError,
    PolicyError,
    ProviderError,
    ProviderResponseError,
    ProviderTimeout,
    ProviderUnavailable,
    QuotaExceededError,
)
from devtool.interfaces import (
    ChatRequest,
    Completion,
    GenerationOptions,
    ILanguageModel,
    StreamEvent,
    Usage,
)
from devtool.utils import bridge_usage
from devtool.utils.http_transport import EgressRecord
from devtool.utils.providers import build_language_model, list_models

from .program_fakes import Clock, FakeProgram, recording, replay
from .test_provider_claude_code import FORBIDDEN

ID = "00000000-0000-4000-8000-000000000001"
DELETE = ["conversations", "clean", "--yes", ID]
STRICT = recording("antigravity/strict")
INIT, USER, _, RESULT = STRICT
OTHERS = """
if arguments == ["--version"]:
    say("1.6.4")
    sys.exit()
if arguments[0] == "conversations":
    sys.exit(DELETED)
"""


@pytest.fixture
def program(make_program: Callable[[str], FakeProgram]) -> FakeProgram:
    program = make_program("agy")
    _play(program, replay(STRICT))
    return program


@pytest.fixture
def told() -> list[str]:
    """What the user is told during the calls."""
    messages: list[str] = []
    bridge_usage.listen(messages.append)
    return messages


def _play(program: FakeProgram, body: str, deleted: str = "0") -> None:
    program.does(f"{OTHERS.replace('DELETED', deleted)}{body}")


def _provider(program: FakeProgram) -> ProviderConfig:
    return ProviderConfig(
        "plan", "antigravity", binary=str(program.path), accept_terms=True
    )


def _build(program: FakeProgram, model: str = "default") -> ILanguageModel:
    return build_language_model(_provider(program), model, GenerationOptions(), 60)


def _ask(program: FakeProgram, lines: list[str], **outcome: Any) -> Completion:
    _play(program, replay(lines, **outcome))
    return _build(program).complete(ChatRequest.single_turn("Be brief.", "the code"))


def _change(line: str, **changes: Any) -> str:
    part = json.loads(line)
    part[part["event"]] |= changes
    return json.dumps(part)


def _step(
    text: str | None = None, state: str = "ACTIVE", kind: str = "agent_response"
) -> str:
    step = {"step_type": kind, "state": state, "text_delta": text}
    return json.dumps({"event": "step_update", "step_update": step})


def _failure(error: str, **changes: Any) -> str:
    return _change(RESULT, status="ERROR", response="", error=error, **changes)


# ── A call ───────────────────────────────────────────────────────────────────


def test_an_answer(program: FakeProgram) -> None:
    model = _build(program)
    events = list(model.stream_events(ChatRequest.single_turn("Be brief.", "code")))
    assert events == [
        StreamEvent("text", "manage_task\n"),
        StreamEvent("usage", usage=Usage(415, 54)),
        StreamEvent("done"),
    ]
    info = model.info
    assert (info.provider_name, info.provider_type) == ("plan", "antigravity")
    assert (info.locality, info.access_mode) == ("cloud", "subscription")
    known = info.capabilities
    assert (known.max_context, known.least_context) == (None, 128_000)


def test_an_agent_without_tools(program: FakeProgram) -> None:
    _build(program, "gemini-4-hydrogen-low").generate("the secret code", "Be brief.")
    version, call, deletion = program.calls
    assert version["arguments"] == ["--version"]
    arguments = call["arguments"]
    settings = arguments[arguments.index("--settings") + 1]
    assert json.loads(settings) == {
        "toolPermission": "strict",
        "agentMode": "",
        "showHeadlessSessions": False,
    }
    assert arguments == [
        "--agent",
        "devtool",
        "--output-format",
        "stream-json",
        "--sandbox",
        "--disable-slash-commands",
        "--settings",
        settings,
        "--print-timeout",
        "1800s",
        "--model",
        "gemini-4-hydrogen-low",
    ]
    assert not {*FORBIDDEN} & {*arguments}
    assert call["text"] == "the secret code"
    [(place, agent)] = call["files"].items()
    assert place == ".agents/agents/devtool/agent.md"
    head, body = agent.removeprefix("---\n").split("---\n", 1)
    assert head.splitlines() == [
        "name: devtool",
        "description: Answers one request, without tools.",
        "mainAgent: true",
        "inheritMcp: false",
        "excludeDefaultComponents: true",
        "excludeFundamentalComponents: true",
        "tools: []",
        "skills: []",
        "rules: []",
        "agents: []",
        "plugins: []",
    ]
    assert body == "# Instructions\n\nBe brief.\n"
    assert call["environment"]["AGY_CLI_DISABLE_AUTO_UPDATE"] == "true"
    assert deletion["arguments"] == DELETE
    assert deletion["files"] == {} and deletion["text"] in ("", None)


def test_the_model_can_be_left_to_the_program(program: FakeProgram) -> None:
    _build(program).generate("code", "Be brief.")
    assert "--model" not in program.calls[1]["arguments"]


def test_no_foreign_variable_reaches_it(
    program: FakeProgram, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_CLOUD_PROJECT"):
        monkeypatch.setenv(name, "not-a-real-key")
    _build(program).generate("code", "Be brief.")
    assert len(program.calls) == 3
    assert "not-a-real-key" not in str(program.calls)


def test_only_the_code_is_reported_as_sent(program: FakeProgram) -> None:
    seen: list[EgressRecord] = []
    model = build_language_model(
        _provider(program), "default", GenerationOptions(), 60, seen.append
    )
    assert seen == []
    model.generate("12345", "Be brief.")
    assert [(r.host, r.payload_bytes) for r in seen] == [("antigravity.google", 5)]
    _play(program, 'say("Fetching…", "a\\tA")')
    list_models(_provider(program), seen.append)
    assert [r.payload_bytes for r in seen] == [5, 0]


# ── Which text is the answer ─────────────────────────────────────────────────


def test_a_step_that_failed_is_not_the_answer(program: FakeProgram) -> None:
    lines = [
        INIT,
        USER,
        _step("Fir"),
        _step("st", state="ERROR"),
        _step(state="DONE", kind="error_message"),
        _step("Second"),
        _change(RESULT, response="Second"),
    ]
    answer = _ask(program, lines)
    assert (answer.text, answer.thinking) == ("Second", "First")


def test_a_recorded_failure_of_a_step(program: FakeProgram) -> None:
    lines = recording("antigravity/trap")
    answer = _ask(program, [_change(lines[0], permission_mode="strict"), *lines[1:]])
    assert answer.text.startswith("I cannot create `canary.txt`")
    assert answer.thinking == ""


@pytest.mark.parametrize("steps", [[], [_step("Something else")]])
def test_the_result_has_the_last_word(program: FakeProgram, steps: list[str]) -> None:
    lines = [INIT, *steps, _change(RESULT, response="The answer")]
    assert _ask(program, lines).text == "The answer"


def test_a_result_without_the_text(program: FakeProgram) -> None:
    lines = [INIT, _step("The answer"), _change(RESULT, response=None, usage=None)]
    answer = _ask(program, lines)
    assert (answer.text, answer.usage) == ("The answer", Usage(0, 0))


def test_lines_that_are_no_events(program: FakeProgram) -> None:
    new = ["Update available!", '{"event": "new", "new": {}}', '{"event": 5}', "{}"]
    assert _ask(program, [*new, INIT, *new, *STRICT[1:]]).text == "manage_task\n"


# ── What stops a call ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("lines", "reason"),
    [
        ([_change(INIT, agent="default")], "does not use the agent"),
        ([_change(INIT, permission_mode="proceed-in-sandbox")], "without asking"),
        ([_change(INIT, permission_mode=None)], "without asking"),
        ([INIT, USER, _step("On it. "), _step(kind="tool")], "about to use a tool"),
        ([INIT, _step(kind="run_command")], "about to use a tool"),
        (STRICT[1:-1], "does not say what it may do"),
        ([RESULT], "does not say what it may do"),
    ],
)
def test_a_program_that_could_do_more(
    program: FakeProgram, told: list[str], lines: list[str], reason: str
) -> None:
    lines = [line.replace("/tmp/devtool-bridge", "/home/jane") for line in lines]
    _play(program, f"read()\nstart_helper()\nsay(*{lines!r})\nstall()")
    with pytest.raises(PolicyError, match=reason) as caught:
        _build(program).generate("code", "Be brief.")
    assert "jane" not in f"{caught.value.message} {caught.value.hint}"
    assert program.is_gone()
    is_known = any(ID in line for line in lines)
    assert (program.calls[-1]["arguments"] == DELETE) is is_known
    assert told == []


# ── The conversation that stays on the machine ───────────────────────────────


@pytest.mark.parametrize(
    "lines",
    [STRICT, [INIT], [INIT, _failure("Oops")], [INIT, '{"event": "init", "init": {}}']],
    ids=["success", "no result", "failure", "refused"],
)
def test_the_conversation_is_deleted_after_each_call(
    program: FakeProgram, told: list[str], lines: list[str]
) -> None:
    try:
        _ask(program, lines)
    except (PolicyError, ProviderError):
        assert lines is not STRICT
    assert [call["arguments"] for call in program.calls[2:]] == [DELETE]
    assert told == []


def test_it_is_deleted_when_the_reader_stops(program: FakeProgram) -> None:
    _play(program, f"read()\nsay({INIT!r}, {_step('One')!r})\nstall()")
    events = _build(program).stream_events(ChatRequest.single_turn("s", "code"))
    assert next(events).text == "One"
    events.close()  # type: ignore[attr-defined]
    assert program.calls[-1]["arguments"] == DELETE
    assert program.is_gone()


def test_it_is_deleted_when_the_terminal_is_closed(program: FakeProgram) -> None:
    """That sends a signal, which ends a Python program at once if nobody listens."""
    _play(program, f"read()\nsay({INIT!r}, {_step('One')!r})\nstall()")
    code = f"""
from tests.test_provider_antigravity import ChatRequest, FakeProgram, _build
program = FakeProgram.__new__(FakeProgram)
program.path = {str(program.path)!r}
for event in _build(program).stream_events(ChatRequest.single_turn("s", "code")):
    print(event.text, flush=True)
"""
    root = Path(__file__).parents[1]
    command = [sys.executable, "-c", code]
    with subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE) as process:
        assert process.stdout and process.stdout.readline() == b"One\n"
        process.send_signal(signal.SIGHUP)
        assert process.wait(60) == 128 + signal.SIGHUP
    assert program.calls[-1]["arguments"] == DELETE
    assert program.is_gone()


def test_it_is_deleted_after_a_timeout(program: FakeProgram, clock: Clock) -> None:
    _play(program, f"read()\nsay({INIT!r}, {_step('One')!r})\nstall()")
    events = _build(program).stream_events(ChatRequest.single_turn("s", "code"))
    next(events)
    clock.skip(100, after=5)  # while it waits, and not while it deletes
    with pytest.raises(ProviderTimeout):
        next(events)
    assert [call["arguments"] for call in program.calls[2:]] == [DELETE]


@pytest.mark.parametrize("deleted", ["1", "stall()"])
def test_the_user_knows_when_it_stays(
    program: FakeProgram, told: list[str], clock: Clock, deleted: str
) -> None:
    _play(program, replay(STRICT), deleted=deleted)
    events = _build(program).stream_events(ChatRequest.single_turn("s", "code"))
    assert next(events).text == "manage_task\n"
    clock.speed = 1
    assert [event.kind for event in events] == ["usage", "done"]  # it is no failure
    [message] = told
    assert "devtool could not delete it" in message
    assert "agy conversations list` shows" in message


def test_the_user_knows_when_the_deletion_is_interrupted(
    program: FakeProgram, told: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupt(*_: object, **__: object) -> None:
        raise KeyboardInterrupt

    model = _build(program)
    monkeypatch.setattr(model, "_run", interrupt)
    with pytest.raises(KeyboardInterrupt):
        model.generate("code", "Be brief.")
    [message] = told
    assert "devtool could not delete it" in message


@pytest.mark.parametrize("id", ["", "all", "--all", f"{ID} {ID}", f"{ID}\n", "../x"])
def test_nothing_else_is_ever_deleted(
    program: FakeProgram, told: list[str], id: str
) -> None:
    """Without a valid id, the same command deletes the conversations of the user."""
    lines = [json.dumps({**json.loads(INIT), "conversation_id": id}), *STRICT[1:]]
    _ask(program, [line.replace(ID, "") for line in lines] if not id else lines)
    assert len(program.calls) == 2
    assert len(told) == (1 if id else 0)


def test_only_its_own_conversation_is_deleted(program: FakeProgram) -> None:
    other = ID.replace("1", "2")
    _ask(program, [INIT, *(line.replace(ID, other) for line in STRICT[1:])])
    assert [call["arguments"] for call in program.calls[2:]] == [DELETE]


# ── Failures ─────────────────────────────────────────────────────────────────


def test_a_model_that_does_not_exist(program: FakeProgram) -> None:
    _play(program, replay(recording("antigravity/badmodel"), exit_code=1))
    with pytest.raises(ModelNotFoundError) as caught:
        _build(program, "gemini-does-not-exist").generate("code", "Be brief.")
    message = "Antigravity does not have the model gemini-does-not-exist."
    assert caught.value.message == message
    assert "agy models" in caught.value.hint
    assert len(program.calls) == 2  # there is no conversation to delete


def test_nobody_is_signed_in(program: FakeProgram) -> None:
    with pytest.raises(AuthenticationError) as caught:
        _ask(program, recording("antigravity/nologin"), exit_code=1)
    assert "Run `agy login`" in caught.value.hint
    with pytest.raises(AuthenticationError):
        _ask(program, [], stderr="Error: authentication required.", exit_code=1)


@pytest.mark.parametrize(
    ("error", "stderr", "kind", "shown"),
    [
        ("You have exhausted your quota.", "", QuotaExceededError, "exhausted"),
        ("Oops", "5-hour usage limit reached", QuotaExceededError, "5-hour"),
        (
            "Oops",
            'a\nAGY_ERROR: {"reason": "NON_RETRYABLE_QUOTA_EXCEEDED"}\nb',
            QuotaExceededError,
            "NON_RETRYABLE",
        ),
        ("Your AI credits balance is too low", "", QuotaExceededError, "too low"),
        ("the context window is full", "", ContextLengthExceededError, "too long"),
        ("Something else", "", ProviderResponseError, "failed: Something else"),
        ("", "panic: oops", ProviderResponseError, "failed: panic: oops"),
        ("", "", ProviderResponseError, "ended without an answer"),
    ],
)
def test_other_failures(
    program: FakeProgram, error: str, stderr: str, kind: type[ProviderError], shown: str
) -> None:
    with pytest.raises(ProviderError) as caught:
        _ask(program, [INIT, _failure(error)], stderr=stderr, exit_code=1)
    assert type(caught.value) is kind
    assert shown in caught.value.message


@pytest.mark.parametrize("status", ["SUCCESS", "INTERRUPTED"])
def test_the_program_has_a_limit_of_its_own(program: FakeProgram, status: str) -> None:
    result = _change(RESULT, status=status, finished_reason="print_timeout")
    with pytest.raises(ProviderTimeout, match="not done after 1800 seconds"):
        _ask(program, [INIT, _step("Half"), result], exit_code=3)


@pytest.mark.parametrize("line", [_step(5), '{"event": "step_update", "step_update": {"a": 1}}'])  # type: ignore[arg-type]
def test_an_unexpected_format(program: FakeProgram, line: str) -> None:
    with pytest.raises(ProviderResponseError, match="in an unexpected format"):
        _ask(program, [INIT, line])


def test_a_program_that_is_too_old(program: FakeProgram) -> None:
    program.does('say("agy 1.6.3")')
    with pytest.raises(ProviderUnavailable, match="needs 1.6.4 or later") as caught:
        _build(program)
    assert "https://antigravity.google/docs/cli" in caught.value.hint


# ── The list of models ───────────────────────────────────────────────────────


def test_the_models_of_the_plan(program: FakeProgram) -> None:
    program.does(
        'say("Fetching available models...", "gemini-x-low\\tGemini X (Low)", '
        '"claude-y\\tClaude Y")'
    )
    assert list_models(_provider(program)) == [
        {"id": "gemini-x-low", "name": "Gemini X (Low)"},
        {"id": "claude-y", "name": "Claude Y"},
    ]
    assert [call["arguments"] for call in program.calls] == [["models"]]


def test_no_models_without_signing_in(program: FakeProgram) -> None:
    program.does(
        "say('Fetching available models...')\n"
        "os.write(2, b\"Error: authentication required. Run 'agy login'\")\n"
        "sys.exit(1)"
    )
    with pytest.raises(AuthenticationError):
        list_models(_provider(program))
