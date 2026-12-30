"""Tests for the adapter for Claude Code (RFC 028 §6.4).

The program is a fake one. What it writes was recorded from the real one, version 2.1.358,
then cleaned of everything personal.
"""

import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from devtool.config import ProviderConfig
from devtool.errors import (
    AuthenticationError,
    ConfigError,
    ContextLengthExceededError,
    ModelNotFoundError,
    PolicyError,
    ProviderError,
    ProviderResponseError,
    ProviderUnavailable,
    QuotaExceededError,
    RateLimitedError,
    RequestRefusedError,
)
from devtool.interfaces import (
    ChatRequest,
    Completion,
    GenerationOptions,
    ILanguageModel,
    StreamEvent,
    Usage,
)
from devtool.utils.providers import build_language_model, list_models
from devtool.utils.providers._bridge import clean

from .program_fakes import FakeProgram, recording, replay

FORBIDDEN = (
    "--dangerously-skip-permissions",
    "--remote-agent",
    "--remote-control",
    "--bare",
)
VERSION = (
    'if arguments == ["--version"]:\n    say("2.1.358 (Claude Code)")\n    sys.exit()\n'
)
OK = recording("claude_code/ok")
INIT, ANSWER, RESULT = OK[0], OK[1:-2], OK[-1]


@pytest.fixture
def program(make_program: Callable[[str], FakeProgram]) -> FakeProgram:
    program = make_program("claude")
    program.does(VERSION + replay(OK))
    return program


def _provider(program: FakeProgram, **settings: Any) -> ProviderConfig:
    return ProviderConfig(
        "plan", "claude_code", binary=str(program.path), accept_terms=True, **settings
    )


def _build(
    program: FakeProgram,
    model: str = "default",
    options: GenerationOptions = GenerationOptions(),
) -> ILanguageModel:
    return build_language_model(_provider(program), model, options, timeout=60)


def _ask(program: FakeProgram, lines: list[str], **outcome: Any) -> Completion:
    program.does(VERSION + replay(lines, **outcome))
    return _build(program).complete(ChatRequest.single_turn("Be brief.", "the code"))


def _change(line: str, **changes: Any) -> str:
    return json.dumps({**json.loads(line), **changes})


def _event(**event: Any) -> str:
    return json.dumps({"type": "stream_event", "event": event})


def _text(text: str) -> str:
    delta = {"type": "text_delta", "text": text}
    return _event(type="content_block_delta", index=0, delta=delta)


START = _event(type="message_start", message={})
STOP = [
    _event(type="message_delta", delta={"stop_reason": "end_turn"}, usage={}),
    _event(type="message_stop"),
]


def _failure(category: str, message: str, *limits: dict[str, Any]) -> list[str]:
    """Return what Claude Code writes when a call fails."""
    return [
        INIT,
        *(
            json.dumps({"type": "rate_limit_event", "rate_limit_info": limit})
            for limit in limits
        ),
        json.dumps({"type": "assistant", "error": category, "message": {}}),
        json.dumps({"type": "result", "is_error": True, "result": message}),
    ]


# ── A call ───────────────────────────────────────────────────────────────────


def test_an_answer(program: FakeProgram) -> None:
    model = _build(program)
    events = list(model.stream_events(ChatRequest.single_turn("Be brief.", "code")))
    assert events == [
        StreamEvent("text", "OK"),
        StreamEvent("usage", usage=Usage(651, 4)),
        StreamEvent("done", stop_reason="end"),
    ]
    info = model.info
    assert (info.provider_name, info.provider_type) == ("plan", "claude_code")
    assert (info.locality, info.access_mode) == ("cloud", "subscription")
    known = info.capabilities  # the plan decides how much more it can read
    assert (known.max_context, known.least_context) == (None, 130_000)


def test_the_flags_that_leave_it_no_tools(program: FakeProgram) -> None:
    _build(program).generate("the secret code", "Be brief.")
    version, call = program.calls
    assert version["arguments"] == ["--version"]
    assert call["arguments"] == [
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
        "--tools",
        "",
        "--safe-mode",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--permission-prompts",
        "none",
        "--no-session-persistence",
        "--system-prompt",
        "Be brief.",
    ]
    assert not {*FORBIDDEN} & {*call["arguments"]}
    assert call["text"] == "the secret code"
    assert call["files"] == {}
    # Without this, "@name" in the code would add a file to the text.
    assert call["environment"]["CLAUDE_CODE_DISABLE_ATTACHMENTS"] == "1"
    assert call["environment"]["DISABLE_AUTOUPDATER"] == "1"


def test_no_foreign_variable_reaches_it(
    program: FakeProgram, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")
    names += ("CLAUDE_CODE_OAUTH_TOKEN", "CLAUDECODE")
    for name in names:
        monkeypatch.setenv(name, "not-a-real-key")
    _build(program).generate("code", "Be brief.")
    for call in program.calls:
        assert "not-a-real-key" not in str(call)


def test_it_uses_the_account_of_this_shell(
    program: FakeProgram, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whoever has two accounts keeps each one in a folder, and names it like this."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/home/somebody/.claude-work")
    _build(program).generate("code", "Be brief.")
    for call in program.calls:
        folder = call["environment"]["CLAUDE_CONFIG_DIR"]
        assert folder == "/home/somebody/.claude-work"


@pytest.mark.parametrize(
    ("model", "reasoning", "flags"),
    [
        ("default", None, []),
        ("opus", None, ["--model", "opus"]),
        ("default", "off", ["--effort", "low"]),
        ("default", "medium", ["--effort", "medium"]),
        ("sonnet", "max", ["--model", "sonnet", "--effort", "max"]),
    ],
)
def test_the_model_and_its_effort(
    program: FakeProgram, model: str, reasoning: Any, flags: list[str]
) -> None:
    options = GenerationOptions(reasoning=reasoning, max_output_tokens=9)
    _build(program, model, options).generate("code", "Be brief.")
    assert program.calls[-1]["arguments"][15:] == flags


def test_the_reasoning_is_not_the_answer(program: FakeProgram) -> None:
    delta = {"type": "thinking_delta", "thinking": "Hmm."}
    thinking = _event(type="content_block_delta", index=0, delta=delta)
    lines = [INIT, START, thinking, _text("Yes"), *STOP, RESULT]
    answer = _ask(program, lines)
    assert (answer.text, answer.thinking) == ("Yes", "Hmm.")


def test_an_answer_that_begins_again(program: FakeProgram) -> None:
    """Claude Code tries again by itself. The first part must not stay in the answer."""
    lines = [INIT, START, _text("Fir"), START, _text("Second"), *STOP, RESULT]
    answer = _ask(program, lines)
    assert (answer.text, answer.thinking) == ("Second", "Fir")


def test_an_answer_that_goes_on(program: FakeProgram) -> None:
    """After its output limit, Claude Code asks for the rest."""
    lines = [INIT, START, _text("One, "), *STOP, START, _text("two"), *STOP, RESULT]
    assert _ask(program, lines).text == "One, two"
    lines[-3:-1] = [START, _text("again"), *STOP]
    with pytest.raises(ProviderResponseError, match="cut off in the middle"):
        _ask(program, lines)


@pytest.mark.parametrize(
    ("details", "said"),
    [
        ({"explanation": "It is about weapons."}, "answer: It is about weapons."),
        (None, "The model declined to answer: it gives no reason."),
    ],
)
def test_a_model_that_declines(program: FakeProgram, details: Any, said: str) -> None:
    """What it wrote before that is not an answer."""
    delta = {"stop_reason": "refusal", "stop_details": details}
    end = _event(type="message_delta", delta=delta, usage={})
    with pytest.raises(RequestRefusedError) as caught:
        _ask(program, [INIT, START, _text("Well, "), end, STOP[1], RESULT])
    assert said in caught.value.message
    assert "another model" in caught.value.hint


def test_an_answer_without_counts(program: FakeProgram) -> None:
    answer = _ask(program, [*OK[:-1], _change(RESULT, usage=None)])
    assert (answer.text, answer.usage) == ("OK", None)


def test_lines_that_are_no_events(program: FakeProgram) -> None:
    new = json.dumps({"type": "something_new", "event": {}})
    lines = ["Update available!", "[1, 2]", new, *OK[:3], new, *OK[3:]]
    assert _ask(program, lines).text == "OK"


# ── What stops a call ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"tools": ["Bash"]}, "it still has tools"),
        ({"mcp_servers": [{"name": "x", "status": "pending"}]}, "it still has tools"),
        ({"tools": None}, "it still has tools"),
        ({"apiKeySource": "ANTHROPIC_API_KEY"}, "it uses an API key"),
        ({"apiKeySource": None}, "it uses an API key"),
    ],
)
def test_a_program_that_could_do_more(
    program: FakeProgram, changes: dict[str, Any], reason: str
) -> None:
    init = _change(INIT, plugins=[{"path": "/home/jane/private"}], **changes)
    program.does(
        f"{VERSION}read()\nstart_helper()\nsay({init!r}, *{ANSWER!r})\nstall()"
    )
    with pytest.raises(PolicyError, match=reason) as caught:
        _build(program).generate("code", "Be brief.")
    assert "jane" not in f"{caught.value.message} {caught.value.hint}"
    assert "ANTHROPIC_API_KEY" not in caught.value.message
    assert program.is_gone()


@pytest.mark.parametrize("kind", ["tool_use", "server_tool_use", "mcp_tool_use"])
def test_a_tool_in_the_answer(program: FakeProgram, kind: str) -> None:
    """Even if the program said that it has none."""
    block = {"type": kind, "name": "Bash", "input": {}}
    lines = [INIT, START, _event(type="content_block_start", content_block=block)]
    program.does(f"{VERSION}read()\nstart_helper()\nsay(*{lines!r})\nstall()")
    with pytest.raises(PolicyError, match="it was about to use a tool"):
        _build(program).generate("code", "Be brief.")
    assert program.is_gone()


@pytest.mark.parametrize("lines", [ANSWER, [RESULT]], ids=["answer", "result"])
def test_a_program_that_does_not_say_what_it_can_do(
    program: FakeProgram, lines: list[str]
) -> None:
    """It is stopped at its first word, and not only once it is done."""
    program.does(f"{VERSION}read()\nsay(*{lines!r})\nstall()")
    with pytest.raises(PolicyError, match="does not say which tools it has"):
        _build(program).generate("code", "Be brief.")
    assert program.is_gone()


# ── Failures ─────────────────────────────────────────────────────────────────


def test_a_model_that_does_not_exist(program: FakeProgram) -> None:
    with pytest.raises(ModelNotFoundError) as caught:
        _ask(program, recording("claude_code/badmodel"), exit_code=1)
    assert "sonnet" in caught.value.hint
    assert caught.value.provider_name == "plan"


def test_nobody_is_signed_in(program: FakeProgram) -> None:
    with pytest.raises(AuthenticationError) as caught:
        _ask(program, recording("claude_code/nologin"), exit_code=1)
    assert "Run `claude`, then /login" in caught.value.hint


@pytest.mark.parametrize(
    ("category", "message", "kind"),
    [
        ("oauth_org_not_allowed", "Not allowed", AuthenticationError),
        ("account_on_hold", "On hold", AuthenticationError),
        ("billing_error", "Credit balance is too low", QuotaExceededError),
        ("rate_limit", "You've hit your limit", QuotaExceededError),
        ("invalid_request", "Bad request", RequestRefusedError),
        ("invalid_request", "Prompt is too long", ContextLengthExceededError),
        ("overloaded", "Try later", ProviderResponseError),
        ("server_error", "Oops", ProviderResponseError),
        ("something_new", "Oops", ProviderResponseError),
        ("", "Oops", ProviderResponseError),
    ],
)
def test_other_failures(
    program: FakeProgram, category: str, message: str, kind: type[ProviderError]
) -> None:
    with pytest.raises(ProviderError) as caught:
        _ask(program, _failure(category, message), exit_code=1)
    assert type(caught.value) is kind
    assert message in caught.value.message


def test_when_the_plan_allows_more(program: FakeProgram) -> None:
    limit = {"status": "rejected", "resetsAt": 1800000000}
    with pytest.raises(QuotaExceededError, match="limit of your plan") as caught:
        _ask(program, _failure("rate_limit", "Limit reached", limit), exit_code=1)
    when = time.strftime("%Y-%m-%d at %H:%M", time.localtime(1800000000))
    assert f"You can go on from {when}" in caught.value.hint


@pytest.mark.parametrize("moment", [None, "soon", 1e300, float("nan")])
def test_a_limit_without_a_time(program: FakeProgram, moment: Any) -> None:
    limit = {"status": "rejected", "resetsAt": moment}
    with pytest.raises(QuotaExceededError) as caught:
        _ask(program, _failure("rate_limit", "Limit reached", limit), exit_code=1)
    assert not re.search(r"\d", caught.value.hint)


def test_too_many_requests_are_not_the_end_of_the_plan(program: FakeProgram) -> None:
    lines = _failure("rate_limit", "Slow down", {"status": "allowed_warning"})
    with pytest.raises(RateLimitedError, match="Slow down") as caught:
        _ask(program, lines, exit_code=1)
    assert "still allows more" in caught.value.hint


def test_an_error_that_was_overcome(program: FakeProgram) -> None:
    error = json.dumps({"type": "assistant", "error": "overloaded", "message": {}})
    assert _ask(program, [INIT, error, *OK[1:]]).text == "OK"


@pytest.mark.parametrize(
    ("lines", "stderr", "message"),
    [
        ([], "", "Claude Code ended without an answer."),
        ([], "error: unknown option '--safe-mode'", "unknown option '--safe-mode'"),
        (OK[:5], "", "ended without an answer"),
        (["not json at all"], "Killed", "Claude Code failed: Killed"),
        ([INIT, START, '{"type": "stream_event"}'], "", "in an unexpected format"),
        ([INIT, _event(type="content_block_delta", delta=5)], "", "unexpected format"),
        ([INIT, START, _text(5)], "", "unexpected format"),  # type: ignore[arg-type]
    ],
)
def test_an_answer_that_is_not_there(
    program: FakeProgram, lines: list[str], stderr: str, message: str
) -> None:
    with pytest.raises(ProviderResponseError) as caught:
        _ask(program, lines, stderr=stderr, exit_code=1)
    assert message in caught.value.message


def test_errors_hide_what_is_private(program: FakeProgram) -> None:
    message = (
        f"no access to {Path.home()}/notes.txt for jane.doe@example.com "
        "with sk-ant-oat01-aaaabbbbcccc \x1b[2J" + "x" * 900
    )
    with pytest.raises(ProviderResponseError) as caught:
        _ask(program, _failure("", message), exit_code=1)
    shown = caught.value.message
    assert "no access to ~/notes.txt for [hidden] with [hidden]" in shown
    assert "\x1b" not in shown and len(shown) < 600


def test_a_very_long_word_takes_no_time() -> None:
    word = "a" * 40_000
    started = time.perf_counter()
    assert clean(f"{word} jane@example.com") == f"{word} [hidden]"
    assert time.perf_counter() - started < 3  # and not 20


# ── Before the first call ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("version", "message"),
    [
        ("2.1.318 (Claude Code)", "2.1.318 is too old: devtool needs 2.1.319"),
        ("1.9.999", "is too old"),
        ("who knows", "does not tell its version"),
    ],
)
def test_a_program_that_is_too_old(
    program: FakeProgram, version: str, message: str
) -> None:
    program.does(f"say({version!r})")
    with pytest.raises(ProviderUnavailable) as caught:
        _build(program)
    assert message in caught.value.message
    assert "https://code.claude.com" in caught.value.hint


def test_the_version_is_asked_once(program: FakeProgram) -> None:
    program.does('say("2.1.319")')
    for model in ("opus", "haiku"):
        _build(program, model)
    assert len(program.calls) == 1


def test_a_program_that_is_not_installed(tmp_path: Path) -> None:
    provider = ProviderConfig(
        "plan", "claude_code", binary=str(tmp_path / "claude"), accept_terms=True
    )
    with pytest.raises(ProviderUnavailable, match="was not found") as caught:
        build_language_model(provider, "default", GenerationOptions(), 60)
    assert "https://code.claude.com/docs/en/setup" in caught.value.hint


def test_nothing_starts_without_consent(program: FakeProgram) -> None:
    provider = ProviderConfig("plan", "claude_code", binary=str(program.path))
    with pytest.raises(ConfigError, match="have not accepted the terms"):
        build_language_model(provider, "default", GenerationOptions(), 60)
    with pytest.raises(ConfigError, match="have not accepted the terms"):
        list_models(provider)
    assert program.calls == []


def test_a_model_cannot_be_a_flag(program: FakeProgram) -> None:
    with pytest.raises(ConfigError, match="is not the name of a model"):
        _build(program, "--dangerously-skip-permissions")
    assert program.calls == []


def test_the_models_are_known_without_a_call(program: FakeProgram) -> None:
    names = [model["id"] for model in list_models(_provider(program))]
    assert names == ["fable", "opus", "sonnet", "haiku"]
    assert program.calls == []
