"""Adapter for Claude Code, on the plan that the user has signed in with (RFC 028 §6.4)."""

import time
from collections.abc import Iterator, Mapping
from contextlib import suppress
from typing import Any

from ...errors import (
    AuthenticationError,
    ContextLengthExceededError,
    DevtoolError,
    ModelNotFoundError,
    ProviderError,
    QuotaExceededError,
    RateLimitedError,
    RequestRefusedError,
)
from ...interfaces import Capabilities, GenerationOptions, StreamEvent
from ..http_transport import _mentions_context
from ._bridge import MAX_DETAIL, BridgeLanguageModel, Failure, clean
from ._claude_events import ClaudeEvents
from ._claude_models import window_of

# It writes one JSON object per line, asks no question, and keeps nothing on the disk.
# "--tools" with an empty value removes its own tools, "--safe-mode" all that the user or
# a project adds to it, and "--strict-mcp-config" the servers that offer others.
_FLAGS = (
    *("-p", "--output-format", "stream-json", "--verbose"),
    *("--include-partial-messages", "--tools", "", "--safe-mode"),
    *("--strict-mcp-config", "--disable-slash-commands"),
    *("--permission-prompts", "none", "--no-session-persistence"),
)
_REFUSAL = "refusal"  # as a stop reason: what the model wrote before is no answer
_SIGN_IN = "Run `claude`, then /login. devtool never sees how you sign in."
_ERRORS: Mapping[str, tuple[type[ProviderError], str]] = {
    "authentication_failed": (AuthenticationError, _SIGN_IN),
    "oauth_org_not_allowed": (AuthenticationError, _SIGN_IN),
    "account_on_hold": (AuthenticationError, "Check your account on claude.ai."),
    "billing_error": (QuotaExceededError, "Check the plan of your account."),
    "model_not_found": (ModelNotFoundError, "Try opus, sonnet or haiku."),
    "invalid_request": (
        RequestRefusedError,
        "Check the model, or leave out the content that it refuses.",
    ),
}


class ClaudeCodeLanguageModel(BridgeLanguageModel):
    """Text generation with ``claude -p``.

    It has no flag for the output limit, the temperature or the context window: Claude
    Code decides. The instructions of devtool are an argument, so other users of the
    machine can see them while it runs. The code goes through standard input.
    """

    provider_type = "claude_code"
    title = "Claude Code"
    minimum_version = (2, 1, 319)
    install_hint = "See https://code.claude.com/docs/en/setup."
    variables = {
        # Without this, "@name" in the code would add that file to the text.
        "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1",
        # devtool stops it after the answer, which could cut an update in two.
        "DISABLE_AUTOUPDATER": "1",
    }
    capabilities = Capabilities(
        reasoning_stream=True, list_models=True, max_context=window_of("claude")
    )

    def list_models(self) -> list[dict[str, Any]]:
        """Return the names that always lead to the latest model of each size."""
        return [{"id": name} for name in ("fable", "opus", "sonnet", "haiku")]

    def _answer(
        self, system: str, text: str, options: GenerationOptions
    ) -> Iterator[StreamEvent]:
        arguments = [*_FLAGS, "--system-prompt", system, *self._model_flag()]
        if options.reasoning:
            # Not every model can do without it. This is the least that all of them know.
            is_off = options.reasoning == "off"
            arguments += ["--effort", "low" if is_off else options.reasoning]
        with self._runner.start(arguments, text) as run:
            yield from self._follow(run, _Reader(self))

    def _explain(self, failure: Failure, stderr: str) -> DevtoolError:
        detail = clean(failure.message)[:MAX_DETAIL] or "it gives no reason."
        if _mentions_context(detail):
            return self.error(
                ContextLengthExceededError,
                f"The text is too long for {self.title}: {detail}",
                "Send less code, or use a model with a larger context window.",
            )
        if failure.category == "rate_limit":
            return self._explain_limit(detail, failure.limit)
        if failure.category == _REFUSAL:
            return self.error(
                RequestRefusedError,
                f"The model declined to answer: {detail}",
                "Use another model for this, or leave out the content that it declines.",
            )
        if failure.category in _ERRORS:
            kind, hint = _ERRORS[failure.category]
            return self.error(kind, f"{self.title} refused: {detail}", hint)
        return self._failed(failure, stderr)

    def _explain_limit(self, detail: str, limit: Mapping[str, Any]) -> DevtoolError:
        """Tell the end of what the plan allows from too many requests at once."""
        if str(limit.get("status")).startswith("allowed"):
            return self.error(
                RateLimitedError,
                f"{self.title} refused: {detail}",
                "Your plan still allows more. Wait a moment before trying again.",
            )
        when = _format_time(limit.get("resetsAt"))
        return self.error(
            QuotaExceededError,
            f"The limit of your plan is reached: {detail}",
            (
                f"You can go on from {when}. Until then, choose another model."
                if when
                else "Wait until you can go on, or choose another model."
            ),
        )


class _Reader:
    """Follows one answer, from the first line of Claude Code to its result."""

    def __init__(self, bridge: ClaudeCodeLanguageModel) -> None:
        self._bridge = bridge
        self._events = ClaudeEvents()
        self._is_checked = False
        self._is_open = False  # a message has begun, and has not ended
        self._has_text = False  # this message has a text
        self._has_answer = False  # one that has ended had a text
        self._stop_reason: str | None = None
        self._error = ""
        self._limit: Mapping[str, Any] = {}

    def read(self, part: dict[str, Any]) -> list[StreamEvent]:
        """Return what *part* adds to the answer. See ``Reader``."""
        kind = part.get("type")
        if kind == "system" and part.get("subtype") == "init":
            self._check(part)
        elif kind == "stream_event":
            self._require_check()
            return self._convert(part["event"])
        elif kind == "assistant" and part.get("error"):
            # Its text is not needed: it has come already, or is no answer.
            self._error = str(part["error"])
        elif kind == "rate_limit_event":
            self._limit = part["rate_limit_info"]
        elif kind == "result":
            return self._finish(part)
        return []

    def _check(self, init: Mapping[str, Any]) -> None:
        """Make sure that the program can do nothing but write.

        It also names files and plugins of the user here, so no message quotes this.
        """
        if init.get("tools") != [] or init.get("mcp_servers") != []:
            raise self._bridge.refuse("it still has tools.")
        if init.get("apiKeySource") != "none":
            raise self._bridge.refuse(
                "it uses an API key, so this would not be part of your plan. Its command "
                "/status shows where the key comes from."
            )
        self._is_checked = True

    def _require_check(self) -> None:
        if not self._is_checked:
            raise self._bridge.refuse("it does not say which tools it has.")

    def _convert(self, event: dict[str, Any]) -> list[StreamEvent]:
        if event["type"] == "content_block_start":
            if str(event["content_block"]["type"]).endswith("tool_use"):
                raise self._bridge.refuse("it was about to use a tool.")
        corrected = self._begin() if event["type"] == "message_start" else []
        events = self._events.convert(event) or []
        for each in events:
            self._has_text |= each.kind == "text"
            self._stop_reason = each.stop_reason or self._stop_reason
        if self._stop_reason == _REFUSAL:
            details = event["delta"].get("stop_details") or {}
            raise Failure(str(details.get("explanation") or ""), _REFUSAL)
        if event["type"] == "message_stop":
            self._is_open = False
            self._has_answer |= self._has_text
        # The result tells when the whole answer is there, and what it took.
        return corrected + [e for e in events if e.kind in ("text", "thinking")]

    def _begin(self) -> list[StreamEvent]:
        """Begin a message. If the one before was cut off, this one replaces it."""
        was_cut = self._is_open and self._has_text
        if was_cut and self._has_answer:  # only a part of the text would be wrong
            raise Failure("the answer was cut off in the middle.")
        self._events = ClaudeEvents()
        self._is_open, self._has_text = True, False
        return [StreamEvent("text_was_thinking")] if was_cut else []

    def _finish(self, result: Mapping[str, Any]) -> list[StreamEvent]:
        if result.get("is_error", bool(self._error)):
            message = str(result.get("result") or "")
            raise Failure(message, self._error, self._limit)
        self._require_check()
        # It has the same form as the end of a message, and counts all of them.
        usage = ClaudeEvents().convert(
            {"type": "message_delta", "delta": {}, "usage": result.get("usage")}
        )
        return [*(usage or []), StreamEvent("done", stop_reason=self._stop_reason)]


def _format_time(seconds: Any) -> str:
    """Write a moment in the time zone of the user, or return "" if it is none."""
    if not isinstance(seconds, int | float):
        return ""
    with suppress(OSError, OverflowError, ValueError):
        return time.strftime("%Y-%m-%d at %H:%M", time.localtime(seconds))
    return ""
