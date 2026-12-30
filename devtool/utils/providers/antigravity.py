"""Adapter for Antigravity, on the plan that the user has signed in with (RFC 028 §6.5)."""

import json
import re
from collections.abc import Iterator, Mapping
from contextlib import suppress
from typing import Any

from ...errors import (
    AuthenticationError,
    ContextLengthExceededError,
    DevtoolError,
    ModelNotFoundError,
    ProviderTimeout,
    QuotaExceededError,
)
from ...interfaces import Capabilities, GenerationOptions, StreamEvent, Usage
from ..bridge_usage import tell
from ..http_transport import _mentions_context
from ._bridge import MAX_DETAIL, BridgeLanguageModel, Failure, clean

_AGENT = "devtool"
# An agent of our own is the only way to give it our instructions, and to take away its
# tools. It lives in the temporary folder of one call.
_AGENT_FILE = f".agents/agents/{_AGENT}/agent.md"
_AGENT_SETTINGS = f"""\
---
name: {_AGENT}
description: Answers one request, without tools.
mainAgent: true
inheritMcp: false
excludeDefaultComponents: true
excludeFundamentalComponents: true
tools: []
skills: []
rules: []
agents: []
plugins: []
---
# Instructions

"""
# For this call only. "strict" asks before each tool, and here nobody can say yes.
_SETTINGS = {"toolPermission": "strict", "agentMode": "", "showHeadlessSessions": False}
_WRITING = "agent_response"
_HARMLESS_STEPS = ("user_input", _WRITING, "error_message")
_CONVERSATION = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)

_NOT_SIGNED_IN = ("authentication failed", "authentication required", "agy login")
_UNKNOWN_MODEL = "not recognized as a known model"
_LIMITS = ("quota", "usage limit", "credits balance", "prepaid balance")


class AntigravityLanguageModel(BridgeLanguageModel):
    """Text generation with ``agy``, which answers a text from standard input once.

    It has no setting for the output limit, the temperature or the context window. How much
    a model reasons is part of its name, such as ``…-low``. Antigravity stores every
    conversation on the machine, so the adapter deletes its own ones.
    """

    provider_type = "antigravity"
    title = "Antigravity"
    minimum_version = (1, 6, 4)
    install_hint = "See https://antigravity.google/docs/cli."
    # devtool stops it after the answer, which could cut an update in two.
    variables = {"AGY_CLI_DISABLE_AUTO_UPDATE": "true"}
    # An estimate on the safe side. The documentation only gives the size of two models,
    # "up to 512K tokens", and Antigravity has others.
    capabilities = Capabilities(list_models=True, least_context=128_000)

    def list_models(self) -> list[dict[str, Any]]:
        """Return the models of the user's plan.

        Raises:
            DevtoolError: If the program does not list any.
        """
        outcome = self._run(["models"])
        lines = (line.partition("\t") for line in outcome.output.splitlines())
        models = [
            {"id": id.strip(), "name": name.strip()} for id, tab, name in lines if tab
        ]
        if not models:
            raise self._explain(Failure(), outcome.stderr)
        return models

    def _answer(
        self, system: str, text: str, options: GenerationOptions
    ) -> Iterator[StreamEvent]:
        arguments = [
            *("--agent", _AGENT, "--output-format", "stream-json", "--sandbox"),
            *("--disable-slash-commands", "--settings", json.dumps(_SETTINGS)),
            *("--print-timeout", f"{self._runner.time_limit:.0f}s"),
            *self._model_flag(),
        ]
        reader = _Reader(self)
        try:
            files = {_AGENT_FILE: f"{_AGENT_SETTINGS}{system}\n"}
            with self._runner.start(arguments, text, files=files) as run:
                yield from self._follow(run, reader)
        finally:
            if reader.conversation:
                self._delete(reader.conversation)

    def _delete(self, conversation: str) -> None:
        """Delete a conversation from the machine, once the program has ended.

        Without a valid id, the same command would delete those of the user.
        """
        is_deleted = False
        try:
            if _CONVERSATION.fullmatch(conversation):
                arguments = ["conversations", "clean", "--yes", conversation]
                with suppress(DevtoolError):  # the message below says what to do
                    is_deleted = self._run(arguments, is_local=True).exit_code == 0
        finally:  # also if the user does not want to wait for it
            if not is_deleted:
                tell(
                    f"{self.title} stored this conversation on your machine, with the "
                    "code in it, and devtool could not delete it. "
                    f"`{self._runner.binary} conversations list` shows what is stored."
                )

    def _explain(self, failure: Failure, stderr: str) -> DevtoolError:
        said = clean(f"{failure.message}\n{stderr}")
        lowered = said.lower()
        if failure.category == "print_timeout":
            return self.error(
                ProviderTimeout,
                f"{self.title} was not done after {self._runner.time_limit:g} seconds.",
                "Send less code at once, or try again.",
            )
        if any(marker in lowered for marker in _NOT_SIGNED_IN):
            return self.error(
                AuthenticationError,
                f"{self.title} is not signed in, or not anymore.",
                "Run `agy login`. devtool never sees how you sign in.",
            )
        if _UNKNOWN_MODEL in lowered:
            return self.error(
                ModelNotFoundError,
                f"{self.title} does not have the model {self.info.model}.",
                "`agy models` lists those of your plan.",
            )
        for line in said.splitlines():
            if any(marker in line.lower() for marker in _LIMITS):
                return self.error(
                    QuotaExceededError,
                    f"The limit of your plan is reached: {line.strip()[:MAX_DETAIL]}",
                    "Wait until you can go on, or choose another model.",
                )
        if _mentions_context(said):
            return self.error(
                ContextLengthExceededError,
                f"The text is too long for {self.title}.",
                "Send less code, or use a model with a larger context window.",
            )
        return self._failed(failure, stderr)


class _Reader:
    """Follows one answer, from the first line of Antigravity to its result."""

    def __init__(self, bridge: AntigravityLanguageModel) -> None:
        self.conversation = ""
        self._bridge = bridge
        self._is_checked = False
        self._text = ""

    def read(self, part: dict[str, Any]) -> list[StreamEvent]:
        """Return what *part* adds to the answer. See ``Reader``."""
        kind = part.get("event")
        content = part.get(str(kind))
        if not isinstance(content, dict):
            return []
        if not self.conversation:  # the first one is ours, whatever comes later
            found = part.get("conversation_id") or content.get("conversation_id")
            self.conversation = str(found or "")
        if kind == "init":
            self._check(content)
        elif kind == "step_update":
            return self._follow_step(content)
        elif kind == "result":
            return self._finish(content)
        return []

    def _check(self, init: Mapping[str, Any]) -> None:
        """Make sure that our agent answers, and that it may not use a tool.

        The list of tools proves nothing: it is always complete.
        """
        if init.get("agent") != _AGENT:
            raise self._bridge.refuse("it does not use the agent that has no tools.")
        if init.get("permission_mode") != "strict":
            raise self._bridge.refuse("it could use tools without asking.")
        self._is_checked = True

    def _follow_step(self, step: Mapping[str, Any]) -> list[StreamEvent]:
        self._require_check()
        if step["step_type"] not in _HARMLESS_STEPS:
            raise self._bridge.refuse("it was about to use a tool.")
        events = []
        text = step.get("text_delta")
        if text and step["step_type"] == _WRITING:
            self._text += text
            events.append(StreamEvent("text", text))
        if step.get("state") == "ERROR" and self._text:  # it tries again in a new step
            self._text = ""
            events.append(StreamEvent("text_was_thinking"))
        return events

    def _require_check(self) -> None:
        if not self._is_checked:
            raise self._bridge.refuse("it does not say what it may do.")

    def _finish(self, result: Mapping[str, Any]) -> list[StreamEvent]:
        reason = str(result.get("finished_reason") or "")
        if result.get("status") != "SUCCESS" or reason == "print_timeout":
            raise Failure(str(result.get("error") or ""), reason)
        self._require_check()
        counts = result.get("usage") or {}
        usage = Usage(counts.get("input_tokens") or 0, counts.get("output_tokens") or 0)
        return [
            *self._correct(result.get("response") or ""),
            StreamEvent("usage", usage=usage),
            StreamEvent("done"),
        ]

    def _correct(self, answer: str) -> list[StreamEvent]:
        """Replace what has been shown, if it is not the answer in the end."""
        if not answer or answer == self._text:
            return []
        shown = [StreamEvent("text_was_thinking")] if self._text else []
        return [*shown, StreamEvent("text", answer)]
