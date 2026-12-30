"""Adapter for the Claude API, and for the gateways that speak it (RFC 028 §6.3)."""

from typing import Any, Iterator
from urllib.parse import urlencode

from ...interfaces import (
    Capabilities,
    ChatRequest,
    GenerationOptions,
    ILanguageModel,
    ModelInfo,
    StreamEvent,
)
from ..http_transport import HttpTransport
from ..sse import parse_ndjson, parse_sse
from ._claude_events import ClaudeEvents
from ._claude_models import LEAST_WINDOW, settings_for, window_of
from ._shared import given, to_events

# The next one, 2026-10-21, rejects every temperature. Gateways may not know it yet.
API_VERSION = "2023-06-01"
# The API needs a limit. Every model accepts this one, and it leaves room for reasoning.
_DEFAULT_MAX_TOKENS = 32_000
_MODELS_PER_PAGE = 1000  # the most that the API allows


class AnthropicLanguageModel(ILanguageModel):
    """Text generation through ``/v1/messages``.

    Whole answers are streamed too: a long one would otherwise look like a server that
    does not respond. ``max_output_tokens`` includes the reasoning. The API has no field
    for ``GenerationOptions.context_window``: the model decides.

    Args:
        http: Transport bound to the API root, with or without the version (``…/v1``).
            Its headers name the version of the API.
        model: Model name, as the server knows it.
        options: Used for the options that a request leaves unset.
    """

    def __init__(
        self,
        http: HttpTransport,
        model: str,
        *,
        options: GenerationOptions = GenerationOptions(),
    ) -> None:
        self.info = ModelInfo(
            provider_name=http.provider_name,
            provider_type="anthropic",
            model=model,
            locality=http.locality,
            access_mode="api" if http.locality == "cloud" else "local",
            capabilities=Capabilities(
                reasoning_stream=True,
                list_models=True,
                max_context=window_of(model),
                least_context=LEAST_WINDOW if "claude" in model else None,
            ),
        )
        self._http = http
        self._options = options
        self._root = "" if http.base_url.endswith("/v1") else "/v1"

    def stream_events(self, request: ChatRequest) -> Iterator[StreamEvent]:
        """Answer step by step, as the model writes."""
        payload = self._payload(request)
        lines = self._http.stream_lines("POST", f"{self._root}/messages", payload)
        parts = parse_ndjson(event.data for event in parse_sse(lines))
        claude = ClaudeEvents()

        def convert(part: dict[str, Any]) -> list[StreamEvent] | None:
            events = claude.convert(part)
            if any(event.stop_reason == "refusal" for event in events or ()):
                details = part["delta"].get("stop_details") or {}
                raise self._http.refused_answer(details.get("explanation") or "")
            return events

        events = to_events(self._http, parts, convert, inline_thinking=False)
        return self._until_the_end(events)

    def list_models(self) -> list[dict[str, Any]]:
        """Return the models this key can use, newest first, as the API describes them.

        Raises:
            ProviderError: If the server cannot be reached, or refuses the key.
        """
        models: list[dict[str, Any]] = []
        last = None
        while True:
            query = urlencode(given(limit=_MODELS_PER_PAGE, after_id=last))
            page = self._http.request_json("GET", f"{self._root}/models?{query}")
            if not isinstance(page.get("data"), list):
                raise self._http.malformed_answer()
            models += page["data"]
            if not page.get("has_more") or page.get("last_id") in (None, last):
                return models
            last = page["last_id"]

    def _payload(self, request: ChatRequest) -> dict[str, Any]:
        options = request.options.with_defaults(self._options)
        limit = options.max_output_tokens
        return {
            "model": self.info.model,
            "max_tokens": limit if limit and limit > 0 else _DEFAULT_MAX_TOKENS,
            **given(system=request.system or None),
            "messages": [
                {"role": m.role, "content": m.content} for m in request.messages
            ],
            "stream": True,
            **settings_for(self.info.model, options),
            **options.extra,
        }

    def _until_the_end(self, events: Iterator[StreamEvent]) -> Iterator[StreamEvent]:
        """Pass *events* on, and raise if the answer stops without giving a reason."""
        for event in events:
            if event.kind == "done" and not event.stop_reason:
                raise self._http.cut_answer()
            yield event
