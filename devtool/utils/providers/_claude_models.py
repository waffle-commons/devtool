"""What each Claude model accepts in a request (RFC 028 §6.3).

The API rejects the whole request when a model does not know one of its settings. From
the documentation of the API, read on 2026-12-30: "Thinking configuration", "Effort" and
"Model deprecations".
"""

import re
from dataclasses import dataclass
from typing import Any, Mapping

from ...interfaces import GenerationOptions

_VISIBLE = {"type": "adaptive", "display": "summarized"}  # by default, it stays hidden


@dataclass(frozen=True)
class _Model:
    """How to set the reasoning of a model, and whether it accepts a temperature.

    ``off`` stops the reasoning of a model that reasons without being asked. It is None
    if nothing does. ``efforts`` are the accepted levels, from the lowest to the highest.
    """

    reasons_unasked: bool = True
    off: str | None = None
    adaptive: bool = True
    efforts: tuple[str, ...] = ("low", "medium", "high", "max")
    temperature: bool = False


_ALWAYS_REASONS = _Model()
_REASONS = _Model(off="disabled")
_CAN_REASON = _Model(reasons_unasked=False)

_MODELS: Mapping[str, _Model] = {
    "fable-5-2": _ALWAYS_REASONS,
    "fable-5-1": _ALWAYS_REASONS,
    "fable-5": _ALWAYS_REASONS,
    "mythos-5-2": _ALWAYS_REASONS,
    "mythos-5-1": _ALWAYS_REASONS,
    "mythos-5": _ALWAYS_REASONS,
    "opus-5-6": _ALWAYS_REASONS,
    "opus-5-5": _ALWAYS_REASONS,
    "opus-5": _REASONS,
    "opus-4-8": _CAN_REASON,
    "opus-4-7": _CAN_REASON,
    "opus-4-6": _Model(reasons_unasked=False, temperature=True),
    "opus-4-5": _Model(
        reasons_unasked=False,
        adaptive=False,
        efforts=("low", "medium", "high"),
        temperature=True,
    ),
    "sonnet-5-6": _ALWAYS_REASONS,
    "sonnet-5-5": _Model(off="between_tools"),
    "sonnet-5": _REASONS,
    "sonnet-4-6": _Model(reasons_unasked=False, temperature=True),
    "haiku-5-5": _REASONS,
    "haiku-4-5": _Model(
        reasons_unasked=False, adaptive=False, efforts=(), temperature=True
    ),
}
# Part of the longer names too that other platforms and gateways use, such as
# "us.anthropic.claude-opus-4-6-v1" or "anthropic/claude-haiku-4.5".
_NAME = re.compile(r"claude-([a-z]+-\d+(?:[-.]\d{1,2})?)(?!\d)")


def window_of(name: str) -> int | None:
    """Return how many tokens a model can read, or None for one that is not Claude.

    Many Claude models can read more. This is what all of them can.
    """
    return 200_000 if "claude" in name else None


def settings_for(name: str, options: GenerationOptions) -> dict[str, Any]:
    """Return the fields for the reasoning and the temperature that *options* ask for.

    What the model does not accept is left out, or replaced by the closest setting that
    it does. A Claude model that is not in the table gets none of these fields.

    Args:
        name: The model, as in the request.
        options: The settings of the request, defaults included.
    """
    if "claude" not in name:  # another model, behind a gateway that speaks this API
        return _temperature(options)
    found = _NAME.search(name)
    model = _MODELS.get(found[1].replace(".", "-")) if found else None
    if model is None:
        return {}
    fields = _reasoning(model, options.reasoning)
    if model.temperature and "thinking" not in fields:
        fields |= _temperature(options)
    return fields


def _reasoning(model: _Model, level: str | None) -> dict[str, Any]:
    if level is None:
        return {"thinking": _VISIBLE} if model.reasons_unasked else {}
    if level == "off":
        if not model.reasons_unasked:
            return {}
        if model.off:
            return {"thinking": {"type": model.off}}
        level = "low"
    fields: dict[str, Any] = {"thinking": _VISIBLE} if model.adaptive else {}
    if model.efforts:
        effort = level if level in model.efforts else model.efforts[-1]
        fields["output_config"] = {"effort": effort}
    return fields


def _temperature(options: GenerationOptions) -> dict[str, Any]:
    if options.temperature is None:
        return {}
    return {"temperature": min(options.temperature, 1.0)}  # the highest in this API
