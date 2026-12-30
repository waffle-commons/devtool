"""What each Claude model accepts in a request (RFC 028 §6.3).

The API rejects the whole request when a model does not know one of its settings. From
the documentation of the API, read on 2026-12-30: "Thinking configuration", "Effort",
"Model deprecations", "Models overview" and "Context windows".
"""

import re
from dataclasses import dataclass
from typing import Any, Mapping

from ...interfaces import GenerationOptions

_VISIBLE = {"type": "adaptive", "display": "summarized"}  # by default, it stays hidden

# How much text fits into the windows of 1M and 200k tokens, in tokens as devtool counts
# them (services/budget.py). That is less, because Claude needs more tokens for a text:
# since Opus 4.7, 1M of them are only about 2.5M characters, and 3.4M for older models.
# devtool counts one for up to 3.9 characters of prose.
_1M = 650_000
_1M_BEFORE_OPUS_4_7 = 850_000
_200K_BEFORE_OPUS_4_7 = 170_000
LEAST_WINDOW = 130_000  # no model has less than 200k tokens


@dataclass(frozen=True)
class _Model:
    """How to set the reasoning of a model, and whether it accepts a temperature.

    ``off`` stops the reasoning of a model that reasons without being asked. It is None
    if nothing does. ``efforts`` are the accepted levels, from the lowest to the highest.
    ``window`` is how much it can read.
    """

    reasons_unasked: bool = True
    off: str | None = None
    adaptive: bool = True
    efforts: tuple[str, ...] = ("low", "medium", "high", "max")
    temperature: bool = False
    window: int = _1M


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
    "opus-4-6": _Model(
        reasons_unasked=False, temperature=True, window=_1M_BEFORE_OPUS_4_7
    ),
    "opus-4-5": _Model(
        reasons_unasked=False,
        adaptive=False,
        efforts=("low", "medium", "high"),
        temperature=True,
        window=_200K_BEFORE_OPUS_4_7,
    ),
    "sonnet-5-6": _ALWAYS_REASONS,
    "sonnet-5-5": _Model(off="between_tools"),
    "sonnet-5": _REASONS,
    "sonnet-4-6": _Model(
        reasons_unasked=False, temperature=True, window=_1M_BEFORE_OPUS_4_7
    ),
    "haiku-5-5": _REASONS,
    "haiku-4-5": _Model(
        reasons_unasked=False,
        adaptive=False,
        efforts=(),
        temperature=True,
        window=_200K_BEFORE_OPUS_4_7,
    ),
}
# Part of the longer names too that other platforms and gateways use, such as
# "us.anthropic.claude-opus-4-6-v1" or "anthropic/claude-haiku-4.5".
_NAME = re.compile(r"claude-([a-z]+-\d+(?:[-.]\d{1,2})?)(?!\d)")


def window_of(name: str) -> int | None:
    """Return how much a model can read, as devtool counts it, or None if unknown."""
    model = _find(name)
    return model.window if model else None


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
    model = _find(name)
    if model is None:
        return {}
    fields = _reasoning(model, options.reasoning)
    if model.temperature and "thinking" not in fields:
        fields |= _temperature(options)
    return fields


def _find(name: str) -> _Model | None:
    found = _NAME.search(name)
    return _MODELS.get(found[1].replace(".", "-")) if found else None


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
