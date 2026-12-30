"""Asks the real Claude API, for a fraction of a cent. It never runs unless you say so:

ANTHROPIC_API_KEY=… python -m pytest -m live tests/live
"""

import os

import pytest

from devtool.config.providers import PRESETS
from devtool.interfaces import ChatRequest, GenerationOptions
from devtool.utils.providers import build_language_model, list_models

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not os.environ.get("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY is not set"
    ),
]
CLAUDE = PRESETS["anthropic"]
SMALLEST = CLAUDE.model_for("fast")


@pytest.mark.parametrize("reasoning", [None, "off", "low"])
def test_a_short_answer(reasoning: str | None) -> None:
    options = GenerationOptions(max_output_tokens=2000, reasoning=reasoning)
    model = build_language_model(CLAUDE, SMALLEST, options, timeout=60)
    ask = ChatRequest.single_turn(
        "Answer with one word.", "What color is a ripe lemon?"
    )
    answer = model.complete(ask)
    assert "yellow" in answer.text.lower()
    assert answer.stop_reason == "end"
    assert answer.usage and answer.usage.input_tokens and answer.usage.output_tokens


def test_the_models_of_the_preset_exist() -> None:
    known = {model["id"] for model in list_models(CLAUDE)}
    assert set(CLAUDE.models.values()) <= known
