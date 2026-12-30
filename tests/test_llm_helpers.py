"""Tests for devtool.commands._llm_helpers — showing an answer while it streams."""

import io

import pytest
from rich.console import Console

from devtool.commands._llm_helpers import render_answer
from devtool.errors import ProviderUnavailable
from devtool.interfaces import StreamEvent

from .llm_fakes import answer


@pytest.fixture
def console() -> Console:
    return Console(file=io.StringIO(), width=80)


@pytest.mark.parametrize("show_thoughts", [True, False])
def test_shows_the_answer_and_returns_it_without_its_reasoning(
    console, user_file, show_thoughts
):
    user_file.write_text(f"[general]\nshow_thoughts = {str(show_thoughts).lower()}")
    text = render_answer(answer("All good.", thinking="hmm"), console, "review")
    assert text == "All good."
    shown = console.file.getvalue()
    assert "All good." in shown
    assert ("hmm" in shown) == show_thoughts


def test_keeps_what_was_received_before_a_failure_on_screen(console):
    def _cut_off():
        yield StreamEvent("text", "Half an ans")
        raise ProviderUnavailable("The connection was lost.")

    with pytest.raises(ProviderUnavailable):
        render_answer(_cut_off(), console, "review")
    shown = console.file.getvalue()
    assert "Half an ans" in shown
    assert shown.endswith("\n")  # the error that follows starts on its own line
