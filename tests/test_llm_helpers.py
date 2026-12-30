"""Tests for devtool.commands._llm_helpers — showing an answer while it streams."""

import io

import pytest
from rich.console import Console

from devtool.commands._llm_helpers import fit, render_answer, show_answer
from devtool.errors import ContextLengthExceededError, ProviderUnavailable
from devtool.interfaces import StreamEvent
from devtool.services.budget import Budget

from .llm_fakes import answer
from .terminal import flat

BOX = """
[providers.box]
type = "openai_compat"
base_url = "http://localhost:9000/v1"
[models]
review = "box/m"
"""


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


@pytest.mark.parametrize(
    ("reason", "said"),
    [
        ("length", "it reached the output limit. To raise it, set max_output_tokens"),
        ("window", "it filled the context window of the model. Send less code"),
        ("content_filter", "it ran into a content filter of the provider."),
        ("insufficient_system_resource", "it ran out of resources on the server."),
        ("aborted", "it got interrupted by the server."),
        ("error", "it ran into an error on the server."),
    ],
)
def test_says_why_an_answer_is_not_complete(console, capsys, reason, said):
    shown = show_answer(answer("Half", stop_reason=reason), console, "review")
    assert (shown.text, shown.is_cut) == ("Half", True)
    warning = flat(capsys.readouterr().err)
    assert f"The answer stops here because {said}" in warning
    assert ("under [options.review]" in warning) is (reason == "length")


@pytest.mark.parametrize("reason", ["end", "eos_token"])
def test_says_nothing_about_a_complete_answer(console, capsys, reason):
    assert not show_answer(answer("All", stop_reason=reason), console, "review").is_cut
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    ("source", "limit", "advice"),
    [
        (
            "setting",
            "a context window of 9,000 tokens",
            "raise context_window under [options.review]",
        ),
        ("model", "the context window of the model", "use a model with a larger one"),
        (
            "assumption",
            "the context window of 9,000 tokens that devtool assumes for box/m",
            "set context_window under [options.review] if the model reads more",
        ),
    ],
)
def test_says_where_a_limit_comes_from(
    console, user_file, mocker, source, limit, advice
):
    """Only a setting can be raised."""
    user_file.write_text(BOX)
    budget = Budget(9000, 100, source)
    mocker.patch("devtool.commands._llm_helpers.get_budget", return_value=budget)
    [short] = fit(console, "review", "The code", "word " * 200)
    assert len(short) < 1000
    shown = flat(console.file.getvalue())
    assert f"sent, because of {limit}. To send more, {advice}." in shown

    document = {"a.md": "word " * 90}
    with pytest.raises(ContextLengthExceededError) as caught:
        fit(console, "review", "The code", "word " * 200, whole=document)
    assert "a.md is too long to be rewritten as a whole: " in caught.value.message
    assert f"and {limit} has room for 100 in all." in caught.value.message
    assert caught.value.hint.lower() == f"{advice.lower()}, or split the file."
    with pytest.raises(ContextLengthExceededError) as caught:
        fit(console, "review", "The code", "x " * 200, whole=document, rewritten=False)
    assert "a.md is too long: it takes" in caught.value.message
    assert "split" not in caught.value.hint


@pytest.mark.parametrize(
    ("answer", "settings"),
    [
        (89, "context_window and max_output_tokens under"),
        (90, "context_window under"),
        (-1, "context_window under"),
    ],
)
def test_a_new_version_of_a_document_has_to_fit_into_the_answer(
    console, user_file, mocker, answer, settings
):
    """Otherwise the next try would only fail later."""
    user_file.write_text(f"{BOX}[options.review]\nmax_output_tokens = {answer}\n")
    budget = Budget(9000, 100, "setting")
    mocker.patch("devtool.commands._llm_helpers.get_budget", return_value=budget)
    document = {"a.md": "word " * 90}
    with pytest.raises(ContextLengthExceededError) as caught:
        fit(console, "review", "The code", "word " * 200, whole=document)
    assert caught.value.hint.startswith(f"Raise {settings} [options.review]")
    with pytest.raises(ContextLengthExceededError) as caught:
        fit(console, "review", "The code", "x " * 200, whole=document, rewritten=False)
    assert "max_output_tokens" not in caught.value.hint


def test_keeps_what_was_received_before_a_failure_on_screen(console):
    def _cut_off():
        yield StreamEvent("text", "Half an ans")
        raise ProviderUnavailable("The connection was lost.")

    with pytest.raises(ProviderUnavailable):
        render_answer(_cut_off(), console, "review")
    shown = console.file.getvalue()
    assert "Half an ans" in shown
    assert shown.endswith("\n")  # the error that follows starts on its own line
