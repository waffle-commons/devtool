"""Tests for devtool.services.generation_service — GenerationService."""

import pytest

from devtool.errors import EmptyAnswerError, ProviderUnavailable
from devtool.interfaces import Completion, StreamEvent
from devtool.services.generation_service import GenerationService

from .llm_fakes import FakeLanguageModel

PURPOSES = ("fast", "coding", "review", "default")

# method, arguments, purpose of the model that must answer
WHOLE = [
    ("generate_commit_message", ("diff",), "fast"),
    ("summarize_file", ("code",), "fast"),
    ("generate_text", ("prompt", "system"), "default"),
    ("generate_text", ("prompt", "system", "coding"), "coding"),
    ("generate_text", ("prompt", "system", "unknown"), "default"),
]
STREAMED = [
    ("pre_review_stream", ("diff",), "review"),
    ("sec_audit_stream", ("code",), "review"),
    ("docgen_stream", ("code", "tutorial", "Python"), "coding"),
    ("testgen_stream", ("code", "Python", "pytest"), "coding"),
    ("repo_architect_stream", ("tree", "summaries"), "default"),
    ("rag_ask_stream", ("question", "context"), "default"),
]


def _service(text: str = "ok", **how: str) -> tuple[GenerationService, dict]:
    """Return a service, and its four models by purpose."""
    models = {
        purpose: FakeLanguageModel(f"m-{purpose}", text, **how) for purpose in PURPOSES
    }
    return GenerationService(models.__getitem__), models


def _run(service: GenerationService, method: str, args: tuple) -> str:
    """Call *method* and return the answer, whichever way it comes."""
    result = getattr(service, method)(*args)
    whole = isinstance(result, Completion)
    return (result if whole else Completion.from_events(result)).text


@pytest.mark.parametrize(("method", "args", "purpose"), WHOLE + STREAMED)
class TestEveryTask:
    def test_asks_the_model_of_its_purpose_once(self, method, args, purpose):
        service, models = _service("an answer")
        assert _run(service, method, args) == "an answer"
        assert {p: len(m.requests) for p, m in models.items()} == {
            p: int(p == purpose) for p in PURPOSES
        }
        [message] = models[purpose].requests[0].messages
        assert message.role == "user" and message.content
        assert models[purpose].requests[0].system

    @pytest.mark.parametrize("text", ["", " \n"])
    def test_an_answer_without_text_is_an_error(self, method, args, purpose, text):
        service, _ = _service(text, thinking="hmm")
        with pytest.raises(EmptyAnswerError) as caught:
            _run(service, method, args)
        error = caught.value
        assert (error.provider_name, error.model) == ("fake", f"m-{purpose}")
        assert "another model" in error.hint

    def test_a_spent_limit_names_the_setting_to_raise(self, method, args, purpose):
        service, _ = _service("", thinking="hmm", stop_reason="length")
        with pytest.raises(EmptyAnswerError, match="output limit") as caught:
            _run(service, method, args)
        setting = f"max_output_tokens under [options.{purpose}]"
        assert setting in caught.value.hint

    def test_an_answer_that_was_stopped_at_its_start(self, method, args, purpose):
        service, _ = _service("", stop_reason="content_filter")
        with pytest.raises(EmptyAnswerError, match="into a content filter") as caught:
            _run(service, method, args)
        assert "leave out the content" in caught.value.hint
        assert "max_output_tokens" not in caught.value.hint


@pytest.mark.parametrize(
    ("reason", "is_cut"), [("length", True), ("error", True), ("end", False)]
)
def test_a_truncated_answer_is_still_an_answer(reason, is_cut):
    service, _ = _service("feat: x", stop_reason=reason)
    for answer in (
        service.generate_commit_message("diff"),
        service.summarize_file("code"),
        service.generate_text("prompt", "system"),
    ):
        assert (answer.text, answer.is_cut) == ("feat: x", is_cut)


def test_whole_answers_are_stripped():
    service, _ = _service("\n feat: x \n", thinking="hmm")
    assert service.generate_commit_message("diff").text == "feat: x"


def test_a_stream_is_live_and_its_errors_reach_the_reader(monkeypatch):
    def _cut_off(_request):
        yield StreamEvent("text", "Half an ans")
        raise ProviderUnavailable("The connection was lost.")

    service, models = _service()
    monkeypatch.setattr(models["review"], "stream_events", _cut_off)
    stream = service.pre_review_stream("diff")
    assert next(stream).text == "Half an ans"
    with pytest.raises(ProviderUnavailable):
        next(stream)


class TestIdentifyExternalCalls:
    @pytest.mark.parametrize(
        ("text", "names"),
        [
            ("sanitize\nvalidate\nlog", ["sanitize", "validate", "log"]),
            ("  sanitize  \n\n \r\n validate", ["sanitize", "validate"]),
            ("NONE", []),
            ("none\n", []),
        ],
    )
    def test_reads_one_name_per_line(self, text, names):
        service, models = _service(text)
        assert service.identify_external_calls("code") == names
        assert len(models["fast"].requests) == 1

    def test_a_failure_is_not_mistaken_for_no_calls(self):
        service, _ = _service("")
        with pytest.raises(EmptyAnswerError):
            service.identify_external_calls("code")
