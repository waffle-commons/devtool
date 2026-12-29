"""Tests for devtool.interfaces — ABC contract enforcement."""

import pytest

from devtool.interfaces import (
    ChatRequest,
    Completion,
    GenerationOptions,
    IEmbeddingModel,
    IIndexStore,
    ILanguageModel,
    Message,
    StreamEvent,
)
from devtool.stream import OllamaStreamProcessor, ReviewState, split_thinking


class TestABCsCannotBeInstantiated:
    def test_language_model_abc(self):
        with pytest.raises(TypeError, match="abstract method"):
            ILanguageModel()

    def test_embedding_model_abc(self):
        with pytest.raises(TypeError, match="abstract method"):
            IEmbeddingModel()

    def test_index_store_abc(self):
        with pytest.raises(TypeError, match="abstract method"):
            IIndexStore()


class TestFakeImplementationsFromFixtures:
    """Verify that the conftest fakes properly implement the ABCs."""

    def test_fake_llm_implements_interface(self, fake_llm):
        assert isinstance(fake_llm, ILanguageModel)
        assert fake_llm.generate("p", "s") == "fake response"
        assert list(fake_llm.stream("p", "s")) == ["chunk1 ", "chunk2"]

    def test_fake_embedder_implements_interface(self, fake_embedder):
        assert isinstance(fake_embedder, IEmbeddingModel)
        vec = fake_embedder.embed("test")
        assert len(vec) == 8
        assert all(isinstance(v, float) for v in vec)

    def test_fake_store_implements_interface(self, fake_store):
        assert isinstance(fake_store, IIndexStore)
        assert fake_store.exists("nonexistent") is False

        fake_store.save([[1.0, 2.0]], [{"file": "a.py"}], "test_path")
        assert fake_store.exists("test_path") is True

        index, meta = fake_store.load("test_path")
        assert meta == [{"file": "a.py"}]

        results = fake_store.search(index, [1.0, 2.0], top_k=1)
        assert len(results) == 1
        assert results[0][1] == 0  # index 0


class ScriptedModel(ILanguageModel):
    """Emits the given events and remembers the request."""

    def __init__(self, *events: StreamEvent):
        self.events = events
        self.request: ChatRequest | None = None

    def stream_events(self, request):
        self.request = request
        yield from self.events


class TestLanguageModelDefaults:
    EVENTS = (
        StreamEvent("thinking", "pl"),
        StreamEvent("thinking", "an"),
        StreamEvent("text", " Hel"),
        StreamEvent("text", "lo\n"),
        StreamEvent("done", stop_reason="end"),
    )

    def test_complete_gathers_the_events(self):
        request = ChatRequest("s", (Message("user", "p"),))
        done = ScriptedModel(*self.EVENTS).complete(request)
        assert done == Completion(" Hello\n", "plan", None, "end")

    def test_generate_leaves_the_reasoning_out(self):
        model = ScriptedModel(*self.EVENTS)
        assert model.generate("question", "system") == "Hello"
        assert model.request == ChatRequest("system", (Message("user", "question"),))

    @pytest.mark.parametrize("text", ["", " \n"])
    def test_generate_returns_none_for_an_empty_answer(self, text):
        assert ScriptedModel(StreamEvent("text", text)).generate("p", "s") is None

    def test_stream_puts_the_reasoning_between_tags(self):
        chunks = list(ScriptedModel(*self.EVENTS).stream("p", "s"))
        assert chunks == ["<think>", "pl", "an", "</think>", " Hel", "lo\n"]

    @pytest.mark.parametrize(
        ("raw", "thinking", "final"),
        [
            ("<think>plan</think>answer", "plan", "answer"),
            ("<think>a</think>\n<think>b</think>c", "ab", "\nc"),
            ("<think>never closed", "never closed", ""),
            ("just text", "", "just text"),
        ],
    )
    def test_stream_still_suits_the_commands(self, raw, thinking, final):
        events = split_thinking(StreamEvent("text", char) for char in raw)
        states = OllamaStreamProcessor().process(
            ScriptedModel(*events).stream("p", "s")
        )
        last = ReviewState()
        for last in states:
            pass
        assert (last.thinking, last.final) == (thinking, final)

    def test_a_lone_closing_tag_is_passed_on(self):
        events = split_thinking([StreamEvent("text", "plan</think>answer")])
        chunks = list(ScriptedModel(*events).stream("p", "s"))
        assert chunks == ["plan", "</think>", "answer"]


def test_unset_options_come_from_the_defaults():
    defaults = GenerationOptions(500, 0.7, 4000, "low", {"seed": 1, "top_k": 2})
    options = GenerationOptions(temperature=0.0, extra={"seed": 7})
    assert options.with_defaults(defaults) == GenerationOptions(
        500, 0.0, 4000, "low", {"seed": 7, "top_k": 2}
    )
    assert defaults.extra == {"seed": 1, "top_k": 2}


def test_embed_batch_keeps_the_order(fake_embedder):
    vectors = fake_embedder.embed_batch(["a", "b"])
    assert vectors == [fake_embedder.embed("a"), fake_embedder.embed("b")]
