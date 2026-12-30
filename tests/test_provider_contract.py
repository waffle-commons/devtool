"""One contract for all adapters (RFC 028 §4.1): the same cases, whatever the provider.

The answers of each kind of server are in ``fixtures/providers/<name>/<case>.http``. The
README there says which of them are recorded, and how to add another kind. A server on this
machine plays them, so the adapter and all that is below it are the real ones.
"""

import socket
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Thread
from typing import Any

import pytest

from devtool.config.providers import PRESETS, ProviderConfig
from devtool.errors import (
    AuthenticationError,
    ContextLengthExceededError,
    ModelNotFoundError,
    ProviderError,
    ProviderResponseError,
)
from devtool.interfaces import (
    ChatRequest,
    Completion,
    GenerationOptions,
    ILanguageModel,
    Message,
)
from devtool.utils.providers import build_language_model

from .http_fakes import Playback, read_answer

FOLDER = Path(__file__).parent / "fixtures/providers"
KEY = "not-a-real-key"
ANSWER = "The capital of France is Paris."
QUESTION = ChatRequest(
    "Answer with one short sentence.",
    (Message("user", "What is the capital of France?"),),
)
ANSWERS = ("text", "stream", "thinking", "thinking-stream", "limit", "empty")
FAILURES: dict[str, type[ProviderError]] = {
    "wrong-key": AuthenticationError,
    "unknown-model": ModelNotFoundError,
    "too-long": ContextLengthExceededError,
    "server-error": ProviderResponseError,
}


@dataclass(frozen=True)
class Runtime:
    """A kind of server that runs models.

    ``root`` is what its address ends in, and ``path`` what the adapter calls there.
    ``lacks`` has the cases that do not exist for it, with the reason. ``same`` has those
    that are the same as another one, such as "text" for an adapter that always streams.

    A program is another kind of runtime. All that it does in its own way is ``connect``.
    """

    name: str
    provider: ProviderConfig
    model: str
    root: str = "/v1"
    path: str = "/chat/completions"
    lacks: Mapping[str, str] = field(default_factory=dict)
    same: Mapping[str, str] = field(default_factory=dict)

    def connect(
        self, case: str, server: Playback, *, cut: bool = False
    ) -> ILanguageModel:
        """Return a model that answers with the fixture of *case*."""
        file = FOLDER / self.name / f"{self.same.get(case, case)}.http"
        server.path, server.answer = self.root + self.path, read_answer(file, cut=cut)
        address = server.url + self.root
        provider = replace(self.provider, base_url=address, api_key=KEY)
        reasoning = "low" if case.startswith("thinking") else None
        options = GenerationOptions(max_output_tokens=300, reasoning=reasoning)
        return build_language_model(provider, self.model, options, timeout=5)


SERVERS = [
    Runtime(
        "ollama",
        PRESETS["ollama"],
        "qwen2.5-coder:3b",
        root="",
        path="/api/chat",
        lacks={"wrong-key": "it has no keys"},
    ),
    Runtime(
        "llamacpp",
        PRESETS["llamacpp"],
        "qwen2.5-coder:3b",
        lacks={"unknown-model": "it answers to any name with the model that it runs"},
    ),
    Runtime("vllm", PRESETS["vllm"], "Qwen/Qwen3-0.6B"),
    Runtime(
        "mlx",
        PRESETS["mlx"],
        "default_model",
        lacks={
            "wrong-key": "it has no keys",
            "too-long": "it has no limit of its own",
            "server-error": "it answers 404 if the model fails",
        },
    ),
    Runtime(
        "openai",
        PRESETS["openai"],
        "gpt-made-up",
        lacks=dict.fromkeys(
            ("thinking", "thinking-stream"), "this API does not show the reasoning"
        ),
    ),
    Runtime("huggingface", PRESETS["huggingface"], "openai/gpt-oss-120b:cheapest"),
    Runtime("mistral", PRESETS["mistral"], "mistral-medium-latest"),
    Runtime(
        "anthropic",
        PRESETS["anthropic"],
        "claude-sonnet-5-6",
        root="",
        path="/v1/messages",
        same={"text": "stream", "thinking": "thinking-stream"},
    ),
]


RUNTIMES = SERVERS  # and the programs, once there are any


def with_each(*cases: str) -> pytest.MarkDecorator:
    """Run a test with every runtime, for those of *cases* that it has."""
    pairs = [(r, case) for r in RUNTIMES for case in cases if case not in r.lacks]
    ids = [f"{runtime.name}-{case}" for runtime, case in pairs]
    return pytest.mark.parametrize(("runtime", "case"), pairs, ids=ids)


@pytest.fixture(scope="module")
def _playback() -> Iterator[Playback]:
    server = Playback()
    Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def server(_playback: Playback, monkeypatch: pytest.MonkeyPatch) -> Playback:
    """The server that plays the fixtures: the only address that a test can reach."""
    refuse = socket.socket.connect

    def connect(sock: socket.socket, address: Any) -> None:
        if address != _playback.server_address:
            refuse(sock, address)
        super(socket.socket, sock).connect(address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr("devtool.utils.http_transport.MAX_ATTEMPTS", 1)
    _playback.asked.clear()
    return _playback


def _ask(model: ILanguageModel, stream: bool) -> Completion:
    if stream:
        return Completion.from_events(model.stream_events(QUESTION))
    return model.complete(QUESTION)


# ── Answers ──────────────────────────────────────────────────────────────────


@with_each("text")
def test_a_whole_answer(runtime: Runtime, server: Playback, case: str) -> None:
    answer = runtime.connect(case, server).complete(QUESTION)
    assert (answer.text, answer.thinking) == (ANSWER, "")
    assert (answer.stop_reason, answer.is_cut) == ("end", False)


@with_each("stream")
def test_a_streamed_answer(runtime: Runtime, server: Playback, case: str) -> None:
    events = list(runtime.connect(case, server).stream_events(QUESTION))
    texts = [event.text for event in events if event.kind == "text"]
    assert "".join(texts) == ANSWER
    assert len(texts) > 1
    assert {event.kind for event in events} == {"text", "usage", "done"}
    assert (events[-1].kind, events[-1].stop_reason) == ("done", "end")


@with_each("thinking", "thinking-stream")
def test_reasoning_is_not_part_of_the_answer(
    runtime: Runtime, server: Playback, case: str
) -> None:
    answer = _ask(runtime.connect(case, server), case.endswith("stream"))
    assert "Paris" in answer.text
    assert answer.thinking
    assert answer.thinking not in answer.text
    assert answer.stop_reason == "end"


@with_each("thinking-stream")
def test_reasoning_is_streamed_before_the_answer(
    runtime: Runtime, server: Playback, case: str
) -> None:
    events = runtime.connect(case, server).stream_events(QUESTION)
    kinds = [event.kind for event in events]
    count = kinds.count("thinking")
    assert count > 1
    assert kinds[:count] == ["thinking"] * count


@with_each("text", "stream", "thinking", "thinking-stream")
def test_the_tokens_are_counted(runtime: Runtime, server: Playback, case: str) -> None:
    usage = _ask(runtime.connect(case, server), case.endswith("stream")).usage
    assert usage and usage.input_tokens > 20
    assert usage.output_tokens > (10 if case.startswith("thinking") else 5)


@with_each("limit")
def test_an_answer_that_reaches_the_limit(
    runtime: Runtime, server: Playback, case: str
) -> None:
    answer = runtime.connect(case, server).complete(QUESTION)
    assert answer.is_cut
    assert ANSWER.startswith(answer.text)


@with_each("empty")
def test_an_empty_answer(runtime: Runtime, server: Playback, case: str) -> None:
    answer = runtime.connect(case, server).complete(QUESTION)
    assert (answer.text, answer.stop_reason) == ("", "end")


@pytest.mark.parametrize("case", ["text", "stream"])
@pytest.mark.parametrize("runtime", SERVERS, ids=lambda runtime: runtime.name)
def test_what_a_server_is_asked(runtime: Runtime, server: Playback, case: str) -> None:
    _ask(runtime.connect(case, server), case == "stream")
    [(path, headers, payload)] = server.asked
    assert path == runtime.root + runtime.path
    assert KEY in " ".join(headers.values())
    assert payload["model"] == runtime.model
    assert payload["messages"][-1] == {
        "role": "user",
        "content": "What is the capital of France?",
    }


# ── Failures ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
@with_each(*FAILURES)
def test_a_failure(runtime: Runtime, server: Playback, case: str, stream: bool) -> None:
    model = runtime.connect(case, server)
    with pytest.raises(FAILURES[case]) as caught:
        _ask(model, stream)
    error = caught.value
    assert type(error) is FAILURES[case]
    assert error.provider_name == runtime.provider.name
    assert error.message.partition(": ")[2], "the server gives a reason"
    assert "{" not in error.message
    assert error.hint
    assert KEY not in str(error)
    assert len(server.asked) <= 1  # asking again would not help


@with_each("stream")
def test_a_connection_that_is_lost(
    runtime: Runtime, server: Playback, case: str
) -> None:
    events = runtime.connect(case, server, cut=True).stream_events(QUESTION)
    first = next(events)
    assert first.kind == "text"
    assert ANSWER.startswith(first.text)
    with pytest.raises(ProviderResponseError, match="in the middle of the answer"):
        list(events)


# ── The fixtures ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("runtime", RUNTIMES, ids=lambda runtime: runtime.name)
def test_every_case_has_a_fixture_or_a_reason(runtime: Runtime) -> None:
    files = {file.stem for file in (FOLDER / runtime.name).glob("*.http")}
    assert files == {*ANSWERS, *FAILURES} - {*runtime.lacks, *runtime.same}
    readme = (FOLDER / "README.md").read_text(encoding="utf-8")
    assert f"| `{runtime.name}` |" in readme
