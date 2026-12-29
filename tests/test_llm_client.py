"""Tests for the LLM entry points that the commands use, and for model routing.

Tests cover:
  - Building the adapters from the config (purpose, options, endpoint, key)
  - Printing errors instead of raising them, until the commands handle typed errors
  - Config-based provider routing via ModelRoute (RFC 017)

The adapters have their own tests: test_provider_ollama.py, test_provider_openai_compat.py.
"""

import pytest
import requests

# Mark entire module as slow tests
pytestmark = pytest.mark.slow

from devtool.config import Config, ModelRoute  # noqa: E402
from devtool.errors import ProviderError, ProviderUnavailable  # noqa: E402
from devtool.utils import llm_client  # noqa: E402
from devtool.utils.llm_client import (  # noqa: E402
    OllamaEmbeddingModel,
    OllamaLanguageModel,
    OpenAIEmbeddingProvider,
    OpenAIProvider,
)

from .http_fakes import ScriptedAdapter, refused, reply  # noqa: E402


@pytest.fixture
def server(monkeypatch) -> ScriptedAdapter:
    """Answer every HTTP request from ``server.script``, without retries."""
    adapter = ScriptedAdapter()
    monkeypatch.setattr(requests.Session, "get_adapter", lambda self, url: adapter)
    monkeypatch.setattr("devtool.utils.http_transport.MAX_ATTEMPTS", 1)
    return adapter


@pytest.fixture
def printed(capsys):
    """Return what was printed on stderr since the last call, whatever the line width."""
    return lambda: " ".join(capsys.readouterr().err.split())


# ── Building the adapters ────────────────────────────────────────────────────


class TestOllama:
    @pytest.mark.parametrize(
        ("purpose", "model", "num_ctx", "num_predict"),
        [
            ("fast", "fast-model", 1, 5),
            ("coding", "coding-model", 2, 6),
            ("review", "gemma4", 3, 7),
            ("default", "gemma4", 4, 8),
        ],
    )
    def test_each_purpose_has_its_model_and_options(
        self, server, purpose, model, num_ctx, num_predict
    ):
        config = Config(
            ollama_endpoint="http://ollama.test:11434/",
            model_fast="fast-model",
            model_coding="coding-model",
            num_ctx_fast=1,
            num_ctx_coding=2,
            num_ctx_review=3,
            num_ctx=4,
            num_predict_fast=5,
            num_predict_coding=6,
            num_predict_review=7,
            num_predict_default=8,
            keep_alive="7m",
            request_timeout=42,
        )
        server.script = [reply(body={"response": " Hello \n", "done": True})]
        llm = OllamaLanguageModel(config, purpose=purpose)
        assert llm.generate("question", "system") == "Hello"
        request, options = server.sent[0]
        assert request.url == "http://ollama.test:11434/api/generate"
        assert options["timeout"] == (10, 42)
        assert server.payload() == {
            "model": model,
            "prompt": "question",
            "system": "system",
            "stream": False,
            "options": {"num_ctx": num_ctx, "num_predict": num_predict},
            "keep_alive": "7m",
        }
        assert llm.info.model == model

    def test_stream(self, server):
        server.script = [reply(body=b'{"response":"Hel"}\n{"response":"lo"}\n')]
        assert list(OllamaLanguageModel(Config()).stream("p", "s")) == ["Hel", "lo"]
        assert server.payload()["stream"] is True

    def test_embed(self, server):
        server.script = [reply(body={"embedding": [0.1]})]
        embedder = OllamaEmbeddingModel(Config(embedding_model="nomic"))
        assert embedder.embed("text") == [0.1]
        assert server.payload()["model"] == embedder.info.model == "nomic"

    def test_list_models_gives_up_quickly(self, server):
        server.script = [reply(body={"models": [{"name": "gemma4"}]})]
        assert llm_client.list_models(Config()) == [{"name": "gemma4"}]
        assert server.sent[0][1]["timeout"] == (10, 10)


class TestOpenAI:
    @pytest.mark.parametrize("key", ["test-key", None])
    def test_generate(self, server, key):
        server.script = [reply(body={"choices": [{"message": {"content": "Hi"}}]})]
        llm = OpenAIProvider("http://openai.test:8000/", "gpt", key, timeout=42)
        assert llm.generate("question", "system") == "Hi"
        request, options = server.sent[0]
        assert request.url == "http://openai.test:8000/v1/chat/completions"
        assert options["timeout"] == (10, 42)
        expected = f"Bearer {key}" if key else None
        assert request.headers.get("Authorization") == expected
        assert llm.info.model == "gpt"

    def test_embed(self, server):
        server.script = [reply(body={"data": [{"embedding": [0.1]}]})]
        embedder = OpenAIEmbeddingProvider("http://openai.test:8000", "embed", "key")
        assert embedder.embed("text") == [0.1]
        request = server.sent[0][0]
        assert request.url == "http://openai.test:8000/v1/embeddings"
        assert request.headers["Authorization"] == "Bearer key"


# ── Failures ─────────────────────────────────────────────────────────────────


class TestFailuresArePrinted:
    def test_generate_returns_none(self, server, printed):
        server.script = [refused()]
        assert OllamaLanguageModel(Config()).generate("p", "s") is None
        shown = printed()
        assert "Provider unavailable" in shown
        assert "Is the server running?" in shown

    def test_stream_keeps_what_was_received(self, server, printed):
        lost = requests.exceptions.ChunkedEncodingError("cut")
        server.script = [reply(body=b'{"response":"Hel"}\n', error=lost)]
        assert list(OllamaLanguageModel(Config()).stream("p", "s")) == ["Hel"]
        assert "connection was lost" in printed()

    def test_embed_still_raises(self, server, printed):
        server.script = [refused()]
        with pytest.raises(ProviderUnavailable):
            OllamaEmbeddingModel(Config()).embed("text")
        assert "Provider unavailable" in printed()

    def test_list_models_returns_none(self, server, printed):
        server.script = [refused()]
        assert llm_client.list_models(Config()) is None
        assert "Provider unavailable" in printed()

    def test_server_text_is_not_read_as_markup(self, server, printed):
        server.script = [reply(400, {"error": "unexpected [/INST] in [red]template"})]
        assert OllamaLanguageModel(Config()).generate("p", "s") is None
        assert "unexpected [/INST] in [red]template" in printed()


class TestBadSettingsOnlyFailWhenUsed:
    """The container builds the models of every purpose, even those a command ignores."""

    def test_endpoint(self, server, printed):
        llm = OllamaLanguageModel(Config(ollama_endpoint="localhost:11434"))
        assert llm.generate("p", "s") is None
        assert "not a valid http:// or https:// URL" in printed()
        assert server.sent == []

    def test_key(self, server, printed):
        llm = OpenAIProvider("http://openai.test", "gpt", "secret\nkey")
        assert list(llm.stream("p", "s")) == []
        shown = printed()
        assert "Authorization contains a character" in shown
        assert "secret" not in shown

    def test_embedding_endpoint(self, server):
        embedder = OpenAIEmbeddingProvider("nowhere", "embed")
        with pytest.raises(ProviderError):
            embedder.embed("text")


# ── ModelRoute Tests ─────────────────────────────────────────────────────────


class TestModelRoute:
    """Test ModelRoute parsing and construction."""

    def test_from_string_simple(self):
        """Test parsing a simple string model name."""
        route = ModelRoute.from_config_value("gemma4", "http://localhost:11434")
        assert route.provider == "ollama"
        assert route.model == "gemma4"
        assert route.endpoint == "http://localhost:11434"
        assert route.api_key is None

    def test_from_dict_ollama(self):
        """Test parsing Ollama as a dict config."""
        config = {
            "provider": "ollama",
            "endpoint": "http://ai-server.internal.corp:11434",
            "model": "qwen3-coder:72b",
        }
        route = ModelRoute.from_config_value(config, "http://localhost:11434")
        assert route.provider == "ollama"
        assert route.model == "qwen3-coder:72b"
        assert route.endpoint == "http://ai-server.internal.corp:11434"

    def test_from_dict_openai(self):
        """Test parsing OpenAI-compatible as a dict config."""
        config = {
            "provider": "openai",
            "endpoint": "http://localhost:8000/v1",
            "model": "claude-3-5-sonnet",
            "api_key": "test-key",
        }
        route = ModelRoute.from_config_value(config, "http://localhost:11434")
        assert route.provider == "openai"
        assert route.model == "claude-3-5-sonnet"
        assert route.endpoint == "http://localhost:8000/v1"
        assert route.api_key == "test-key"

    def test_from_dict_uses_default_endpoint(self):
        """Test that missing endpoint uses default."""
        config = {"provider": "ollama", "model": "mistral"}
        route = ModelRoute.from_config_value(config, "http://default:11434")
        assert route.endpoint == "http://default:11434"

    def test_from_dict_env_expansion(self):
        """Test environment variable expansion in dict config."""
        import os

        os.environ["TEST_API_KEY"] = "secret-value"
        config = {
            "provider": "openai",
            "endpoint": "http://localhost:8000",
            "model": "gpt-4",
            "api_key": "ENV:TEST_API_KEY",
        }
        route = ModelRoute.from_config_value(config, "http://localhost:11434")
        assert route.api_key == "secret-value"

    def test_from_dict_env_expansion_missing_raises(self):
        """Test that missing env var raises ValueError."""
        config = {"api_key": "ENV:NONEXISTENT_VAR"}
        with pytest.raises(ValueError, match="Environment variable"):
            ModelRoute.from_config_value(config, "http://localhost:11434")


# ── Config Integration Tests ─────────────────────────────────────────────────


class TestConfigModelRouteIntegration:
    """Test Config.get_model_route for RFC 017 integration."""

    def test_get_model_route_fallback_to_simple_string(self):
        """Test that get_model_route falls back to string models if no routes set."""
        config = Config(
            ollama_endpoint="http://localhost:11434",
            ollama_model="default-model",
            model_fast="fast-model",
        )
        route = config.get_model_route("fast")
        assert route.provider == "ollama"
        assert route.model == "fast-model"
        assert route.endpoint == "http://localhost:11434"

    def test_get_model_route_uses_stored_route(self):
        """Test that get_model_route returns stored ModelRoute if available."""
        config = Config()
        config._route_coding = ModelRoute(
            provider="openai",
            endpoint="http://localhost:8000",
            model="gpt-4",
            api_key="key",
        )
        route = config.get_model_route("coding")
        assert route.provider == "openai"
        assert route.model == "gpt-4"
