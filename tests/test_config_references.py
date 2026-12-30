"""Tests for turning the name of a model into a provider and a model (RFC 028 §5)."""

from dataclasses import replace

import pytest

from devtool.config.model import PURPOSES, Config, RouteConfig
from devtool.config.providers import (
    AVAILABLE_TYPES,
    PRESETS,
    ProviderConfig,
    api_root,
    is_cloud_model,
)
from devtool.config.references import (
    config_route,
    find_provider,
    provider_target,
    resolve_reference,
)
from devtool.errors import ConfigError

CONFIG = Config(
    providers={
        "ollama": PRESETS["ollama"],
        "gpu": ProviderConfig(
            "gpu",
            "openai_compat",
            "http://10.0.0.5:8000/v1",
            models={"default": "org/big", "review": "org/huge"},
        ),
        "bare": ProviderConfig("bare", "openai_compat", "http://localhost:9/v1"),
        "second": ProviderConfig("second", "ollama", "http://localhost:2"),
    },
    aliases={
        "best": "gpu/org/huge",
        "server": "gpu",
        "exact": RouteConfig("gpu", "gpu/odd"),
    },
    profiles={"mixed": {"review": "best"}},
)


@pytest.mark.parametrize(
    ("ref", "purpose", "expected"),
    [
        ("best", "fast", "gpu/org/huge"),
        ("server", "review", "gpu/org/huge"),
        ("exact", "fast", "gpu/gpu/odd"),
        ("gpu", "fast", "gpu/org/big"),
        ("gpu", "review", "gpu/org/huge"),
        ("gpu/org/model:tag", "fast", "gpu/org/model:tag"),
        ("gpu/default", "review", "gpu/org/huge"),
        ("bare/default", "fast", "bare/default"),
        ("llamacpp", "fast", "llamacpp/default"),
        ("openrouter/anthropic/claude", "fast", "openrouter/anthropic/claude"),
        ("qwen2.5-coder:7b", "fast", "ollama/qwen2.5-coder:7b"),
        ("unknown/model", "fast", "ollama/unknown/model"),
        ("default", "review", "ollama/gemma4"),
        ("ollama/review", "review", "ollama/review"),
        ("ollama", "embedding", "ollama/nomic-embed-text"),
        (RouteConfig("gpu", "best"), "fast", "gpu/best"),
        (RouteConfig("gpu", "default"), "review", "gpu/org/huge"),
        (RouteConfig("gpu"), "review", "gpu/org/huge"),
    ],
)
def test_resolve_reference(ref: str, purpose: str, expected: str) -> None:
    provider, model = resolve_reference(ref, purpose, CONFIG)
    assert f"{provider.name}/{model}" == expected


@pytest.mark.parametrize(
    ("ref", "purpose", "message", "hint"),
    [
        ("mixed", "fast", "mixed is a profile", "`devtool use mixed`"),
        ("gpu/", "fast", "gpu/ is not complete", "Write gpu/<model>"),
        ("bare", "fast", "bare has no model for the purpose 'fast'", "bare/<model>"),
        ("gpu", "embedding", "gpu has no model for the purpose 'embedding'", "gpu/"),
        ("second/default", "fast", "second has no model", "[providers.second]"),
        (RouteConfig("nope", "x"), "fast", "'nope' is not defined", "bare, gpu"),
        ("review", "fast", "review is a purpose, not a model", "review=<model>"),
        ("embedding", "fast", "embedding is a purpose", "ollama/embedding"),
    ],
)
def test_references_that_cannot_work(
    ref: str, purpose: str, message: str, hint: str
) -> None:
    with pytest.raises(ConfigError) as caught:
        resolve_reference(ref, purpose, CONFIG)
    assert message in caught.value.message
    assert hint in caught.value.hint


@pytest.mark.parametrize(
    ("name", "message", "hint"),
    [
        ("best", "best is an alias, not a provider", "-m best"),
        ("mixed", "mixed is a profile, not a provider", "--profile mixed"),
        ("a\x1b[2J", r"'a\x1b[2J' is not defined", "ollama"),
    ],
)
def test_names_that_are_no_provider(name: str, message: str, hint: str) -> None:
    with pytest.raises(ConfigError) as caught:
        find_provider(name, CONFIG)
    assert message in caught.value.message
    assert hint in caught.value.hint


def test_a_declared_provider_replaces_the_preset_of_the_same_name() -> None:
    mine = ProviderConfig("groq", "openai_compat", "http://localhost:1/v1")
    assert find_provider("groq", Config(providers={"groq": mine})) is mine
    assert find_provider("groq", Config()).host == "api.groq.com"


def test_provider_target_uses_its_own_models() -> None:
    assert provider_target("gpu", "review", CONFIG)[1] == "org/huge"


# ── What the config files choose ─────────────────────────────────────────────


def _routes(config: Config) -> dict[str, str]:
    found = {}
    for purpose in PURPOSES:
        provider, model, origin = config_route(purpose, config)
        found[purpose] = f"{provider.name}/{model} ({origin})"
    return found


def test_without_a_file_everything_is_local() -> None:
    gemma = "ollama/gemma4 (built-in)"
    assert _routes(Config()) == {
        **dict.fromkeys(PURPOSES, gemma),
        "embedding": "ollama/nomic-embed-text (built-in)",
    }


def test_profile_then_models_then_default_provider() -> None:
    config = Config(
        providers=CONFIG.providers,
        aliases=CONFIG.aliases,
        profiles=CONFIG.profiles,
        profile="mixed",
        default_provider="gpu",
        models={"review": "small", "coding": "ollama/coder"},
        origins={("models", "coding"): ".devtool.toml"},
        project_files=(".devtool.toml",),
    )
    assert _routes(config) == {
        "default": "gpu/org/big (config)",
        "fast": "gpu/org/big (config)",
        "coding": "ollama/coder (project config)",
        "review": "gpu/org/huge (config, profile mixed)",
        # gpu cannot embed, so embeddings stay where they are without a config.
        "embedding": "ollama/nomic-embed-text (config)",
    }


@pytest.mark.parametrize(
    ("origins", "expected"),
    [
        ({}, "llamacpp/default (built-in)"),
        ({("routing", "default_provider"): "mine"}, "llamacpp/default (config)"),
        (
            {("routing", "default_provider"): "theirs"},
            "llamacpp/default (project config)",
        ),
        (
            {
                ("routing", "default_provider"): "mine",
                ("providers", "llamacpp", "models", "default"): "theirs",
            },
            "llamacpp/default (project config)",
        ),
        (
            {
                ("routing", "default_provider"): "mine",
                ("providers", "llamacpp", "keep_alive"): "theirs",
            },
            "llamacpp/default (config)",
        ),
    ],
)
def test_who_chose_the_default_provider(
    origins: dict[tuple[str, ...], str], expected: str
) -> None:
    config = Config(
        default_provider="llamacpp", origins=origins, project_files=("theirs",)
    )
    assert _routes(config) == {
        **dict.fromkeys(PURPOSES, expected),
        "embedding": "ollama/nomic-embed-text (built-in)",
    }


def test_who_chose_the_profile() -> None:
    config = Config(
        profiles={"mixed": {"fast": "x"}},
        profile="mixed",
        origins={("routing", "profile"): "theirs"},
        project_files=("theirs",),
    )
    assert _routes(config)["fast"] == "ollama/x (project config, profile mixed)"


# ── Providers ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("url", "root"),
    [
        ("http://localhost:8000", "http://localhost:8000/v1"),
        ("http://localhost:8000/", "http://localhost:8000/v1"),
        ("http://localhost:8000/v1/", "http://localhost:8000/v1"),
        ("http://localhost:3000/api", "http://localhost:3000/api"),
        ("https://h/v1beta/openai", "https://h/v1beta/openai"),
        ("https://api.deepseek.com/", "https://api.deepseek.com"),
        ("http://localhost:11434", "http://localhost:11434/v1"),
    ],
)
def test_api_root(url: str, root: str) -> None:
    assert api_root(url) == root


@pytest.mark.parametrize(
    ("provider", "locality"),
    [
        (PRESETS["ollama"], "local"),
        (PRESETS["openai"], "cloud"),
        (PRESETS["litellm-proxy"], "cloud"),
        (CONFIG.providers["gpu"], "lan"),
        (ProviderConfig("x", "ollama", "http://gpu-server:11434"), "cloud"),
        (ProviderConfig("x", "ollama", "http://gpu", declared_locality="lan"), "lan"),
        (ProviderConfig("x", "claude_code"), "cloud"),
    ],
)
def test_locality(provider: ProviderConfig, locality: str) -> None:
    assert provider.locality == locality


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("kimi-k2.6:cloud", True),
        ("gpt-oss:120b-cloud", True),
        ("user/x:Cloud", True),
        ("registry:5000/user/x:671b-v3.1-cloud", True),
        ("cloud", False),
        ("cloud:7b", False),
        ("x-cloud", False),
        ("x:mycloud", False),
        ("x:cloudy", False),
        ("registry:5000/my-cloud", False),
    ],
)
def test_models_of_the_cloud_of_ollama(model: str, expected: bool) -> None:
    """Their work leaves a server on this machine, or on the network."""
    assert is_cloud_model(model) is expected
    for near in (PRESETS["ollama"], PRESETS["ollama-openai"], CONFIG.providers["gpu"]):
        assert near.forwards(model) is expected
    for far in (PRESETS["openrouter"], PRESETS["litellm-proxy"]):
        assert not far.forwards(model)  # where that one is says it all


SERVER = ProviderConfig("a", "openai_compat", "http://gpu.example.com/v1")


@pytest.mark.parametrize(
    ("type", "url", "same_server", "same_place"),
    [
        ("openai_compat", "http://gpu.example.com/v1", True, True),
        ("openai_compat", "HTTP://GPU.example.com.:80/v1/", True, True),
        ("openai_compat", "http://gpu.example.com/v2", False, True),
        ("ollama", "http://gpu.example.com/v1", False, True),
        ("openai_compat", "http://gpu.example.com:81/v1", False, False),
        ("openai_compat", "https://gpu.example.com/v1", False, False),
        ("openai_compat", "http://example.com/v1", False, False),
        ("openai_compat", "", False, False),
        ("openai_compat", "ENV:NOT_SET", False, False),
    ],
)
def test_what_is_the_same_server(
    type: str, url: str, same_server: bool, same_place: bool
) -> None:
    other = ProviderConfig("b", type, url)
    assert SERVER.is_same_server(other) is other.is_same_server(SERVER) is same_server
    assert SERVER.is_same_place(other) is other.is_same_place(SERVER) is same_place


def test_a_server_without_an_address_is_nowhere() -> None:
    nowhere = ProviderConfig("a", "claude_code")
    assert not nowhere.is_same_place(ProviderConfig("b", "claude_code"))


def test_a_preset_is_as_far_as_what_is_declared_there() -> None:
    """Except for what has a declaration of its own."""
    tunnel = ProviderConfig(
        "tunnel", "openai_compat", "http://127.0.0.1:8080/x", declared_locality="cloud"
    )
    config = Config(providers={"tunnel": tunnel})
    for name, locality in (("llamacpp", "cloud"), ("vllm", "local")):
        provider = config.provider(name)
        assert provider and (provider.name, provider.locality) == (name, locality)
    declared = Config(providers={"tunnel": tunnel, "llamacpp": PRESETS["llamacpp"]})
    assert declared.provider("llamacpp") == PRESETS["llamacpp"]
    near = replace(PRESETS["openai"], name="mine", declared_locality="local")
    config = Config(providers={"mine": near})
    assert config.provider("openai") == PRESETS["openai"]  # it cannot become nearer
    assert config.provider("no-such-name") is None


@pytest.mark.parametrize("name", ["gpu/ m", "gpu/m ", "gpu/\tm", "gpu/m\x1b[1m"])
def test_a_model_with_spaces_around_it(name: str) -> None:
    with pytest.raises(ConfigError, match="does not name a model") as caught:
        resolve_reference(name, "fast", CONFIG)
    assert caught.value.message.isprintable()


@pytest.mark.parametrize(
    ("provider", "problem"),
    [
        (ProviderConfig("x", "inprocess"), "no support for the type inprocess"),
        (PRESETS["foundry-local"], "needs a base_url"),
        (ProviderConfig("x", "ollama", "ENV:GPU_URL"), "GPU_URL, which is not set"),
        (PRESETS["ollama"], ""),
    ],
)
def test_providers_that_cannot_be_used_say_why(
    provider: ProviderConfig, problem: str
) -> None:
    assert problem in provider.problem
    assert bool(problem) == bool(provider.problem)


def test_presets_are_consistent() -> None:
    for name, preset in PRESETS.items():
        assert preset.name == name
        if preset.type == "openai_compat" and preset.base_url:
            assert api_root(preset.base_url) == preset.base_url
        is_vendor = preset.locality == "cloud" and not preset.gateway
        assert bool(preset.api_key) == (is_vendor and bool(preset.base_url))
        assert preset.type in AVAILABLE_TYPES


def test_the_models_of_the_claude_api() -> None:
    claude = PRESETS["anthropic"]
    assert claude.model_for("review") == claude.model_for("default")
    assert claude.model_for("fast") != claude.model_for("default")
    assert claude.model_for("embedding") == ""  # it has none


def test_a_key_never_shows_in_a_dump() -> None:
    assert "sk-123" not in repr(ProviderConfig("x", "ollama", api_key="sk-123"))
