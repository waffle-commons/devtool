"""Tests for turning the name of a model into a provider and a model (RFC 028 §5)."""

import pytest

from devtool.config.model import PURPOSES, Config, RouteConfig
from devtool.config.providers import AVAILABLE_TYPES, PRESETS, ProviderConfig, api_root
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
    ("provider", "problem"),
    [
        (PRESETS["anthropic"], "no support for the type anthropic"),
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
        assert preset.type in (*AVAILABLE_TYPES, "anthropic")


def test_a_key_never_shows_in_a_dump() -> None:
    assert "sk-123" not in repr(ProviderConfig("x", "ollama", api_key="sk-123"))
