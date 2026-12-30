"""Tests for deciding which model does each kind of work (RFC 028 §5.1)."""

from dataclasses import replace
from itertools import combinations
from typing import get_args

import pytest

from devtool.config.model import (
    BUILTIN_OPTIONS,
    GENERATION_PURPOSES,
    PURPOSES,
    Config,
    PrivacyConfig,
    RouteConfig,
    Selection,
    Source,
)
from devtool.config.providers import PRESETS, ProviderConfig
from devtool.errors import CloudConsentRequired, ConfigError, PolicyError
from devtool.interfaces import GenerationOptions
from devtool.services.routing import (
    SAVED,
    amend,
    check_route,
    find_covered,
    find_unused,
    refuse_foreign_names,
    resolve_route,
)

SOURCES: tuple[Source, ...] = get_args(Source)  # the strongest first
LOCAL = "http://localhost:1/v1"

CONFIG = Config(
    providers={
        "ollama": PRESETS["ollama"],
        "gpu": ProviderConfig(
            "gpu",
            "openai_compat",
            "http://10.0.0.5/v1",
            models={"default": "big", "review": "huge", "embedding": "vectors"},
        ),
        "claude": ProviderConfig(
            "claude", "openai_compat", "https://claude.example.com/v1"
        ),
    },
    models={"coding": "coder"},
    aliases={"opus": "claude/opus"},
    profiles={
        "mixed": {"review": "opus", "fast": "small"},
        "vectors": {"embedding": "gpu"},
    },
    privacy=PrivacyConfig(allow_cloud=True),
)


LAN = Selection("flags", {p: "gpu/x" for p in PURPOSES})
CLOUD = Selection("flags", {p: "claude/x" for p in PURPOSES})


def _routes(*selections: Selection, config: Config = CONFIG) -> dict[str, str]:
    return {p: resolve_route(p, config, selections).label for p in PURPOSES}


def _from(source: Source, selection: Selection) -> Selection:
    """Say the same as *selection* from another source."""
    if source not in SAVED:
        return replace(selection, source=source)
    name = selection.model or selection.provider or selection.profile
    return _save(Selection(source, selection.models, name))


def _save(asked: Selection, config: Config = CONFIG) -> Selection:
    """Return what ``devtool use`` writes down, if nothing was chosen before."""
    return amend(Selection(asked.source), asked, config)


UNTOUCHED = {
    "default": "ollama/gemma4",
    "fast": "ollama/gemma4",
    "coding": "ollama/coder",
    "review": "ollama/gemma4",
    "embedding": "ollama/nomic-embed-text",
}


def test_without_a_selection_the_config_decides() -> None:
    assert _routes() == UNTOUCHED
    assert resolve_route("coding", CONFIG).origin == "config"


# ── The matrix: every source × every scope ───────────────────────────────────

SCOPES: dict[str, tuple[Selection, dict[str, str]]] = {
    "one purpose": (Selection("flags", {"review": "opus"}), {"review": "claude/opus"}),
    "embedding, by name": (
        Selection("flags", {"embedding": "gpu"}),
        {"embedding": "gpu/vectors"},
    ),
    "a model": (
        Selection("flags", model="opus"),
        dict.fromkeys(GENERATION_PURPOSES, "claude/opus"),
    ),
    "a provider": (
        Selection("flags", provider="gpu"),
        {**dict.fromkeys(GENERATION_PURPOSES, "gpu/big"), "review": "gpu/huge"},
    ),
    "a profile": (
        Selection("flags", profile="mixed"),
        {"review": "claude/opus", "fast": "ollama/small"},
    ),
    "a profile with embeddings": (
        Selection("flags", profile="vectors"),
        {"embedding": "gpu/vectors"},
    ),
}
ORIGINS = {
    "flags": ("-m", "--provider", "--profile"),
    "env": ("DEVTOOL_MODEL", "DEVTOOL_PROVIDER", "DEVTOOL_PROFILE"),
    "repo": ("devtool use, this repository",) * 3,
    "global": ("devtool use, global",) * 3,
}


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize(("selection", "moved"), SCOPES.values(), ids=SCOPES)
def test_every_source_and_scope(
    source: Source, selection: Selection, moved: dict[str, str]
) -> None:
    selection = _from(source, selection)
    assert _routes(selection) == {**UNTOUCHED, **moved}
    for purpose in PURPOSES:
        origin = resolve_route(purpose, CONFIG, [selection]).origin
        by_model, by_provider, by_profile = ORIGINS[source]
        expected = by_provider if selection.provider else by_model
        if selection.profile:
            in_use = source in ("repo", "global")
            expected = by_profile if in_use else f"{by_profile} {selection.profile}"
        if purpose not in moved:
            expected = "config"
        assert origin == expected


@pytest.mark.parametrize(("strong", "weak"), list(combinations(SOURCES, 2)))
def test_the_stronger_source_wins_for_each_purpose(
    strong: Source, weak: Source
) -> None:
    """Whatever its scope is: a profile in a flag beats a model in a variable."""
    selections = [
        Selection(strong, profile="mixed"),
        _from(weak, Selection("flags", {"review": "weak", "coding": "weak"})),
    ]
    assert _routes(*selections) == {
        **UNTOUCHED,
        "review": "claude/opus",  # both name it
        "fast": "ollama/small",
        "coding": "ollama/weak",  # only the weaker one does
    }


def test_all_sources_together() -> None:
    selections = [
        Selection("flags", {"fast": "flag"}),
        Selection("env", {"fast": "env", "review": "env"}),
        _save(Selection("repo", {"fast": "repo", "review": "repo", "default": "repo"})),
        _save(Selection("global", dict.fromkeys(GENERATION_PURPOSES, "global"))),
    ]
    assert _routes(*selections) == {
        "fast": "ollama/flag",
        "review": "ollama/env",
        "default": "ollama/repo",
        "coding": "ollama/global",
        "embedding": "ollama/nomic-embed-text",
    }


def test_the_order_within_a_source() -> None:
    everything = Selection("flags", {"fast": "a"}, "b", "gpu", "mixed")
    assert _routes(everything)["fast"] == "ollama/a"
    assert _routes(everything)["review"] == "ollama/b"
    without_model = replace(everything, model="")
    assert _routes(without_model)["review"] == "gpu/huge"
    without_provider = replace(without_model, provider="")
    assert _routes(without_provider)["review"] == "claude/opus"
    assert _routes(without_provider)["coding"] == "ollama/coder"


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize(
    "selection",
    [
        Selection("flags", model="gpu/x"),
        Selection("flags", model="gpu"),
        Selection("flags", provider="gpu"),
        Selection("flags", profile="mixed"),
        Selection("flags", {"default": "gpu", "review": "gpu"}),
    ],
)
def test_embeddings_never_move_by_accident(
    source: Source, selection: Selection
) -> None:
    """Even to a provider that could do them: the index would not match any more."""
    route = resolve_route("embedding", CONFIG, [_from(source, selection)])
    assert (route.label, route.origin) == ("ollama/nomic-embed-text", "config")


def test_the_active_profile_of_the_config() -> None:
    config = replace(CONFIG, profile="mixed", models={"review": "a", "coding": "b"})
    assert _routes(config=config) == {
        **UNTOUCHED,
        "review": "claude/opus",
        "fast": "ollama/small",
        "coding": "ollama/b",
    }
    assert _routes(Selection("env", profile="vectors"), config=config) == {
        **_routes(config=config),
        "embedding": "gpu/vectors",
    }


@pytest.mark.parametrize(
    ("selection", "message"),
    [
        (Selection("flags", provider="gpt"), "The provider 'gpt' is not defined"),
        (Selection("flags", profile="fast"), "The profile 'fast' is not defined"),
        (Selection("flags", model="mixed"), "mixed is a profile, not a model"),
        (Selection("flags", provider="claude"), "claude has no model for the purpose"),
    ],
)
def test_names_that_lead_nowhere(selection: Selection, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        resolve_route("review", CONFIG, [selection])


@pytest.mark.parametrize(
    ("source", "undo"),
    [
        ("flags", None),
        ("env", "This choice comes from a DEVTOOL_… variable."),
        ("repo", "To forget this choice: `devtool use --reset --here`."),
        ("global", "To forget this choice: `devtool use --reset`."),
    ],
)
def test_an_error_about_an_earlier_choice_says_how_to_undo_it(
    source: Source, undo: str | None
) -> None:
    hint = "Yours: mixed, vectors. Add others under [profiles.<name>] in .devtool.toml."
    with pytest.raises(ConfigError) as caught:
        resolve_route("review", CONFIG, [Selection(source, profile="gone")])
    assert caught.value.hint == (f"{hint} {undo}" if undo else hint)


@pytest.mark.parametrize(
    ("source", "undo"),
    [
        ("flags", ""),
        ("env", "This choice comes from a DEVTOOL_… variable."),
        ("repo", "To forget this choice: `devtool use --reset --here`."),
        ("global", "To forget this choice: `devtool use --reset`."),
    ],
)
@pytest.mark.parametrize(
    "privacy", [PrivacyConfig(), PrivacyConfig(local_only_by="x.toml")]
)
def test_so_does_a_refusal(source: Source, undo: str, privacy: PrivacyConfig) -> None:
    """The rules may have changed since."""
    config = replace(CONFIG, privacy=privacy)
    route = resolve_route("fast", config, [_from(source, CLOUD)])
    with pytest.raises(PolicyError) as caught:
        check_route(route, config)
    assert undo in caught.value.hint
    assert ("devtool use --reset" in caught.value.hint) == (source in SAVED)


# ── What `devtool use` remembers ─────────────────────────────────────────────

GPU = RouteConfig("gpu")
BEFORE = Selection("global", {"review": "opus"}, GPU)


@pytest.mark.parametrize(
    ("asked", "remembered"),
    [
        (
            Selection("global", {"fast": "b"}),
            Selection(
                "global", {"review": "opus", "fast": RouteConfig("ollama", "b")}, GPU
            ),
        ),
        (
            Selection("global", {"review": "gpu"}),
            Selection("global", {"review": GPU}, GPU),
        ),
        (Selection("global", model="opus"), Selection("global", model="opus")),
        (
            Selection("global", model="gpu/x"),
            Selection("global", model=RouteConfig("gpu", "x")),
        ),
        (
            Selection("global", model="org/x"),
            Selection("global", model=RouteConfig("ollama", "org/x")),
        ),
        (
            Selection("global", model="default"),
            Selection("global", model=RouteConfig("ollama", "default")),
        ),
        (
            Selection("global", model="groq"),
            Selection("global", model=RouteConfig("groq")),
        ),
        (Selection("global", model="mixed"), Selection("global", profile="mixed")),
        (
            Selection("global", {"fast": "claude/b"}, "mixed"),
            Selection("global", {"fast": RouteConfig("claude", "b")}, profile="mixed"),
        ),
    ],
)
def test_amend(asked: Selection, remembered: Selection) -> None:
    """A name replaces the whole choice, and ``purpose=model`` only one part of it."""
    assert amend(BEFORE, asked, CONFIG) == remembered


@pytest.mark.parametrize(
    ("name", "embedding"),
    [
        ("claude", "gpu/other"),
        ("opus", "gpu/other"),
        ("x", "gpu/other"),
        ("mixed", "gpu/other"),
        ("vectors", "gpu/vectors"),
    ],
)
def test_the_model_for_embeddings_is_kept(name: str, embedding: str) -> None:
    """Unless it is named, or in the new profile: the index would not match any more."""
    before = _save(Selection("repo", {"embedding": "gpu/other", "fast": "x"}))
    chosen = amend(before, Selection("repo", model=name), CONFIG)
    assert set(chosen.models) <= {"embedding"}
    assert resolve_route("embedding", CONFIG, [chosen]).label == embedding
    chosen = amend(before, Selection("repo", {"embedding": "y"}, name), CONFIG)
    assert resolve_route("embedding", CONFIG, [chosen]).label == "ollama/y"


@pytest.mark.parametrize(
    ("name", "embedding"),
    [
        ("x", "gpu/vectors"),
        ("opus", "gpu/vectors"),
        ("mixed", "gpu/vectors"),
        ("other", "ollama/bge"),
    ],
)
def test_so_is_the_one_that_a_profile_chose(name: str, embedding: str) -> None:
    config = replace(
        CONFIG, profiles={**CONFIG.profiles, "other": {"embedding": "bge"}}
    )
    before = Selection("global", profile="vectors")
    chosen = amend(before, Selection("global", model=name), config)
    assert resolve_route("embedding", config, [chosen]).label == embedding
    chosen = amend(before, Selection("global", {"embedding": "y"}, name), config)
    assert resolve_route("embedding", config, [chosen]).label == "ollama/y"
    gone = Selection("global", profile="gone")  # nobody knows what it had
    assert not amend(gone, Selection("global", model="x"), config).models


def test_an_alias_for_embeddings_stays_an_alias() -> None:
    config = replace(
        CONFIG,
        aliases={**CONFIG.aliases, "vec": "gpu/a"},
        profiles={"p": {"embedding": "vec"}},
    )
    asked = Selection("global", model="x")
    chosen = amend(Selection("global", profile="p"), asked, config)
    assert chosen.models == {"embedding": "vec"}
    later = replace(config, aliases={})  # it is not a model of that name now
    assert amend(chosen, asked, later).models == {"embedding": "vec"}


@pytest.mark.parametrize(
    ("asked", "lost"),
    [
        (Selection("global", model="gpu"), "The provider 'gpu' is not defined."),
        (Selection("global", model="gpu/x"), "The provider 'gpu' is not defined."),
        (Selection("global", {"fast": "gpu"}), "The provider 'gpu' is not defined."),
        (Selection("global", {"fast": "gpu/x"}), "The provider 'gpu' is not defined."),
        (Selection("global", model="opus"), "The alias 'opus' is not defined."),
        (Selection("global", {"fast": "opus"}), "The alias 'opus' is not defined."),
        (Selection("global", model="mixed"), "The profile 'mixed' is not defined."),
    ],
)
def test_a_choice_never_changes_its_meaning(asked: Selection, lost: str) -> None:
    """Otherwise ``gpu/x`` would become a model of the default provider: in the cloud."""
    providers = {"claude": CONFIG.providers["claude"]}
    later = Config(providers, "claude", privacy=PrivacyConfig(allow_cloud=True))
    with pytest.raises(ConfigError) as caught:
        resolve_route("fast", later, [_save(asked)])
    assert caught.value.message == lost
    assert "`devtool use --reset`" in caught.value.hint


def test_a_plain_model_stays_with_its_provider() -> None:
    chosen = _save(Selection("global", {"review": "org/y"}, "x"))
    later = replace(CONFIG, default_provider="claude")
    assert resolve_route("fast", later, [chosen]).label == "ollama/x"
    assert resolve_route("review", later, [chosen]).label == "ollama/org/y"


def test_find_covered() -> None:
    assert find_covered(Selection("global"), CONFIG) == []
    assert find_covered(Selection("global", model="a"), CONFIG) == [
        *GENERATION_PURPOSES
    ]
    assert find_covered(Selection("global", profile="mixed"), CONFIG) == [
        "fast",
        "review",
    ]
    assert find_covered(Selection("global", {"embedding": "a"}), CONFIG) == [
        "embedding"
    ]


@pytest.mark.parametrize("name", ["best", "team", "server"])
def test_a_name_that_only_a_project_defines(name: str) -> None:
    here = replace(
        CONFIG,
        aliases={"best": "ollama/x"},
        profiles={"team": {}},
        providers={**CONFIG.providers, "server": CONFIG.providers["gpu"]},
    )
    asked = [Selection("global", model=name), Selection("global", {"review": name})]
    if name == "server":
        asked.append(Selection("global", model="server/x"))
    for selection in asked:
        with pytest.raises(ConfigError, match=f"Only .* this project defines {name}"):
            refuse_foreign_names(selection, CONFIG, here)
        refuse_foreign_names(selection, here, here)
    refuse_foreign_names(Selection("global", {"fast": "gpu/x"}, "opus"), CONFIG, here)


# ── What the privacy rules allow ─────────────────────────────────────────────

PRIVACY = {
    "by default": (PrivacyConfig(), True, False),
    "with consent": (PrivacyConfig(allow_cloud=True), True, True),
    "cloud-allowed": (PrivacyConfig(mode="cloud-allowed"), True, True),
    "local-only": (PrivacyConfig("local-only", True, "client.toml"), False, False),
    "forbidden by a project": (
        PrivacyConfig("cloud-allowed", True, cloud_forbidden_by="client.toml"),
        True,
        False,
    ),
}


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("purpose", PURPOSES)
@pytest.mark.parametrize(("privacy", "lan", "cloud"), PRIVACY.values(), ids=PRIVACY)
def test_where_the_work_may_go(
    privacy: PrivacyConfig, lan: bool, cloud: bool, purpose: str, source: Source
) -> None:
    """No selection is stronger than the rules, whichever way it was made."""
    config = replace(CONFIG, privacy=privacy)
    check_route(resolve_route(purpose, config), config)  # this machine: always
    cloud = cloud and purpose != "embedding"
    for selection, allowed in ((LAN, lan), (CLOUD, cloud)):
        route = resolve_route(purpose, config, [_from(source, selection)])
        if allowed:
            check_route(route, config)
        else:
            with pytest.raises(PolicyError) as caught:
                check_route(route, config)
            assert route.label in caught.value.message
            if privacy.local_only_by or privacy.cloud_forbidden_by:
                assert "client.toml" in caught.value.message


def test_a_gateway_may_forward_so_it_counts_as_cloud() -> None:
    route = resolve_route("fast", Config(), [Selection("env", model="privaite/x")])
    with pytest.raises(CloudConsentRequired) as caught:
        check_route(route, Config())
    assert caught.value.message == (
        "privaite/x may be in the cloud, because privaite is a gateway."
    )
    assert "If privaite only uses models on your own machines, set" in caught.value.hint


@pytest.mark.parametrize("provider", ["ollama", "ollama-openai", "gpu", "box"])
def test_a_model_that_ollama_runs_in_its_cloud(provider: str) -> None:
    """The server is here, but it passes the work on."""
    name = f"{provider}/kimi:cloud"
    box = ProviderConfig("box", "ollama", "http://box:11434", declared_locality="lan")
    providers = {**CONFIG.providers, "box": box}
    config = Config(providers, default_provider="gpu")
    route = resolve_route("fast", config, [Selection("flags", model=name)])
    assert (route.locality, route.host) == ("cloud", "ollama.com")
    with pytest.raises(CloudConsentRequired) as caught:
        check_route(route, config)
    assert caught.value.message == (
        f"{name} is in the cloud: your code would go to ollama.com."
    )
    assert caught.value.hint == (
        "To allow it, add --allow-cloud for this run, or set allow_cloud = true under "
        "[privacy] in your own config."
    )
    check_route(route, replace(config, privacy=PrivacyConfig(allow_cloud=True)))
    strict = PrivacyConfig("local-only", True, "client.toml")
    with pytest.raises(PolicyError, match="client.toml allows only models on this"):
        check_route(route, replace(config, privacy=strict))
    allowed = replace(config, privacy=PrivacyConfig(allow_cloud=True))
    route = resolve_route(
        "embedding", allowed, [Selection("flags", {"embedding": name})]
    )
    with pytest.raises(PolicyError, match="computes embeddings only on this machine"):
        check_route(route, allowed)


def test_a_place_that_only_the_config_knows_is_explained() -> None:
    tunnel = ProviderConfig(
        "tunnel", "openai_compat", "http://localhost:1/v1", declared_locality="cloud"
    )
    config = Config(providers={"tunnel": tunnel})
    route = resolve_route("fast", config, [Selection("flags", model="tunnel/x")])
    with pytest.raises(CloudConsentRequired) as caught:
        check_route(route, config)
    assert caught.value.message == (
        "tunnel/x is in the cloud: your code would go to localhost, which counts as "
        "cloud in your config."
    )


@pytest.mark.parametrize(
    ("ollama", "privacy", "url", "purpose", "expected"),
    [
        (
            "http://localhost:11434",
            PrivacyConfig(local_only_by="client.toml"),
            "http://10.0.0.5",
            "fast",
            "Choose a model on this machine, with -m fast=ollama/<model> or `devtool use "
            "fast=ollama/<model>`.",
        ),
        (  # there, that would not help either
            "http://10.0.0.5:11434",
            PrivacyConfig(local_only_by="client.toml"),
            "http://gpu.example.com",
            "fast",
            "Choose a model on this machine, with -m fast=<provider>/<model> or `devtool "
            "use fast=<provider>/<model>`. If gpu.example.com is this machine, set "
            'locality = "local" under [providers.gpu] in your own config.',
        ),
        (
            "http://localhost:11434",
            PrivacyConfig(allow_cloud=True, cloud_forbidden_by="client.toml"),
            "http://gpu.example.com",
            "fast",
            "Choose a model on this machine, with -m fast=ollama/<model> or `devtool use "
            "fast=ollama/<model>`. If gpu.example.com is your own server, set locality = "
            '"lan" under [providers.gpu] in your own config.',
        ),
        (
            "http://localhost:11434",
            PrivacyConfig(allow_cloud=True),
            "http://gpu.example.com",
            "embedding",
            "Choose a model on this machine, with -m embedding=ollama/<model> or `devtool "
            "use embedding=ollama/<model>`. If gpu.example.com is your own server, set "
            'locality = "lan" under [providers.gpu] in your own config.',
        ),
        (
            "http://localhost:11434",
            PrivacyConfig(),
            "http://gpu.example.com",
            "fast",
            "To allow it, add --allow-cloud for this run, or set allow_cloud = true under "
            "[privacy] in your own config. If "
            'gpu.example.com is your own server, set locality = "lan" under '
            "[providers.gpu] in your own config.",
        ),
    ],
)
def test_a_refusal_says_what_helps(
    ollama: str, privacy: PrivacyConfig, url: str, purpose: str, expected: str
) -> None:
    config = Config(
        providers={
            "ollama": ProviderConfig("ollama", "ollama", ollama),
            "gpu": ProviderConfig("gpu", "ollama", url),
        },
        privacy=privacy,
    )
    route = resolve_route(purpose, config, [Selection("flags", {purpose: "gpu/m"})])
    with pytest.raises(PolicyError) as caught:
        check_route(route, config)
    assert caught.value.hint == expected


def test_a_model_name_with_a_slash_can_look_like_a_provider() -> None:
    """Several providers have a model called ``openai/gpt-oss-20b``."""
    config = replace(CONFIG, default_provider="gpu", privacy=PrivacyConfig())
    flags = Selection("flags", model="openai/gpt-oss-20b")
    with pytest.raises(CloudConsentRequired) as caught:
        check_route(resolve_route("fast", config, [flags]), config)
    expected = "If you meant a model of gpu, write gpu/openai/gpt-oss-20b."
    assert expected in caught.value.hint
    mine = replace(config, providers={**CONFIG.providers, "openai": PRESETS["openai"]})
    with pytest.raises(CloudConsentRequired) as caught:
        check_route(resolve_route("fast", mine, [flags]), mine)
    assert "If you meant" not in caught.value.hint  # it is a provider that I declared


def test_the_consent_error_explains_an_accident() -> None:
    """``mistral`` is a vendor for devtool, and a model that many people have."""
    route = resolve_route("fast", Config(), [Selection("env", model="mistral/x")])
    with pytest.raises(CloudConsentRequired) as caught:
        check_route(route, Config())
    assert "your code would go to api.mistral.ai" in caught.value.message
    assert "allow_cloud = true" in caught.value.hint
    assert "write ollama/mistral/x." in caught.value.hint
    assert "locality" not in caught.value.hint  # everybody knows where that is
    with pytest.raises(ConfigError) as error:
        resolve_route("fast", Config(), [Selection("env", model="mistral")])
    assert "write ollama/mistral" in error.value.hint


# ── Options ──────────────────────────────────────────────────────────────────


def test_options_are_merged_field_by_field() -> None:
    gpu = replace(
        CONFIG.providers["gpu"],
        options=GenerationOptions(temperature=0.1, max_output_tokens=1),
    )
    config = replace(
        CONFIG,
        providers={"gpu": gpu},
        options={"review": GenerationOptions(context_window=1000)},
        model_options={
            "gpu/huge": GenerationOptions(context_window=7, max_output_tokens=2)
        },
    )
    selection = [Selection("flags", provider="gpu")]
    review = resolve_route("review", config, selection).options
    assert review == GenerationOptions(
        context_window=1000, max_output_tokens=2, temperature=0.1
    )
    fast = resolve_route("fast", config, selection).options
    assert fast == GenerationOptions(max_output_tokens=1, temperature=0.1)
    gpu = replace(gpu, type="ollama", models={"fast": "small"})
    config = replace(config, providers={"gpu": gpu})
    fast = resolve_route("fast", config, selection).options
    assert fast == GenerationOptions(
        context_window=4096, max_output_tokens=1, temperature=0.1
    )


@pytest.mark.parametrize(
    ("provider", "purpose", "temperature", "limit"),
    [
        ("gpu", "review", 0.5, 9),
        ("gpu", "fast", 0.4, 7),  # these are not for this task
        ("ollama", "review", None, 9),
    ],
)
def test_the_options_of_a_task_at_one_provider(
    provider: str, purpose: str, temperature: float | None, limit: int
) -> None:
    """They win over those of the model and of the provider, but not over [options]."""
    gpu = replace(
        CONFIG.providers["gpu"],
        models={"default": "m"},
        options=GenerationOptions(temperature=0.3, max_output_tokens=7),
        purpose_options={
            "review": GenerationOptions(temperature=0.5, max_output_tokens=8)
        },
    )
    config = replace(
        CONFIG,
        providers={"gpu": gpu},
        options={"review": GenerationOptions(max_output_tokens=9)},
        model_options={"gpu/m": GenerationOptions(temperature=0.4)},
    )
    chosen = [Selection("flags", provider=provider)]
    options = resolve_route(purpose, config, chosen).options
    assert (options.temperature, options.max_output_tokens) == (temperature, limit)


@pytest.mark.parametrize(
    ("window", "limit", "asked"),
    [
        (4096, None, 2048),  # the built-in limit is 4096
        (4096, 2048, 2048),
        (4096, 2049, 2048),
        (16384, 12000, 8192),
        (4096, -1, -1),
        (None, 12000, 12000),
        (1, 10, 1),
    ],
)
def test_the_answer_may_take_half_of_the_window(
    window: int | None, limit: int | None, asked: int
) -> None:
    """vLLM refuses a request if its text and the longest answer do not fit together."""
    chosen = GenerationOptions(context_window=window, max_output_tokens=limit)
    config = replace(CONFIG, options={"coding": chosen})
    gpu = [Selection("flags", model="gpu/huge")]
    options = resolve_route("coding", config, gpu).options
    assert options == replace(chosen, max_output_tokens=asked)
    # Ollama has one window for both, and refuses nothing.
    ollama = [Selection("flags", model="ollama/a")]
    options = resolve_route("coding", config, ollama).options
    assert options.max_output_tokens == (limit or 4096)


def test_a_switch_keeps_the_budget_of_each_task() -> None:
    """Except for the context windows: those suit a model on this machine."""
    for purpose in GENERATION_PURPOSES:
        route = resolve_route(purpose, CONFIG, [Selection("flags", model="opus")])
        builtin = BUILTIN_OPTIONS[purpose]
        assert route.options == replace(builtin, context_window=None)
        local = resolve_route(purpose, CONFIG, [Selection("flags", model="ollama/a")])
        assert local.options == builtin
    assert resolve_route("embedding", CONFIG).options == GenerationOptions()


# ── Flags without effect ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("selection", "purposes", "unused"),
    [
        (Selection("flags"), ["fast"], []),
        (Selection("flags", model="a"), ["fast"], []),
        (Selection("flags", {"fast": "b"}, "a"), ["fast"], ["-m a"]),
        (Selection("flags", {"fast": "b"}, "a"), ["fast", "review"], []),
        (Selection("flags", {"review": "b"}), ["fast"], ["-m review=b"]),
        (Selection("flags", {}, "a", "gpu"), ["fast"], ["--provider gpu"]),
        (Selection("flags", {}, "a"), ["embedding"], ["-m a"]),
        (Selection("flags", profile="mixed"), ["coding"], ["--profile mixed"]),
        (
            Selection("flags", {"fast": "b"}, "a", "gpu", "mixed"),
            ["fast"],
            ["-m a", "--provider gpu", "--profile mixed"],
        ),
    ],
)
def test_find_unused(
    selection: Selection, purposes: list[str], unused: list[str]
) -> None:
    assert find_unused(selection, purposes, CONFIG) == unused


def test_an_inline_route_is_exact() -> None:
    config = replace(CONFIG, models={"fast": RouteConfig("gpu", "opus")})
    assert resolve_route("fast", config).label == "gpu/opus"
