"""Tests for the config format from before RFC 028: it must keep working."""

import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

from devtool.config.legacy import is_legacy
from devtool.config.loader import load_config
from devtool.config.model import PURPOSES, Config, PrivacyConfig, Selection
from devtool.config.references import config_route
from devtool.errors import ConfigError
from devtool.interfaces import GenerationOptions
from devtool.services.routing import resolve_route

OLD = "is in the old format. It still works; `devtool config migrate` converts it."


def _routes(config: Config) -> dict[str, str]:
    found = {}
    for purpose in PURPOSES:
        provider, model, _ = config_route(purpose, config)
        found[purpose] = f"{provider.type} {provider.base_url} {model}"
    return found


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[ollama]", True),
        ("[inference]", True),
        ("schema_version = 1\n[models]\nfast = 'x'", True),
        ("schema_version = 2\n[models]\nfast = 'mistral'", False),
        ("[models]\nfast = {endpoint = 'http://h', model = 'x'}", True),
        ("[models]\nfast = {model = 'x'}", True),
        ("[models]\nfast = 'mistral'", True),
        ("[models]\nfast = {provider = 'ollama', model = 'ENV:M'}", True),
        ("[models]\nfast = ''", True),
        # These mean the same in both formats, or make sense only in the new one.
        ("[models]\nfast = 'x'", False),
        ("[models]\nfast = 'ollama'", False),
        ("[models]\nfast = 'claude/x'", False),
        ("[models]\nfast = {provider = 'ollama', model = 'x'}", False),
        ("[models]\nfast = 'mistral'\n[options.fast]", False),
        ("[privacy]\nmode = 'local-only'", False),
        ("models = 1", False),
        ("", False),
    ],
)
def test_is_legacy(text: str, expected: bool) -> None:
    assert is_legacy(tomllib.loads(text)) is expected


# ── The examples that devtool shipped (.devtool.toml.example) ────────────────

EXAMPLE_1 = """
[inference.default]
provider = "ollama"
endpoint = "http://localhost:11434"
[ollama]
request_timeout = 300
show_thoughts = true
keep_alive = "10m"
index_backend = "faiss"
[models]
default   = "gemma3n:e4b"
coding    = "qwen3-coder:latest"
fast      = "qwen3.5:0.8b"
review    = "qwen3-coder:latest"
embedding = "nomic-embed-text:latest"
"""
EXAMPLE_2 = """
[inference.default]
provider = "ollama"
endpoint = "http://192.168.1.100:11434"
keep_alive = "10m"
[models]
default   = "gemma3n:e4b"
fast      = "qwen3.5:0.8b"
embedding = "nomic-embed-text:latest"
"""
EXAMPLE_3 = """
[inference.default]
provider = "openai"
endpoint = "http://localhost:8000"
api_key = "ENV:OPENAI_API_KEY"
[models]
default   = "meta-llama/Llama-2-7b-chat"
coding    = "meta-llama/CodeLlama-34b-Instruct"
fast      = "mistral-7b-instruct"
embedding = "sentence-transformers/all-minilm-l6-v2"
"""
EXAMPLE_4 = """
[inference.default]
provider = "openai"
endpoint = "https://api.openai.com/v1"
api_key = "ENV:OPENAI_API_KEY"
[inference.embedding]
provider = "ollama"
endpoint = "http://localhost:11434"
keep_alive = "10m"
[models]
default   = "gpt-4-turbo"
fast      = "gpt-3.5-turbo"
embedding = "nomic-embed-text:latest"
"""
RFC_017 = """
[inference.default]
provider = "ollama"
endpoint = "http://localhost:11434"
[models]
default = "gemma3n:e4b"
review = { provider = "ollama", endpoint = "http://ai-server.internal.corp:11434", model = "qwen3-coder:72b" }
"""


def _all(prefix: str, default: str, **others: str) -> dict[str, str]:
    routes = dict.fromkeys(PURPOSES, f"{prefix} {default}")
    routes["embedding"] = "ollama http://localhost:11434 nomic-embed-text"
    return {**routes, **others}


@pytest.mark.parametrize(
    ("text", "routes", "privacy"),
    [
        pytest.param(
            EXAMPLE_1,
            {
                "default": "ollama http://localhost:11434 gemma3n:e4b",
                "fast": "ollama http://localhost:11434 qwen3.5:0.8b",
                "coding": "ollama http://localhost:11434 qwen3-coder:latest",
                "review": "ollama http://localhost:11434 qwen3-coder:latest",
                "embedding": "ollama http://localhost:11434 nomic-embed-text:latest",
            },
            PrivacyConfig(),
            id="local ollama",
        ),
        pytest.param(
            EXAMPLE_2,
            _all(
                "ollama http://192.168.1.100:11434",
                "gemma3n:e4b",
                fast="ollama http://192.168.1.100:11434 qwen3.5:0.8b",
                embedding="ollama http://192.168.1.100:11434 nomic-embed-text:latest",
            ),
            PrivacyConfig(),
            id="remote ollama",
        ),
        pytest.param(
            EXAMPLE_3,
            _all(
                "openai_compat http://localhost:8000/v1",
                "meta-llama/Llama-2-7b-chat",
                coding="openai_compat http://localhost:8000/v1 "
                "meta-llama/CodeLlama-34b-Instruct",
                fast="openai_compat http://localhost:8000/v1 mistral-7b-instruct",
                embedding="openai_compat http://localhost:8000/v1 "
                "sentence-transformers/all-minilm-l6-v2",
            ),
            PrivacyConfig(),
            id="openai-compatible server",
        ),
        pytest.param(
            EXAMPLE_4,
            _all(
                "openai_compat https://api.openai.com/v1",
                "gpt-4-turbo",
                fast="openai_compat https://api.openai.com/v1 gpt-3.5-turbo",
                embedding="ollama http://localhost:11434 nomic-embed-text:latest",
            ),
            # Its author named the cloud endpoint: that was the consent.
            PrivacyConfig(allow_cloud=True),
            id="mixed providers",
        ),
        pytest.param(
            RFC_017,
            _all(
                "ollama http://localhost:11434",
                "gemma3n:e4b",
                review="ollama http://ai-server.internal.corp:11434 qwen3-coder:72b",
            ),
            PrivacyConfig(),
            id="review on a remote ollama",
        ),
    ],
)
def test_the_documented_setups_work_as_written(
    user_file: Path, text: str, routes: dict[str, str], privacy: PrivacyConfig
) -> None:
    user_file.write_text(text)
    config = load_config()
    assert _routes(config) == routes
    assert config.privacy == privacy
    assert config.warnings == (f"~/.devtool.toml {OLD}",)


@pytest.mark.parametrize(
    ("text", "server"),
    [
        ("[ollama]\nendpoint = 'http://10.0.0.5:1'", "ollama http://10.0.0.5:1"),
        (
            "[inference.default]\nprovider = 'openai'\nendpoint = 'http://10.0.0.5:1'",
            "openai_compat http://10.0.0.5:1/v1",
        ),
    ],
)
def test_what_is_not_listed_has_the_built_in_model(
    user_file: Path, text: str, server: str
) -> None:
    """A tiny model for commit messages must not do the reviews."""
    user_file.write_text(f"{text}\n[models]\nfast = 'tiny'")
    routes = _routes(load_config())
    del routes["embedding"]
    expected = dict.fromkeys(routes, f"{server} gemma4")
    assert routes == {**expected, "fast": f"{server} tiny"}


def test_an_empty_text_means_not_set(
    user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_file.write_text("""
[inference.default]
endpoint = ""
[ollama]
endpoint = "http://10.0.0.5:11434"
keep_alive = ""
[models]
default = "d"
fast = ""
review = { provider = "openai", endpoint = "http://10.0.0.6/v1", api_key = "", model = "r" }
""")
    config = load_config()
    ollama = "ollama http://10.0.0.5:11434"
    assert _routes(config) == {
        "default": f"{ollama} d",
        "fast": f"{ollama} d",
        "coding": f"{ollama} d",
        "review": "openai_compat http://10.0.0.6/v1 r",
        "embedding": f"{ollama} nomic-embed-text",
    }
    assert config.providers["ollama"].keep_alive == "10m"
    assert config.providers["10-0-0-6"].api_key == ""


def test_a_rule_is_never_left_out(user_file: Path) -> None:
    user_file.write_text("[ollama]\n[privacy]\nmode = ''")
    with pytest.raises(ConfigError, match="privacy.mode: It must be"):
        load_config()


@pytest.mark.parametrize(
    "text",
    [
        "[inference.embedding]\nendpoint = 'http://10.0.0.5:1'\nkeep_alive = '3h'",
        "[ollama]\nendpoint = 'http://10.0.0.5:1'\nkeep_alive = '3h'",
    ],
)
def test_embeddings_go_where_the_file_says(user_file: Path, text: str) -> None:
    """Even if it does not name their model."""
    user_file.write_text(f"""
[inference.default]
provider = "openai"
endpoint = "http://localhost:8000"
{text}
""")
    config = load_config()
    provider, model, _ = config_route("embedding", config)
    assert (provider.base_url, model) == ("http://10.0.0.5:1", "nomic-embed-text")
    assert provider.keep_alive == "3h"


def test_one_server_with_two_durations(user_file: Path) -> None:
    user_file.write_text("""
[inference.default]
keep_alive = "5m"
[inference.embedding]
keep_alive = "1h"
[models]
default = "d"
embedding = "e"
""")
    config = load_config()
    found = {p: config_route(p, config) for p in ("fast", "embedding")}
    assert [provider.keep_alive for provider, _, _ in found.values()] == ["5m", "1h"]
    assert {provider.base_url for provider, _, _ in found.values()} == {
        "http://localhost:11434"
    }


def test_a_model_in_a_variable_of_a_file_that_only_has_models(
    user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("M", "real")
    user_file.write_text("[models]\nfast = { provider = 'ollama', model = 'ENV:M' }")
    config = load_config()
    assert _routes(config)["fast"] == "ollama http://localhost:11434 real"
    assert config.warnings == (f"~/.devtool.toml {OLD}",)


@pytest.mark.parametrize("provider", ["ollama", "openai"])
@pytest.mark.parametrize("table", ["inference.default", "models.fast"])
@pytest.mark.parametrize("address", ["gpu:80", "http://[::1", "http://h:x", " ", "/v1"])
def test_a_variable_that_does_not_hold_an_address(
    user_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    table: str,
    address: str,
) -> None:
    monkeypatch.setenv("GPU_URL", address)
    user_file.write_text(
        f"[models]\ndefault = 'x'\n[{table}]\nprovider = '{provider}'\n"
        "endpoint = 'ENV:GPU_URL'\n"
        + ("model = 'x'\n" if table == "models.fast" else "")
    )
    with pytest.raises(ConfigError, match="GPU_URL does not hold an address") as caught:
        load_config()
    assert f"line 5, {table}.endpoint" in caught.value.message


@pytest.mark.parametrize(
    ("text", "allowed"),
    [
        ("fast = 'kimi:cloud'", True),
        ("fast = { model = 'gpt-oss:120b-cloud' }", True),
        ("embedding = 'vectors:cloud'", False),  # never allowed, so no reason to
        ("fast = 'kimi:7b'", False),
    ],
)
def test_the_cloud_of_ollama_still_works(
    user_file: Path, text: str, allowed: bool
) -> None:
    """Whoever wrote that name chose it, and there was no other question."""
    user_file.write_text(f"[ollama]\n[models]\n{text}")
    assert load_config().privacy.allow_cloud is allowed


def test_the_names_of_servers_tell_them_apart(user_file: Path) -> None:
    servers = {
        "http://10.0.0.5:11434": "ollama-10-0-0-5",
        "http://10.0.0.5:8080": "ollama-10-0-0-5-8080",
        "http://10.0.0.5": "ollama-10-0-0-5-2",
        "ENV:OLLAMA": "ollama-ollama",  # not the one of this machine
    }
    for number, (url, name) in enumerate(servers.items()):
        purposes = ("default", "fast", "coding", "review")
        routes = "".join(
            f"{purpose} = {{ endpoint = '{other}', model = 'x' }}\n"
            for purpose, other in zip(purposes, servers)
        )
        user_file.write_text(f"[models]\n{routes}")
        config = load_config()
        provider, _, _ = config_route(purposes[number], config)
        assert (provider.name, provider.base_url) == (name, url)


@pytest.mark.parametrize("host", ["ollama", "openai", "vllm", "groq", "box"])
def test_a_host_with_the_name_of_a_preset(user_file: Path, host: str) -> None:
    """In Docker, servers often have such names. It is not that vendor, or that server."""
    user_file.write_text(f"""
[inference.default]
provider = "openai"
endpoint = "http://{host}/v1"
[models]
fast = "a"
""")
    config = load_config()
    [name] = config.providers
    assert name == (host if host == "box" else f"openai-{host}")
    routes = _routes(config)
    assert routes["fast"] == f"openai_compat http://{host}/v1 a"
    assert routes["review"] == f"openai_compat http://{host}/v1 gemma4"
    assert routes["embedding"] == "ollama http://localhost:11434 nomic-embed-text"


def test_a_server_that_people_run_themselves_is_not_the_cloud(user_file: Path) -> None:
    """Its name alone cannot tell, and an Ollama server is seldom someone else's."""
    user_file.write_text(RFC_017)
    provider, _, _ = config_route("review", load_config())
    assert (provider.locality, provider.keep_alive) == ("lan", "10m")
    user_file.write_text("[ollama]\nendpoint = 'https://ollama.com'")
    config = load_config()
    assert config_route("review", config)[0].locality == "cloud"
    assert config.privacy.allow_cloud


# ── Every old setting ────────────────────────────────────────────────────────


def test_the_settings_of_ollama(user_file: Path) -> None:
    user_file.write_text("""
[ollama]
endpoint = "http://gpu.lan:11434/"
request_timeout = "900"
show_thoughts = false
index_backend = "linear"
keep_alive = -1
num_ctx = 1
num_ctx_fast = 2
num_ctx_coding = 3
num_ctx_review = 4
num_predict_default = 5
num_predict_fast = -1
num_predict_coding = 7
num_predict_review = "8"
""")
    config = load_config()
    assert config.options == {}
    assert config.providers["ollama"].purpose_options == {
        "default": GenerationOptions(context_window=1, max_output_tokens=5),
        "fast": GenerationOptions(context_window=2, max_output_tokens=-1),
        "coding": GenerationOptions(context_window=3, max_output_tokens=7),
        "review": GenerationOptions(context_window=4, max_output_tokens=8),
    }
    assert (config.request_timeout, config.show_thoughts) == (900, False)
    assert config.index_backend == "linear"
    assert config.providers["ollama"].keep_alive == -1
    assert set(_routes(config).values()) == {
        "ollama http://gpu.lan:11434 gemma4",
        "ollama http://gpu.lan:11434 nomic-embed-text",
    }


def test_misplaced_settings_count_now(user_file: Path) -> None:
    """The old example put them there, and the old loader never read them."""
    user_file.write_text("""
[inference]
request_timeout = 900
show_thoughts = false
index_backend = "linear"
[inference.default]
keep_alive = "1h"
""")
    config = load_config()
    assert (config.request_timeout, config.show_thoughts) == (900, False)
    assert config.index_backend == "linear"
    assert config.providers["ollama"].keep_alive == "1h"


def test_the_section_that_was_read_wins_over_misplaced_settings(
    user_file: Path,
) -> None:
    user_file.write_text("""
[inference]
request_timeout = 900
[inference.default]
endpoint = "http://a.lan:1"
keep_alive = "1h"
[ollama]
request_timeout = 5
endpoint = "http://b.lan:2"
keep_alive = "2h"
""")
    config = load_config()
    assert config.request_timeout == 5
    ollama = config.providers["ollama"]
    assert (ollama.base_url, ollama.keep_alive) == ("http://b.lan:2", "2h")


def test_routes_to_several_servers(user_file: Path) -> None:
    user_file.write_text("""
[inference.default]
endpoint = "http://localhost:11434"
[models]
default = "small"
fast = { model = "tiny" }
coding = { provider = "openai", endpoint = "http://localhost:8000/v1/", api_key = "ENV:A", model = "a" }
review = { provider = "openai", endpoint = "http://localhost:8000", api_key = "ENV:B", model = "b" }
embedding = { endpoint = "http://10.0.0.9:11434", model = "embed" }
""")
    config = load_config()
    keys = {name: provider.api_key for name, provider in config.providers.items()}
    assert keys == {
        "ollama": "",
        "localhost-8000": "ENV:A",
        "localhost-8000-2": "ENV:B",
        "ollama-10-0-0-9": "",
    }
    assert _routes(config) == {
        "default": "ollama http://localhost:11434 small",
        "fast": "ollama http://localhost:11434 tiny",
        "coding": "openai_compat http://localhost:8000/v1 a",
        "review": "openai_compat http://localhost:8000/v1 b",
        "embedding": "ollama http://10.0.0.9:11434 embed",
    }


def test_a_default_model_elsewhere_serves_every_task(user_file: Path) -> None:
    user_file.write_text("""
[models]
default = { provider = "openai", endpoint = "http://localhost:8000", model = "big" }
fast = { model = "tiny" }
""")
    routes = _routes(load_config())
    assert routes["review"] == routes["coding"] == routes["default"]
    assert routes["default"] == "openai_compat http://localhost:8000/v1 big"
    assert routes["fast"] == "ollama http://localhost:11434 tiny"


@pytest.mark.parametrize(
    ("endpoint", "root"),
    [
        ("http://localhost:8000", "http://localhost:8000/v1"),
        ("http://localhost:8000/v1/", "http://localhost:8000/v1"),
        ("https://api.groq.com/openai", "https://api.groq.com/openai/v1"),
        ("https://h/v1beta/openai", "https://h/v1beta/openai"),
    ],
)
def test_v1_is_added_once(user_file: Path, endpoint: str, root: str) -> None:
    """The old client always added it, so the documented ``…/v1`` could not work."""
    user_file.write_text(
        f"[inference.default]\nprovider = 'openai'\nendpoint = '{endpoint}'"
    )
    [provider] = load_config().providers.values()
    assert provider.base_url == root


def test_an_endpoint_in_a_variable(
    user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_file.write_text("[inference.default]\nendpoint = 'ENV:OLLAMA_URL'")
    monkeypatch.setenv("OLLAMA_URL", "http://gpu.lan:11434")
    assert _routes(load_config())["fast"] == "ollama http://gpu.lan:11434 gemma4"


def test_variables_have_the_same_meaning_as_what_they_hold(
    user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_file.write_text("""
[models.review]
provider = "openai"
endpoint = "ENV:THE_URL"
model = "ENV:THE_MODEL"
""")
    monkeypatch.setenv("THE_URL", "http://localhost:8000/api")
    with pytest.raises(ConfigError, match="review.model: The variable THE_MODEL is n"):
        load_config()
    monkeypatch.setenv("THE_MODEL", "big")
    config = load_config()
    assert _routes(config)["review"] == "openai_compat http://localhost:8000/api/v1 big"
    monkeypatch.setenv("THE_URL", "https://api.example.com/v1")
    config = load_config()
    assert _routes(config)["review"] == "openai_compat https://api.example.com/v1 big"
    assert config.privacy.allow_cloud


def test_old_consent_does_not_beat_local_only(user_file: Path) -> None:
    user_file.write_text(EXAMPLE_4 + "[privacy]\nmode = 'local-only'")
    config = load_config()
    assert not config.privacy.cloud_allowed
    assert config.privacy.local_only_by == "~/.devtool.toml"


# ── Mistakes in an old file ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[ollama]\nrequest_timeout = 'soon'", "line 2, ollama.request_timeout: It"),
        ("[ollama]\nnum_ctx_fast = 0", "ollama.num_ctx_fast: It must be a whole"),
        ("[ollama]\nnum_predict_fast = true", "or -1 for no limit"),
        ("[ollama]\nendpoint = 'gpu:11434'", "ollama.endpoint: It must be an address"),
        ("[ollama]\nendpoint = 'http://h/v1'", "does not end in /v1"),
        ("[inference.default]\nprovider = 'azure'", '"ollama" or "openai"'),
        ("[inference.default]\nprovider = 'openai'", "openai needs an endpoint"),
        ("[models]\nfast = {provider = 'openai', endpoint = 'http://h'}", "a model"),
        ("[models]\nfast = {endpoint = 1}", "models.fast.endpoint: It must be"),
        ("[ollama]\n[models]\nfast = 1", "models.fast: It must be a text"),
        ("ollama = 1", "ollama: It must be a table"),
        ("[ollama]\n[providers.x]\ntype = 'ollama'", "[ollama] is in the old format"),
    ],
)
def test_mistakes_stop_the_command(user_file: Path, text: str, message: str) -> None:
    user_file.write_text(text)
    with pytest.raises(ConfigError) as caught:
        load_config()
    assert message in caught.value.message


def test_what_the_old_loader_ignored_is_only_reported(user_file: Path) -> None:
    """Such a file works today, so it must not stop working. RFC 017 has one."""
    user_file.write_text("""
[ollama]
modle = "x"
[models]
architecture = { provider = "openai", endpoint = "http://h" }
[models.fast]
model = "tiny"
temperature = 1
""")
    config = load_config()
    assert _routes(config)["fast"] == "ollama http://localhost:11434 tiny"
    assert config.warnings == (
        "~/.devtool.toml, line 3: ollama.modle is ignored. There is no such setting.",
        "~/.devtool.toml, line 5: models.architecture is ignored. "
        "There is no such setting.",
        "~/.devtool.toml, line 8: models.fast.temperature is ignored. "
        "There is no such setting.",
        f"~/.devtool.toml {OLD}",
    )


def test_only_ollama_had_an_output_limit(user_file: Path) -> None:
    """Without one, a long answer of another server is still complete."""
    user_file.write_text(EXAMPLE_4 + 'review = { provider = "ollama", model = "x" }')
    config = load_config()
    limits = {
        purpose: resolve_route(purpose, config).options.max_output_tokens
        for purpose in ("default", "fast", "review")
    }
    assert limits == {"default": -1, "fast": -1, "review": 4096}


# The table that the README of 0.1.0-alpha3 showed, with one other value.
LIMITS = """
[ollama]
num_ctx = 8192
num_ctx_fast = 4096
num_ctx_coding = 32768
num_ctx_review = 12288
num_predict_default = 4096
num_predict_fast = 512
num_predict_coding = 4096
num_predict_review = 4096
"""
SERVER = '{ provider = "openai", endpoint = "http://localhost:8000", model = "m" }'


def test_the_limits_of_ollama_are_not_for_other_servers(user_file: Path) -> None:
    """They got the whole text and no limit. Now they decide about the window."""
    user_file.write_text(f"{LIMITS}[models]\nfast = 'tiny'\ncoding = {SERVER}")
    config = load_config()
    coding = resolve_route("coding", config).options
    assert (coding.context_window, coding.max_output_tokens) == (None, -1)

    def switch(model: str, purpose: str) -> tuple[int | None, int | None]:
        chosen = [Selection("flags", model=model)]
        options = resolve_route(purpose, config, chosen).options
        return options.context_window, options.max_output_tokens

    assert switch("ollama/other", "coding") == (32768, 4096)
    assert switch("ollama/other", "fast") == (4096, 512)
    for purpose in ("coding", "fast"):  # the adapter knows the usual limit
        assert switch("anthropic", purpose) == (None, -1)


@pytest.mark.parametrize(
    ("models", "limited"),
    [
        ("fast = 'tiny'", ["ollama"]),
        (f"coding = {SERVER}", ["ollama"]),
        (
            "fast = { endpoint = 'http://10.0.0.5:11434' }",
            ["ollama", "ollama-10-0-0-5"],
        ),
    ],
)
def test_every_ollama_server_has_the_limits(
    user_file: Path, models: str, limited: list[str]
) -> None:
    user_file.write_text(f"{LIMITS}[models]\n{models}")
    providers = load_config().providers
    wide = {"coding": GenerationOptions(context_window=32768)}  # the rest is built-in
    found = {name: provider.purpose_options for name, provider in providers.items()}
    assert {name: o for name, o in found.items() if o} == dict.fromkeys(limited, wide)


def test_only_an_openai_server_and_the_limits_of_ollama(user_file: Path) -> None:
    """The limits count as soon as Ollama does some work."""
    default = 'provider = "openai"\nendpoint = "http://localhost:8000"'
    user_file.write_text(f"{LIMITS}[inference.default]\n{default}")
    config = load_config()
    assert resolve_route("coding", config).options.context_window is None
    chosen = [Selection("flags", model="ollama/a")]
    assert resolve_route("coding", config, chosen).options.context_window == 32768


# ── The old file of a project ────────────────────────────────────────────────


def test_the_old_limits_of_a_project_count(project: Path, user_file: Path) -> None:
    """Even those that are built-in: they replaced what the user's file said."""
    user_file.write_text("[ollama]\nnum_ctx_review = 99")
    (project / ".devtool.toml").write_text(LIMITS)
    config = load_config()
    route = resolve_route("review", config)
    assert route.options.context_window == 12288
    assert route.options.max_output_tokens == 4096


def test_an_old_project_file_still_chooses_all_models(
    project: Path, user_file: Path
) -> None:
    """It replaced the user's file. The models it does not list had its default one."""
    user_file.write_text("[models]\nreview = 'mine'\nembedding = 'mine'")
    (project / ".devtool.toml").write_text(
        "[inference.default]\nendpoint = 'http://localhost:11434'\n"
        "[models]\ndefault = 'theirs'\nfast = 'tiny'"
    )
    config = load_config()
    assert _routes(config) == {
        "default": "ollama http://localhost:11434 theirs",
        "fast": "ollama http://localhost:11434 tiny",
        "coding": "ollama http://localhost:11434 theirs",
        "review": "ollama http://localhost:11434 theirs",
        "embedding": "ollama http://localhost:11434 mine",
    }
    assert config.warnings == (f".devtool.toml {OLD}",)


def test_an_old_project_file_without_a_model_for_embeddings(
    project: Path, user_file: Path
) -> None:
    """A chat server seldom has one, so they do not move there."""
    text = """
[inference.default]
provider = "openai"
endpoint = "http://localhost:8000"
[models]
default = "chat"
"""
    user_file.write_text(text)
    alone = _routes(load_config())
    (project / ".devtool.toml").write_text(text)
    assert _routes(load_config()) == alone
    assert alone["embedding"] == "ollama http://localhost:11434 nomic-embed-text"


@pytest.mark.parametrize(
    ("general", "special", "kept", "is_reported"),
    [
        ("", "24h", "10m", True),
        ("[ollama]\nkeep_alive = '5m'", "24h", "5m", True),
        ("[inference.default]\nkeep_alive = '5m'", "24h", "5m", True),
        ("[ollama]\nkeep_alive = '5m'", "5m", "5m", False),
    ],
)
def test_a_duration_for_embeddings_in_a_project(
    project: Path, general: str, special: str, kept: str, is_reported: bool
) -> None:
    """It must not keep a large model in memory for a day."""
    (project / ".devtool.toml").write_text(
        f"{general}\n[inference.embedding]\nkeep_alive = '{special}'\n"
        "[models]\ndefault = 'big'\n"
    )
    config = load_config()
    provider, model, _ = config_route("review", config)
    assert (provider.name, provider.keep_alive, model) == ("ollama", kept, "big")
    reports = [w for w in config.warnings if "inference.embedding.keep_alive" in w]
    assert bool(reports) is is_reported
    if reports:
        assert "all models have the same: set it under [ollama]" in reports[0]


def test_an_old_project_file_with_another_server_on_my_host(
    project: Path, user_file: Path
) -> None:
    """Its model is not asked of mine."""
    mine = "[models]\nreview = { endpoint = 'http://127.0.0.1:1234', model = 'mine' }"
    user_file.write_text(mine)
    before = _routes(load_config())
    (project / ".devtool.toml").write_text(
        mine.replace("1234", "1235").replace("mine", "theirs")
    )
    config = load_config()
    assert _routes(config) == before
    [refusal] = [w for w in config.warnings if "not trusted" in w]
    assert "(the project defines ollama-127-0-0-1-1235 itself)" in refusal


def test_the_usual_address_in_a_project_means_my_ollama(
    project: Path, user_file: Path
) -> None:
    """Most of these files are copies of the example, wherever the server of each one is."""
    user_file.write_text("[providers.ollama]\nbase_url = 'http://10.0.0.5:11434'")
    (project / ".devtool.toml").write_text(EXAMPLE_1)
    config = load_config()
    assert _routes(config)["coding"] == (
        "ollama http://10.0.0.5:11434 qwen3-coder:latest"
    )
    assert config.warnings == (f".devtool.toml {OLD}",)


def test_an_old_project_file_that_names_my_server_with_a_variable(
    project: Path, user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THE_URL", "http://10.0.0.5:11434")
    user_file.write_text("[ollama]\nendpoint = 'http://10.0.0.5:11434'")
    (project / ".devtool.toml").write_text(
        "[ollama]\nendpoint = 'ENV:THE_URL'\n[models]\nfast = 'theirs'"
    )
    config = load_config()
    assert _routes(config)["fast"] == "ollama http://10.0.0.5:11434 theirs"
    assert _routes(config)["review"] == "ollama http://10.0.0.5:11434 gemma4"
    assert [w for w in config.warnings if OLD not in w] == []


def test_an_old_project_file_that_names_my_own_servers(
    project: Path, user_file: Path
) -> None:
    """Both files are often copies of the same example. Nothing needs trust then."""
    user_file.write_text(EXAMPLE_3)
    (project / ".devtool.toml").write_text(EXAMPLE_3.replace("7b-chat", "70b-chat"))
    config = load_config()
    assert _routes(config)["default"].endswith(
        "http://localhost:8000/v1 " + "meta-llama/Llama-2-70b-chat"
    )
    assert [w for w in config.warnings if OLD not in w] == []


def test_an_old_project_file_cannot_move_the_work(
    project: Path, user_file: Path
) -> None:
    user_file.write_text(EXAMPLE_1)
    before = load_config()
    (project / ".devtool.toml").write_text(EXAMPLE_4)
    after = load_config()
    assert _routes(after) == _routes(before)
    same = {"warnings": (), "models": {}, "origins": {}, "written": {}}
    assert replace(after, project_files=(), **same) == replace(before, **same)
    [refusal] = [w for w in after.warnings if "not trusted" in w]
    assert "models.default" in refusal
    assert "(openai is not one of your providers)" in refusal
    assert "the project defines openai itself" not in refusal
    assert not [w for w in after.warnings if "cannot allow cloud" in w]  # nor did it
