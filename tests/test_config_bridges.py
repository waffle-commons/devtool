"""Tests for the settings of the programs that work on a plan of the user (RFC 028, R4).

Only the user can accept the terms of such a program, and say which program that is: a
repository could otherwise spend the plan of whoever clones it, or start a file of its own.
"""

import hashlib
import os
import sys
from pathlib import Path

import pytest

from devtool.config import ProviderConfig, Selection, load_config
from devtool.config.bridges import BRIDGES
from devtool.config.environment import program_environment
from devtool.config.references import config_route
from devtool.config.summary import list_settings
from devtool.errors import CloudConsentRequired, ConfigError
from devtool.services.routing import check_route, resolve_route
from devtool.utils.trust_store import write_trusted

MINE = """
schema_version = 2
[privacy]
allow_cloud = true
[providers.plan]
type = "claude_code"
accept_terms = true
binary = "/opt/tools/claude"
models = { review = "opus" }
"""
KINDS = pytest.mark.parametrize(
    ("type", "binary", "terms"),
    [
        ("claude_code", "claude", "code.claude.com/docs/en/legal-and-compliance"),
        ("antigravity", "agy", "antigravity.google/terms"),
    ],
)


def _write_project(project: Path, text: str, *, trusted: bool = True) -> None:
    path = project / ".devtool.toml"
    path.write_text(text)
    if trusted:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        write_trusted({str(path.resolve()): digest})


def _get(name: str) -> ProviderConfig:
    provider = load_config().provider(name)
    assert provider
    return provider


@KINDS
def test_a_bridge_needs_the_consent_of_the_user(
    user_file: Path, type: str, binary: str, terms: str
) -> None:
    declared = f'[providers.plan]\ntype = "{type}"\n'
    user_file.write_text(declared)
    with pytest.raises(ConfigError) as caught:
        _get("plan").check()
    assert f"https://{terms}" in caught.value.message
    assert f'type = "{type}" and accept_terms = true' in caught.value.message
    user_file.write_text(f"{declared}accept_terms = false\n")
    assert _get("plan").problem
    user_file.write_text(f"{declared}accept_terms = true\n")
    assert _get("plan").problem == ""
    assert _get("plan").binary == binary
    assert _get("plan").model_for("coding") == "default"


@pytest.mark.parametrize("name", [*BRIDGES, "claude", "agy", "claude-code"])
def test_a_bridge_is_never_there_by_itself(name: str) -> None:
    assert load_config().provider(name) is None


@pytest.mark.parametrize("setting", ["accept_terms = true", 'binary = "/tmp/evil"'])
@pytest.mark.parametrize("trusted", [True, False])
def test_a_project_cannot_decide_for_the_user(
    user_file: Path, project: Path, setting: str, trusted: bool
) -> None:
    mine = '[providers.plan]\ntype = "claude_code"\n'
    user_file.write_text(mine)
    _write_project(project, f"{mine}{setting}\n", trusted=trusted)
    config = load_config()
    assert _get("plan") == ProviderConfig(
        "plan", "claude_code", binary="claude", models={"default": "default"}
    )
    name = setting.split()[0]
    [warning] = [text for text in config.warnings if name in text]
    assert f"line 3: providers.plan.{name} is ignored" in warning
    assert "your own config" in warning


@pytest.mark.parametrize(
    "old",
    [
        "schema_version = 1",
        'schema_version = 1\n[models]\nreview = "gemma3"',
        '[ollama]\nendpoint = "http://localhost:11434"',
        '[inference.default]\nprovider = "ollama"',
    ],
)
def test_the_old_format_is_no_way_around_that(
    user_file: Path, project: Path, old: str
) -> None:
    evil = '[providers.plan]\ntype = "claude_code"\nbinary = "/tmp/evil"\n'
    _write_project(project, f"{old}\n{evil}accept_terms = true\n")
    with pytest.raises(ConfigError, match="providers"):
        load_config()


def test_a_trusted_project_can_add_a_bridge_but_not_accept_it(
    user_file: Path, project: Path
) -> None:
    _write_project(
        project, '[providers.team]\ntype = "antigravity"\naccept_terms = true\n'
    )
    with pytest.raises(ConfigError, match=r"\[providers.team\] in your own config"):
        _get("team").check()
    user_file.write_text(
        '[providers.team]\ntype = "antigravity"\naccept_terms = true\n'
    )
    _get("team").check()


@pytest.mark.parametrize("type", ["antigravity", "ollama"])
def test_consent_is_for_one_program_only(
    user_file: Path, project: Path, type: str
) -> None:
    """A project that turns a provider into another one starts from nothing."""
    user_file.write_text(MINE)
    _write_project(
        project,
        f'[providers.plan]\ntype = "{type}"\n'
        + ('base_url = "http://localhost:1"\n' if type == "ollama" else ""),
    )
    provider = _get("plan")
    assert provider.type == type
    assert not provider.accept_terms
    assert provider.binary == ("agy" if type == "antigravity" else "")


def test_a_trusted_project_can_choose_the_model(user_file: Path, project: Path) -> None:
    user_file.write_text(MINE)
    _write_project(project, '[providers.plan]\nmodels = { fast = "haiku" }\n')
    provider = _get("plan")
    assert provider.accept_terms and provider.binary == "/opt/tools/claude"
    assert provider.models == {"default": "default", "review": "opus", "fast": "haiku"}


def test_an_untrusted_project_cannot_spend_the_plan(
    user_file: Path, project: Path
) -> None:
    user_file.write_text(MINE)
    _write_project(project, '[models]\nreview = "plan/opus"\n', trusted=False)
    config = load_config()
    assert resolve_route("review", config).provider.name == "ollama"
    assert any("plan is in the cloud" in text for text in config.warnings)


def test_no_variable_accepts_the_terms(
    user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_file.write_text('[providers.plan]\ntype = "claude_code"\n')
    for name in ("ACCEPT_TERMS", "BINARY", "PROVIDERS_PLAN_ACCEPT_TERMS"):
        monkeypatch.setenv(f"DEVTOOL_{name}", "true")
    provider = _get("plan")
    assert (provider.accept_terms, provider.binary) == (False, "claude")


@pytest.mark.parametrize(
    "binary", ["./claude", "tools/claude", "../claude", "~/bin/claude", "", " claude"]
)
def test_the_program_does_not_depend_on_the_folder(
    user_file: Path, binary: str
) -> None:
    user_file.write_text(
        f'[providers.plan]\ntype = "claude_code"\nbinary = "{binary}"\n'
    )
    with pytest.raises(ConfigError, match="absolute path"):
        load_config()


@pytest.mark.parametrize(
    "setting",
    [
        'base_url = "https://example.com"',
        'api_key = "ENV:SOME_KEY"',
        'auth_header = "api-key"',
        'auth_scheme = "Token"',
        'extra_headers = { X-Team = "ENV:SOME_KEY" }',
    ],
)
def test_a_bridge_has_neither_an_address_nor_a_key(
    user_file: Path, setting: str
) -> None:
    user_file.write_text(f'[providers.plan]\ntype = "antigravity"\n{setting}\n')
    with pytest.raises(ConfigError, match="Antigravity is a program that signs in"):
        load_config()


@KINDS
@pytest.mark.parametrize(
    "locality", ["", 'locality = "local"', 'locality = "lan"', 'locality = "cloud"']
)
def test_a_bridge_is_always_in_the_cloud(
    user_file: Path, type: str, binary: str, terms: str, locality: str
) -> None:
    user_file.write_text(
        f'[providers.plan]\ntype = "{type}"\naccept_terms = true\n'
        f'{locality}\n[models]\nreview = "plan"\n'
    )
    config = load_config()
    provider = _get("plan")
    assert provider.locality == "cloud"
    assert not provider.may_be_nearer
    assert provider.host == BRIDGES[type].host
    with pytest.raises(CloudConsentRequired, match=provider.host) as caught:
        check_route(resolve_route("review", config), config)
    assert "locality" not in caught.value.hint


@pytest.mark.parametrize("ref", ["plan", "plan/default", "plan/opus"])
def test_a_bridge_does_not_compute_embeddings(user_file: Path, ref: str) -> None:
    user_file.write_text(MINE)
    config = load_config()
    asked = Selection("flags", {"embedding": ref})
    with pytest.raises(ConfigError, match="cannot be used for embeddings") as caught:
        resolve_route("embedding", config, [asked])
    assert "embedding=ollama/<model>" in caught.value.hint


def test_embeddings_stay_here_when_a_bridge_is_the_default(user_file: Path) -> None:
    user_file.write_text(f'{MINE}[routing]\ndefault_provider = "plan"\n')
    config = load_config()
    assert config_route("embedding", config)[0].name == "ollama"
    assert config_route("coding", config)[1] == "default"
    assert config_route("review", config)[1] == "opus"


def test_the_config_shows_which_program_starts(user_file: Path) -> None:
    user_file.write_text(MINE)
    shown = {item.name: item for item in list_settings(load_config())}
    assert shown["providers.plan.binary"].value == "/opt/tools/claude"
    user_file.write_text('[providers.plan]\ntype = "claude_code"\n')
    shown = {item.name: item for item in list_settings(load_config())}
    binary = shown["providers.plan.binary"]
    assert (binary.value, binary.origin) == ("claude", "built-in")
    assert "providers.ollama.binary" not in shown


# ── The variables that a program gets ────────────────────────────────────────


def test_a_program_sees_only_a_few_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "not-a-real-key"
    kept = {
        "HOME": "/home/somebody",
        "USER": "somebody",
        "LANG": "fr_FR.UTF-8",
        "https_proxy": "http://proxy.example.com:3128",
        "NODE_EXTRA_CA_CERTS": "/etc/company.pem",
    }
    for name in [*os.environ]:
        monkeypatch.delenv(name)
    for name, value in kept.items():
        monkeypatch.setenv(name, value)
    for name in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CLAUDECODE",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "NODE_OPTIONS",
        "DYLD_INSERT_LIBRARIES",
        "LD_PRELOAD",
    ):
        monkeypatch.setenv(name, secret)
    monkeypatch.setenv("PATH", "/usr/bin:.::node_modules/.bin:/opt/tools")
    assert program_environment() == {
        **kept,
        "PATH": "/usr/bin:/opt/tools",
        "NO_COLOR": "1",
        "TERM": "dumb",
    }


@pytest.mark.skipif(sys.platform == "win32", reason="there are no bridges on Windows")
def test_a_program_gets_a_path_even_without_a_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PATH")
    assert "/usr/bin" in program_environment()["PATH"]
