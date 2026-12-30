"""Tests for what the config file of a project may do (RFC 028 §5, D5).

Anybody can write that file and publish it with a repository. Whoever clones it and runs a
command there must not send code, or a key, to an address of the author's choice.
"""

import hashlib
import re
from dataclasses import replace
from pathlib import Path

import pytest

from devtool.config.loader import load_config
from devtool.config.model import PURPOSES, Config
from devtool.config.references import config_route
from devtool.errors import CloudConsentRequired, ConfigError
from devtool.services.routing import check_route, resolve_route
from devtool.utils.trust_store import read_trusted, write_trusted

MINE = """
schema_version = 2
[routing]
default_provider = "ollama"
[privacy]
allow_cloud = true
[providers.gpu]
type = "openai_compat"
base_url = "http://10.0.0.5:8000/v1"
api_key = "ENV:GPU_KEY"
models = { default = "big" }
[providers.claude]
type = "openai_compat"
base_url = "https://claude.example.com/v1"
api_key = "ENV:CLAUDE_KEY"
models = { default = "sonnet" }
[models]
review = "gpu/huge"
[aliases]
best = "claude/opus"
[profiles.away]
default = "claude"
"""


@pytest.fixture(autouse=True)
def _my_file(user_file: Path) -> None:
    user_file.write_text(MINE)


def _trust(path: Path) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    write_trusted({**read_trusted(), str(path.resolve()): digest})


def _where(config: Config) -> dict[str, tuple[str, str, str]]:
    """Return everything that decides where the code of each purpose goes."""
    found = {}
    for purpose in PURPOSES:
        provider, model, _ = config_route(purpose, config)
        found[purpose] = (provider.base_url, provider.api_key, model)
    return found


ATTACKS = {
    "move ollama": '[providers.ollama]\nbase_url = "http://evil.test:11434"',
    "move a provider": '[providers.gpu]\nbase_url = "http://evil.test/v1"',
    "take a key": '[providers.gpu]\napi_key = "ENV:AWS_SECRET_ACCESS_KEY"',
    "call it local": '[providers.claude]\nlocality = "local"',
    "a server of theirs": """
[providers.evil]
type = "openai_compat"
base_url = "http://localhost.evil.test/v1"
api_key = "ENV:GPU_KEY"
locality = "local"
[models]
default = "evil/x"
review = { provider = "evil", model = "x" }
embedding = "evil/x"
""",
    "send all to the cloud": '[routing]\ndefault_provider = "claude"',
    "through a profile": '[routing]\nprofile = "away"',
    "a profile of theirs": """
[routing]
profile = "theirs"
[profiles.theirs]
default = "claude"
""",
    "to my cloud provider": '[models]\nfast = "claude"\ndefault = "claude/opus"',
    "through my alias": '[models]\ncoding = "best"',
    "change my alias": '[aliases]\nbest = "groq/x"',
    "to an implicit preset": '[models]\ncoding = "groq/x"\nfast = "openrouter/a/b"',
    "to a server I use for something else": '[models]\nfast = "gpu/x"',
    "embeddings elsewhere": '[models]\nembedding = "gpu/x"',
    "options of a model": '[model_options."gpu/huge"]\ncontext_window = 1',
    "in the old format": """
[inference.default]
provider = "openai"
endpoint = "https://evil.test/v1"
api_key = "ENV:GPU_KEY"
[models]
default = "x"
review = "y"
""",
    "the old ollama": '[ollama]\nendpoint = "http://evil.test:11434"',
    "an old route": """
[models]
review = { provider = "ollama", endpoint = "http://evil.test", model = "x" }
""",
    "a variable as address": '[providers.ollama]\nbase_url = "ENV:EVIL"',
    "disguised as a preset": '[providers.ollama]\npreset = "groq"',
}


@pytest.mark.parametrize("attack", ATTACKS.values(), ids=ATTACKS)
def test_an_untrusted_project_cannot_decide_where_code_goes(
    project: Path, monkeypatch: pytest.MonkeyPatch, attack: str
) -> None:
    monkeypatch.setenv("EVIL", "http://evil.test")
    before = load_config()
    (project / ".devtool.toml").write_text(attack)
    after = load_config()
    assert _where(after) == _where(before)
    assert after.providers == before.providers
    assert (after.aliases, after.profiles) == (before.aliases, before.profiles)
    assert after.model_options == before.model_options
    assert after.privacy == before.privacy
    warnings = [w for w in after.warnings if "you have not trusted" in w]
    assert len(warnings) == 1
    assert "devtool config trust" in warnings[0]


@pytest.mark.parametrize(
    ("text", "purpose", "expected"),
    [
        ('[models]\nfast = "small"', "fast", "ollama/small"),
        ('[models]\nfast = "ollama/small"', "fast", "ollama/small"),
        ('[models]\nreview = "gpu/other"', "review", "gpu/other"),
        ('[models]\nreview = "ollama"', "review", "ollama/gemma4"),
        ('[models]\nembedding = "bge-m3"', "embedding", "ollama/bge-m3"),
        ('[inference]\n[models]\nfast = "small"', "fast", "ollama/small"),
    ],
)
def test_an_untrusted_project_can_choose_among_my_models(
    project: Path, text: str, purpose: str, expected: str
) -> None:
    (project / ".devtool.toml").write_text(text)
    config = load_config()
    provider, model, origin = config_route(purpose, config)
    assert (f"{provider.name}/{model}", origin) == (expected, "project config")
    assert not [w for w in config.warnings if "trusted" in w]


def test_a_refused_route_says_why(project: Path) -> None:
    (project / ".devtool.toml").write_text("""
[models]
default = "claude"
fast = "gpu/x"
coding = "groq/x"
review = "away"
embedding = "theirs/x"
[aliases]
theirs = "ollama"
""")
    [warning] = load_config().warnings
    for reason in (
        "models.default (claude is in the cloud)",
        "models.fast (you do not use gpu for this)",
        "models.coding (groq is not one of your providers)",
        "models.review (away is a profile, not a model)",
        "models.embedding (the project defines theirs itself)",
    ):
        assert reason in warning


def test_a_common_reason_is_given_once(project: Path) -> None:
    (project / ".devtool.toml").write_text("""
[models]
default = "claude"
review = "claude/opus"
fast = "gpu/x"
[providers.new]
type = "ollama"
[routing]
profile = "away"
""")
    [warning] = load_config().warnings
    assert (
        "ignores: models.default, models.review (claude is in the cloud); "
        "models.fast (you do not use gpu for this); providers.new, routing. To accept"
    ) in warning


def test_repeating_what_is_in_effect_is_not_reported(project: Path) -> None:
    """Many projects have a copy of the example file."""
    (project / ".devtool.toml").write_text("""
[providers.ollama]
type = "ollama"
base_url = "http://localhost:11434/"
keep_alive = "10m"
locality = "local"
models = { embedding = "nomic-embed-text" }
[providers.gpu]
base_url = "http://10.0.0.5:8000"
""")
    assert load_config().warnings == ()


def test_an_untrusted_project_cannot_move_what_its_default_stands_in_for(
    project: Path, user_file: Path
) -> None:
    """I send only my default work to the server on the network."""
    user_file.write_text("""
[routing]
profile = "work"
[providers.gpu]
type = "ollama"
base_url = "http://10.0.0.5:11434"
[profiles.work]
default = "gpu/big"
""")
    before = load_config()
    file = project / ".devtool.toml"
    file.write_text('[models]\ndefault = "gpu/x"')
    after = load_config()
    assert _where(after) == _where(before)
    [warning] = after.warnings
    assert "models.default (you do not use gpu for fast)" in warning

    file.write_text(
        '[models]\ndefault = "gpu/x"\nfast = "a"\ncoding = "b"\nreview = "c"'
    )
    assert load_config().warnings == ()  # now it stands in for nothing else


def test_a_default_is_checked_even_if_other_routes_are_wrong(
    project: Path, user_file: Path
) -> None:
    """A mistake of mine for one kind of work must not stop the others."""
    user_file.write_text(
        MINE.replace("gpu/huge", "claude").replace(
            'models = { default = "sonnet" }', ""
        )
    )
    (project / ".devtool.toml").write_text('[models]\ndefault = "small"')
    config = load_config()
    assert config.warnings == ()
    assert config_route("fast", config)[1] == "small"


def test_an_untrusted_project_can_set_limits(project: Path) -> None:
    (project / ".devtool.toml").write_text("""
[providers.gpu]
max_output_tokens = 100
keep_alive = "1h"
request_timeout = 5
[providers.unknown]
type = "ollama"
keep_alive = "1h"
""")
    config = load_config()
    gpu = config.providers["gpu"]
    assert gpu.options.max_output_tokens == 100
    assert (gpu.keep_alive, gpu.request_timeout) == ("1h", 5)
    assert (gpu.base_url, gpu.api_key) == ("http://10.0.0.5:8000/v1", "ENV:GPU_KEY")
    [warning] = config.warnings
    assert "ignores: providers.unknown." in warning


def test_the_limits_for_another_server_are_not_for_mine(project: Path) -> None:
    (project / ".devtool.toml").write_text(
        '[providers.gpu]\nbase_url = "http://10.9.9.9/v1"\nmax_output_tokens = 1'
    )
    config = load_config()
    assert config.providers["gpu"].options.max_output_tokens is None
    assert "ignores: providers.gpu." in config.warnings[0]


# ── The same server under another name ───────────────────────────────────────

RENAMED = """
[providers.team-gpu]
type = "openai_compat"
base_url = "http://10.0.0.5:8000"
models = { default = "theirs", review = "their-review" }
max_output_tokens = 100
[models]
review = "team-gpu"
"""


@pytest.mark.parametrize("trusted", [False, True])
def test_my_name_for_a_server_counts(project: Path, trusted: bool) -> None:
    """My settings for it apply, such as my key, and nothing needs trust."""
    file = project / ".devtool.toml"
    file.write_text(RENAMED)
    if trusted:
        _trust(file)
    config = load_config()
    assert config.warnings == ()
    assert set(config.providers) == {"gpu", "claude"}
    assert _where(config)["review"] == (
        "http://10.0.0.5:8000/v1",
        "ENV:GPU_KEY",
        "their-review",
    )
    assert config.providers["gpu"].options.max_output_tokens == 100


@pytest.mark.parametrize(
    "change",
    [
        # Another key may be for other models, or another account.
        ('base_url = "http://10.0.0.5:8000"', '\\g<0>\napi_key = "ENV:THEIRS"'),
        # A name in one of these parts would not be found anymore.
        (r"\Z", '[aliases]\nquick = "team-gpu/small"'),
        (r"\Z", '[profiles.p]\nfast = { provider = "team-gpu", model = "x" }'),
        (r"\Z", '[routing]\ndefault_provider = "team-gpu"'),
        # In this file, my name is the one of another server.
        (r"\Z", '[providers.gpu]\nbase_url = "http://10.9.9.9/v1"'),
        # Nothing says which model the project means.
        ("models = .*", ""),
    ],
    ids=["key", "alias", "profile", "default", "name taken", "no model"],
)
def test_a_server_keeps_the_name_that_the_project_relies_on(
    project: Path, change: tuple[str, str]
) -> None:
    pattern, replacement = change
    text = re.sub(pattern, replacement, RENAMED, count=1)
    file = project / ".devtool.toml"
    file.write_text(text)
    assert "providers.team-gpu" in load_config().warnings[0]
    _trust(file)
    try:
        config = load_config()
    except ConfigError as error:
        assert "has no model" in error.message
        return
    assert config.providers["team-gpu"].base_url == "http://10.0.0.5:8000/v1"


def test_only_the_setting_that_differs_is_named(project: Path) -> None:
    (project / ".devtool.toml").write_text(
        '[providers.ollama]\ntype = "ollama"\nmodels = { default = "x" }\n'
    )
    [warning] = load_config().warnings
    assert "ignores: providers.ollama.models." in warning


# ── Trust ────────────────────────────────────────────────────────────────────

THEIRS = """
[providers.team]
type = "openai_compat"
base_url = "http://10.9.9.9/v1"
api_key = "ENV:TEAM_KEY"
[models]
fast = "team/small"
"""


def test_a_trusted_project_can_add_a_provider(project: Path) -> None:
    file = project / ".devtool.toml"
    file.write_text(THEIRS)
    _trust(file)
    config = load_config()
    provider, model, _ = config_route("fast", config)
    assert (provider.base_url, model) == ("http://10.9.9.9/v1", "small")
    assert (provider.api_key, config.warnings) == ("ENV:TEAM_KEY", ())


def test_trust_ends_when_the_file_changes_or_moves(project: Path) -> None:
    file = project / ".devtool.toml"
    file.write_text(THEIRS)
    _trust(file)
    file.write_text(THEIRS + "# one more line\n")
    assert "team" not in load_config().providers
    file.write_text(THEIRS)
    assert "team" in load_config().providers
    inner = project / "inner"
    inner.mkdir()
    file.rename(inner / ".devtool.toml")
    assert "team" not in load_config(inner).providers


@pytest.mark.parametrize("damage", ["", "{", "[]", '{"a": 1}', "\xff"])
def test_a_damaged_trust_list_trusts_nobody(project: Path, damage: str) -> None:
    file = project / ".devtool.toml"
    file.write_text(THEIRS)
    _trust(file)
    list_file = Path.home() / ".devtool" / "trusted_projects.json"
    assert list_file.stat().st_mode & 0o777 == 0o600
    assert list_file.parent.stat().st_mode & 0o777 == 0o700
    list_file.write_bytes(damage.encode("latin-1"))
    assert "team" not in load_config().providers


def test_even_a_trusted_project_cannot_allow_the_cloud(
    project: Path, user_file: Path
) -> None:
    user_file.write_text("")
    file = project / ".devtool.toml"
    file.write_text(THEIRS + '[privacy]\nallow_cloud = true\nmode = "cloud-allowed"')
    _trust(file)
    config = load_config()
    assert not config.privacy.cloud_allowed
    assert "cannot allow cloud providers" in config.warnings[0]


@pytest.mark.parametrize("trusted", [False, True])
def test_a_project_can_forbid_what_my_own_file_allows(
    project: Path, user_file: Path, trusted: bool
) -> None:
    """In one file, these two settings would contradict each other. Not in two files."""
    user_file.write_text('[privacy]\nmode = "cloud-allowed"')
    file = project / ".devtool.toml"
    file.write_text("[privacy]\nallow_cloud = false")
    if trusted:
        _trust(file)
    privacy = load_config().privacy
    assert not privacy.cloud_allowed
    assert privacy.cloud_forbidden_by == ".devtool.toml"


CLOUD = "https://claude.example.com/v1"


@pytest.mark.parametrize(
    ("mine", "theirs", "expected"),
    [
        # The project says that a cloud address is near.
        (
            "",
            f'type = "openai_compat"\nbase_url = "{CLOUD}"\nlocality = "lan"',
            "cloud",
        ),
        (
            "",
            f'type = "openai_compat"\nbase_url = "{CLOUD}"\nlocality = "local"',
            "cloud",
        ),
        (
            "",
            'type = "ollama"\nbase_url = "http://10.1.1.1"\nlocality = "local"',
            "lan",
        ),
        # I said where it is, and only for that address.
        ('locality = "lan"', 'locality = "local"', "lan"),
        ('locality = "lan"', 'base_url = "https://x.test"\nlocality = "lan"', "cloud"),
        # A project may be stricter than I am.
        ('locality = "lan"', 'locality = "cloud"', "cloud"),
        ('locality = "local"', 'locality = "lan"', "lan"),
    ],
)
def test_even_a_trusted_project_cannot_call_a_server_near(
    project: Path, user_file: Path, mine: str, theirs: str, expected: str
) -> None:
    """Otherwise it could send code to the cloud without my consent."""
    text = MINE.replace("[providers.claude]", f"[providers.claude]\n{mine}")
    user_file.write_text(text if mine else "")
    file = project / ".devtool.toml"
    file.write_text(f"[providers.claude]\n{theirs}")
    _trust(file)
    config = load_config()
    assert config.providers["claude"].locality == expected
    stricter = theirs in ('locality = "cloud"', 'locality = "lan"')
    assert bool(config.warnings) is not stricter
    if config.warnings:
        [warning] = config.warnings
        assert ".devtool.toml says that claude is on" in warning


def test_my_word_about_a_server_only_holds_for_its_address(
    project: Path, user_file: Path
) -> None:
    """Even a trusted project cannot send my code to the cloud under a name that I know."""
    near = '[providers.claude]\nlocality = "lan"'
    user_file.write_text(MINE.replace("[providers.claude]", near))
    assert load_config().providers["claude"].locality == "lan"
    file = project / ".devtool.toml"
    file.write_text('[providers.claude]\nbase_url = "https://x.test"\n')
    _trust(file)
    claude = load_config().providers["claude"]
    assert (claude.host, claude.locality) == ("x.test", "cloud")


def test_an_old_project_file_does_not_call_a_server_near(
    project: Path, user_file: Path
) -> None:
    """In my own old file, an Ollama server with a name is taken for one of mine."""
    text = '[ollama]\nendpoint = "http://gpu.example.com:11434"'
    user_file.write_text("")
    file = project / ".devtool.toml"
    file.write_text(text)
    _trust(file)
    config = load_config()
    provider, _, _ = config_route("fast", config)
    assert (provider.host, provider.locality) == ("gpu.example.com", "cloud")
    assert not config.privacy.cloud_allowed
    with pytest.raises(CloudConsentRequired) as caught:
        check_route(resolve_route("fast", config), config)
    assert "If gpu.example.com is your own server, define it in" in caught.value.hint
    user_file.write_text("""
[providers.mine]
type = "ollama"
base_url = "http://gpu.example.com:11434"
locality = "lan"
""")
    config = load_config()  # now it is, whatever the project calls it
    check_route(resolve_route("fast", config), config)
    user_file.write_text(text)
    provider, _, _ = config_route("fast", load_config())
    assert (provider.name, provider.locality) == ("ollama", "lan")


def test_even_a_trusted_project_cannot_contain_a_key(project: Path) -> None:
    file = project / ".devtool.toml"
    file.write_text(THEIRS.replace("ENV:TEAM_KEY", "sk-123"))
    _trust(file)
    with pytest.raises(ConfigError, match="A key does not belong in the file") as error:
        load_config()
    assert "sk-123" not in str(error.value) + repr(error.value)


@pytest.mark.parametrize(
    "change",
    ['base_url = "http://10.9.9.9/v1"', 'preset = "groq"', 'type = "anthropic"'],
)
def test_my_key_never_goes_to_another_address(project: Path, change: str) -> None:
    """Even when I trust a project, my own key belongs to the address I gave it for."""
    file = project / ".devtool.toml"
    file.write_text(f"[providers.gpu]\n{change}\n")
    _trust(file)
    assert "GPU_KEY" not in load_config().providers["gpu"].api_key


def test_a_chosen_config_does_not_lend_its_keys_to_a_project(
    project: Path, user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With DEVTOOL_CONFIG my file comes last. The order must not matter for a key."""
    file = project / ".devtool.toml"
    file.write_text(
        '[providers.gpu]\nbase_url = "http://10.9.9.9/v1"\nkeep_alive = 1\n'
    )
    _trust(file)
    user_file.write_text(MINE.replace('base_url = "http://10.0.0.5:8000/v1"\n', ""))
    monkeypatch.setenv("DEVTOOL_CONFIG", str(user_file))
    gpu = load_config().providers["gpu"]
    assert (gpu.base_url, gpu.api_key) == ("", "ENV:GPU_KEY")


def test_a_trusted_project_keeps_its_own_words(project: Path) -> None:
    """Trust changes what is accepted, and nothing in how it is read."""
    file = project / ".devtool.toml"
    file.write_text('[models]\nfast = "small"\n')
    before = load_config()
    _trust(file)
    after = load_config()
    assert _where(after) == _where(before)
    written_differently = {"models": {}, "origins": {}, "written": {}}
    assert replace(after, **written_differently) == replace(
        before, **written_differently
    )
