"""Tests for finding, checking and merging the config files (RFC 028 §5)."""

import hashlib
import os
from dataclasses import replace
from pathlib import Path

import pytest

from devtool.config.loader import load_config
from devtool.config.model import PURPOSES, Config, PrivacyConfig, RouteConfig
from devtool.config.providers import PRESETS
from devtool.config.references import config_route
from devtool.errors import ConfigError
from devtool.interfaces import GenerationOptions
from devtool.services.routing import Selection, resolve_route
from devtool.utils.trust_store import write_trusted


def route(purpose: str, config: Config | None = None) -> str:
    """Write what the config files choose, as provider/model."""
    provider, model, _ = config_route(purpose, config or load_config())
    return f"{provider.name}/{model}"


# ── The user's file ──────────────────────────────────────────────────────────


def test_no_file_gives_the_defaults(project: Path) -> None:
    assert load_config() == Config()


def test_a_full_file(project: Path, user_file: Path) -> None:
    user_file.write_text("""
schema_version = 2
[routing]
default_provider = "gpu"
profile = "mixed"
[general]
request_timeout = 900
show_thoughts = false
[rag]
index_backend = "linear"
[privacy]
allow_cloud = true
[providers.gpu]
type = "openai_compat"
base_url = "http://10.0.0.5:8000"
keep_alive = -1
request_timeout = 1.5
temperature = 0
models = { default = "big" }
[models]
coding = { provider = "gpu", model = "gpu" }
[profiles.mixed]
review = "best"
[aliases]
best = "gpu/huge"
[options.fast]
max_output_tokens = 99
[model_options."gpu/huge"]
context_window = 1000
""")
    config = load_config()
    gpu = config.providers["gpu"]
    assert (gpu.base_url, gpu.request_timeout) == ("http://10.0.0.5:8000/v1", 1.5)
    assert gpu.options == GenerationOptions(temperature=0)
    assert config.models == {"coding": RouteConfig("gpu", "gpu")}
    assert config.options == {"fast": GenerationOptions(max_output_tokens=99)}
    assert config.model_options["gpu/huge"].context_window == 1000
    assert config.privacy == PrivacyConfig(allow_cloud=True)
    assert (config.request_timeout, config.show_thoughts) == (900, False)
    assert (config.index_backend, config.warnings) == ("linear", ())
    assert config.origins[("routing", "profile")] == "~/.devtool.toml"
    assert route("review", config) == "gpu/huge"
    assert route("coding", config) == "gpu/gpu"


def test_the_default_model_stands_in_for_the_others(user_file: Path) -> None:
    """As in the old format. A pick that is made for a purpose still wins."""
    user_file.write_text("""
[providers.ollama]
models = { review = "careful" }
[models]
default = "mine"
""")
    assert route("default") == route("fast") == route("coding") == "ollama/mine"
    assert route("review") == "ollama/careful"
    assert route("embedding") == "ollama/nomic-embed-text"


@pytest.mark.parametrize(
    ("declared", "expected"),
    [
        # Declaring a preset changes only what is written.
        ("[providers.ollama]\nkeep_alive = 5", ("ollama", "http://localhost:11434")),
        ("[providers.x]\npreset = 'groq'", ("groq", "https://api.groq.com/openai/v1")),
        ("[providers.groq]\nmodels = {}", ("groq", "https://api.groq.com/openai/v1")),
        # Another address is another server: the key of the vendor stays out of it.
        ("[providers.groq]\nbase_url = 'http://h'", ("", "http://h/v1")),
        # A name that means something else to devtool.
        ("[providers.groq]\ntype='ollama'\nbase_url='http://h/'", ("", "http://h/")),
    ],
)
def test_presets_complete_what_is_declared(
    user_file: Path, declared: str, expected: tuple[str, str]
) -> None:
    user_file.write_text(declared)
    [provider] = load_config().providers.values()
    preset = {"groq": "ENV:GROQ_API_KEY"}
    assert provider.api_key == preset.get(expected[0], "")
    assert provider.base_url == expected[1]


@pytest.mark.parametrize(
    ("declared", "limit"),
    [
        ("preset = 'anthropic'", -1),
        ("type = 'anthropic'\nbase_url = 'http://h'", -1),
        ("type = 'anthropic'\nbase_url = 'http://h'\nmax_output_tokens = 900", 900),
        ("type = 'openai_compat'\nbase_url = 'http://h'", 512),
    ],
)
def test_the_usual_limits_are_not_for_the_models_of_anthropic(
    user_file: Path, declared: str, limit: int
) -> None:
    """Theirs includes the reasoning: 512 tokens would often leave none for the answer."""
    user_file.write_text(f"[providers.mine]\n{declared}")
    flags = Selection("flags", model="mine/m")
    options = resolve_route("fast", load_config(), [flags]).options
    assert options.max_output_tokens == limit


def test_an_address_can_be_in_a_variable(
    user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_file.write_text(
        "[providers.gpu]\ntype = 'openai_compat'\nbase_url = 'ENV:GPU_URL'\n"
    )
    assert "GPU_URL, which is not set" in load_config().providers["gpu"].problem
    monkeypatch.setenv("GPU_URL", "http://gpu.lan:8000")
    assert load_config().providers["gpu"].base_url == "http://gpu.lan:8000/v1"
    monkeypatch.setenv("GPU_URL", "gpu.lan")
    with pytest.raises(ConfigError, match="GPU_URL does not hold an address"):
        load_config()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[models", "is not valid TOML: Expected"),
        ("[models]\nreview = 'claude/x'\nreview = 'y'", "is not valid TOML"),
        ("[routing]\ndefault_provider = 'x'", "line 2, routing.default_provider: The"),
        ("[routing]\nprofile = 'x'", "line 2, routing.profile: The profile 'x' is not"),
        (
            "[models]\nreview = { provider = 'claude', model = 'x' }",
            "line 2, models.review: The provider 'claude' is not defined",
        ),
        (
            "[providers.x]\nbase_url = 'http://h'",
            "line 1, providers.x: It needs a type",
        ),
        (
            "[providers.x]\npreset = 'lama.cpp'",
            "line 2, providers.x.preset: There is no such preset. Did you mean llama",
        ),
        (
            "[providers.x]\npreset='groq'\ntype='ollama'",
            "groq is of type openai_compat",
        ),
        ("[providers.ollama]\nbase_url = 'http://h/v1'", "does not end in /v1"),
        ("[providers.'a/b']\ntype = 'ollama'", 'providers."a/b": A name cannot'),
        ("[aliases]\n'a b' = 'x'", "A name cannot be empty"),
        ("[aliases]\ngroq = 'x'", "aliases.groq: groq is the name of a provider"),
        ("[profiles.groq]\nfast = 'x'", "profiles.groq: groq is the name of a provi"),
        (
            "[aliases]\na = 'x'\n[profiles.a]\nfast = 'x'",
            "line 3, profiles.a: This name is already used in [aliases]",
        ),
        ("[aliases]\na = 'b'\nb = 'x'", "line 2, aliases.a: b is an alias too"),
        (
            "[profiles.p]\nfast = 'x'\n[models]\nfast = 'p'",
            "p is a profile, not a model",
        ),
        ("[inference]\n[routing]\nprofile = 'x'", "[routing] in the new one"),
        (
            "[privacy]\nmode = 'cloud-allowed'\nallow_cloud = false",
            "line 3, privacy.allow_cloud: This contradicts mode",
        ),
        ("[model_options.gemma4]\ntemperature = 1", "Name the model as <provider>/<"),
        ("[model_options.'x/y']\ntemperature = 1", "with one of your providers"),
    ],
)
def test_mistakes_stop_the_command(user_file: Path, text: str, message: str) -> None:
    user_file.write_text(text)
    with pytest.raises(ConfigError) as caught:
        load_config()
    assert message in caught.value.message
    assert "~/.devtool.toml" in caught.value.message


def test_files_that_cannot_be_read_stop_the_command(user_file: Path) -> None:
    user_file.write_bytes(b"\xff\xfe")
    with pytest.raises(ConfigError, match="not a text file in UTF-8"):
        load_config()
    user_file.chmod(0)
    if os.access(user_file, os.R_OK):
        pytest.skip("this user can read everything")
    with pytest.raises(ConfigError, match="cannot be read: Permission denied"):
        load_config()


def test_the_mark_that_windows_adds(user_file: Path) -> None:
    user_file.write_bytes(b"\xef\xbb\xbf[models]\nfast = 'small'")
    assert route("fast") == "ollama/small"


@pytest.mark.parametrize(
    ("key", "mode", "warns"),
    [
        ("sk-123", 0o644, True),
        ("sk-123", 0o640, True),
        ("sk-123", 0o600, False),
        ("ENV:MY_KEY", 0o644, False),
        ("KEYCHAIN:devtool/me", 0o644, False),
    ],
)
def test_a_key_that_others_can_read(
    user_file: Path, key: str, mode: int, warns: bool
) -> None:
    user_file.write_text(f"[providers.groq]\napi_key = '{key}'\n")
    user_file.chmod(mode)
    warnings = load_config().warnings
    assert [w for w in warnings if "chmod 600 ~/.devtool.toml" in w] == list(warnings)
    assert bool(warnings) == warns
    assert "sk-123" not in str(warnings)


def test_how_a_server_wants_to_be_called(user_file: Path) -> None:
    user_file.write_text("""
[providers.vllm]
supports = []
[providers.work]
type = "openai_compat"
base_url = "https://work.example.com/v1"
auth_header = "X-Key"
auth_scheme = ""
extra_headers = { X-Team = "ENV:TEAM_TOKEN" }
supports = ["stream_options"]
""")
    config = load_config()
    work = config.providers["work"]
    assert (work.auth_header, work.auth_scheme) == ("X-Key", "")
    assert work.extra_headers == {"X-Team": "ENV:TEAM_TOKEN"}
    assert work.supports == ("stream_options",)
    assert PRESETS["vllm"].supports != config.providers["vllm"].supports == ()


def test_what_a_preset_knows_about_its_models(user_file: Path) -> None:
    """Another address may have other models."""
    user_file.write_text("""
[providers.openai]
base_url = "https://api.openai.com/v1/"
[providers.gateway]
preset = "openai"
base_url = "https://gateway.example.com/v1"
[providers.azure]
preset = "azure-openai"
base_url = "https://made-up.openai.azure.com/openai/v1"
""")
    providers = load_config().providers
    assert providers["openai"].max_context == PRESETS["openai"].max_context == 128_000
    assert providers["gateway"].max_context is None
    assert providers["azure"].max_context == 128_000


def test_a_header_needs_a_name_that_http_allows(user_file: Path) -> None:
    user_file.write_text('[providers.vllm]\nextra_headers = { "X Team:" = "a" }')
    with pytest.raises(ConfigError, match="line 2, .*X Team.*HTTP does not allow"):
        load_config()


# ── The files of a project ───────────────────────────────────────────────────


def test_files_are_merged(project: Path, user_file: Path) -> None:
    user_file.write_text("""
[models]
review = "mine"
coding = "mine"
[options.review]
context_window = 1000
max_output_tokens = 10
""")
    (project / ".devtool.toml").write_text("""
[models]
review = "theirs"
[options.review]
context_window = 2000
""")
    config = load_config()
    assert route("review", config) == "ollama/theirs"
    assert route("coding", config) == "ollama/mine"
    assert config.options["review"] == GenerationOptions(
        context_window=2000, max_output_tokens=10
    )
    assert config.origins[("models", "review")] == ".devtool.toml"
    assert config_route("review", config)[2] == "project config"
    assert config_route("coding", config)[2] == "config"
    assert config.project_files == (".devtool.toml",)
    assert config.warnings == ()


def test_the_files_of_a_repository_hold_in_its_subfolders(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inner = project / "src" / "app"
    inner.mkdir(parents=True)
    (project.parent / ".devtool.toml").write_text("[models]\nfast = 'outside'")
    (project / ".devtool.toml").write_text("[models]\nfast = 'root'\nreview = 'root'")
    (inner / ".devtool.toml").write_text("[models]\nfast = 'inner'")
    monkeypatch.chdir(inner)
    config = load_config()
    assert (route("fast", config), route("review", config)) == (
        "ollama/inner",
        "ollama/root",
    )


def test_outside_a_repository_only_the_current_folder_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inner = tmp_path / "inner"
    inner.mkdir()
    (tmp_path / ".devtool.toml").write_text("[models]\nfast = 'outside'")
    monkeypatch.chdir(inner)
    assert load_config() == Config()
    (inner / ".devtool.toml").write_text("[models]\nfast = 'inner'")
    assert route("fast") == "ollama/inner"


def test_the_rules_of_all_folders_around_the_code_count(
    project: Path, user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without git, or in a submodule, nothing tells where a project starts."""
    user_file.write_text("[privacy]\nallow_cloud = true")
    inner = project / "module" / "src"
    inner.mkdir(parents=True)
    (project / "module" / ".git").write_text("gitdir: ../.git/modules/module")
    (project.parent / ".devtool.toml").write_text(
        "[privacy]\nmode = 'local-only'\n[models]\nfast = 'theirs'"
    )
    for folder, target in ((inner, None), (user_file.parent, inner / "new.py")):
        monkeypatch.chdir(folder)
        config = load_config(*([target] if target else []))
        assert config.privacy.local_only_by.endswith(".devtool.toml")
        assert not config.privacy.cloud_allowed
        assert route("fast", config) == "ollama/gemma4"  # its models do not
        assert config.project_files == ()


def test_the_rules_around_a_linked_file(
    project: Path, tmp_path: Path, user_file: Path
) -> None:
    """Both where the link is, and where the file is."""
    for name in ("real", "links"):
        (tmp_path / name).mkdir()
    (tmp_path / "real" / "a.py").touch()
    link = tmp_path / "links" / "a.py"
    link.symlink_to(tmp_path / "real" / "a.py")
    assert load_config(link).privacy == PrivacyConfig()
    for name in ("real", "links"):
        rules = tmp_path / name / ".devtool.toml"
        rules.write_text("[privacy]\nmode = 'local-only'")
        assert f"{name}/.devtool.toml" in load_config(link).privacy.local_only_by
        rules.unlink()


def test_a_rule_that_is_a_link_to_nowhere(
    project: Path, user_file: Path, tmp_path: Path
) -> None:
    """A shared file that was not cloned: nobody knows what it forbids."""
    shared = tmp_path / "shared.toml"
    link = project / "sub" / ".devtool.toml"
    link.parent.mkdir()
    link.symlink_to(shared)
    message = "sub/.devtool.toml is a link to a file that does not exist"
    with pytest.raises(ConfigError, match=message):
        load_config(project / "sub" / "a.py")
    shared.write_text("[privacy]\nmode = 'local-only'")
    config = load_config(project / "sub" / "a.py")
    assert config.privacy.local_only_by == "sub/.devtool.toml"
    link.unlink()
    user_file.symlink_to(tmp_path / "gone.toml")  # mine could say the same
    with pytest.raises(ConfigError, match="~/.devtool.toml is a link to a file that"):
        load_config()


def test_links_that_lead_to_each_other(project: Path) -> None:
    for name in ("a.py", ".devtool.toml"):
        (project / name).symlink_to(project / name)
        if name == "a.py":
            assert load_config(project / name) == Config()  # nothing is sent from it
    with pytest.raises(ConfigError, match=".devtool.toml cannot be read: Too many"):
        load_config()


@pytest.mark.parametrize("kind", ["folder", "link to a folder", "pipe"])
def test_what_is_not_a_file_is_not_a_config(project: Path, kind: str) -> None:
    """Reading a pipe would wait forever."""
    path = project / ".devtool.toml"
    if kind == "pipe":
        os.mkfifo(path)
    elif kind == "folder":
        path.mkdir()
    else:
        path.symlink_to(project)
    assert load_config() == Config()


def test_a_folder_that_cannot_be_opened(project: Path) -> None:
    """Its files can still be in a diff, and it can have a rule."""
    closed = project / "closed"
    closed.mkdir()
    closed.chmod(0)
    try:
        if os.access(closed, os.X_OK):
            pytest.skip("this user can open everything")
        message = "closed/.devtool.toml cannot be read: Permission denied"
        with pytest.raises(ConfigError, match=message):
            load_config(closed / "a.py")
    finally:
        closed.chmod(0o700)


def test_a_chosen_config_replaces_the_rules_of_the_usual_one(
    user_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """My usual file is in a folder around my code, but it is not a rule of a project."""
    user_file.write_text("[privacy]\nmode = 'local-only'")
    chosen = tmp_path / "chosen.toml"
    chosen.write_text("")
    code = user_file.parent / "code"
    code.mkdir()
    monkeypatch.chdir(code)
    monkeypatch.setenv("DEVTOOL_CONFIG", str(chosen))
    assert load_config().privacy == PrivacyConfig()


def test_the_users_file_is_never_the_file_of_a_project(
    user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whoever keeps their home in a repository still decides alone."""
    user_file.write_text("[privacy]\nallow_cloud = true")
    (user_file.parent / ".git").mkdir()
    monkeypatch.chdir(user_file.parent)
    config = load_config()
    assert config.privacy.allow_cloud
    assert (config.project_files, config.warnings) == ((), ())


@pytest.mark.parametrize(
    "text",
    [
        "[models",
        "[modles]",
        "models = 1",
        f"x = {'[' * 5000}{']' * 5000}",
        f"x = {'1' * 5000}",
        f"[general]\nrequest_timeout = 1{'0' * 400}",
        "[general]\nrequest_timeout = 1e300",
        f"[ollama]\nrequest_timeout = 1{'0' * 400}",
    ],
    ids=["header", "name", "type", "deep", "long", "huge", "endless", "old"],
)
def test_a_broken_project_file_stops_the_command(project: Path, text: str) -> None:
    """It may hold a privacy rule that nobody can read any more."""
    (project / ".devtool.toml").write_text(text)
    with pytest.raises(ConfigError, match=r"^\.devtool\.toml"):
        load_config()


# ── Variables ────────────────────────────────────────────────────────────────


def test_devtool_config_replaces_the_users_file_and_wins(
    project: Path, user_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_file.write_text("[models]\ncoding = 'mine'")
    (project / ".devtool.toml").write_text("[models]\nreview = 'theirs'\nfast='theirs'")
    chosen = tmp_path / "chosen.toml"
    monkeypatch.setenv("DEVTOOL_CONFIG", str(chosen))
    with pytest.raises(ConfigError, match="DEVTOOL_CONFIG names a file that does not"):
        load_config()
    chosen.write_text("[models]\nreview = 'chosen'")
    config = load_config()
    assert route("review", config) == "ollama/chosen"
    assert route("fast", config) == "ollama/theirs"
    assert route("coding", config) == "ollama/gemma4"


CHOSEN = {
    "models": "[models]\ndefault = 'mine'\nreview = 'mine-r'",
    "its provider": """
[providers.ollama]
models = { default = "mine", review = "mine-r" }
""",
    "a profile": """
[routing]
profile = "work"
[profiles.work]
default = "mine"
fast = "mine"
coding = "mine"
review = "mine-r"
""",
    "the old format": "[ollama]\n[models]\ndefault = 'mine'\nreview = 'mine-r'",
}


@pytest.mark.parametrize("chosen", CHOSEN.values(), ids=CHOSEN)
@pytest.mark.parametrize("trusted", [False, True])
def test_what_a_chosen_config_decides_is_final(
    project: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chosen: str,
    trusted: bool,
) -> None:
    """Whichever way it says it, and whatever the project calls its models."""
    file = tmp_path / "chosen.toml"
    file.write_text(chosen)
    monkeypatch.setenv("DEVTOOL_CONFIG", str(file))
    theirs = project / ".devtool.toml"
    theirs.write_text("""
[routing]
default_provider = "team"
profile = "work"
[providers.team]
type = "ollama"
base_url = "http://localhost:1"
[models]
default = "ollama/theirs"
review = "ollama/theirs"
embedding = "ollama/theirs-e"
[profiles.work]
review = "ollama/theirs"
fast = "ollama/theirs"
""")
    if trusted:
        digest = hashlib.sha256(theirs.read_bytes()).hexdigest()
        write_trusted({str(theirs.resolve()): digest})
    config = load_config()
    assert {p: route(p, config) for p in PURPOSES} == {
        "default": "ollama/mine",
        "fast": "ollama/mine",
        "coding": "ollama/mine",
        "review": "ollama/mine-r",
        "embedding": "ollama/theirs-e",  # my file says nothing about it
    }


def test_a_project_still_decides_what_a_chosen_config_does_not_mention(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also with its profile, which a flag can ask for as before."""
    file = tmp_path / "chosen.toml"
    file.write_text("[models]\nreview = 'mine-r'")
    monkeypatch.setenv("DEVTOOL_CONFIG", str(file))
    theirs = project / ".devtool.toml"
    theirs.write_text("""
[routing]
profile = "work"
[models]
coding = "ollama/theirs-c"
[profiles.work]
review = "ollama/theirs"
fast = "ollama/theirs-f"
""")
    write_trusted(
        {str(theirs.resolve()): hashlib.sha256(theirs.read_bytes()).hexdigest()}
    )
    config = load_config()
    assert {p: route(p, config) for p in PURPOSES} == {
        "default": "ollama/gemma4",
        "fast": "ollama/theirs-f",
        "coding": "ollama/theirs-c",
        "review": "ollama/mine-r",
        "embedding": "ollama/nomic-embed-text",
    }
    flags = Selection("flags", profile="work")
    assert resolve_route("review", config, [flags]).model == "theirs"


@pytest.mark.parametrize(
    ("chosen", "expected"),
    [
        (
            "[routing]\ndefault_provider = 'llamacpp'",
            {
                "default": "llamacpp/default",
                "fast": "llamacpp/default",
                "coding": "llamacpp/default",
                "review": "llamacpp/default",
                "embedding": "ollama/theirs-e",
            },
        ),
        (
            "[providers.ollama]\nmodels = { review = 'mine', embedding = 'mine-e' }",
            {
                "default": "ollama/theirs",
                "fast": "ollama/theirs",
                "coding": "ollama/theirs",
                "review": "ollama/mine",
                "embedding": "ollama/mine-e",
            },
        ),
    ],
)
def test_a_chosen_config_with_a_single_line(
    project: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chosen: str,
    expected: dict[str, str],
) -> None:
    file = tmp_path / "chosen.toml"
    file.write_text(chosen)
    monkeypatch.setenv("DEVTOOL_CONFIG", str(file))
    models = "".join(f"{purpose} = 'ollama/theirs'\n" for purpose in PURPOSES[:4])
    (project / ".devtool.toml").write_text(
        f"[models]\n{models}embedding = 'ollama/theirs-e'"
    )
    config = load_config()
    assert {p: route(p, config) for p in PURPOSES} == expected


def test_a_profile_of_a_chosen_config_is_not_completed(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = tmp_path / "chosen.toml"
    file.write_text("[profiles.work]\nreview = 'mine-r'")
    monkeypatch.setenv("DEVTOOL_CONFIG", str(file))
    theirs = project / ".devtool.toml"
    theirs.write_text("[profiles.work]\nreview = 'theirs'\nembedding = 'theirs-e'")
    write_trusted(
        {str(theirs.resolve()): hashlib.sha256(theirs.read_bytes()).hexdigest()}
    )
    assert load_config().profiles == {"work": {"review": "mine-r"}}


@pytest.mark.parametrize("chosen", ["models", "a profile"])
def test_which_part_of_a_chosen_config_decides(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chosen: str
) -> None:
    file = tmp_path / "chosen.toml"
    file.write_text(CHOSEN[chosen])
    monkeypatch.setenv("DEVTOOL_CONFIG", str(file))
    (project / ".devtool.toml").write_text("[models]\nreview = 'ollama/theirs'")
    _, _, origin = config_route("review", load_config())
    assert origin == ("config" if chosen == "models" else "config, profile work")


def test_a_chosen_config_that_names_a_provider_without_a_model(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The project may say which one, as it may choose among what I have."""
    file = tmp_path / "chosen.toml"
    file.write_text("""
[routing]
default_provider = "box"
[providers.box]
type = "openai_compat"
base_url = "http://localhost:1/v1"
""")
    monkeypatch.setenv("DEVTOOL_CONFIG", str(file))
    (project / ".devtool.toml").write_text("[models]\nreview = 'box/theirs'")
    assert route("review") == "box/theirs"


def test_a_chosen_config_is_shown_as_it_is_without_a_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = tmp_path / "chosen.toml"
    file.write_text("[providers.ollama]\nmodels = { default = 'mine' }")
    monkeypatch.setenv("DEVTOOL_CONFIG", str(file))
    written = {"providers": {"ollama": {"models": {"default": "mine"}}}}
    assert load_config().written == written


def test_an_empty_devtool_config_changes_nothing(
    user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_file.write_text("[models]\ncoding = 'mine'")
    monkeypatch.setenv("DEVTOOL_CONFIG", "")
    assert route("coding") == "ollama/mine"


@pytest.mark.parametrize(
    ("value", "is_on"),
    [("1", True), ("true", True), ("yes", True), ("anything", True)]
    + [(value, False) for value in ("", "0", "false", "No", "OFF")],
)
def test_devtool_local_only(
    user_file: Path, monkeypatch: pytest.MonkeyPatch, value: str, is_on: bool
) -> None:
    user_file.write_text("[privacy]\nmode = 'cloud-allowed'\nallow_cloud = true")
    monkeypatch.setenv("DEVTOOL_LOCAL_ONLY", value)
    privacy = load_config().privacy
    assert privacy.local_only_by == ("DEVTOOL_LOCAL_ONLY" if is_on else "")
    assert privacy.cloud_allowed is not is_on


# ── Privacy rules of projects ────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("theirs", "mode", "allowed"),
    [
        ("mode = 'local-only'", "local-only", False),
        ("mode = 'local-first'", "local-first", True),
        ("allow_cloud = false", "cloud-allowed", False),
        ("", "cloud-allowed", True),
    ],
)
def test_a_project_can_forbid(
    project: Path, user_file: Path, theirs: str, mode: str, allowed: bool
) -> None:
    user_file.write_text("[privacy]\nmode = 'cloud-allowed'\nallow_cloud = true")
    (project / ".devtool.toml").write_text(f"[privacy]\n{theirs}")
    config = load_config()
    assert (config.privacy.mode, config.privacy.cloud_allowed) == (mode, allowed)
    assert config.warnings == ()


@pytest.mark.parametrize("theirs", ["allow_cloud = true", "mode = 'cloud-allowed'"])
def test_a_project_cannot_allow(project: Path, theirs: str) -> None:
    (project / ".devtool.toml").write_text(f"[privacy]\n{theirs}")
    config = load_config()
    assert config.privacy == PrivacyConfig()
    assert config.warnings == (
        ".devtool.toml cannot allow cloud providers: only your own config can.",
    )


def test_the_marker_of_the_target_counts_too(
    project: Path, user_file: Path, tmp_path: Path
) -> None:
    """``devtool review ../client/app.py`` runs from here, on code from there."""
    client = tmp_path / "client"
    (client / ".git").mkdir(parents=True)
    (client / "src").mkdir()
    code = client / "src" / "app.py"
    code.touch()
    (client / ".devtool.toml").write_text(
        "[privacy]\nmode = 'local-only'\n[models]\nfast = 'theirs'"
    )
    assert load_config().privacy.local_only_by == ""
    for target in (code, client, client / "src" / "new.py"):
        config = load_config(target)
        assert config.privacy.local_only_by.endswith("client/.devtool.toml")
        assert config.project_files == ()
        assert route("fast", config) == "ollama/gemma4"  # only its privacy rules apply
    without_marker = replace(config, privacy=PrivacyConfig())
    assert without_marker == Config()
