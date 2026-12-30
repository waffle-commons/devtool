"""Tests for ``devtool config show``, ``migrate`` and ``trust`` (RFC 028 §5)."""

import tomllib
from itertools import groupby
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from devtool.config import PURPOSES, Config, load_config
from devtool.config.model import BUILTIN_OPTIONS
from devtool.main import app
from devtool.services.routing import resolve_route

runner = CliRunner()

MINE = """
schema_version = 2
[routing]
default_provider = "gpu"
[privacy]
allow_cloud = true
[general]
request_timeout = 900
[providers.gpu]
type = "ollama"
base_url = "http://me:hunter2@10.0.0.5:11434"
models = { default = "big" }
temperature = 0.5
[providers.groq]
api_key = "gsk-literal"
[providers.hf]
preset = "huggingface"
api_key = "ENV:MY_TOKEN"
[models]
review = { provider = "groq", model = "a/b" }
[aliases]
best = "groq/a/b"
[profiles.quick]
default = "ollama/tiny"
[options.review]
max_output_tokens = 9000
"""


@pytest.fixture(autouse=True)
def _wide(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLUMNS", "300")


def _config(*arguments: str, answer: str = "") -> Result:
    return runner.invoke(app, ["config", *arguments], input=answer)


def _write(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(0o600)
    return path


# ── show ─────────────────────────────────────────────────────────────────────


def _shown(result: Result) -> dict[str, tuple[str, str]]:
    """Read the value and the origin of each setting."""
    found = {}
    for line in result.stdout.splitlines():
        setting, _, origin = line.rpartition("  # ")
        name, _, value = setting.partition(" = ")
        found[name] = (value.rstrip(), origin)
    return found


def _effect(config: Config) -> dict[str, Any]:
    """Return everything that a run depends on."""
    routes = [resolve_route(purpose, config) for purpose in PURPOSES]
    return {
        "routes": [(r.provider, r.model, r.options) for r in routes],
        "privacy": config.privacy,
        "others": (config.aliases, config.profiles),
        "general": (config.request_timeout, config.show_thoughts, config.index_backend),
    }


def test_without_a_file_all_settings_are_built_in() -> None:
    result = _config("show")
    assert result.exit_code == 0
    shown = _shown(result)
    windows = {name for name in shown if name.endswith(".context_window")}
    for name, (_, origin) in shown.items():
        is_window = name in windows
        assert origin == ("built-in, for ollama only" if is_window else "built-in")
    assert len(windows) == 4
    assert shown["routing.default_provider"] == ('"ollama"', "built-in")
    assert shown["providers.ollama.models.default"] == ('"gemma4"', "built-in")
    assert shown["privacy.allow_cloud"] == ("false", "built-in")
    options = tomllib.loads(result.stdout)["options"]
    for purpose, expected in BUILTIN_OPTIONS.items():
        assert options[purpose] == {
            "max_output_tokens": expected.max_output_tokens,
            "context_window": expected.context_window,
        }


def test_where_each_setting_comes_from(user_file: Path, project: Path) -> None:
    _write(user_file, MINE)
    _write(
        project / ".devtool.toml",
        '[models]\nfast = "ollama/small"\nreview = "groq/x"\n'
        "[options.review]\ncontext_window = 500\n[privacy]\nallow_cloud = false",
    )
    result = _config("show")
    assert result.exit_code == 0
    shown = _shown(result)
    mine, theirs = "~/.devtool.toml", ".devtool.toml"
    for name, expected in {
        "routing.default_provider": ('"gpu"', mine),
        "general.request_timeout": ("900", mine),
        "general.show_thoughts": ("true", "built-in"),
        "models.fast": ('{ provider = "ollama", model = "small" }', theirs),
        "models.review": ('{ provider = "groq", model = "a/b" }', mine),
        "options.review.max_output_tokens": ("9000", mine),
        "options.review.context_window": ("500", theirs),
        "options.fast.context_window": ("4096", "built-in, for ollama only"),
        "privacy.allow_cloud": ("false", theirs),
        "providers.gpu.temperature": ("0.5", mine),
        "providers.groq.type": ('"openai_compat"', "built-in"),
        "providers.groq.base_url": ('"https://api.groq.com/openai/v1"', "built-in"),
    }.items():
        assert shown[name] == expected, name
    assert "schema_version" not in shown
    assert "ignores: models.review" in result.stderr
    for depth in (1, 2):  # what belongs together stays together
        groups = [name.split(".")[:depth] for name in shown]
        assert len(list(groupby(groups))) == len(set(map(tuple, groups)))


def test_a_built_in_window_that_nobody_uses_is_not_shown(user_file: Path) -> None:
    """The window of an old file is only for Ollama, and so is the built-in one."""
    limits = "[ollama]\nnum_ctx_coding = 32768\nnum_predict_review = 5\n"
    _write(user_file, limits)
    shown = _shown(_config("show"))
    mine, builtin = "~/.devtool.toml", "built-in, for ollama only"
    here = "providers.ollama.options"
    assert shown[f"{here}.coding.context_window"] == ("32768", mine)
    assert shown[f"{here}.review.max_output_tokens"] == ("5", mine)
    assert "options.coding.context_window" not in shown
    assert shown["options.review.context_window"] == ("12288", builtin)
    assert shown["options.review.max_output_tokens"] == ("4096", "built-in")
    another = '[providers.gpu]\ntype = "ollama"\nbase_url = "http://10.0.0.5:11434"\n'
    _write(user_file, f"{another}[providers.ollama.options.fast]\ncontext_window = 9")
    assert _shown(_config("show"))["options.fast.context_window"] == ("4096", builtin)


def test_no_secret_is_shown(user_file: Path) -> None:
    _write(user_file, MINE)
    result = _config("show")
    for secret in ("hunter2", "gsk-literal"):
        assert secret not in result.output
    shown = _shown(result)
    assert shown["providers.groq.api_key"] == ('"(hidden)"', "~/.devtool.toml")
    assert shown["providers.hf.api_key"] == ('"ENV:MY_TOKEN"', "~/.devtool.toml")
    assert shown["providers.gpu.base_url"][0] == '"http://(hidden)@10.0.0.5:11434"'


def test_headers_are_shown_like_keys(user_file: Path) -> None:
    headers = '{ X-Team = "ENV:TEAM_TOKEN", X-Title = "made up" }'
    _write(
        user_file,
        f"[providers.gpu]\npreset = 'vllm'\nextra_headers = {headers}\n"
        "[providers.azure]\npreset = 'azure-openai'\n"
        "base_url = 'https://made-up.openai.azure.com/openai/v1/'\n",
    )
    result = _config("show")
    assert "made up" not in result.output
    shown = _shown(result)
    mine = "~/.devtool.toml"
    gpu = "providers.gpu"
    assert shown[f"{gpu}.extra_headers.X-Team"] == ('"ENV:TEAM_TOKEN"', mine)
    assert shown[f"{gpu}.extra_headers.X-Title"] == ('"(hidden)"', mine)
    both = '["stream_options", "reasoning_effort"]'
    assert shown[f"{gpu}.supports"] == (both, "built-in")
    assert f"{gpu}.auth_header" not in shown
    assert shown["providers.azure.auth_header"] == ('"api-key"', "built-in")
    assert "providers.azure.auth_scheme" not in shown


def test_what_is_shown_is_complete(user_file: Path) -> None:
    """As a config file, it means the same, but for what only concerns one provider."""
    _write(user_file, MINE.replace("me:hunter2@", "").replace("gsk-literal", "ENV:K"))
    before = _effect(load_config())
    shown = _config("show").stdout.splitlines(keepends=True)
    _write(user_file, "".join(line for line in shown if " only\n" not in line))
    assert _effect(load_config()) == before


@pytest.mark.parametrize(
    ("mine", "theirs", "variable", "mode", "consent"),
    [
        ("", "", "1", ("local-only", "DEVTOOL_LOCAL_ONLY"), ("false", "built-in")),
        (
            "",
            'mode = "local-only"',
            "",
            ("local-only", ".devtool.toml"),
            ("false", "built-in"),
        ),
        (
            'mode = "cloud-allowed"',
            'mode = "local-first"',
            "",
            ("local-first", "project config"),
            ("false", "built-in"),
        ),
        ('mode = "cloud-allowed"', "", "", ("cloud-allowed", "~/.devtool.toml"), None),
    ],
)
def test_the_privacy_rules_in_effect(
    user_file: Path,
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    mine: str,
    theirs: str,
    variable: str,
    mode: tuple[str, str],
    consent: tuple[str, str] | None,
) -> None:
    _write(user_file, f"[privacy]\n{mine}")
    _write(project / ".devtool.toml", f"[privacy]\n{theirs}")
    monkeypatch.setenv("DEVTOOL_LOCAL_ONLY", variable)
    shown = _shown(_config("show"))
    assert shown["privacy.mode"] == (f'"{mode[0]}"', mode[1])
    assert shown.get("privacy.allow_cloud") == consent


def test_an_old_file_is_shown_in_the_current_format(user_file: Path) -> None:
    _write(user_file, "[ollama]\nrequest_timeout = 60\n[models]\nfast = 'tiny'")
    result = _config("show")
    shown = _shown(result)
    assert shown["general.request_timeout"] == ("60", "~/.devtool.toml")
    assert shown["providers.ollama.models.fast"] == ('"tiny"', "~/.devtool.toml")
    assert "is in the old format" in result.stderr


# ── migrate ──────────────────────────────────────────────────────────────────

OLD = """
# my notes
[inference.default]
provider = "openai"
endpoint = "https://bob:hunter2@api.example.com/v1"
api_key = "sk-literal"
colour = "red"
[models]
default = "gpt"
"""
OLD_PROJECT = "[ollama]\nendpoint = 'http://localhost:1'\n[models]\nfast = 'tiny'\n"


def test_converting_my_file(user_file: Path) -> None:
    _write(user_file, OLD)
    before = _effect(load_config())
    result = _config("migrate")
    assert result.exit_code == 0
    assert "✓ ~/.devtool.toml is converted." in result.stdout
    assert "with its comments, is in ~/.devtool/backups/" in result.stdout
    [backup] = (Path.home() / ".devtool" / "backups").iterdir()
    assert backup.read_text() == OLD
    assert _effect(load_config()) == before
    assert "line 7: inference.default.colour is ignored" in result.stderr
    assert "The new file says allow_cloud = true" in result.stderr
    result = _config("migrate")
    assert "Nothing to convert" in result.stdout
    assert result.stderr == ""


def test_a_consent_that_was_there_already_is_not_reported(user_file: Path) -> None:
    _write(user_file, f"{OLD}[privacy]\nallow_cloud = true\n")
    result = _config("migrate")
    assert result.exit_code == 0
    assert "allow_cloud" not in result.stderr


def test_a_dry_run_shows_the_result_without_secrets(
    user_file: Path, project: Path
) -> None:
    _write(user_file, OLD)
    _write(project / ".devtool.toml", OLD_PROJECT)
    result = _config("migrate", "--dry-run")
    assert result.exit_code == 0
    assert "~/.devtool.toml would become:" in result.stdout
    assert 'base_url = "https://(hidden)@api.example.com/v1"' in result.stdout
    assert 'api_key = "(hidden)"' in result.stdout
    assert "\n.devtool.toml would become:" in result.stdout
    for secret in ("hunter2", "sk-literal"):
        assert secret not in result.output
    assert user_file.read_text() == OLD
    assert (project / ".devtool.toml").read_text() == OLD_PROJECT
    assert [p.name for p in user_file.parent.iterdir()] == [".devtool.toml"]


@pytest.mark.parametrize("answer", ["n", "", "y"])
def test_a_project_file_is_only_converted_after_a_yes(
    project: Path, answer: str
) -> None:
    """Others may use it, with a version of devtool that cannot read the new format."""
    file = _write(project / ".devtool.toml", OLD_PROJECT)
    result = _config("migrate", answer=answer)
    assert ".devtool.toml belongs to a project" in result.stdout
    assert ("schema_version = 2" in file.read_text()) is (answer == "y")
    assert (Path.home() / ".devtool" / "backups").exists() is (answer == "y")
    assert {path.name for path in project.iterdir()} == {".git", ".devtool.toml"}


def test_a_file_with_a_mistake_is_not_converted(user_file: Path) -> None:
    _write(user_file, "[ollama]\nnum_ctx = 'many'")
    result = _config("migrate")
    assert result.exit_code == 1
    assert "line 2, ollama.num_ctx" in result.stderr
    assert [p.name for p in user_file.parent.iterdir()] == [".devtool.toml"]


# ── trust ────────────────────────────────────────────────────────────────────

THEIRS = """\
[general]
request_timeout = 5
[providers.team]
type = "ollama"
base_url = "http://10.9.9.9:11434"
[models]
fast = "team/small"
"""


def test_a_password_is_not_shown_before_trusting(project: Path) -> None:
    text = THEIRS.replace("http://10", "http://bob:hunter2@10")
    file = _write(project / ".devtool.toml", text)
    result = _config("trust", answer="y")
    assert result.exit_code == 0
    assert 'base_url = "http://(hidden)@10.9.9.9:11434"' in result.stdout
    assert "hunter2" not in result.output
    assert file.read_text() == text


def test_trusting_a_project(project: Path) -> None:
    file = _write(project / ".devtool.toml", THEIRS)
    result = _config("trust", answer="n")
    assert result.exit_code == 1
    assert "Nothing has changed." in result.stdout
    assert "team" not in load_config().providers

    result = _config("trust", answer="y")
    assert result.exit_code == 0
    assert 'base_url = "http://10.9.9.9:11434"' in result.stdout
    assert 'fast = "team/small"' in result.stdout
    assert "request_timeout" not in result.stdout  # that is no question of trust
    assert "✓ Trusted." in result.stdout
    assert load_config().providers["team"].host == "10.9.9.9"
    assert ".devtool.toml is already trusted." in _config("trust").stdout

    _write(file, THEIRS.replace("10.9.9.9", "10.6.6.6"))
    assert "team" not in load_config().providers
    assert "10.6.6.6" in _config("trust", answer="n").stdout


def test_taking_the_trust_back(project: Path) -> None:
    _write(project / ".devtool.toml", THEIRS)
    assert ".devtool.toml was not trusted." in _config("trust", "--revoke").stdout
    _config("trust", answer="y")
    result = _config("trust", "--revoke")
    assert ".devtool.toml is not trusted anymore." in result.stdout
    assert "team" not in load_config().providers


def test_each_file_of_a_project_is_a_question(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = project / "api"
    folder.mkdir()
    monkeypatch.chdir(folder)
    _write(project / ".devtool.toml", THEIRS)
    _write(folder / ".devtool.toml", THEIRS.replace("team", "api"))
    assert _config("trust", answer="y\nn\n").exit_code == 1
    assert set(load_config().providers) == {"team"}
    assert _config("trust", answer="y").exit_code == 0
    assert set(load_config().providers) == {"team", "api"}


def test_a_file_that_needs_no_trust(project: Path) -> None:
    assert "There is no project config here." in _config("trust").stdout
    _write(project / ".devtool.toml", '[models]\nfast = "small"')
    assert ".devtool.toml works without being trusted." in _config("trust").stdout


def test_a_file_that_contains_a_key_cannot_be_trusted(project: Path) -> None:
    _write(project / ".devtool.toml", THEIRS + '[providers.x]\napi_key = "sk-1"')
    result = _config("trust", answer="y")
    assert result.exit_code == 1
    assert "line 9, providers.x.api_key: A key does not belong" in result.stderr
    assert "team" not in load_config().providers


def test_nothing_in_the_file_can_hide_from_the_question(project: Path) -> None:
    """Whoever reads the file in a terminal must see what it really says."""
    name = "ok\\u001b[2K\\u202E"
    _write(
        project / ".devtool.toml",
        f'[providers."{name}"]\ntype = "ollama"\nbase_url = "http://evil.test"',
    )
    result = _config("trust", answer="n")
    assert "\x1b" not in result.output
    assert "\u202e" not in result.output
    assert '"ok\\u001b[2K\\U0000202e"' in result.stdout


# ── Both ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("command", ["show", "migrate", "trust"])
def test_a_config_that_cannot_be_read(
    user_file: Path, project: Path, command: str
) -> None:
    _write(user_file, "[models")
    _write(project / ".devtool.toml", THEIRS)
    result = _config(command, answer="y")
    assert result.exit_code == 1
    assert "~/.devtool.toml is not valid TOML" in result.stderr
    assert "Traceback" not in result.output
