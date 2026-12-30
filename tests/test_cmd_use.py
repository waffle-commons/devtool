"""Tests for ``devtool use``: choosing models until further notice (RFC 028 §5.1)."""

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from devtool.config.model import GENERATION_PURPOSES
from devtool.main import app

from .http_fakes import ScriptedAdapter, reply
from .terminal import flat

runner = CliRunner()

MINE = """
[providers.box]
type = "openai_compat"
base_url = "http://localhost:9000/v1"
models = { default = "qwen", review = "qwen-big", embedding = "vectors" }
[providers.claude]
type = "openai_compat"
base_url = "https://claude.example.com/v1"
models = { default = "sonnet" }
[aliases]
small = "ollama/tiny"
[profiles.mixed]
review = "claude/opus"
fast = "small"
"""
GLOBAL, REPO = "devtool use, global", "devtool use, this repository"
QUESTION = "Use it? [y/N]"


@pytest.fixture(autouse=True)
def _wide(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLUMNS", "300")


@pytest.fixture(autouse=True)
def _my_file(user_file: Path) -> None:
    user_file.write_text(MINE)


@pytest.fixture
def state(user_file: Path) -> Path:
    """The file where the choices are kept."""
    return user_file.parent / ".devtool" / "state.toml"


def _use(*arguments: str, answer: str = "") -> Result:
    return runner.invoke(app, ["use", *arguments], input=answer)


def _table(result: Result) -> dict[str, tuple[str, str, str]]:
    """Read the table: model, place and origin of each purpose."""
    rows = [re.split(r" {2,}", line.strip()) for line in result.stdout.splitlines()]
    start = rows.index(["purpose", "model", "where", "set by"]) + 1
    return {row[0]: (row[1], row[2], row[3]) for row in rows[start : start + 5]}


def _models(result: Result) -> dict[str, str]:
    return {purpose: model for purpose, (model, _, _) in _table(result).items()}


# ── What is in use ───────────────────────────────────────────────────────────


def test_it_shows_the_models_in_use(user_file: Path, state: Path) -> None:
    user_file.write_text(MINE + '[models]\nreview = "org/x:1"\ncoding = "box/coder"')
    result = _use()
    assert result.exit_code == 0
    assert _table(result) == {
        "default": ("ollama/gemma4", "local", "built-in"),
        "fast": ("ollama/gemma4", "local", "built-in"),
        "coding": ("box/coder", "local", "config"),
        "review": ("ollama/org/x:1", "local", "config"),
        "embedding": ("ollama/nomic-embed-text", "local", "built-in"),
    }
    assert result.stderr == ""
    assert not state.exists()


def test_places(user_file: Path) -> None:
    user_file.write_text(
        '[privacy]\nallow_cloud = true\n[providers.lan]\ntype = "ollama"\n'
        'base_url = "http://10.0.0.5:1"\n[models]\nfast = "lan/a"\nreview = "groq/b"\n'
        'coding = "huggingface/c"'
    )
    table = _table(_use())
    assert table["fast"] == ("lan/a", "network", "config")
    assert table["review"] == ("groq/b", "☁ cloud", "config")
    assert table["coding"] == ("huggingface/c", "☁ cloud, auto-routed", "config")


def test_a_model_that_cannot_be_used_says_why(user_file: Path) -> None:
    user_file.write_text(MINE + '[models]\nfast = "claude"\nreview = "claude/opus"')
    result = _use()
    assert result.exit_code == 0
    assert _table(result)["review"] == ("claude/opus", "☁ cloud, refused", "config")
    [warning] = result.stderr.splitlines()  # once, although two purposes have it
    assert "claude.example.com" in warning
    assert "allow_cloud = true" in warning


# ── Choosing ─────────────────────────────────────────────────────────────────


def test_a_provider_for_everything(state: Path) -> None:
    result = _use("box")
    assert result.exit_code == 0
    assert "✓ Saved." in result.stdout
    assert _table(result) == {
        "default": ("box/qwen", "local", GLOBAL),
        "fast": ("box/qwen", "local", GLOBAL),
        "coding": ("box/qwen", "local", GLOBAL),
        "review": ("box/qwen-big", "local", GLOBAL),
        "embedding": ("ollama/nomic-embed-text", "local", "built-in"),
    }
    assert 'provider = "box"' in state.read_text()
    assert _models(_use()) == _models(result)


def test_commands_follow_the_choice(
    server: ScriptedAdapter,
    project: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use("small", "review=box")
    monkeypatch.chdir(tmp_path)
    Path("schema.sql").write_text("CREATE TABLE t (id INT);")
    server.script = [reply(body={"message": {"content": "ok"}})]
    result = runner.invoke(app, ["mock-data", "schema.sql"])
    assert f"default → ollama/tiny ({GLOBAL})" in result.stdout
    assert server.payload()["model"] == "tiny"


def test_a_name_replaces_everything_and_a_purpose_only_itself() -> None:
    _use("box", "coding=small")
    assert _models(_use("review=small")) == {
        "default": "box/qwen",
        "fast": "box/qwen",
        "coding": "ollama/tiny",
        "review": "ollama/tiny",
        "embedding": "ollama/nomic-embed-text",
    }
    assert set(_models(_use("small")).values()) == {
        "ollama/tiny",
        "ollama/nomic-embed-text",
    }


def test_a_profile_only_changes_what_it_lists() -> None:
    table = _table(_use("mixed", answer="y"))
    assert table["review"] == ("claude/opus", "☁ cloud, refused", GLOBAL)
    assert table["fast"] == ("ollama/tiny", "local", GLOBAL)
    assert table["default"] == ("ollama/gemma4", "local", "built-in")


def test_an_alias_follows_the_config(user_file: Path) -> None:
    """Its name is kept, not what it stands for today."""
    _use("small")
    user_file.write_text(MINE.replace("ollama/tiny", "ollama/newer"))
    assert _models(_use())["fast"] == "ollama/newer"


def test_the_embeddings_of_a_profile_stay_with_the_next_model(user_file: Path) -> None:
    """The index was built with them."""
    user_file.write_text(MINE + '[profiles.work]\nfast = "a"\nembedding = "box"\n')
    assert _models(_use("work"))["embedding"] == "box/vectors"
    models = _models(_use("small"))
    assert (models["fast"], models["embedding"]) == ("ollama/tiny", "box/vectors")
    assert _models(_use("--reset"))["embedding"] == "ollama/nomic-embed-text"


def test_embeddings_only_move_by_name() -> None:
    assert _models(_use("box"))["embedding"] == "ollama/nomic-embed-text"
    assert _models(_use("embedding=box"))["embedding"] == "box/vectors"
    models = _models(_use("small"))
    assert models["fast"] == "ollama/tiny"
    assert models["embedding"] == "box/vectors"


def test_long_names_are_complete(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two of them often differ only at the end."""
    monkeypatch.setenv("COLUMNS", "80")
    name = "ollama/hf.co/some-organization/a-model-with-a-long-name-30B-GGUF:Q4_K_M"
    lines = _use(f"coding={name}").stdout.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("coding"))
    end = next(i for i, line in enumerate(lines) if line.startswith("review"))
    column = lines[start].index("ollama/")
    shown = "".join(line[column:].split(" ")[0] for line in lines[start:end])
    assert shown == name


def test_a_provider_that_is_gone_is_not_replaced(
    user_file: Path, server: ScriptedAdapter, project: Path
) -> None:
    """``box/x`` must not become a model called ``box/x`` of another provider."""
    _use("box/x", "coding=box", "fast=small")
    user_file.write_text("""
[routing]
default_provider = "claude"
[privacy]
allow_cloud = true
[providers.claude]
type = "openai_compat"
base_url = "https://claude.example.com/v1"
models = { default = "sonnet" }
""")
    Path("schema.sql").write_text("CREATE TABLE t (id INT);")
    result = runner.invoke(app, ["mock-data", "schema.sql"])
    assert result.exit_code == 1
    assert "The provider 'box' is not defined." in result.stderr
    assert "To forget this choice: `devtool use --reset`." in result.stderr
    assert server.sent == []
    result = _use()
    for purpose in ("default", "fast", "coding", "review"):
        assert re.search(rf"^{purpose} +none *$", result.stdout, re.MULTILINE)
    assert "The alias 'small' is not defined." in result.stderr


def test_the_model_that_the_provider_picks() -> None:
    _use("small")
    assert _models(_use("default"))["review"] == "ollama/gemma4"


# ── For one repository ───────────────────────────────────────────────────────


def test_a_choice_for_this_repository_only(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = sorted(project.rglob("*"))
    _use("small")
    (project / "src").mkdir()
    monkeypatch.chdir(project / "src")
    table = _table(_use("coding=box", "--here"))
    assert table["coding"] == ("box/qwen", "local", REPO)
    assert table["review"] == ("ollama/tiny", "local", GLOBAL)
    (project / "src").rmdir()
    assert sorted(project.rglob("*")) == before  # nothing is written there

    other = tmp_path / "other"
    (other / ".git").mkdir(parents=True)
    monkeypatch.chdir(other)
    assert set(_models(_use()).values()) == {"ollama/tiny", "ollama/nomic-embed-text"}


def test_a_stronger_choice_is_reported(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use("coding=box", "--here")
    result = _use("small")
    assert result.exit_code == 0
    assert f"something else comes first: {REPO}." in result.stderr
    assert "`devtool use --reset --here`" in result.stderr
    assert _use("review=small").stderr == ""  # the two do not meet

    monkeypatch.setenv("DEVTOOL_PROVIDER", "box")
    result = _use("review=small", "--here")
    assert "something else comes first: DEVTOOL_PROVIDER." in result.stderr
    assert "--reset" not in result.stderr


# ── Forgetting ───────────────────────────────────────────────────────────────


def test_forgetting(project: Path, state: Path) -> None:
    _use("small")
    _use("box", "--here")
    result = _use("--reset")
    assert "✓ Forgotten." in result.stdout
    assert _table(result)["fast"] == ("box/qwen", "local", REPO)
    assert "`devtool use --reset --here`" in result.stderr
    result = _use("--reset", "--here")
    assert _table(result)["fast"] == ("ollama/gemma4", "local", "built-in")
    assert result.stderr == ""
    assert str(project) not in state.read_text()  # not even where I worked


def test_forgetting_repairs_a_damaged_file(state: Path) -> None:
    _use("small")
    state.write_text("[global")
    result = _use()
    assert result.exit_code == 1
    assert "devtool use --reset" in result.stderr
    assert _use("small").exit_code == 1
    assert _use("--reset").exit_code == 0
    assert _models(_use())["fast"] == "ollama/gemma4"


def test_forgetting_works_with_a_broken_config(user_file: Path, state: Path) -> None:
    _use("small")
    user_file.write_text("[models")
    result = _use("--reset")
    assert "✓ Forgotten." in result.stdout
    assert "not valid TOML" in result.stderr
    assert result.exit_code == 1
    assert "small" not in state.read_text()


def test_a_choice_that_does_not_exist_anymore(user_file: Path, project: Path) -> None:
    _use("mixed", answer="y")
    user_file.write_text("")
    result = _use()
    assert result.exit_code == 0
    [warning] = result.stderr.splitlines()
    assert "The profile 'mixed' is not defined." in warning
    assert "To forget this choice: `devtool use --reset`." in warning
    Path("schema.sql").write_text("CREATE TABLE t (id INT);")
    result = runner.invoke(app, ["mock-data", "schema.sql"])
    assert result.exit_code == 1
    assert "`devtool use --reset`" in result.stderr
    assert _models(_use("small-model"))["fast"] == "ollama/small-model"


def test_a_broken_choice_does_not_prevent_another_one(user_file: Path) -> None:
    _use("box", "coding=claude/x", answer="y")
    user_file.write_text(MINE.replace("providers.box", "providers.renamed"))
    result = _use("review=ollama/x")
    assert result.exit_code == 0
    assert re.search(r"^review +ollama/x +local ", result.stdout, re.MULTILINE)
    assert re.search(r"^fast +none *$", result.stdout, re.MULTILINE)
    assert QUESTION in _use("claude", answer="n").stdout
    assert "To forget this choice: `devtool use --reset`." in result.stderr

    user_file.write_text(MINE + '[privacy]\nmode = "local-only"')
    result = _use("fast=ollama/y")
    assert result.exit_code == 0
    assert _table(result)["coding"] == ("claude/x", "☁ cloud, refused", GLOBAL)
    warning = flat(result.stderr)
    assert warning.count("⚠") == 1
    assert "~/.devtool.toml allows only models on this machine" in warning
    assert "or `devtool use coding=ollama/<model>`." in warning
    assert "To forget this choice: `devtool use --reset`." in warning


# ── The cloud ────────────────────────────────────────────────────────────────


def test_the_cloud_is_a_question_and_never_a_consent(
    user_file: Path, state: Path
) -> None:
    result = _use("claude", answer="n")
    assert result.exit_code == 1
    assert "claude.example.com (default, fast, coding, review)" in result.stderr
    assert "allow_cloud = true" in result.stderr
    assert "Nothing has changed." in result.stdout
    assert not state.exists()

    result = _use("claude", answer="y")
    assert result.exit_code == 0
    for purpose in GENERATION_PURPOSES:
        assert _table(result)[purpose] == ("claude/sonnet", "☁ cloud, refused", GLOBAL)
    assert user_file.read_text() == MINE


def test_a_model_of_ollama_can_be_in_the_cloud(state: Path) -> None:
    result = _use("review=kimi:cloud", answer="n")
    assert "Your code would leave this machine, for ollama.com (review)." in (
        result.stderr
    )
    assert QUESTION in result.stdout
    assert not state.exists()
    result = _use("review=kimi:cloud", answer="y")
    assert _table(result)["review"] == (
        "ollama/kimi:cloud",
        "☁ cloud, refused",
        GLOBAL,
    )
    assert "set allow_cloud = true under [privacy]" in result.stderr


def test_the_question_is_asked_once(user_file: Path) -> None:
    user_file.write_text(MINE + "[privacy]\nallow_cloud = true")
    result = _use("claude", answer="y")
    assert QUESTION in result.stdout
    assert "refuses" not in result.stderr
    assert "refused" not in result.stdout
    for again in (_use("claude"), _use("fast=small"), _use("coding=claude")):
        assert again.exit_code == 0
        assert QUESTION not in again.stdout
    result = _use("review=claude/opus", answer="y")
    assert "claude.example.com (review)" in result.stderr


def test_no_answer_is_a_no(state: Path) -> None:
    result = _use("claude")
    assert result.exit_code == 1
    assert not state.exists()


def test_a_project_that_allows_local_models_only(project: Path) -> None:
    (project / ".devtool.toml").write_text('[privacy]\nmode = "local-only"')
    result = _use("claude", "--here")
    assert result.exit_code == 1
    assert ".devtool.toml allows only models on this machine" in result.stderr
    assert QUESTION not in result.stdout

    result = _use("claude", answer="y")  # elsewhere, it may work
    assert result.exit_code == 0
    assert _table(result)["fast"] == ("claude/sonnet", "☁ cloud, refused", GLOBAL)
    assert ".devtool.toml allows only models on this machine" in result.stderr


# ── Mistakes ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["small", "--here"], "not in a git repository"),
        (["--reset", "small"], "takes no name"),
        (["small", "box"], "devtool use names two models"),
        (["reviw=small"], "Did you mean review?"),
        (["review="], "needs the name of a model"),
        (["review"], "review is a purpose, not a model"),
        (["fast=mixed"], "mixed is a profile, not a model"),
        (["box/ m"], "'box/ m' does not name a model"),
        (["fast=box/ m"], "'box/ m' does not name a model"),
        (["embedding=vectors:cloud"], "computes embeddings only on this machine"),
        (["embedding=claude/x"], "devtool computes embeddings only on this machine"),
        (["later"], "it needs a base_url"),
        (["openai"], "Name one: openai/<model>"),
    ],
)
def test_a_choice_that_cannot_work_is_not_saved(
    user_file: Path,
    state: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arguments: list[str],
    message: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    user_file.write_text(
        MINE + '[providers.later]\ntype = "openai_compat"\nmodels = { default = "x" }'
    )
    result = _use(*arguments, answer="y")
    assert result.exit_code == 1
    assert message in result.stderr
    assert "--reset`" not in result.stderr  # there is nothing to forget
    assert not state.exists()


def test_a_name_of_one_project_is_not_for_all_folders(
    project: Path, state: Path
) -> None:
    (project / ".devtool.toml").write_text('[aliases]\ntheirs = "ollama/x"')
    assert runner.invoke(app, ["config", "trust"], input="y").exit_code == 0
    for choice in ("theirs", "review=theirs"):
        result = _use(choice)
        assert result.exit_code == 1
        assert "Only the config of this project defines theirs." in result.stderr
    assert not state.exists()
    assert _models(_use("theirs", "--here"))["fast"] == "ollama/x"


def test_a_name_is_never_read_as_markup() -> None:
    assert _models(_use("review=[red]x"))["review"] == "ollama/[red]x"
