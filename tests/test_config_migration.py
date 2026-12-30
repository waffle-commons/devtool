"""Tests for converting an old config file: the result must mean exactly the same."""

import re
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

from devtool.config.files import find_project_files, read_project_file
from devtool.config.legacy import is_legacy
from devtool.config.loader import load_config
from devtool.config.migration import convert, find_old_files, write_converted
from devtool.errors import ConfigError
from devtool.utils.trust_store import write_trusted

from .test_config_legacy import EXAMPLE_1, EXAMPLE_2, EXAMPLE_3, EXAMPLE_4, RFC_017

# Made from the first example, with settings in the two places that people used.
USUAL = """
# RFC 017: Multi-provider LLM routing
[inference]
show_thoughts = true
index_backend = "faiss"

[inference.default]
provider = "ollama"
endpoint = "http://localhost:11434"
keep_alive = "10m"

[ollama]
request_timeout = 600   # a comment

[models]
default   = "model-a:latest"
coding    = "model-b"
fast      = "model-c:1b"
review    = "model-b"
embedding = "nomic-embed-text:latest"
"""
EVERYTHING = """
[inference]
show_thoughts = false
[inference.default]
provider = "openai"
endpoint = "ENV:MY_SERVER"
api_key = "ENV:OPENAI_API_KEY"
[inference.embedding]
endpoint = "http://10.0.0.9:11434"
keep_alive = "1h"
[ollama]
keep_alive = -1
index_backend = "linear"
num_ctx = 100
num_predict_review = -1
[models]
default = "a/b"
review = { provider = "openai", endpoint = "https://api.groq.com/openai/v1", api_key = "ENV:G", model = "c/d" }
coding = { endpoint = "http://gpu.lan:11434", model = "e" }
embedding = "f"
[privacy]
mode = "local-first"
"""


@pytest.mark.parametrize(
    "text",
    [USUAL, EXAMPLE_1, EXAMPLE_2, EXAMPLE_3, EXAMPLE_4, RFC_017, EVERYTHING],
    ids=["usual", "local", "remote", "openai", "mixed", "rfc017", "everything"],
)
def test_the_converted_file_means_the_same(
    user_file: Path, text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MY_SERVER", "http://localhost:8000")
    user_file.write_text(text)
    before = load_config()
    [old] = find_old_files()
    write_converted(old)
    after = load_config()
    assert after == replace(before, warnings=())
    assert find_old_files() == []
    data = tomllib.loads(user_file.read_text())
    assert data["schema_version"] == 2
    assert not is_legacy(data)


def test_the_result_is_easy_to_read(user_file: Path) -> None:
    user_file.write_text(USUAL)
    [old] = find_old_files()
    text = convert(old).replace(Path.home().name, "HOME")
    assert text == """\
# Settings of devtool. .devtool.toml.example describes all of them.
# Converted from the old format. Yours: ~/.devtool/backups/HOME.devtool.toml

schema_version = 2

[routing]
default_provider = "ollama"

[general]
request_timeout = 600
show_thoughts = true

[rag]
index_backend = "faiss"

[providers.ollama]
type = "ollama"
base_url = "http://localhost:11434"
keep_alive = "10m"
models = { default = "model-a:latest", fast = "model-c:1b", coding = "model-b", review = "model-b", embedding = "nomic-embed-text:latest" }
"""


def test_the_old_version_is_kept(user_file: Path) -> None:
    folder = Path.home() / ".devtool" / "backups"
    names = [f"{Path.home().name}.devtool.toml{end}" for end in ("", ".2", ".3")]
    for number, name in enumerate(names):
        text = f"[ollama]\nnum_ctx = {number + 1}\n"
        user_file.write_text(text)
        user_file.chmod(0o640)
        [old] = find_old_files()
        assert write_converted(old) == f"~/.devtool/backups/{name}"
        assert (folder / name).read_text() == text
        assert f"Yours: ~/.devtool/backups/{name}\n" in user_file.read_text()
        assert (folder / name).stat().st_mode & 0o777 == 0o600  # it may contain a key
        assert user_file.stat().st_mode & 0o777 == 0o640
    assert sorted(path.name for path in folder.iterdir()) == names


def test_the_old_version_never_goes_through_a_link(user_file: Path) -> None:
    folder = Path.home() / ".devtool" / "backups"
    folder.mkdir(parents=True)
    (folder / f"{Path.home().name}.devtool.toml").symlink_to(folder / "missing")
    user_file.write_text(USUAL)
    [old] = find_old_files()
    assert write_converted(old).endswith(".devtool.toml.2")
    assert not (folder / "missing").exists()


def test_a_linked_file_stays_a_link(user_file: Path, tmp_path: Path) -> None:
    """People keep such files in a repository, with a link in their home folder."""
    real = tmp_path / "dotfiles.toml"
    real.write_text(USUAL)
    user_file.symlink_to(real)
    [old] = find_old_files()
    write_converted(old)
    assert user_file.is_symlink()
    assert "schema_version = 2" in real.read_text()


def test_a_project_file_is_converted_too(project: Path, user_file: Path) -> None:
    user_file.write_text(USUAL)
    theirs = project / ".devtool.toml"
    theirs.write_text(EXAMPLE_1)
    before = load_config()
    mine, old = find_old_files()
    assert (mine.label, old.label) == ("~/.devtool.toml", ".devtool.toml")
    write_converted(old)
    write_converted(mine)
    assert load_config() == replace(before, warnings=())
    assert "Yours" not in theirs.read_text()  # its other readers have no backup
    assert {path.name for path in project.iterdir()} == {".git", ".devtool.toml"}


@pytest.mark.parametrize("text", [EXAMPLE_1, EXAMPLE_2, EXAMPLE_3], ids="123")
def test_a_converted_project_file_works_for_the_whole_team(
    project: Path, user_file: Path, text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whoever converts it may have these servers already, with other names."""
    theirs = project / ".devtool.toml"
    results = []
    for mine in ("", text, "[providers.x]\ntype = 'ollama'\nbase_url = 'http://x'"):
        user_file.write_text(mine)
        theirs.write_text(text)
        old = find_old_files()[-1]
        results.append(convert(old))
    assert len(set(results)) == 1

    user_file.write_text("")
    write_trusted({str(theirs.resolve()): old.digest})
    before = load_config()
    write_converted(old)
    [new] = map(read_project_file, find_project_files())
    write_trusted({str(theirs.resolve()): new.digest})
    after = load_config()
    assert after == replace(before, warnings=())


def test_a_project_file_that_is_a_link_is_left_alone(
    project: Path, tmp_path: Path
) -> None:
    """Whoever wrote the repository chose where it leads."""
    real = tmp_path / "elsewhere.toml"
    real.write_text(USUAL)
    (project / ".devtool.toml").symlink_to(real)
    [old] = find_old_files()
    with pytest.raises(ConfigError, match="is a link") as caught:
        write_converted(old)
    assert "where the file itself is" in caught.value.hint
    assert real.read_text() == USUAL


@pytest.mark.parametrize("name", ["a b", "x\n[privacy]", "é"])
def test_any_folder_name_gives_a_backup(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / name).mkdir()
    (tmp_path / name / ".devtool.toml").write_text(USUAL)
    monkeypatch.chdir(tmp_path / name)
    [old] = find_old_files()
    backup = write_converted(old)
    assert re.fullmatch(r"~/\.devtool/backups/[\w-]+\.devtool\.toml", backup)
    assert Path(backup).expanduser().read_text() == USUAL


@pytest.mark.parametrize(
    ("text", "value", "expected"),
    [
        (
            "[ollama]\nendpoint = 'ENV:MY_URL'",
            None,
            "ollama.endpoint: The variable MY_URL is not set, so devtool cannot tell "
            "where this server is. Set it first.",
        ),
        (
            "[inference.default]\nprovider = 'openai'\nendpoint = 'ENV:MY_URL'",
            "http://localhost:8000/api",
            "inference.default.endpoint: The new format does not add /v1 to MY_URL. Add "
            "it there first.",
        ),
        (
            "[models]\nfast = { model = 'ENV:MY_URL' }",
            "tiny",
            "models.fast.model: The new format has no variables for models. Name the "
            "model first.",
        ),
    ],
    ids=["address not set", "version", "model"],
)
def test_what_the_new_format_cannot_say(
    text: str,
    value: str | None,
    expected: str,
    user_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A guess could change where code goes. The old file itself keeps working."""
    if value:
        monkeypatch.setenv("MY_URL", value)
    user_file.write_text(text)
    [old] = find_old_files()
    with pytest.raises(ConfigError) as caught:
        write_converted(old)
    assert caught.value.message == f"~/.devtool.toml, {expected}"
    assert "This file has not changed." in caught.value.hint
    assert user_file.read_text() == text
    assert not (Path.home() / ".devtool").exists()


def test_a_failure_changes_nothing(
    user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_file.write_text(USUAL)
    [old] = find_old_files()
    real_replace = Path.replace

    def fail_at_the_end(self: Path, target: Path) -> Path:
        if target.name == ".devtool.toml":
            raise OSError(28, "No space left on device")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_at_the_end)
    with pytest.raises(ConfigError, match="cannot be converted: No space left"):
        write_converted(old)
    assert user_file.read_text() == USUAL
    assert [path.name for path in user_file.parent.glob("*.toml*")] == [user_file.name]
