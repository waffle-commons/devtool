"""Tests for converting an old config file: the result must mean exactly the same."""

import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

from devtool.config.legacy import is_legacy
from devtool.config.loader import load_config
from devtool.config.migration import convert, find_old_files, write_converted
from devtool.errors import ConfigError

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
def test_the_converted_file_means_the_same(user_file: Path, text: str) -> None:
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
    assert convert(old) == """\
# Settings of devtool. .devtool.toml.example describes all of them.
# Converted from the old format: .devtool.toml.bak has your version, with its comments.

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
    backups = [user_file.with_name(f".devtool.toml.bak{n}") for n in ("", "2", "3")]
    for number, backup in enumerate(backups):
        text = f"[ollama]\nnum_ctx = {number + 1}\n"
        user_file.write_text(text)
        user_file.chmod(0o640)
        [old] = find_old_files()
        assert write_converted(old) == f"~/{backup.name}"
        assert backup.read_text() == text
        assert backup.name in user_file.read_text()
        for file in (backup, user_file):
            assert file.stat().st_mode & 0o777 == 0o640
    assert sorted(user_file.parent.iterdir()) == sorted([user_file, *backups])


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
    names = {path.name for path in user_file.parent.iterdir()}
    assert names == {".devtool.toml", ".devtool.toml.bak"}
