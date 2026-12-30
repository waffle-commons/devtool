"""Tests for devtool.config.additions — adding servers to the user's own config."""

import stat
import tomllib
from pathlib import Path

import pytest

from devtool.config import Config, load_config
from devtool.config.additions import describe_servers, extend_user_file
from devtool.errors import ConfigError
from devtool.utils.discovery import FoundServer

VLLM = FoundServer("http://localhost:8000/v1", ("org/m",), "vllm")
STUDIO = FoundServer(
    "http://localhost:1234/v1", ("text-embedding-x", "coder", "writer"), "lmstudio"
)
UNKNOWN = FoundServer("http://localhost:8080/v1", ("m",))
OWN = """\
# My settings.

[providers.box]     # the big one
type = "openai_compat"
base_url = "http://10.0.0.5:8000/v1"  # do not change

[models]
review = "box/m"
"""


def _load(text: str, user_file: Path) -> Config:
    user_file.write_text(text)
    return load_config()


# ── What it writes ───────────────────────────────────────────────────────────


def test_a_known_server_needs_only_its_address() -> None:
    """Its preset has the rest, the model that it runs included."""
    assert describe_servers([VLLM], Config()) == (
        '[providers.vllm]\nbase_url = "http://localhost:8000/v1"\n'
    )


def test_a_server_with_several_models_gets_one_for_each_kind_of_work() -> None:
    assert describe_servers([STUDIO], Config()) == (
        "# Its models: text-embedding-x, coder, writer\n"
        "[providers.lmstudio]\n"
        'base_url = "http://localhost:1234/v1"\n'
        'models = { default = "coder", embedding = "text-embedding-x" }\n'
    )


def test_an_unknown_server_counts_as_cloud(user_file: Path) -> None:
    """It may be a gateway, which sends the code somewhere else."""
    text = describe_servers([UNKNOWN], Config())
    assert "# devtool does not know this server." in text
    assert 'locality = "cloud"' in text
    provider = _load(text, user_file).provider("server-8080")
    assert provider
    assert (provider.type, provider.base_url) == ("openai_compat", UNKNOWN.base_url)
    assert (provider.locality, provider.model_for("fast")) == ("cloud", "m")


def test_a_name_is_never_used_twice(user_file: Path) -> None:
    config = _load(
        '[providers.vllm]\nbase_url = "http://10.0.0.5:8000/v1"\n'
        '[aliases]\nserver-8080 = "vllm/m"\n[profiles.vllm-2]\nfast = "vllm"\n',
        user_file,
    )
    text = describe_servers([VLLM, VLLM, UNKNOWN], config)
    added = tomllib.loads(text)["providers"]
    assert list(added) == ["vllm-3", "vllm-4", "server-8080-2"]
    assert added["vllm-3"] == {"preset": "vllm", "base_url": VLLM.base_url}


def test_no_model_is_chosen_where_there_is_none() -> None:
    empty = FoundServer("http://localhost:11434", (), "ollama")
    text = describe_servers([empty], Config())
    assert text == '[providers.ollama]\nbase_url = "http://localhost:11434"\n'


def test_a_long_list_is_cut() -> None:
    many = FoundServer(VLLM.base_url, tuple("abcdefg"), "vllm")
    text = describe_servers([many], Config())
    assert text.startswith("# Its models: a, b, c, d, e and 2 more\n")
    assert 'models = { default = "a" }' in text


def test_a_strange_name_stays_a_name(user_file: Path) -> None:
    name = 'a"] = 1 # {x}'
    strange = FoundServer(UNKNOWN.base_url, (name,))
    text = describe_servers([strange], Config())
    provider = _load(text, user_file).provider("server-8080")
    assert provider and provider.model_for("default") == name


# ── Where it writes ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("own", [OWN, OWN.rstrip("\n"), "\n", "# only a comment"])
def test_everything_that_is_there_stays(user_file: Path, own: str) -> None:
    user_file.write_text(own)
    user_file.chmod(0o640)
    longer = extend_user_file(describe_servers([VLLM, UNKNOWN], Config()))
    assert user_file.read_text() == own  # it only changes with write()
    longer.write()
    text = user_file.read_text()
    assert text.startswith(own)
    assert stat.S_IMODE(user_file.stat().st_mode) == 0o640
    config = load_config()
    assert {"vllm", "server-8080"} <= set(config.providers)
    assert ("box" in config.providers) is ("box" in own)


def test_a_file_is_made_if_there_is_none(user_file: Path) -> None:
    extend_user_file(describe_servers([VLLM], Config())).write()
    assert user_file.read_text().startswith("schema_version = 2\n\n[providers.vllm]\n")
    assert stat.S_IMODE(user_file.stat().st_mode) == 0o600
    assert load_config().providers.keys() == {"vllm"}


def test_a_link_stays_a_link(user_file: Path, tmp_path: Path) -> None:
    """People keep their settings in a repository of their own."""
    target = tmp_path / "settings.toml"
    target.write_text(OWN)
    user_file.symlink_to(target)
    extend_user_file(describe_servers([VLLM], Config())).write()
    assert user_file.is_symlink()
    assert target.read_text().startswith(OWN)
    assert "vllm" in load_config().providers


def test_the_old_format_has_to_be_converted_first(user_file: Path) -> None:
    old = '[ollama]\nendpoint = "http://localhost:11434"\n'
    user_file.write_text(old)
    with pytest.raises(ConfigError, match="old format") as raised:
        extend_user_file(describe_servers([VLLM], Config()))
    assert "devtool config migrate" in raised.value.hint
    assert user_file.read_text() == old


@pytest.mark.parametrize(
    "own",
    [
        'providers = { box = { type = "ollama", base_url = "http://localhost:1" } }\n',
        '[providers.vllm]\nbase_url = "http://localhost:1/v1"\n',
        '[aliases]\nvllm = "ollama/m"\n',
    ],
)
def test_nothing_is_added_if_the_result_would_not_be_valid(
    user_file: Path, own: str
) -> None:
    user_file.write_text(own)
    with pytest.raises(ConfigError, match="would not be valid") as raised:
        extend_user_file(describe_servers([VLLM], Config()))
    assert "It has not changed." in raised.value.hint
    assert user_file.read_text() == own


def test_the_reason_is_given_if_it_cannot_be_written(
    user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _refuse(path: Path, text: str) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("devtool.config.additions.write_private", _refuse)
    with pytest.raises(ConfigError, match="cannot be written: Permission denied"):
        extend_user_file(describe_servers([VLLM], Config())).write()
