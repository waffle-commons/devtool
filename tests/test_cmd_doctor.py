"""Tests for devtool.commands.doctor — doctor, and debug-ollama, which it replaces."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner, Result

from devtool.config import ProviderConfig
from devtool.errors import ProviderResponseError, ProviderUnavailable
from devtool.main import app
from devtool.utils.discovery import FoundServer

from .terminal import flat

CONFIG = """
[providers.ollama]
models = { default = "gemma4", fast = "qwen:0.5b", coding = "Deepseek-Coder" }
"""
INSTALLED = {
    "gemma4:latest": 6_000_000_000,
    "qwen:0.5b": 500_000_000,
    "deepseek-coder:latest": 0,
    "nomic-embed-text:latest": 300_000_000,
}
GIB = 2**30


def _run(*arguments: str) -> Result:
    result = CliRunner().invoke(app, arguments, catch_exceptions=False)
    assert "not-a-real" not in result.output
    return result


def _models(*names: str) -> list[dict[str, Any]]:
    return [
        {"name": name, "size": INSTALLED.get(name, 1), "modified_at": "2025-05-10T12"}
        for name in names
    ]


@pytest.fixture(autouse=True)
def machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """A machine with 16 GiB of memory, where no other server runs."""
    monkeypatch.setattr("devtool.commands.doctor.find_servers", list)
    monkeypatch.setattr("devtool.commands.doctor.total_memory", lambda: 16 * GIB)


@pytest.fixture
def servers(monkeypatch: pytest.MonkeyPatch, user_file: Path) -> MagicMock:
    """Every server: they all have the models above, unless a test says else."""
    user_file.write_text(CONFIG)
    list_models = MagicMock(return_value=_models(*INSTALLED))
    monkeypatch.setattr("devtool.container.list_models", list_models)
    return list_models


def test_all_models_are_installed(servers: MagicMock) -> None:
    """Ollama ignores the case of a name, and adds ``:latest`` to it."""
    result = _run("doctor")
    assert result.exit_code == 0, result.output
    for shown in (
        "✓ coding → ollama/Deepseek-Coder (local, config)",
        "✓ ollama answers.",
        "✓ ollama has gemma4:latest (default, review).",
        "✓ ollama has deepseek-coder:latest (coding).",
        "✓ ollama has nomic-embed-text:latest (embedding).",
        "✓ gemma4:latest takes 5.6 GiB of the 16.0 GiB of memory of this machine.",
    ):
        assert shown in result.output
    assert "deepseek-coder:latest takes" not in result.output  # nobody knows its size
    assert result.output.count("gemma4:latest takes") == 1


def test_the_old_name_still_works(servers: MagicMock) -> None:
    result = _run("debug-ollama")
    assert result.exit_code == 0, result.output
    assert "`devtool doctor` replaces `devtool debug-ollama`." in result.stderr
    assert "✓ ollama answers." in result.stdout
    assert "debug-ollama" not in _run("--help").output


def test_the_server_does_not_answer(servers: MagicMock) -> None:
    servers.side_effect = ProviderUnavailable("Nobody is listening.", hint="Start it.")
    result = _run("doctor")
    assert result.exit_code == 1
    assert "✗ ollama: Nobody is listening.\n    → Start it." in result.output
    assert "ollama pull" not in result.output


def test_no_model_is_installed(servers: MagicMock) -> None:
    servers.return_value = []
    result = _run("doctor")
    assert result.exit_code == 1
    assert "✓ ollama answers." in result.output
    assert result.output.count("ollama pull") == 4  # gemma4 is needed twice


def test_missing_models_are_listed_once(servers: MagicMock) -> None:
    servers.return_value = _models("gemma4:e4b", "qwen:0.5b", "deepseek-coder:latest")
    result = _run("doctor")
    assert result.exit_code == 1
    assert "✓ ollama has qwen:0.5b (fast)." in result.output
    assert "✗ ollama does not have gemma4 (default, review)." in result.output
    advice = "→ Run `ollama pull gemma4`. Did you mean gemma4:e4b?\n"  # another tag
    assert result.output.count(advice) == 1
    assert result.output.count("→ Run `ollama pull nomic-embed-text`.\n") == 1


def test_every_server_in_use_is_checked(servers: MagicMock, user_file: Path) -> None:
    user_file.write_text("""
[providers.big]
type = "ollama"
base_url = "http://10.0.0.5:11434"
[models]
review = "big/gemma4"
""")
    result = _run("doctor")
    checked = [call.args[0].base_url for call in servers.call_args_list]
    assert checked == ["http://localhost:11434", "http://10.0.0.5:11434"]
    assert "✓ review → big/gemma4 (network, config)" in result.output
    assert "✓ big has gemma4:latest (review)." in result.output
    assert result.output.count("gemma4:latest takes") == 1  # not the one over there


def test_one_server_that_is_down_does_not_hide_the_others(
    servers: MagicMock, user_file: Path
) -> None:
    user_file.write_text("""
[providers.gpu]
type = "ollama"
base_url = "http://10.0.0.5:11434"
[models]
review = "gpu/big"
fast = "small; rm x"
""")
    servers.side_effect = lambda provider: (
        _models(*INSTALLED) if provider.name == "ollama" else _models("other")
    )
    result = _run("doctor")
    assert result.exit_code == 1
    # Without an address, the command would install the model on this machine.
    assert "`OLLAMA_HOST=http://10.0.0.5:11434 ollama pull big`" in result.output
    assert "`ollama pull 'small; rm x'`" in result.output  # it comes from a file

    def _first_is_down(provider: ProviderConfig) -> list[dict[str, Any]]:
        if provider.name == "ollama":
            raise ProviderUnavailable("Nobody is listening.")
        return _models("big")

    servers.side_effect = _first_is_down
    result = _run("doctor")
    assert result.exit_code == 1
    assert "✗ ollama: Nobody is listening." in result.output
    assert "✓ gpu has big (review)." in result.output


def test_a_password_in_the_address_is_not_shown(
    servers: MagicMock, user_file: Path
) -> None:
    """People paste this output into bug reports."""
    user_file.write_text(
        '[providers.ollama]\nbase_url = "https://me:hunter2@gpu.lan:1"'
    )
    servers.return_value = _models("other")
    result = _run("doctor")
    address = "'https://(hidden)@gpu.lan:1'"
    assert f"`OLLAMA_HOST={address} ollama pull gemma4`" in result.output
    assert "hunter2" not in result.output


def test_a_model_can_be_checked_before_it_is_used(servers: MagicMock) -> None:
    result = _run("doctor", "-m", "ollama/llama3")
    assert result.exit_code == 1
    assert "ollama pull llama3" in result.output


def test_the_settings_are_named(
    servers: MagicMock, project: Path, user_file: Path
) -> None:
    """Who decides about privacy is part of that."""
    result = _run("doctor")
    assert "✓ No mistake in ~/.devtool.toml.\n" in result.output
    assert "but not to the cloud: you have not allowed it." in result.output
    assert "✓ What goes to another machine is listed in ~/.devtool/egress.log." in (
        result.output
    )
    (project / ".devtool.toml").write_text('[privacy]\nmode = "local-only"\n')
    result = _run("doctor")
    assert "✓ No mistake in ~/.devtool.toml and .devtool.toml.\n" in result.output
    assert "stays on this machine: .devtool.toml says so." in result.output
    assert "egress.log" not in result.output

    user_file.unlink()
    (project / ".devtool.toml").unlink()
    result = _run("doctor")
    assert "✓ There is no config file, so the built-in settings apply." in result.output


def test_a_mistake_in_the_config_stops_it(servers: MagicMock, user_file: Path) -> None:
    user_file.write_text("[models]\nfastt = 'x'")
    result = _run("doctor")
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "Did you mean fast?" in flat(result.stderr)
    servers.assert_not_called()


CLOUD = """
[providers.shop]
type = "openai_compat"
base_url = "https://api.shop.example/v1"
api_key = "ENV:SHOP_KEY"
[models]
review = "shop/m"
fast = "shop/m"
"""


def test_a_model_that_is_not_allowed_is_reported_once_with_all_its_purposes(
    servers: MagicMock, user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its provider is asked all the same: its list needs no consent."""
    monkeypatch.setenv("SHOP_KEY", "not-a-real-key")
    user_file.write_text(CLOUD)
    result = _run("doctor")
    assert result.exit_code == 1
    assert "✗ fast, review → shop/m is in the cloud: your code would" in result.output
    assert result.output.count("add --allow-cloud for this run") == 1
    assert "✓ shop answers." in result.output
    assert "⚠ shop does not list m (fast, review)." in result.output

    result = _run("doctor", "--allow-cloud")
    assert result.exit_code == 0, result.output  # ⚠ alone is no failure
    assert "✓ fast, review → shop/m (☁ cloud, config)" in result.output


def test_a_missing_key_is_wrong(servers: MagicMock, user_file: Path) -> None:
    user_file.write_text(CLOUD + "[privacy]\nallow_cloud = true\n")
    result = _run("doctor")
    assert result.exit_code == 1
    assert "✗ shop needs an API key, and the variable SHOP_KEY is not" in result.output
    assert [call.args[0].name for call in servers.call_args_list] == ["ollama"]


def test_a_provider_that_cannot_be_used_is_reported_once(
    servers: MagicMock, user_file: Path
) -> None:
    user_file.write_text("[models]\nreview = 'foundry-local/m'")
    result = _run("doctor")
    assert result.exit_code == 1
    reason = "foundry-local cannot be used: it has no fixed address"
    assert f"✗ review → {reason}" in result.output
    assert result.output.count("foundry-local cannot be used") == 1


def test_a_purpose_without_a_model_is_wrong(
    servers: MagicMock, user_file: Path
) -> None:
    user_file.write_text("[models]\nembedding = 'vllm'")
    result = _run("doctor")
    assert result.exit_code == 1
    assert "✗ embedding → vllm has no model for the purpose" in result.output
    assert "Index of this folder" not in result.output


def test_nobody_else_is_asked_if_only_this_machine_is_allowed(
    servers: MagicMock, user_file: Path
) -> None:
    user_file.write_text(CLOUD)
    result = _run("doctor", "--local-only")
    assert result.exit_code == 1
    assert "✗ shop is not asked: it is on another machine" in result.output
    assert [call.args[0].name for call in servers.call_args_list] == ["ollama"]


def test_a_server_without_a_list_may_still_work(servers: MagicMock) -> None:
    servers.side_effect = ProviderResponseError("This is no list.")
    result = _run("doctor")
    assert result.exit_code == 0
    text = "⚠ ollama does not tell which models it has: This is no list."
    assert text in result.output
    assert "Memory" not in result.output


@pytest.mark.parametrize("memory, is_shown", [(0, False), (7 * GIB, True)])
def test_a_model_can_be_too_big_for_the_machine(
    servers: MagicMock, monkeypatch: pytest.MonkeyPatch, memory: int, is_shown: bool
) -> None:
    """Not every system tells how much memory it has."""
    monkeypatch.setattr("devtool.commands.doctor.total_memory", lambda: memory)
    result = _run("doctor")
    assert result.exit_code == 0  # it may work, slowly
    warning = "⚠ gemma4:latest takes 5.6 GiB of the 7.0 GiB of memory"
    assert (warning in result.output) is is_shown
    assert ("Memory" in result.output) is is_shown


def test_other_servers_of_this_machine_are_shown(
    servers: MagicMock, user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The advice comes once, after the last one."""
    found = [
        FoundServer("http://localhost:11434", ("m",), "ollama"),
        FoundServer("http://localhost:8000/v1", ("m",), "vllm"),
        FoundServer("http://localhost:8080/v1", ("m",)),
        FoundServer("http://localhost:1234/v1", ("m",), "lmstudio"),
    ]
    monkeypatch.setattr("devtool.commands.doctor.find_servers", lambda: found)
    user_file.write_text("[models]\nreview = 'lmstudio/m'")  # used, but not declared
    result = _run("doctor")
    [part] = result.output.split("Other servers on this machine\n")[1:]
    assert part == (
        "  ✓ vllm answers at http://localhost:8000/v1.\n"
        "  ✓ An unknown server answers at http://localhost:8080/v1.\n"
        "    → `devtool providers discover` shows how to use what is here.\n"
    )


def test_the_index_of_the_folder_is_checked(servers: MagicMock, project: Path) -> None:
    folder = project / ".devtool" / "vectorstore"
    folder.mkdir(parents=True)
    for name in ("metadata.json", "index.faiss"):
        (folder / name).write_bytes(b"")
    result = _run("doctor")
    assert result.exit_code == 0
    text = "⚠ The index of this folder cannot be used: an older version of devtool made"
    assert text in result.output
