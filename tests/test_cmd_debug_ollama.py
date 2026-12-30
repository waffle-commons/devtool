"""Tests for devtool.commands.debug_ollama — debug-ollama command."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from devtool.config import ProviderConfig
from devtool.errors import ProviderUnavailable
from devtool.main import app

runner = CliRunner()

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


def _models(*names: str) -> list[dict[str, Any]]:
    return [
        {"name": name, "size": INSTALLED.get(name, 1), "modified_at": "2025-05-10T12"}
        for name in names
    ]


@pytest.fixture
def servers(monkeypatch: pytest.MonkeyPatch, user_file: Path) -> MagicMock:
    """Every Ollama server: they all have the models above, unless a test says else."""
    user_file.write_text(CONFIG)
    list_models = MagicMock(return_value=_models(*INSTALLED))
    monkeypatch.setattr("devtool.commands.debug_ollama.list_models", list_models)
    return list_models


def test_all_models_are_installed(servers: MagicMock) -> None:
    """Ollama ignores the case of a name, and adds ``:latest`` to it."""
    result = runner.invoke(app, ["debug-ollama"])
    assert result.exit_code == 0
    assert "All configured models are available" in result.output
    assert result.output.count("✓") == 5
    for shown in (
        "http://localhost:11434",
        "coding: Deepseek-Coder",
        "embedding: nomic-embed-text",
        "gemma4:latest",
        "6.00 GB",
        "2025-05-10",
    ):
        assert shown in result.output


def test_the_server_does_not_answer(servers: MagicMock) -> None:
    servers.side_effect = ProviderUnavailable("Nobody is listening.")
    result = runner.invoke(app, ["debug-ollama"])
    assert result.exit_code == 1
    assert "Nobody is listening." in result.output
    assert "no models installed" not in result.output


def test_no_model_is_installed(servers: MagicMock) -> None:
    servers.return_value = []
    result = runner.invoke(app, ["debug-ollama"])
    assert result.exit_code == 1
    assert "Ollama is reachable but has no models installed" in result.output
    assert result.output.count("ollama pull") == 4  # gemma4 is needed twice


def test_missing_models_are_listed_once(servers: MagicMock) -> None:
    servers.return_value = _models("gemma4:e4b", "qwen:0.5b", "deepseek-coder:latest")
    result = runner.invoke(app, ["debug-ollama"])
    assert result.exit_code == 1
    assert "✓ fast → qwen:0.5b" in result.output
    assert "✗ review → gemma4 NOT INSTALLED" in result.output  # another tag
    assert "Some models are missing" in result.output
    assert result.output.count("ollama pull gemma4\n") == 1
    assert result.output.count("ollama pull nomic-embed-text\n") == 1


def test_every_server_in_use_is_checked(servers: MagicMock, user_file: Path) -> None:
    user_file.write_text("""
[providers.big]
type = "ollama"
base_url = "http://10.0.0.5:11434"
[models]
review = "big/gemma4"
""")
    result = runner.invoke(app, ["debug-ollama"])
    checked = [call.args[0].base_url for call in servers.call_args_list]
    assert checked == ["http://localhost:11434", "http://10.0.0.5:11434"]
    assert "Ollama Configuration (big)" in result.output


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
    result = runner.invoke(app, ["debug-ollama"])
    assert result.exit_code == 1
    # Without an address, the command would install the model on this machine.
    assert "  OLLAMA_HOST=http://10.0.0.5:11434 ollama pull big\n" in result.output
    assert "  ollama pull 'small; rm x'\n" in result.output  # it comes from a file

    def _first_is_down(provider: ProviderConfig) -> list[dict[str, Any]]:
        if provider.name == "ollama":
            raise ProviderUnavailable("Nobody is listening.")
        return _models("big")

    servers.side_effect = _first_is_down
    result = runner.invoke(app, ["debug-ollama"])
    assert result.exit_code == 1
    assert "Nobody is listening." in result.stderr
    assert "✓ review → big" in result.output
    assert "All configured models are available" not in result.output


def test_a_password_in_the_address_is_not_shown(
    servers: MagicMock, user_file: Path
) -> None:
    """People paste this output into bug reports."""
    user_file.write_text('[providers.ollama]\nbase_url = "http://me:hunter2@gpu.lan:1"')
    servers.return_value = _models("other")
    result = runner.invoke(app, ["debug-ollama"])
    assert "Endpoint: http://(hidden)@gpu.lan:1" in result.output
    address = "'http://(hidden)@gpu.lan:1'"
    assert f"OLLAMA_HOST={address} ollama pull gemma4\n" in result.output
    assert "hunter2" not in result.output


def test_nothing_uses_ollama(servers: MagicMock, user_file: Path) -> None:
    """Diagnosing never needs the consent to use the cloud."""
    user_file.write_text("""
[models]
default = "groq/x"
embedding = "tei/y"
""")
    result = runner.invoke(app, ["debug-ollama"])
    assert result.exit_code == 0
    assert "Nothing to check" in result.output
    servers.assert_not_called()


def test_one_model_can_be_checked_before_it_is_used(servers: MagicMock) -> None:
    result = runner.invoke(app, ["debug-ollama", "-m", "ollama/llama3"])
    assert result.exit_code == 1
    assert "ollama pull llama3" in result.output
