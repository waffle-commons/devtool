"""Tests for what no command that checks providers may do: tell a secret, or change a file."""

from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from devtool.config.providers import PRESETS
from devtool.main import app

from .fake_servers import FakeServer, openai

Start = Callable[[Mapping[str, Any]], FakeServer]


def _list_files() -> dict[Path, bytes]:
    """Return what the home folder and the current one contain."""
    paths = [*Path.home().rglob("*"), *Path.cwd().rglob("*")]
    return {path: path.read_bytes() for path in paths if path.is_file()}


@pytest.fixture
def servers(
    start: Start, user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, FakeServer]:
    """Two providers, by the secret that they get: a key, and a password."""
    shop, box = start(openai("m")), start(openai("m", "vectors"))
    user_file.write_text(f"""
[routing]
default_provider = "box"
[privacy]
allow_cloud = true
[providers.box]
type = "openai_compat"
base_url = "{box.url.replace('//', '//me:not-a-real-password@')}/v1"
models = {{ default = "m", embedding = "vectors" }}
[providers.shop]
type = "openai_compat"
base_url = "{shop.url}/v1"
locality = "cloud"
api_key = "ENV:SHOP_KEY"
[models]
review = "shop/m"
""")
    monkeypatch.setenv("SHOP_KEY", "not-a-real-key")
    preset = replace(PRESETS["vllm"], base_url=f"{start(openai('a')).url}/v1")
    monkeypatch.setattr("devtool.utils.discovery.PRESETS", {"vllm": preset})
    return {"not-a-real-key": shop, "not-a-real-password": box}


@pytest.mark.parametrize("works", [True, False])
@pytest.mark.parametrize(
    "command, asks",
    [
        ("providers list --all", False),
        ("providers test", True),
        ("providers discover --write", False),
        ("models", True),
        ("doctor", True),
        ("debug-ollama", True),
    ],
)
def test_no_secret_is_told_and_no_file_is_changed(
    servers: dict[str, FakeServer], command: str, asks: bool, works: bool
) -> None:
    if not works:  # then each server repeats the secret that it gets
        for secret, server in servers.items():
            refusal = (401, {"error": f"I do not know {secret}."})
            server.answers = dict.fromkeys(server.answers, refusal)
    before = _list_files()
    result = CliRunner().invoke(
        app, command.split(), input="n\n", catch_exceptions=False
    )
    after = _list_files()

    assert all(any(server.keys) is asks for server in servers.values())
    own = Path.home() / ".devtool"
    assert {p: raw for p, raw in after.items() if own not in p.parents} == before
    written = [raw for path, raw in after.items() if path not in before]
    assert bool(written) is asks
    for text in (result.output.encode(), *written):
        assert not any(secret.encode() in text for secret in servers)
