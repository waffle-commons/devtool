"""The shipped example config must stay valid TOML and load as documented (RFC 028, P0).

It once declared ``[inference.default]`` twice, which TOML forbids: ``load_config`` then
fell back to the built-in defaults, silently ignoring every copy of the example.
"""

import re
import tomllib
from pathlib import Path

import pytest

from devtool.config import load_config

EXAMPLE = Path(__file__).resolve().parent.parent / ".devtool.toml.example"


def test_example_config_is_valid_toml() -> None:
    tomllib.loads(EXAMPLE.read_text(encoding="utf-8"))


def test_example_config_loads_its_models(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / ".devtool.toml").write_text(EXAMPLE.read_text(encoding="utf-8"))
    monkeypatch.chdir(tmp_path)

    config = load_config()

    assert config.ollama_endpoint == "http://localhost:11434"
    assert config.ollama_model == "gemma3n:e4b"
    assert config.resolve_model("fast") == "qwen3.5:0.8b"
    assert config.resolve_model("coding") == "qwen3-coder:latest"
    assert config.embedding_model == "nomic-embed-text:latest"


@pytest.mark.parametrize(
    ("setting", "written", "value"),
    [
        ("request_timeout", "900", 900),
        ("show_thoughts", "false", False),
        ("keep_alive", '"1h"', "1h"),
        ("index_backend", '"linear"', "linear"),
        ("num_ctx_review", "16384", 16384),
        ("num_predict_fast", "1024", 1024),
    ],
)
def test_editing_a_setting_of_the_example_has_an_effect(
    setting: str, written: str, value: object, tmp_path: Path, monkeypatch
) -> None:
    """Some were once under [inference], where devtool does not read them."""
    line = re.compile(rf"^(# )?{setting} *= .*$", re.MULTILINE)
    example = EXAMPLE.read_text(encoding="utf-8")
    edited = line.sub(f"{setting} = {written}", example, count=1)
    (tmp_path / ".devtool.toml").write_text(edited)
    monkeypatch.chdir(tmp_path)

    assert getattr(load_config(), setting) == value
