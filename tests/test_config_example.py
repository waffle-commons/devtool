"""The shipped example config must stay valid TOML and load as documented (RFC 028, P0).

It once declared ``[inference.default]`` twice, which TOML forbids: ``load_config`` then
fell back to the built-in defaults, silently ignoring every copy of the example.
"""

import re
import tomllib
from pathlib import Path

import pytest

from devtool.config import Config, load_config
from devtool.services.routing import resolve_route

EXAMPLE = Path(__file__).resolve().parent.parent / ".devtool.toml.example"


def _options(config: Config, purpose: str) -> tuple[int | None, int | None]:
    options = resolve_route(purpose, config).options
    return options.context_window, options.max_output_tokens


def test_example_config_is_valid_toml() -> None:
    tomllib.loads(EXAMPLE.read_text(encoding="utf-8"))


def test_example_config_loads_its_models(user_file: Path) -> None:
    user_file.write_text(EXAMPLE.read_text(encoding="utf-8"))
    config = load_config()
    assert config.provider("ollama").base_url == "http://localhost:11434"
    models = {
        purpose: resolve_route(purpose, config).label
        for purpose in ("default", "fast", "coding", "embedding")
    }
    assert models == {
        "default": "ollama/gemma3n:e4b",
        "fast": "ollama/qwen3.5:0.8b",
        "coding": "ollama/qwen3-coder:latest",
        "embedding": "ollama/nomic-embed-text:latest",
    }


@pytest.mark.parametrize(
    ("setting", "written", "read"),
    [
        ("request_timeout", "900", lambda c: c.request_timeout == 900),
        ("show_thoughts", "false", lambda c: c.show_thoughts is False),
        ("keep_alive", '"1h"', lambda c: c.provider("ollama").keep_alive == "1h"),
        ("index_backend", '"linear"', lambda c: c.index_backend == "linear"),
        ("num_ctx_review", "16384", lambda c: _options(c, "review")[0] == 16384),
        ("num_predict_fast", "1024", lambda c: _options(c, "fast")[1] == 1024),
    ],
)
def test_editing_a_setting_of_the_example_has_an_effect(
    setting: str, written: str, read, user_file: Path
) -> None:
    """Some were once under [inference], where devtool does not read them."""
    line = re.compile(rf"^(# )?{setting} *= .*$", re.MULTILINE)
    example = EXAMPLE.read_text(encoding="utf-8")
    user_file.write_text(line.sub(f"{setting} = {written}", example, count=1))
    assert read(load_config())
