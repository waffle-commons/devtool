"""The example config must work as it is written, and describe every setting (RFC 028).

It once declared ``[inference.default]`` twice, which TOML forbids: every copy of it was
silently ignored.
"""

import re
import tomllib
from collections.abc import Iterator
from pathlib import Path

import pytest

from devtool.config import PURPOSES, Config, Selection, load_config
from devtool.config.model import BUILTIN_OPTIONS
from devtool.config.providers import PRESETS
from devtool.config.schema import SCHEMA, Named, Node, Table
from devtool.errors import ConfigError, PolicyError
from devtool.services.routing import check_route, resolve_route

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = (ROOT / ".devtool.toml.example").read_text(encoding="utf-8")
WITH_EXAMPLES = re.sub(r"^#(?=[^\s#])", "", EXAMPLE, flags=re.MULTILINE)
OLD_EXAMPLE = (ROOT / "tests/fixtures/old_example.toml").read_text(encoding="utf-8")


def _load(user_file: Path, text: str) -> Config:
    user_file.write_text(text, encoding="utf-8")
    user_file.chmod(0o600)
    return load_config()


def _routes(config: Config, *selections: Selection) -> dict[str, str]:
    return {p: resolve_route(p, config, selections).label for p in PURPOSES}


AS_SHIPPED = {
    "default": "ollama/gemma3n:e4b",
    "fast": "ollama/qwen3.5:0.8b",
    "coding": "ollama/qwen3-coder:latest",
    "review": "ollama/qwen3-coder:latest",
    "embedding": "ollama/nomic-embed-text:latest",
}


def test_the_example_as_it_is(user_file: Path) -> None:
    config = _load(user_file, EXAMPLE)
    assert _routes(config) == AS_SHIPPED
    assert config.warnings == ()
    # Apart from the models, it says what applies without a file.
    default = Config()
    assert config.provider("ollama").base_url == default.provider("ollama").base_url
    assert config.provider("ollama").keep_alive == default.provider("ollama").keep_alive
    for field in ("privacy", "request_timeout", "show_thoughts", "index_backend"):
        assert getattr(config, field) == getattr(default, field)


def test_all_examples_together(user_file: Path) -> None:
    assert WITH_EXAMPLES.count("\n[") == EXAMPLE.count("\n[") + 17
    config = _load(user_file, WITH_EXAMPLES)
    assert config.warnings == ()
    assert _routes(config) == {
        **AS_SHIPPED,
        "coding": "vllm/default",
        "review": "gpu/gemma3:27b",
    }
    assert config.options == BUILTIN_OPTIONS
    assert resolve_route("review", config).options.temperature == 0.2
    here = config.providers["gpu"].purpose_options["review"]
    assert here.context_window == 32768
    places = {name: config.provider(name).locality for name in config.providers}
    assert places == {
        "ollama": "local",
        "gpu": "lan",
        "vllm": "local",
        "huggingface": "cloud",
        "bge": "local",
        "groq-work": "cloud",
        "azure-openai": "cloud",
        "claude": "cloud",
        "agy": "cloud",
    }


@pytest.mark.parametrize(
    ("selection", "review"),
    [
        (Selection("flags", profile="heavy"), "gpu/gemma3:27b"),
        (Selection("flags", {"review": "gemma3:27b"}), "ollama/gemma3:27b"),
        (Selection("flags", model="big"), "gpu/gemma3:27b"),
        (Selection("flags", model="lmstudio/x"), "lmstudio/x"),
        (Selection("flags", provider="huggingface"), "huggingface/openai/gpt-oss-120b"),
        (Selection("flags", provider="groq-work"), "groq-work/openai/gpt-oss-20b"),
    ],
)
def test_what_the_example_says_about_names(
    user_file: Path, selection: Selection, review: str
) -> None:
    config = _load(
        user_file, WITH_EXAMPLES.replace("allow_cloud = false", "allow_cloud = true")
    )
    assert _routes(config, selection)["review"] == review
    check_route(resolve_route("review", config, [selection]), config)


def test_the_model_that_devtool_runs_itself(user_file: Path) -> None:
    config = _load(user_file, WITH_EXAMPLES)
    route = resolve_route(
        "embedding", config, [Selection("flags", {"embedding": "bge"})]
    )
    check_route(route, config)
    assert route.label == "bge/BAAI/bge-small-en-v1.5"


def test_a_mistake_in_the_name_of_a_provider(user_file: Path) -> None:
    """The example explains which way of writing a model notices it."""
    assert '{ provider = "gpu", model = "gemma3:27b" }' in EXAMPLE

    def _review(reference: str) -> str:
        text = WITH_EXAMPLES.replace('\nprofile = "heavy"', "")  # it decides first
        text = text.replace('\nreview = "gpu"', f"\nreview = {reference}")
        assert text.count(f"\nreview = {reference}\n") == 1
        return _routes(_load(user_file, text))["review"]

    assert _review('{ provider = "gpu", model = "gemma3:27b" }') == "gpu/gemma3:27b"
    assert _review('"gpux/gemma3:27b"') == "ollama/gpux/gemma3:27b"
    with pytest.raises(ConfigError, match="gpux"):
        _review('{ provider = "gpux", model = "gemma3:27b" }')


def test_the_third_mode(user_file: Path) -> None:
    text = EXAMPLE.replace('mode = "local-first"', 'mode = "cloud-allowed"')
    with pytest.raises(ConfigError, match='contradicts mode = "cloud-allowed"'):
        _load(user_file, text)
    text = re.sub("^allow_cloud = false.*\n", "", text, flags=re.MULTILINE)
    assert _load(user_file, text).privacy.cloud_allowed


def _settings(node: Node) -> Iterator[str]:
    if isinstance(node, Table):
        for key, inner in node.keys.items():
            yield key
            yield from _settings(inner)
    elif isinstance(node, Named):
        yield from _settings(node.item)


def test_the_example_describes_every_setting() -> None:
    written = set(
        re.findall(r"(?:^#?|[\[.\"{] ?)(\w+)(?: *=|[\].\"])", EXAMPLE, re.MULTILINE)
    )
    assert set(_settings(SCHEMA)) - written == set()


def test_the_example_lists_the_cloud_providers() -> None:
    [listed] = re.findall(r"^#   in the cloud ((?:[\w, -]|\n# {2,})+)", EXAMPLE, re.M)
    known = {
        name
        for name, preset in PRESETS.items()
        if preset.locality == "cloud" and preset.api_key
    }
    assert set(re.findall(r"[\w-]+", listed)) == known
    [listed] = re.findall(r"^#   on this machine ([\w, -]+)", EXAMPLE, re.M)
    assert set(re.findall(r"[\w-]+", listed)) < set(PRESETS)


def test_the_config_in_the_readme(user_file: Path, project: Path) -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    first, servers, rules = re.findall(r"```toml\n(.*?)```", readme, re.DOTALL)
    config = _load(user_file, first)
    assert config.warnings == ()
    assert _routes(config)["fast"] == "ollama/qwen3:0.6b"
    config = _load(user_file, first + servers)
    assert config.warnings == ()
    assert _routes(config)["review"] == "gpu/gemma3:27b"
    assert _routes(config)["coding"] == "ollama/qwen3-coder:latest"
    route = resolve_route(
        "default", config, [Selection("flags", provider="huggingface")]
    )
    assert (route.provider.host, route.provider.locality) == (
        "router.huggingface.co",
        "cloud",
    )

    def _check(purpose: str, *selections: Selection) -> None:
        check_route(resolve_route(purpose, config, selections), config)

    cloud = Selection("flags", provider="huggingface")
    consent = "[privacy]\nallow_cloud = true\n"
    config = _load(user_file, first + servers + consent)
    _check("default", cloud)
    (project / ".devtool.toml").write_text(rules)  # it forbids the cloud, and only that
    config = _load(user_file, first + servers + consent)
    assert config.warnings == ()
    _check("review")
    with pytest.raises(PolicyError):
        _check("default", cloud)
    (project / ".devtool.toml").write_text('[privacy]\nmode = "local-only"\n')
    config = _load(user_file, first + servers + consent)
    _check("default")
    with pytest.raises(PolicyError):
        _check("review")


# ── The example before RFC 028: many people have a copy ──────────────────────


def _options(config: Config, purpose: str) -> tuple[int | None, int | None]:
    options = resolve_route(purpose, config).options
    return options.context_window, options.max_output_tokens


def test_the_old_example_still_works(user_file: Path) -> None:
    config = _load(user_file, OLD_EXAMPLE)
    assert _routes(config) == AS_SHIPPED
    [warning] = config.warnings
    assert "is in the old format. It still works" in warning
    tomllib.loads(OLD_EXAMPLE)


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
def test_editing_a_setting_of_the_old_example_has_an_effect(
    setting: str, written: str, read, user_file: Path
) -> None:
    line = re.compile(rf"^(# )?{setting} *= .*$", re.MULTILINE)
    text = line.sub(f"{setting} = {written}", OLD_EXAMPLE, count=1)
    assert read(_load(user_file, text))
