"""Tests for devtool.commands._completion — what the shell offers."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from devtool.config import ProviderConfig
from devtool.config.providers import PRESETS
from devtool.main import app
from devtool.utils.model_lists import keep_list
from devtool.utils.providers.catalog import ListedModel

CONFIG = """
[routing]
default_provider = "box"
[providers.box]
type = "openai_compat"
base_url = "http://10.0.0.5:8000/v1"
models = { default = "org/m", embedding = "default" }
[providers.shop]
type = "openai_compat"
base_url = "https://api.shop.example/v1"
api_key = "not-a-real-key"
[aliases]
big = "shop/large"
[profiles.heavy]
review = "shop/huge"
coding = "box"
[models]
fast = "ollama/small"
"""
BOX = ProviderConfig("box", "openai_compat", "http://10.0.0.5:8000/v1")


def _complete(*words: str) -> list[str]:
    """Return what zsh would offer for the last word, as in ``devtool use <tab>``."""
    line = " ".join(["devtool", *words])
    variables = {"_DEVTOOL_COMPLETE": "complete_zsh", "_TYPER_COMPLETE_ARGS": line}
    result = CliRunner().invoke(app, [], prog_name="devtool", env=variables)
    assert result.exit_code == 0, repr(result.exception)  # it would be a traceback
    assert result.stderr == ""
    assert "not-a-real-key" not in result.stdout
    found = result.stdout.strip()
    if not found or found == "_files":
        return []
    offered = found.removeprefix("_arguments '*: :((\"").removesuffix("\"))'")
    return [name.replace("\\", "") for name in offered.split('"\n"')]


def _complete_in_bash(*words: str) -> list[str]:
    """Return what bash would offer for the last word."""
    variables = {
        "_DEVTOOL_COMPLETE": "complete_bash",
        "COMP_WORDS": "\n".join(["devtool", *words]),
        "COMP_CWORD": str(len(words)),
    }
    result = CliRunner().invoke(app, [], prog_name="devtool", env=variables)
    assert result.exit_code == 0, repr(result.exception)
    return result.stdout.split()


@pytest.fixture(autouse=True)
def _config(user_file: Path) -> None:
    user_file.write_text(CONFIG)


@pytest.mark.parametrize("command", [["ask"], ["review"], ["doctor"], []])
@pytest.mark.parametrize(
    "option, names",
    [
        ("--provider", ["box", "ollama", "shop"]),
        ("--profile", ["heavy"]),
        (
            "-m",
            [
                "big",
                "box",
                "box/org/m",
                "ollama",
                "ollama/gemma4",
                "ollama/nomic-embed-text",
                "ollama/small",
                "shop/huge",
                "shop/large",
            ],
        ),
    ],
)
def test_the_options_offer_the_names_of_the_config(
    command: list[str], option: str, names: list[str]
) -> None:
    assert _complete(*command, option, "") == names


@pytest.mark.parametrize(
    "words, names",
    [
        (["use", "he"], ["heavy"]),
        (["use", "bi"], ["big"]),
        (["use", "bo"], ["box", "box/org/m"]),
        (["use", "review=shop/"], ["review=shop/huge", "review=shop/large"]),
        (["use", "work=shop/"], []),
        (["providers", "test", "sh"], ["shop"]),
        (["models", "sh"], ["shop"]),
    ],
)
def test_the_arguments_offer_names_too(words: list[str], names: list[str]) -> None:
    assert _complete(*words) == names


def test_a_model_of_the_default_provider_needs_no_prefix() -> None:
    assert _complete("ask", "-m", "or") == ["org/m"]


def test_the_presets_are_offered_to_who_starts_to_type_one() -> None:
    assert "lmstudio" not in _complete("ask", "--provider", "")
    assert _complete("ask", "--provider", "lms") == ["lmstudio"]
    assert _complete("use", "lms") == []  # it has no model of its own
    assert _complete("use", "vl") == ["vllm"]


def test_the_models_that_a_provider_listed_are_offered() -> None:
    keep_list(BOX, [ListedModel("org/coder"), ListedModel("org/m")])
    assert _complete("ask", "-m", "box/") == ["box/org/coder", "box/org/m"]
    assert _complete("ask", "-m", "org/c") == ["org/coder"]


def test_a_short_name_that_means_something_else_is_not_offered(
    user_file: Path,
) -> None:
    """``shop/m`` is a model of the shop, also if the box has one of that name."""
    keep_list(BOX, [ListedModel("shop/m"), ListedModel("big")])
    assert _complete("ask", "-m", "shop/m") == []
    assert _complete("ask", "-m", "bi") == ["big"]
    assert "box/shop/m" in _complete("ask", "-m", "box/")


@pytest.mark.parametrize(
    "name", ["$(touch x)", "a;b", "a`b`", "a\\b", "a b", "a'b", 'a"b', "a(b)", "a\tb"]
)
def test_a_name_that_a_shell_could_run_is_not_offered(name: str) -> None:
    """Names come from servers and repositories, and shells evaluate what they get."""
    keep_list(BOX, [ListedModel(name), ListedModel("fine:1.5-b_c@d+e,f"[:14])])
    offered = _complete("ask", "-m", "box/")
    assert offered == ["box/fine:1.5-b_c@d", "box/org/m"]


def test_bash_gets_no_name_that_it_would_write_twice() -> None:
    """It gets whole names, but only replaces what is behind the last ``:`` or ``=``."""
    keep_list(BOX, [ListedModel("coder:30b")])
    assert _complete_in_bash("ask", "-m", "box/co") == ["box/coder:30b"]
    for typed in ("box/coder:3", "fast=box/co"):
        assert _complete_in_bash("ask", "-m", typed) == []
        assert _complete_in_bash("use", typed) == []
        assert len(_complete("ask", "-m", typed)) == 1  # zsh replaces the whole word
    # From version 4 on, it takes such a word apart before it asks.
    assert _complete_in_bash("use", "fast", "=", "box/co") == ["box/coder:30b"]


@pytest.mark.parametrize("text", ["[", "[models]\nfast = 1"])
def test_a_broken_config_says_nothing(user_file: Path, text: str) -> None:
    """A message in the middle of a command line would only be in the way."""
    user_file.write_text(text)
    for words in (["ask", "-m"], ["ask", "--provider"], ["ask", "--profile"], ["use"]):
        assert _complete(*words, "") == []


def test_an_alias_that_leads_nowhere_is_no_problem(user_file: Path) -> None:
    text = "[providers.gpu]\nbase_url = 'ENV:NOT_SET'\ntype = 'ollama'\n"
    user_file.write_text(text + "[aliases]\nbig = 'gpu'\n")
    assert _complete("ask", "-m", "b") == ["big"]


def test_an_old_config_says_nothing_either(user_file: Path) -> None:
    """The commands warn about the settings in it that mean nothing."""
    user_file.write_text("[ollama]\nnonsense = 1\n[models]\nfast = 'small'\n")
    assert _complete("ask", "-m", "ollama/s") == ["ollama/small"]


def test_it_is_fast_and_loads_no_heavy_library(user_file: Path) -> None:
    """Neither the vector search nor the parsers: they take longer than a moment."""
    code = """
import json, sys
from devtool.commands._completion import complete_model
from devtool import main
names = complete_model("")
print(json.dumps([names, sorted({"faiss", "numpy", "tree_sitter"} & set(sys.modules))]))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parent.parent)},
        check=True,
    )
    names, heavy = json.loads(result.stdout)
    assert "big" in names
    assert heavy == []


def test_presets_exist_for_the_names_above() -> None:
    assert {"lmstudio", "vllm"} <= set(PRESETS)
