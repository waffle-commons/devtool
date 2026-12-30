"""Tests for writing TOML: what is written must read back as the same data."""

import tomllib

import pytest

from devtool.utils.toml_writer import Inline, dumps


def test_layout() -> None:
    data = {
        "version": 2,
        "providers": {
            "ollama": {"url": "http://h", "models": Inline(default="a", review="b")},
            "my server": {"keep": True},
        },
        "models": {"review": Inline(provider="x", model="y")},
    }
    assert dumps(data) == """\
version = 2

[providers.ollama]
url = "http://h"
models = { default = "a", review = "b" }

[providers."my server"]
keep = true

[models]
review = { provider = "x", model = "y" }
"""


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"a": {}},
        {"a": {"b": {"c": {}}}},
        {"a": {"b": {"c": 1}, "d": 2}, "e": 3},
        {"": 1, "a.b": {"c d": 2}, 'quo"te': {"é": 3}},
        {"text": 'a\\b "c"\n\t\x1b\x7f é 🙂'},
        {"numbers": [1, -2, 0.5, 1e300, 1e-7, 300.0]},
        {"flags": [True, False], "empty": []},
        {"inline": Inline(a=Inline(b=1), c=[]), "none": Inline()},
        {"/Users/me/Git/a.b": {"model": "x/y:z"}},
    ],
)
def test_round_trip(data: dict[str, object]) -> None:
    assert tomllib.loads(dumps(data)) == data


def test_what_cannot_be_seen_is_escaped() -> None:
    """In a terminal, it could make a text look like another one."""
    data = {"a\x1b[2K": "x\u202ey\u200bz\x7f"}
    text = dumps(data)
    assert text == '"a\\u001b[2K" = "x\\U0000202ey\\U0000200bz\\U0000007f"\n'
    assert tomllib.loads(text) == data


def test_other_types_are_refused() -> None:
    with pytest.raises(TypeError, match="NoneType"):
        dumps({"a": None})
