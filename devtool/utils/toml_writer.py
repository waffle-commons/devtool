"""Writes TOML. The standard library only reads it."""

import json
import re
from collections.abc import Iterator, Mapping
from typing import Any


class Inline(dict[str, Any]):
    """A table to write on one line, as in ``models = { review = "x" }``."""


def dumps(data: Mapping[str, Any]) -> str:
    """Write nested tables of texts, numbers, booleans, and lists of those.

    Raises:
        TypeError: If a value has another type.
    """
    return "\n".join(_lines(data, ())).strip("\n") + "\n"


def format_key(key: str) -> str:
    """Write a key as TOML does, in quotes only if it needs them."""
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else _quote(key)


def _lines(table: Mapping[str, Any], path: tuple[str, ...]) -> Iterator[str]:
    nested = {
        key: value
        for key, value in table.items()
        if isinstance(value, Mapping) and not isinstance(value, Inline)
    }
    if path and (len(nested) < len(table) or not table):
        yield ""
        yield f"[{'.'.join(map(format_key, path))}]"
    for key, value in table.items():
        if key not in nested:
            yield f"{format_key(key)} = {format_value(value)}"
    for key, value in nested.items():
        yield from _lines(value, (*path, key))


def format_value(value: Any) -> str:
    """Write a value as TOML does, on one line."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return _quote(value)
    if isinstance(value, Mapping):
        pairs = ", ".join(
            f"{format_key(k)} = {format_value(v)}" for k, v in value.items()
        )
        return f"{{ {pairs} }}" if pairs else "{}"
    if isinstance(value, (list, tuple)):
        return f"[{', '.join(map(format_value, value))}]"
    raise TypeError(f"TOML has no form for {type(value).__name__}")


def _quote(text: str) -> str:
    # The escapes of JSON are valid in TOML. What cannot be seen is escaped too: in a
    # terminal, it could make a text look like another one.
    quoted = json.dumps(text, ensure_ascii=False)
    return "".join(c if c.isprintable() else f"\\U{ord(c):08x}" for c in quoted)
