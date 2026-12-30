"""The settings a config file may contain, and where a wrong one is (RFC 028 §5)."""

import json
import math
import re
import tomllib
from dataclasses import dataclass
from difflib import get_close_matches
from typing import Any, Callable, Iterator, Mapping
from urllib.parse import urlsplit

from ..utils.toml_writer import format_key
from .model import GENERATION_PURPOSES, PURPOSES
from .providers import OPTIONAL_FIELDS, PROVIDER_TYPES

SCHEMA_VERSION = 2

KeyPath = tuple[str, ...]


@dataclass(frozen=True)
class Problem:
    """Something wrong in a file, at the setting that *path* names."""

    path: KeyPath
    message: str
    unknown: bool = False


# ── What a value may be ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class Value:
    """A single value. ``expected`` ends the sentence "It must be …"."""

    expected: str
    accepts: Callable[[Any], bool]


@dataclass(frozen=True)
class Table:
    """A table with known keys."""

    keys: Mapping[str, "Node"]


@dataclass(frozen=True)
class Named:
    """A table whose keys are names chosen by the user."""

    item: "Node"


Node = Value | Table | Named


_VARIABLE = re.compile(r"ENV:[A-Za-z_][A-Za-z0-9_]*")
_HOST = re.compile(r"[\w.-]+|[\da-f:.]+(%[\w.-]+)?", re.ASCII | re.IGNORECASE)
_HEADER_NAME = re.compile(r"[A-Za-z0-9!#$%&'*+.^_`|~-]+")
# In seconds: 24 days. The system counts the milliseconds, with 31 bits.
_LONGEST_WAIT = 2**31 // 1000


def is_text(value: Any) -> bool:
    """Tell whether *value* is a text that can be shown and compared as it is.

    Control characters are refused: a repository could use them to disguise a message.
    """
    return (
        isinstance(value, str) and value.isprintable() and value.strip() == value != ""
    )


def _is_number(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:  # it has hundreds of digits
        return False


def is_duration(value: Any) -> bool:
    """Tell whether *value* is a number of seconds that the system can wait for."""
    return _is_number(value) and 0 < value <= _LONGEST_WAIT


def _is_reference(value: Any) -> bool:
    if isinstance(value, dict):
        return set(value) == {"provider", "model"} and all(map(is_text, value.values()))
    return is_text(value)


def is_address(value: Any) -> bool:
    """Tell whether *value* is an HTTP address, or a reference to one.

    In a host, only plain letters are accepted: others can look just like them, and lead
    to another place. A host with such letters has a form that starts with ``xn--``. With
    a backslash, not all programs find the same host in an address.
    """
    if not is_text(value):
        return False
    if value.startswith("ENV:"):
        return bool(_VARIABLE.fullmatch(value))
    try:
        parts = urlsplit(value)
        _ = parts.port  # raises ValueError if it is not a port
    except ValueError:
        return False
    is_clear = bool(_HOST.fullmatch(parts.hostname or "")) and "\\" not in value
    # Requests go to paths below it, so it cannot end in a question.
    is_root = not parts.query and not parts.fragment
    return parts.scheme in ("http", "https") and is_clear and is_root


def _is_key(value: Any) -> bool:
    if not is_text(value):
        return False
    if value.startswith("ENV:"):
        return bool(_VARIABLE.fullmatch(value))
    if value.startswith("KEYCHAIN:"):
        return bool(re.fullmatch(r"KEYCHAIN:[^/]+/.+", value))
    return not value.startswith("CMD:")


def is_header_name(value: Any) -> bool:
    """Tell whether HTTP allows a header with this name."""
    return isinstance(value, str) and bool(_HEADER_NAME.fullmatch(value))


def _is_list_of_fields(value: Any) -> bool:
    return isinstance(value, list) and all(name in OPTIONAL_FIELDS for name in value)


def _is_program(value: Any) -> bool:
    """Tell whether *value* is a name to look up, or the exact place of a program.

    Anything in between would depend on the current folder, and a repository can contain
    a program of any name.
    """
    return is_text(value) and ("/" not in value or value.startswith("/"))


def one_of(*choices: str) -> Value:
    """Accept only these texts."""
    listed = " or ".join(json.dumps(choice) for choice in choices)
    return Value(listed, lambda value: value in choices)


TEXT = Value("a text in quotes, without spaces around it", is_text)
FLAG = Value("true or false", lambda value: isinstance(value, bool))
COUNT = Value("a whole number above 0", lambda value: type(value) is int and value > 0)
LIMIT = Value(
    "a whole number above 0, or -1 for no limit",
    lambda value: type(value) is int and (value > 0 or value in (-1, -2)),
)
SECONDS = Value("a number of seconds above 0", is_duration)
DURATION = Value(
    'a duration such as "10m", or a number of seconds',
    lambda value: is_text(value) or type(value) is int,
)
ADDRESS = Value(
    'an address in plain letters and without "?", such as "http://localhost:11434", or '
    'a reference such as "ENV:MY_URL"',
    is_address,
)
KEY = Value(
    'a reference such as "ENV:MY_API_KEY" or "KEYCHAIN:service/account", or the key '
    "itself. A command is never run",
    _is_key,
)
COMMIT = Value(
    "the full hash of a commit: 40 digits and letters from a to f",
    lambda value: is_text(value) and bool(re.fullmatch(r"[0-9a-f]{40}", value)),
)
HEADER_NAME = Value('the name of a header, such as "api-key"', is_header_name)
SCHEME = Value(
    'a word such as "Bearer", or "" for none',
    lambda value: value == "" or is_text(value),
)
FIELDS = Value(
    f"a list with some of these: {json.dumps(OPTIONAL_FIELDS)[1:-1]}",
    _is_list_of_fields,
)
PROGRAM = Value(
    'the name of a program such as "claude", or its absolute path', _is_program
)
REFERENCE = Value(
    'a model such as "ollama/gemma3", or { provider = "ollama", model = "gemma3" }',
    _is_reference,
)

_OPTIONS: Mapping[str, Node] = {
    "max_output_tokens": LIMIT,
    "context_window": COUNT,
    "temperature": Value(
        "a number from 0 to 2", lambda value: _is_number(value) and 0 <= value <= 2
    ),
    "reasoning": one_of("off", "low", "medium", "high", "max"),
}
_TASK_OPTIONS = Table(dict.fromkeys(GENERATION_PURPOSES, Table(_OPTIONS)))
_ROUTES = Table(dict.fromkeys(PURPOSES, REFERENCE))

SCHEMA = Table(
    {
        "schema_version": Value(
            str(SCHEMA_VERSION), lambda value: value == SCHEMA_VERSION
        ),
        "routing": Table({"default_provider": TEXT, "profile": TEXT}),
        "privacy": Table(
            {
                "mode": one_of("local-only", "local-first", "cloud-allowed"),
                "allow_cloud": FLAG,
                "scan_secrets": one_of("block", "redact"),
                "anonymize": FLAG,
                "audit_log": FLAG,
                "confirm_above_tokens": COUNT,
            }
        ),
        "general": Table({"request_timeout": SECONDS, "show_thoughts": FLAG}),
        "rag": Table({"index_backend": one_of("faiss", "linear")}),
        "providers": Named(
            Table(
                {
                    "type": one_of(*PROVIDER_TYPES),
                    "preset": TEXT,
                    "base_url": ADDRESS,
                    "api_key": KEY,
                    "locality": one_of("local", "lan", "cloud"),
                    "allow_insecure_http": FLAG,
                    "models": Table(dict.fromkeys(PURPOSES, TEXT)),
                    "keep_alive": DURATION,
                    "request_timeout": SECONDS,
                    "auth_header": HEADER_NAME,
                    "auth_scheme": SCHEME,
                    "extra_headers": Named(KEY),
                    "supports": FIELDS,
                    "binary": PROGRAM,
                    "accept_terms": FLAG,
                    "engine": one_of("fastembed"),
                    "revision": COMMIT,
                    **_OPTIONS,
                    "options": _TASK_OPTIONS,
                }
            )
        ),
        "models": _ROUTES,
        "profiles": Named(_ROUTES),
        "aliases": Named(REFERENCE),
        "options": _TASK_OPTIONS,
        "model_options": Named(Table(_OPTIONS)),
    }
)

# What only the user can decide, for a provider: which program devtool may start, and that
# its terms are accepted. In the file of a project, trusted or not, it means nothing.
PERSONAL = ("binary", "accept_terms")


def find_problems(data: Any, node: Node, path: KeyPath = ()) -> Iterator[Problem]:
    """Compare *data* with what *node* allows."""
    if isinstance(node, Value):
        if not node.accepts(data):
            yield Problem(path, f"It must be {node.expected}.")
        return
    if not isinstance(data, dict):
        yield Problem(path, "It must be a table.")
        return
    for key, value in data.items():
        if isinstance(node, Named):
            yield from find_problems(value, node.item, (*path, key))
        elif key in node.keys:
            yield from find_problems(value, node.keys[key], (*path, key))
        else:
            close = get_close_matches(key, node.keys, n=1)
            hint = f" Did you mean {close[0]}?" if close else ""
            yield Problem(
                (*path, key), f"There is no such setting.{hint}", unknown=True
            )


# ── Where a setting is ───────────────────────────────────────────────────────

_KEY = r"""(?:[A-Za-z0-9_-]+|"(?:[^"\\]|\\.)*"|'[^']*')"""
_KEYS = rf"{_KEY}(?:[ \t]*\.[ \t]*{_KEY})*"
_HEADER = re.compile(rf"[ \t]*\[\[?[ \t]*({_KEYS})[ \t]*\]")
_ENTRY = re.compile(rf"[ \t]*({_KEYS})[ \t]*=[ \t]*(\"\"\"|''')?")


def format_path(path: KeyPath) -> str:
    """Write a path as TOML does: ``providers.hf.api_key``."""
    return ".".join(map(format_key, path))


def find_line(text: str, path: KeyPath) -> int | None:
    """Return the line that sets *path*, or else the closest table around it.

    ``tomllib`` does not keep positions. This reads the usual layouts, which is enough to
    point at a mistake: a file that spreads one value over several lines still works.
    """
    best, line_of_best = 0, None
    table: KeyPath = ()
    inside = ""  # the quotes that will end a multi-line text
    for number, line in enumerate(text.splitlines(), 1):
        if inside:
            inside = "" if inside in line else inside
            continue
        header, entry = _HEADER.match(line), _ENTRY.match(line)
        if header:
            table = here = _split(header[1])
        elif entry:
            here = (*table, *_split(entry[1]))
            quotes = entry[2] or ""
            inside = "" if quotes in line[entry.end() :] else quotes
        else:
            continue
        if len(here) > best and path[: len(here)] == here:
            best, line_of_best = len(here), number
    return line_of_best


def _split(dotted: str) -> KeyPath:
    """Read a dotted key. TOML itself knows best how to unquote its parts."""
    keys: list[str] = []
    node: Any = tomllib.loads(f"{dotted} = 0")
    while isinstance(node, dict):
        [(key, node)] = node.items()
        keys.append(key)
    return tuple(keys)
