"""The config format from before RFC 028, rewritten in the current one.

The loader and ``devtool config migrate`` share this module, so that an old file means the
same before and after its migration.
"""

import re
from typing import Any, Mapping
from urllib.parse import urlsplit

from ..utils.toml_writer import Inline
from .model import BUILTIN_OPTIONS, BUILTIN_PROVIDER, GENERATION_PURPOSES, PURPOSES
from .providers import PRESETS, ProviderConfig, api_root, expand, is_cloud_model
from .schema import (
    ADDRESS,
    DURATION,
    FLAG,
    KEY,
    SCHEMA,
    SCHEMA_VERSION,
    TEXT,
    KeyPath,
    Node,
    Problem,
    Table,
    Value,
    find_problems,
    is_address,
    is_duration,
    one_of,
)

_OLD_ONLY = {"inference", "ollama"}
_BOTH = {"models", "privacy", "schema_version"}
_BUILTIN = PRESETS[BUILTIN_PROVIDER]
_USUAL_PORT = urlsplit(_BUILTIN.base_url).port
_VERSION_SEGMENT = re.compile(r"/v\d+\w*(/openai)?$")


def is_legacy(data: Mapping[str, Any]) -> bool:
    """Tell whether *data* is in the old format, which had no version number.

    A file that only lists models can be in both. It is in the old one if it says
    something that the current one would read in another way.
    """
    if "schema_version" in data:
        return bool(data["schema_version"] == 1)
    if _OLD_ONLY & set(data):
        return True
    routes = data.get("models")
    if set(data) - _BOTH or not isinstance(routes, dict):
        return False
    return any(map(_is_old_route, routes.values()))


def _is_old_route(value: Any) -> bool:
    if isinstance(value, dict):
        if set(value) != {"provider", "model"}:
            return True
        return str(value["model"]).startswith("ENV:")  # models have no variables now
    # A model of Ollama then, and a provider now. An empty text meant the default model.
    return value in ("mistral", "")


# ── What an old file may contain ─────────────────────────────────────────────


def drop_empty(data: Mapping[str, Any]) -> dict[str, Any]:
    """Leave out the old settings with an empty text, which meant "not set"."""

    def fill(table: Mapping[str, Any]) -> dict[str, Any]:
        return {name: value for name, value in table.items() if value != ""}

    result = dict(data)
    for section in _OLD_ONLY | {"models"}:
        if isinstance(data.get(section), dict):
            result[section] = {
                name: fill(value) if isinstance(value, dict) else value
                for name, value in fill(data[section]).items()
            }
    return result


def _to_int(value: Any) -> int:
    """Convert like the old loader, which accepted "900" for 900. Return 0 if it fails."""
    if isinstance(value, bool):
        return 0
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return 0


_WHOLE = Value("a whole number above 0", lambda value: _to_int(value) > 0)
_SECONDS = Value(
    "a whole number of seconds above 0", lambda value: is_duration(_to_int(value))
)
_TOKENS = Value(
    "a whole number above 0, or -1 for no limit",
    lambda value: _to_int(value) > 0 or _to_int(value) in (-1, -2),
)
_KIND = Value(
    '"ollama" or "openai"',
    lambda value: isinstance(value, str) and value.lower() in ("ollama", "openai"),
)
_SHARED: Mapping[str, Node] = {
    "request_timeout": _SECONDS,
    "show_thoughts": FLAG,
    "index_backend": one_of("faiss", "linear"),
}
_CONNECTION: Mapping[str, Node] = {
    "provider": _KIND,
    "endpoint": ADDRESS,
    "api_key": KEY,
}
_TOKEN_SETTINGS = {
    "num_ctx": ("default", "context_window"),
    "num_predict_default": ("default", "max_output_tokens"),
    **{
        f"{old}_{purpose}": (purpose, new)
        for purpose in ("fast", "coding", "review")
        for old, new in (
            ("num_ctx", "context_window"),
            ("num_predict", "max_output_tokens"),
        )
    },
}


def find_legacy_problems(
    data: Mapping[str, Any], *, of_project: bool = False
) -> list[Problem]:
    """Check a file in the old format, which may only have a ``[privacy]`` table more."""
    newer = sorted(set(SCHEMA.keys) & set(data) - _BOTH)
    if newer:
        older = " and ".join(f"[{name}]" for name in sorted(_OLD_ONLY & set(data)))
        message = (
            f"{older or 'This file'} is in the old format, and [{newer[0]}] in the new "
            "one. Set this part aside, run `devtool config migrate`, then add its "
            "settings to the new file."
        )
        return [Problem((newer[0],), message)]

    routes = data.get("models")
    tables = {
        purpose: (
            Table({**_CONNECTION, "model": TEXT}) if isinstance(value, dict) else TEXT
        )
        for purpose, value in (routes.items() if isinstance(routes, dict) else ())
        if purpose in PURPOSES
    }
    connection = Table({**_CONNECTION, "keep_alive": DURATION})
    tokens = {
        name: _WHOLE if name.startswith("num_ctx") else _TOKENS
        for name in _TOKEN_SETTINGS
    }
    schema = Table(
        {
            "schema_version": SCHEMA.keys["schema_version"],
            "inference": Table(
                {**_SHARED, "default": connection, "embedding": connection}
            ),
            "ollama": Table(
                {**_SHARED, **tokens, "endpoint": ADDRESS, "keep_alive": DURATION}
            ),
            "models": Table(tables),
            "privacy": SCHEMA.keys["privacy"],
        }
    )
    checked = {k: v for k, v in data.items() if k != "schema_version"}
    problems = list(find_problems(checked, schema))
    if all(problem.unknown for problem in problems):
        problems += _find_mismatches(data)
        if of_project and _Routes(data, of_project).has_two_durations:
            path = ("inference", "embedding", "keep_alive")
            message = "In a project, all models have the same: set it under [ollama]."
            problems.append(Problem(path, message, unknown=True))
    return problems


def _list_connections(data: Mapping[str, Any]) -> dict[KeyPath, Mapping[str, Any]]:
    """Return the tables that describe a server, or a model of one."""
    inference, ollama = data.get("inference", {}), data.get("ollama", {})
    routes = data.get("models", {})
    tables: dict[KeyPath, Any] = {
        ("inference", "default"): inference.get("default", {}),
        ("inference", "embedding"): inference.get("embedding", {}),
        ("ollama",): {k: v for k, v in ollama.items() if k == "endpoint"},
        **{("models", purpose): routes.get(purpose) for purpose in PURPOSES},
    }
    return {path: table for path, table in tables.items() if isinstance(table, dict)}


def _find_mismatches(data: Mapping[str, Any]) -> list[Problem]:
    """Find what does not suit the type of a provider."""
    problems = []
    for path, table in _list_connections(data).items():
        model = table.get("model", "")
        if expand(model).startswith("ENV:"):
            message = f"The variable {model.removeprefix('ENV:')} is not set."
            problems.append(Problem((*path, "model"), message))
        url = table.get("endpoint", "")
        if url and not is_address(expand(url)):
            message = (
                f"The variable {url.removeprefix('ENV:')} does not hold an address."
            )
            problems.append(Problem((*path, "endpoint"), message))
        elif _kind(table) == "ollama":
            if expand(url).rstrip("/").endswith("/v1"):
                message = (
                    "The address of an Ollama server does not end in /v1. Leave that "
                    'out, or set provider = "openai".'
                )
                problems.append(Problem((*path, "endpoint"), message))
        elif path == ("inference", "default") and "endpoint" not in table:
            problems.append(Problem(path, "The provider openai needs an endpoint."))
        elif path[0] == "models" and "model" not in table:
            problems.append(Problem(path, "The provider openai needs a model."))
    return problems


def find_losses(data: Mapping[str, Any]) -> list[Problem]:
    """Find what the current format cannot say, in a file that has been checked."""
    problems = []
    for path, table in _list_connections(data).items():
        url, model = table.get("endpoint", ""), table.get("model", "")
        variable = url.removeprefix("ENV:")
        if expand(url).startswith("ENV:"):
            message = (
                f"The variable {variable} is not set, so devtool cannot tell where this "
                "server is. Set it first."
            )
            problems.append(Problem((*path, "endpoint"), message))
        elif url != variable and _kind(table) == "openai" and _old_api_root(url) != url:
            message = (
                f"The new format does not add /v1 to {variable}. Add it there first."
            )
            problems.append(Problem((*path, "endpoint"), message))
        if model.startswith("ENV:"):
            message = (
                "The new format has no variables for models. Name the model first."
            )
            problems.append(Problem((*path, "model"), message))
    return problems


def _kind(connection: Mapping[str, Any]) -> str:
    return str(connection.get("provider", "ollama")).lower()


# ── The same settings, in the new format ─────────────────────────────────────


def upgrade(data: Mapping[str, Any], *, of_project: bool) -> dict[str, Any]:
    """Rewrite *data*, which has been checked, in the current format.

    Some settings were easy to misplace, and then ignored: those of ``[inference]`` that
    belonged in ``[ollama]``, the provider and key of ``[inference.default]``, and all of
    ``[inference.embedding]``. They count now, unless ``[ollama]`` says otherwise.

    Args:
        data: The content of the file.
        of_project: Whether it belongs to a project, which then only chooses models, or is
            the user's own file.
    """
    inference, ollama = data.get("inference", {}), data.get("ollama", {})
    settings = {**inference, **ollama}
    general: dict[str, Any] = {}
    if "request_timeout" in settings:
        general["request_timeout"] = _to_int(settings["request_timeout"])
    if "show_thoughts" in settings:
        general["show_thoughts"] = settings["show_thoughts"]
    backend = {k: v for k, v in settings.items() if k == "index_backend"}

    routes = _Routes(data, of_project)
    limits = _read_limits(ollama, of_project)
    if limits:  # other servers never got them
        for name in routes.list_ollama():
            routes.providers.setdefault(name, {})["options"] = limits
    privacy = dict(data.get("privacy", {}))
    is_sent = routes.reaches_cloud and not of_project
    if is_sent and privacy.get("mode") != "local-only":
        # The old format had no such switch: naming the endpoint was the consent.
        privacy.setdefault("allow_cloud", True)
    result = {
        "schema_version": SCHEMA_VERSION,
        "routing": {} if of_project else {"default_provider": routes.main},
        "privacy": privacy,
        "general": general,
        "rag": backend,
        "providers": routes.providers,
        "models": routes.models,
    }
    return {name: value for name, value in result.items() if value}


def _read_limits(ollama: Mapping[str, Any], of_project: bool) -> dict[str, Inline]:
    """Return the limits for each purpose, without those that apply anyway.

    In the file of a project, these stay: its readers can have limits of their own.
    """
    limits: dict[str, Inline] = {}
    for old, (purpose, new) in _TOKEN_SETTINGS.items():
        if old in ollama:
            value = _to_int(ollama[old])
            if of_project or value != getattr(BUILTIN_OPTIONS[purpose], new):
                limits.setdefault(purpose, Inline())[new] = value
    return limits


class _Routes:
    """The providers and the models of an old file.

    The file of a project gives the same result for everybody who reads it: once
    converted, it goes to the whole team. There, the usual address of Ollama means the
    Ollama server of each reader, because most of these files are copies of the example.
    """

    def __init__(self, data: Mapping[str, Any], of_project: bool) -> None:
        self.providers: dict[str, dict[str, Any]] = {}
        self.models: dict[str, Inline] = {}
        self.reaches_cloud = False
        self.has_two_durations = False  # for the Ollama server of each reader
        self._of_project = of_project
        self._names: dict[tuple[Any, ...], str] = {}

        inference, self._ollama = data.get("inference", {}), data.get("ollama", {})
        self._default = inference.get("default", {})
        url = self._ollama.get("endpoint", "")
        if _kind(self._default) == "ollama":
            url = url or self._default.get("endpoint", "")
        self._ollama_url = (url or _BUILTIN.base_url).rstrip("/")

        self.main = self._add(self._default)
        targets = self._find_targets(data.get("models", {}), inference.get("embedding"))
        for purpose, (name, model) in targets.items():
            self._route(purpose, name, model)

    def list_ollama(self) -> list[str]:
        """Name the Ollama servers that the file uses, or the built-in one."""
        used = (self.main, *(route["provider"] for route in self.models.values()))
        known = dict.fromkeys((*used, *self.providers))
        kinds = {name: self.providers.get(name, {}).get("type") for name in known}
        # Only the built-in one can have no definition.
        names = [name for name, kind in kinds.items() if kind in ("ollama", None)]
        return names or [BUILTIN_PROVIDER]

    # ── What does each kind of work ──────────────────────────────────────────

    def _find_targets(
        self, listed: Mapping[str, Any], embedding: Mapping[str, Any] | None
    ) -> dict[str, tuple[str, str]]:
        """Return the provider and the model for each purpose that the file decides."""
        targets: dict[str, tuple[str, str]] = {}
        for purpose in PURPOSES:
            value = listed.get(purpose)
            if isinstance(value, dict):
                model = expand(value.get("model", _BUILTIN.models["default"]))
                targets[purpose] = self._add(value), model
            elif value:
                targets[purpose] = self.main, value

        is_remote = _kind(self._default) != "ollama" and "endpoint" in self._ollama
        if not embedding and "embedding" not in listed and is_remote:
            embedding = self._ollama  # where the old version sent them
        if embedding and not isinstance(listed.get("embedding"), dict):
            model = listed.get("embedding", _BUILTIN.models["embedding"])
            targets["embedding"] = self._add(embedding), model

        # What is not listed used the built-in model, and not one of those that are.
        if self.main != BUILTIN_PROVIDER:
            targets.setdefault("default", (self.main, _BUILTIN.models["default"]))
        # The file of a project used to replace the user's file. Now both are merged, and
        # the user's own choices must not take the place of the project's default.
        if self._of_project and "default" in targets:
            for purpose in GENERATION_PURPOSES:
                targets.setdefault(purpose, targets["default"])
        return {p: targets[p] for p in PURPOSES if p in targets}

    def _route(self, purpose: str, name: str, model: str) -> None:
        if purpose != "embedding" and is_cloud_model(model):
            self.reaches_cloud = True
        if self._of_project or name != self.main:
            self.models[purpose] = Inline(provider=name, model=model)
        if self._of_project:
            return
        picks = self.providers[name].setdefault("models", Inline())
        picks[purpose] = model
        if purpose != "embedding" and name != self.main:
            picks.setdefault("default", model)

    # ── Servers ──────────────────────────────────────────────────────────────

    def _add(self, connection: Mapping[str, Any]) -> str:
        """Return the name of the provider at *connection*, and define it if it is new."""
        kind, key, keep_alive = _kind(connection), connection.get("api_key", ""), None
        if kind == "ollama":
            url = self._ollama_url
            if connection is not self._default:
                url = connection.get("endpoint", url).rstrip("/")
            keep_alive = self._keep_alive(connection)
        else:
            url = connection.get("endpoint") or self._default.get("endpoint", "")
            url = _old_api_root(url or _BUILTIN.base_url)
        identity = kind, url, key, keep_alive
        if identity not in self._names:
            self._names[identity] = self._define(kind, url, key, keep_alive)
        return self._names[identity]

    def _keep_alive(self, connection: Mapping[str, Any]) -> Any:
        """Return the setting of *connection*, or else the one for every Ollama server."""
        if connection is not self._default and "keep_alive" in connection:
            return connection["keep_alive"]
        return self._ollama.get("keep_alive", self._default.get("keep_alive"))

    def _define(self, kind: str, url: str, key: str, keep_alive: Any) -> str:
        if self._of_project and (kind, url) == ("ollama", _BUILTIN.base_url):
            for_all = self._keep_alive(self._default)
            if for_all is not None:
                self.providers[BUILTIN_PROVIDER] = {"keep_alive": for_all}
            self.has_two_durations = self.has_two_durations or keep_alive != for_all
            return BUILTIN_PROVIDER

        definition: dict[str, Any] = {
            "type": "ollama" if kind == "ollama" else "openai_compat",
            "base_url": url,
        }
        if key:
            definition["api_key"] = key
        address = expand(url)
        is_cloud = not address.startswith("ENV:") and _is_in_cloud(address)
        if kind == "ollama":
            host = urlsplit(address).hostname or ""
            is_vendor = re.search(r"(^|\.)ollama\.com$", host)
            if is_cloud and not self._of_project and not is_vendor:
                # People run Ollama themselves: the name is one of their own servers.
                definition["locality"], is_cloud = "lan", False
            if keep_alive is not None:
                definition["keep_alive"] = keep_alive
        else:
            definition["max_output_tokens"] = -1  # only Ollama had a limit
        self.reaches_cloud = self.reaches_cloud or is_cloud
        if is_cloud and address.startswith("http:") and not self._of_project:
            definition["allow_insecure_http"] = True  # the old format did not object

        name = self._name(kind, url)
        if (kind, url) == ("ollama", self._ollama_url) and not self._of_project:
            name = name if BUILTIN_PROVIDER in self.providers else BUILTIN_PROVIDER
        self.providers[name] = definition
        return name

    def _name(self, kind: str, url: str) -> str:
        """Name a provider after its host, but never like a preset that it is not."""
        parts = urlsplit(url)
        vendors = [
            preset.name
            for preset in PRESETS.values()
            if kind == "openai" and preset.host == parts.hostname != "localhost"
        ]
        if vendors:
            name = vendors[-1]
        elif url.startswith("ENV:"):
            name = _slug(url.removeprefix("ENV:"))
        else:
            is_usual = kind == "ollama" and parts.port == _USUAL_PORT
            port = f"-{parts.port}" if parts.port and not is_usual else ""
            name = _slug(f"{parts.hostname or 'server'}{port}")
            name = f"ollama-{name}" if kind == "ollama" else name
        if name in PRESETS and name not in vendors:
            name = f"{kind}-{name}"
        taken, number = name, 2
        while taken in self.providers:
            taken, number = f"{name}-{number}", number + 1
        return taken


def _is_in_cloud(address: str) -> bool:
    return ProviderConfig("", "", address).locality == "cloud"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _old_api_root(url: str) -> str:
    """Return what the old format meant: it added ``/v1`` to every endpoint.

    That made ``…/v1`` wrong, although its own examples used it. Now both work. A variable
    is only replaced by its value if that needs the addition.
    """
    address = expand(url)
    if address.startswith("ENV:"):  # it is not set
        return url
    root = api_root(address)
    meant = root if _VERSION_SEGMENT.search(root) else f"{root}/v1"
    return url if url != address and root == meant else meant
