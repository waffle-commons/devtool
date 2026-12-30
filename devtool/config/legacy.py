"""The config format from before RFC 028, rewritten in the current one.

The loader and ``devtool config migrate`` share this module, so that an old file means the
same before and after its migration.
"""

import re
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

from ..interfaces import Locality
from ..utils.toml_writer import Inline
from .model import BUILTIN_PROVIDER, GENERATION_PURPOSES, PURPOSES, Config
from .providers import PRESETS, api_root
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
    one_of,
)

_OLD_ONLY = {"inference", "ollama"}
_BOTH = {"models", "privacy", "schema_version"}
_BUILTIN = PRESETS[BUILTIN_PROVIDER]
_VERSION_SEGMENT = re.compile(r"/v\d+\w*(/openai)?$")

# Tells where an endpoint is, or returns None if that is not known.
Locate = Callable[[str], Locality | None]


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
        return set(value) != {"provider", "model"}
    return bool(value == "mistral")  # a model of Ollama then, a provider now


# ── What an old file may contain ─────────────────────────────────────────────


def _to_int(value: Any) -> int:
    """Convert like the old loader, which accepted "900" for 900. Return 0 if it fails."""
    if isinstance(value, bool):
        return 0
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return 0


_WHOLE = Value("a whole number above 0", lambda value: _to_int(value) > 0)
_TOKENS = Value(
    "a whole number above 0, or -1 for no limit",
    lambda value: _to_int(value) > 0 or _to_int(value) in (-1, -2),
)
_KIND = Value(
    '"ollama" or "openai"',
    lambda value: isinstance(value, str) and value.lower() in ("ollama", "openai"),
)
_SHARED: Mapping[str, Node] = {
    "request_timeout": _WHOLE,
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


def find_legacy_problems(data: Mapping[str, Any]) -> list[Problem]:
    """Check a file in the old format, which may only have a ``[privacy]`` table more."""
    newer = sorted(set(SCHEMA.keys) & set(data) - _BOTH)
    if newer:
        older = " and ".join(f"[{name}]" for name in sorted(_OLD_ONLY & set(data)))
        message = (
            f"{older or 'This file'} is in the old format, and [{newer[0]}] in the new "
            "one. Set this part aside, run `devtool config migrate`, then put it back."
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
    return problems


def _find_mismatches(data: Mapping[str, Any]) -> list[Problem]:
    """Find what does not suit the type of a provider."""
    inference = data.get("inference", {})
    tables: dict[KeyPath, Any] = {
        ("inference", "default"): inference.get("default", {}),
        ("inference", "embedding"): inference.get("embedding", {}),
        ("ollama",): {"endpoint": data.get("ollama", {}).get("endpoint", "")},
        **{("models", purpose): r for purpose, r in data.get("models", {}).items()},
    }
    problems = []
    for path, table in tables.items():
        if not isinstance(table, dict):
            continue
        if _kind(table) == "ollama":
            if table.get("endpoint", "").rstrip("/").endswith("/v1"):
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


def _kind(connection: Mapping[str, Any]) -> str:
    return str(connection.get("provider", "ollama")).lower()


# ── The same settings, in the new format ─────────────────────────────────────


def upgrade(
    data: Mapping[str, Any], locate: Locate, user: Config | None = None
) -> dict[str, Any]:
    """Rewrite *data*, which has been checked, in the current format.

    Some settings were easy to misplace, and then ignored: those of ``[inference]`` that
    belonged in ``[ollama]``, the provider and key of ``[inference.default]``, and all of
    ``[inference.embedding]``. They count now, unless ``[ollama]`` says otherwise.

    Args:
        data: The content of the file.
        locate: Tells where an endpoint is.
        user: The user's config when *data* is the file of a project, which then only
            chooses models. None when *data* is the user's own file.
    """
    inference, ollama = data.get("inference", {}), data.get("ollama", {})
    settings = {**inference, **ollama}
    options: dict[str, dict[str, int]] = {}
    for old, (purpose, new) in _TOKEN_SETTINGS.items():
        if old in ollama:
            options.setdefault(purpose, {})[new] = _to_int(ollama[old])
    general: dict[str, Any] = {}
    if "request_timeout" in settings:
        general["request_timeout"] = _to_int(settings["request_timeout"])
    if "show_thoughts" in settings:
        general["show_thoughts"] = settings["show_thoughts"]
    backend = {k: v for k, v in settings.items() if k == "index_backend"}

    routes = _Routes(data, locate, user)
    privacy = dict(data.get("privacy", {}))
    if user is None and routes.reaches_cloud and privacy.get("mode") != "local-only":
        # The old format had no such switch: naming the endpoint was the consent.
        privacy.setdefault("allow_cloud", True)
    result = {
        "schema_version": SCHEMA_VERSION,
        "routing": {"default_provider": routes.main} if user is None else {},
        "privacy": privacy,
        "general": general,
        "rag": backend,
        "providers": routes.providers,
        "models": routes.models,
        "options": options,
    }
    return {name: value for name, value in result.items() if value}


class _Routes:
    """The providers and the models of an old file."""

    def __init__(
        self, data: Mapping[str, Any], locate: Locate, user: Config | None
    ) -> None:
        self.providers: dict[str, dict[str, Any]] = {}
        self.models: dict[str, Inline] = {}
        self.reaches_cloud = False
        self._new: set[str] = set()
        self._locate, self._user = locate, user
        self._names: dict[tuple[str, str, str], str] = {}

        inference, self._ollama = data.get("inference", {}), data.get("ollama", {})
        self._default = inference.get("default", {})
        own = self._ollama.get("endpoint")
        if _kind(self._default) == "ollama":
            own = own or self._default.get("endpoint")
        known = user.provider(BUILTIN_PROVIDER) if user else None
        self._ollama_url = own or (known or _BUILTIN).base_url

        self.main = self._add(self._default)
        keep_alive = self._keep_alive({})
        if self.main not in self._new and keep_alive is not None:
            self.providers[self.main] = {"keep_alive": keep_alive}
        listed = data.get("models", {})
        embedding = inference.get("embedding")
        targets: dict[str, tuple[str, str]] = {}
        for purpose in PURPOSES:
            value = listed.get(purpose)
            if isinstance(value, dict):
                model = value.get("model", _BUILTIN.models["default"])
                targets[purpose] = self._add(value), model
            elif value and purpose == "embedding" and embedding:
                targets[purpose] = self._add(embedding), value
            elif value:
                targets[purpose] = self.main, value
        self._fill_gaps(targets)
        for purpose, (name, model) in targets.items():
            self._route(purpose, name, model)

    def _fill_gaps(self, targets: dict[str, tuple[str, str]]) -> None:
        """List what the file of a project left out.

        It used to replace the user's file, so its gaps had the built-in values. Now both
        are merged, and the user's own choices would fill them.
        """
        if self._user is not None:
            if self.main in self._new:
                for purpose in ("default", "embedding"):
                    targets.setdefault(purpose, (self.main, _BUILTIN.models[purpose]))
            if "default" in targets:
                for purpose in GENERATION_PURPOSES:
                    targets.setdefault(purpose, targets["default"])

    def _route(self, purpose: str, name: str, model: str) -> None:
        if name in self._new:
            picks = self.providers[name].setdefault("models", Inline())
            picks[purpose] = model
            if purpose != "embedding":
                picks.setdefault("default", model)
        if self._user is not None or name != self.main:
            self.models[purpose] = Inline(provider=name, model=model)

    def _add(self, connection: Mapping[str, Any]) -> str:
        """Return the name of the provider at *connection*, and define it if it is new."""
        kind, key = _kind(connection), connection.get("api_key", "")
        if kind == "ollama":
            url = connection.get("endpoint", self._ollama_url)
            if connection is self._default:
                url = self._ollama_url
            url = url.rstrip("/")
        else:
            url = connection.get("endpoint") or self._default.get("endpoint", "")
            url = _old_api_root(url or _BUILTIN.base_url)
        identity = kind, url, key
        if identity not in self._names:
            self._names[identity] = self._known(kind, url, key) or self._define(
                kind, url, key, connection
            )
        return self._names[identity]

    def _known(self, kind: str, url: str, key: str) -> str:
        """Return the name under which the user's config has this provider, if it does."""
        if self._user is None:
            return ""
        type = "ollama" if kind == "ollama" else "openai_compat"
        mine = {BUILTIN_PROVIDER: _BUILTIN, **self._user.providers}
        for name, provider in mine.items():
            same = (provider.type, provider.base_url.rstrip("/")) == (type, url)
            if same and key in ("", provider.api_key):
                return name
        return ""

    def _define(
        self, kind: str, url: str, key: str, connection: Mapping[str, Any]
    ) -> str:
        where = self._locate(url)
        definition: dict[str, Any] = {
            "type": "ollama" if kind == "ollama" else "openai_compat",
            "base_url": url,
        }
        if key:
            definition["api_key"] = key
        host = urlsplit(url).hostname or ""
        if kind == "ollama":
            if where == "cloud" and not re.search(r"(^|\.)ollama\.com$", host):
                # People run Ollama themselves: the name is one of their own servers.
                definition["locality"] = where = "lan"
            keep_alive = self._keep_alive(connection)
            if keep_alive is not None:
                definition["keep_alive"] = keep_alive
        else:
            definition["max_output_tokens"] = -1  # only Ollama had a limit
        self.reaches_cloud = self.reaches_cloud or where == "cloud"
        main_ollama = kind == "ollama" and url == self._ollama_url.rstrip("/")
        name = self._name(kind, url, plain=main_ollama and self._user is None)
        self.providers[name] = definition
        self._new.add(name)
        return name

    def _keep_alive(self, connection: Mapping[str, Any]) -> Any:
        """Return the setting of *connection*, or else the one for every Ollama server."""
        if connection is not self._default and "keep_alive" in connection:
            return connection["keep_alive"]
        return self._ollama.get("keep_alive", self._default.get("keep_alive"))

    def _name(self, kind: str, url: str, *, plain: bool) -> str:
        """Name a provider after its host. ``ollama`` alone is the main Ollama server."""
        parts = urlsplit(url)
        if plain:
            name = BUILTIN_PROVIDER
        elif url.startswith("ENV:"):
            name = _slug(url.removeprefix("ENV:"))
        else:
            port = f"-{parts.port}" if parts.port else ""
            host = parts.hostname or "server"
            name = _slug(f"{kind}-{host}" if kind == "ollama" else f"{host}{port}")
            for preset in PRESETS.values():
                if kind == "openai" and preset.host == parts.hostname != "localhost":
                    name = preset.name
        taken, number = name, 2
        while taken in self.providers:
            taken, number = f"{name}-{number}", number + 1
        return taken


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _old_api_root(url: str) -> str:
    """Return what the old format meant: it added ``/v1`` to every endpoint.

    That made ``…/v1`` wrong, although its own examples used it. Now both work.
    """
    if url.startswith("ENV:"):
        return url
    url = api_root(url)
    return url if _VERSION_SEGMENT.search(url) else f"{url}/v1"
