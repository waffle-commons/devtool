"""Merges checked files, and turns the result into a config (RFC 028 §5)."""

import os
import stat
from collections.abc import Mapping
from dataclasses import replace
from difflib import get_close_matches
from typing import Any

from ..interfaces import GenerationOptions
from .bridges import BRIDGES
from .files import ConfigFile, list_notes, raise_problems
from .model import (
    BUILTIN_PROVIDER,
    Config,
    ModelRef,
    PrivacyConfig,
    RouteConfig,
    to_ref,
)
from .providers import PRESETS, SERVED_MODEL, ProviderConfig, api_root, expand
from .schema import PERSONAL, KeyPath, Problem, is_address, is_header_name
from .secrets import is_key_reference
from .selections import is_on

OPTION_NAMES = ("max_output_tokens", "context_window", "temperature", "reasoning")
_CREDENTIALS = ("api_key", "auth_header", "auth_scheme", "extra_headers")
_FOR_ONE_ADDRESS = (*_CREDENTIALS, "supports", "locality", "allow_insecure_http")


class Merged:
    """Settings from several files, and the file that each one comes from."""

    def __init__(self, file: ConfigFile | None = None) -> None:
        self.data: dict[str, Any] = {}
        self.origins: dict[KeyPath, ConfigFile] = {}
        self.notes: list[str] = []
        if file:
            self.add(file, file.data)
            self.notes = list_notes(file)

    def add(
        self,
        file: ConfigFile,
        data: Mapping[str, Any],
        *,
        whole: bool = False,
    ) -> None:
        """Add the settings of a file. They win over those already there.

        Args:
            file: Where they come from.
            data: The settings, in the current format.
            whole: Replace the providers and profiles of the same name instead of
                completing them, so that they mean what *data* alone means. The keys in
                *data* then only go to its own addresses.
        """
        if whole:
            for section in ("providers", "profiles"):
                for name in data.get(section, {}):
                    self.forget((section, name))
        self._merge(self.data, data, file, ())

    def locate(self, path: KeyPath) -> str:
        """Say where a setting is, or the closest table around it."""
        for length in range(len(path), 0, -1):
            for known, file in self.origins.items():
                if known[:length] == path[:length]:
                    return file.locate(path)
        return "The configuration"

    def _merge(
        self,
        base: dict[str, Any],
        extra: Mapping[str, Any],
        file: ConfigFile,
        path: KeyPath,
    ) -> None:
        if len(path) == 2 and path[0] == "providers":
            if _is_moved(path[1], base, {**base, **extra}):
                # These belong to the address they were declared with. They must not
                # apply to another one because a second file changes it. The same goes for
                # a program, and for the terms of its vendor.
                for setting in (*_FOR_ONE_ADDRESS, *PERSONAL):
                    self.forget((*path, setting))
        for key, value in extra.items():
            here = (*path, key)
            if isinstance(value, dict) and not _is_inline_ref(here, value):
                if not isinstance(base.get(key), dict):
                    base[key] = {}
                self._merge(base[key], value, file, here)
            else:
                base[key] = value
                self.origins[here] = file

    def forget(self, path: KeyPath) -> None:
        """Remove a setting, or a whole table."""
        table = self.data
        for key in path[:-1]:
            table = table.get(key, {})
        table.pop(path[-1], None)
        for known in [k for k in self.origins if k[: len(path)] == path]:
            del self.origins[known]


def _is_moved(name: str, before: Mapping[str, Any], after: Mapping[str, Any]) -> bool:
    """Tell whether a provider is not the same server anymore, or may not be."""
    try:
        old, new = build_provider(name, before), build_provider(name, after)
    except Misfit:
        return True
    return not old.is_same_server(new)


def build(merged: Merged) -> Config:
    """Turn checked settings into a config.

    Raises:
        ConfigError: If settings do not fit together, each with its place.
    """
    data = merged.data
    problems: list[Problem] = []
    providers: dict[str, ProviderConfig] = {}
    for name, declared in data.get("providers", {}).items():
        try:
            providers[name] = build_provider(name, declared)
        except Misfit as misfit:
            problems.append(Problem(("providers", name, *misfit.path), str(misfit)))
    general, routing = data.get("general", {}), data.get("routing", {})
    privacy = data.get("privacy", {})
    config = Config(
        providers=providers,
        default_provider=routing.get("default_provider", BUILTIN_PROVIDER),
        profile=routing.get("profile", ""),
        models=_to_refs(data.get("models", {})),
        profiles={n: _to_refs(p) for n, p in data.get("profiles", {}).items()},
        aliases=_to_refs(data.get("aliases", {})),
        options={p: _to_options(o) for p, o in data.get("options", {}).items()},
        model_options={
            m: _to_options(o) for m, o in data.get("model_options", {}).items()
        },
        privacy=_build_privacy(privacy, merged),
        show_thoughts=general.get("show_thoughts", True),
        request_timeout=general.get("request_timeout", Config.request_timeout),
        index_backend=data.get("rag", {}).get("index_backend", Config.index_backend),
        warnings=tuple(merged.notes),
        written=data,
        origins={path: file.label for path, file in merged.origins.items()},
    )
    problems += _find_misfits(config, set(data.get("providers", {})))
    if privacy.get("mode") == "cloud-allowed" and privacy.get("allow_cloud") is False:
        message = 'This contradicts mode = "cloud-allowed".'
        problems.append(Problem(("privacy", "allow_cloud"), message))
    raise_problems(problems, merged.locate)
    for name, provider in providers.items():
        file = merged.origins.get(("providers", name, "api_key"))
        warning = file and _check_literal_key(provider, file)
        if warning:
            config = replace(config, warnings=(*config.warnings, warning))
    return config


def _is_inline_ref(path: KeyPath, value: Mapping[str, Any]) -> bool:
    depth = {"models": 2, "aliases": 2, "profiles": 3}.get(path[0])
    return len(path) == depth and "provider" in value


def _build_privacy(rules: Mapping[str, Any], merged: Merged) -> PrivacyConfig:
    mode, local_only_by = rules.get("mode", "local-first"), ""
    if mode == "local-only":
        local_only_by = merged.origins[("privacy", "mode")].label
    if is_on("DEVTOOL_LOCAL_ONLY"):
        mode, local_only_by = "local-only", "DEVTOOL_LOCAL_ONLY"
    others = {name: value for name, value in rules.items() if name != "mode"}
    return PrivacyConfig(mode, local_only_by=local_only_by, **others)


class Misfit(Exception):
    """A setting of a provider that does not fit the others."""

    def __init__(self, message: str, *path: str) -> None:
        super().__init__(message)
        self.path = path


def build_provider(name: str, declared: Mapping[str, Any]) -> ProviderConfig:
    """Complete a declared provider with its preset: the one it names, or its namesake."""
    base = PRESETS.get(declared.get("preset", name))
    if base is None and "preset" in declared:
        close = get_close_matches(declared["preset"], PRESETS, n=1)
        hint = f" Did you mean {close[0]}?" if close else ""
        raise Misfit(f"There is no such preset.{hint}", "preset")
    type = declared.get("type") or (base.type if base else "")
    if not type:
        raise Misfit('It needs a type, such as type = "openai_compat".')
    if base and base.type != type:
        if "preset" in declared:
            raise Misfit(f"The preset {base.name} is of type {base.type}.", "type")
        base = None
    if base is None:
        keep_alive = PRESETS["ollama"].keep_alive if type == "ollama" else None
        base = ProviderConfig(name, type, keep_alive=keep_alive)
        if type == "anthropic":
            base = replace(base, options=PRESETS["anthropic"].options)
    if type in BRIDGES:
        for setting in ("base_url", *_CREDENTIALS):
            if setting in declared:
                raise Misfit(
                    f"{BRIDGES[type].title} is a program that signs in by itself. It "
                    "takes neither an address nor a key.",
                    setting,
                )
        base = replace(
            base, binary=BRIDGES[type].binary, models={"default": SERVED_MODEL}
        )

    url = expand(declared.get("base_url", ""))
    if url and not is_address(url):
        variable = declared["base_url"].removeprefix("ENV:")
        raise Misfit(f"The variable {variable} does not hold an address.", "base_url")
    if type == "ollama" and url.rstrip("/").endswith("/v1"):
        raise Misfit(
            "The address of an Ollama server does not end in /v1. Leave that out, or "
            'set type = "openai_compat".',
            "base_url",
        )
    if type == "openai_compat" and url and not url.startswith("ENV:"):
        url = api_root(url)
    for header in declared.get("extra_headers", {}):
        if not is_header_name(header):
            raise Misfit("HTTP does not allow this name.", "extra_headers", header)
    provider = replace(
        base,
        name=name,
        base_url=url or base.base_url,
        # The key of a preset is for the address of that preset only.
        api_key=declared.get("api_key", "" if url else base.api_key),
        declared_locality=declared.get("locality"),
        models={**base.models, **declared.get("models", {})},
        options=_to_options(declared).with_defaults(base.options),
        purpose_options={
            purpose: _to_options(settings)
            for purpose, settings in declared.get("options", {}).items()
        },
        keep_alive=declared.get("keep_alive", base.keep_alive),
        request_timeout=declared.get("request_timeout"),
        auth_header=declared.get("auth_header", base.auth_header),
        auth_scheme=declared.get("auth_scheme", base.auth_scheme),
        extra_headers=declared.get("extra_headers", {}),
        supports=tuple(declared.get("supports", base.supports)),
        allow_insecure_http=declared.get("allow_insecure_http", False),
        binary=declared.get("binary", base.binary),
        accept_terms=declared.get("accept_terms", False),
        revision=declared.get("revision", ""),
    )
    if base.base_url and not provider.is_same_server(base):
        return replace(provider, max_context=None)  # other models may be there
    return provider


def _to_options(settings: Mapping[str, Any]) -> GenerationOptions:
    return GenerationOptions(
        **{name: settings[name] for name in OPTION_NAMES if name in settings}
    )


def _to_refs(values: Mapping[str, Any]) -> dict[str, ModelRef]:
    return {name: to_ref(value) for name, value in values.items()}


def _find_misfits(config: Config, declared: set[str]) -> list[Problem]:
    """Find names that clash, and names that stand for nothing."""
    problems: list[Problem] = []

    def check(path: KeyPath, message: str) -> None:
        problems.append(Problem(path, message))

    def is_known(provider: str) -> bool:
        return provider in declared or config.provider(provider) is not None

    kinds = {
        "providers": declared,
        "aliases": set(config.aliases),
        "profiles": set(config.profiles),
    }
    owners: dict[str, str] = {}
    for kind, names in kinds.items():
        for name in names:
            path: KeyPath = (kind, name)
            if not name or any(c in "/=" or c.isspace() for c in name):
                check(path, "A name cannot be empty, or contain a space, / or =.")
            if name in owners:
                check(path, f"This name is already used in [{owners[name]}].")
            elif kind != "providers" and name in PRESETS:
                check(path, f"{name} is the name of a provider that devtool knows.")
            owners.setdefault(name, kind)

    if not is_known(config.default_provider):
        path = ("routing", "default_provider")
        check(path, f"The provider {config.default_provider!r} is not defined.")
    if config.profile and config.profile not in config.profiles:
        path = ("routing", "profile")
        check(path, f"The profile {config.profile!r} is not defined.")

    references: dict[KeyPath, ModelRef] = {
        ("models", purpose): ref for purpose, ref in config.models.items()
    }
    references |= {("aliases", name): ref for name, ref in config.aliases.items()}
    references |= {
        ("profiles", name, p): ref
        for name, profile in config.profiles.items()
        for p, ref in profile.items()
    }
    for path, ref in references.items():
        if isinstance(ref, RouteConfig):
            if not is_known(ref.provider):
                check(path, f"The provider {ref.provider!r} is not defined.")
        elif ref in config.profiles:
            check(path, f"{ref} is a profile, not a model.")
        elif path[0] == "aliases" and ref in config.aliases:
            check(path, f"{ref} is an alias too. Name the model itself.")
    for name in config.model_options:
        provider, _, model = name.partition("/")
        if not model or not is_known(provider):
            message = (
                "Name the model as <provider>/<model>, with one of your providers."
            )
            check(("model_options", name), message)
    return problems


def _check_literal_key(provider: ProviderConfig, file: ConfigFile) -> str:
    """Warn about a key that is written in a file which other people can read."""
    if not provider.api_key or is_key_reference(provider.api_key):
        return ""
    readable = file.path.stat().st_mode & (stat.S_IRGRP | stat.S_IROTH)
    if os.name != "posix" or not readable:
        return ""
    return (
        f"{file.label} contains the API key of {provider.name}, and other users of this "
        f"machine can read it. Run `chmod 600 {file.label}`, or use ENV:NAME instead."
    )
