"""Lists the settings in effect, for ``devtool config show`` (RFC 028 §8)."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any

from ..interfaces import GenerationOptions
from .model import BUILTIN_OPTIONS, BUILTIN_PROVIDER, Config, PrivacyConfig
from .providers import ProviderConfig
from .schema import SCHEMA, KeyPath, format_path
from .secrets import HIDDEN, hide_password, is_key_reference

BUILTIN = "built-in"
_WINDOW = f"{BUILTIN}, for {BUILTIN_PROVIDER} only"  # the window of others is their own


@dataclass(frozen=True)
class Setting:
    """A setting in effect, and the file or variable it comes from."""

    name: str
    value: Any
    origin: str


def list_settings(config: Config) -> list[Setting]:
    """Return every setting in effect, without the secrets that a file contains."""
    found = {
        path: (value, _WINDOW if _is_window(path) else BUILTIN)
        for path, value in _list_builtin(config)
    }
    written = hide_secrets(config.written)
    for path, origin in config.origins.items():
        value: Any = written
        for key in path:
            value = value[key]
        found[path] = (value, origin)
    found.update(_list_stricter_rules(config))
    found.pop(("schema_version",), None)

    sections = list(SCHEMA.keys)
    groups = list(dict.fromkeys(path[:2] for path in found))
    order = sorted(found, key=lambda p: (sections.index(p[0]), groups.index(p[:2])))
    return [Setting(format_path(path), *found[path]) for path in order]


def hide_secrets(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Return *settings* without the keys and passwords. References stay visible."""
    shown = dict(settings)
    if "providers" in shown:
        shown["providers"] = {
            name: {
                setting: _hide(setting, value) for setting, value in declared.items()
            }
            for name, declared in shown["providers"].items()
        }
    return shown


def _hide(setting: str, value: Any) -> Any:
    if setting == "extra_headers":
        return {name: _hide("api_key", header) for name, header in value.items()}
    if setting == "api_key" and not is_key_reference(value):
        return HIDDEN
    return hide_password(value) if setting == "base_url" else value


def _is_window(path: KeyPath) -> bool:
    return path[0] == "options" and path[-1] == "context_window"


def _list_builtin(config: Config) -> Iterator[tuple[KeyPath, Any]]:
    """Yield what applies when no file says otherwise."""
    yield ("routing", "default_provider"), Config.default_provider
    yield ("privacy", "mode"), PrivacyConfig.mode
    if config.privacy.mode != "cloud-allowed":  # which is a consent by itself
        yield ("privacy", "allow_cloud"), PrivacyConfig.allow_cloud
    for name in ("scan_secrets", "anonymize", "audit_log", "confirm_above_tokens"):
        yield ("privacy", name), getattr(PrivacyConfig, name)
    yield ("general", "request_timeout"), Config.request_timeout
    yield ("general", "show_thoughts"), Config.show_thoughts
    yield ("rag", "index_backend"), Config.index_backend
    names = dict.fromkeys([BUILTIN_PROVIDER, *config.providers])
    providers = {name: found for name in names if (found := config.provider(name))}
    limits = [p.purpose_options for p in providers.values() if p.takes_window]
    for purpose, options in BUILTIN_OPTIONS.items():
        own = [one.get(purpose, GenerationOptions()).context_window for one in limits]
        if all(own):  # then nobody uses this one
            options = replace(options, context_window=None)
        yield from _list_options(("options", purpose), options)
    for name, provider in providers.items():
        yield from _list_provider(("providers", name), provider)


def _list_provider(
    path: KeyPath, provider: ProviderConfig
) -> Iterator[tuple[KeyPath, Any]]:
    """Yield the settings of a provider, with those that its preset completes."""
    yield (*path, "type"), provider.type
    if provider.base_url:
        yield (*path, "base_url"), hide_password(provider.base_url)
    if is_key_reference(provider.api_key):
        yield (*path, "api_key"), provider.api_key
    if provider.allow_insecure_http:
        yield (*path, "allow_insecure_http"), True
    if provider.binary:
        yield (*path, "binary"), provider.binary
    if provider.keep_alive is not None:
        yield (*path, "keep_alive"), provider.keep_alive
    for setting in ("auth_header", "auth_scheme", "supports"):
        value = getattr(provider, setting)
        if value != getattr(ProviderConfig, setting):
            yield (*path, setting), value
    for purpose, model in provider.models.items():
        yield (*path, "models", purpose), model
    yield from _list_options(path, provider.options)


def _list_options(
    path: KeyPath, options: GenerationOptions
) -> Iterator[tuple[KeyPath, Any]]:
    for name, value in vars(options).items():
        if value not in (None, {}):
            yield (*path, name), value


def _list_stricter_rules(config: Config) -> Iterator[tuple[KeyPath, tuple[Any, str]]]:
    """Yield the privacy rules that a project or a variable makes stricter."""
    privacy = config.privacy
    asked = config.written.get("privacy", {}).get("mode", PrivacyConfig.mode)
    if privacy.mode != asked:
        origin = privacy.local_only_by or "project config"
        yield ("privacy", "mode"), (privacy.mode, origin)
    if privacy.cloud_forbidden_by:
        yield ("privacy", "allow_cloud"), (False, privacy.cloud_forbidden_by)
    for name, origin in privacy.stricter_by.items():
        yield ("privacy", name), (getattr(privacy, name), origin)
