"""From the name of a model to a provider and one of its models (RFC 028 §5)."""

from collections.abc import Mapping

from ..errors import ConfigError
from .model import BUILTIN_PROVIDER, PURPOSES, Config, ModelRef, RouteConfig
from .providers import SERVED_MODEL, ProviderConfig
from .schema import KeyPath, is_text

Target = tuple[ProviderConfig, str]


def find_names(ref: ModelRef) -> set[str]:
    """Return what *ref* could name, besides a model. See :attr:`Config.names`."""
    if isinstance(ref, RouteConfig):
        return {ref.provider}
    return {ref, ref.split("/")[0]}


def resolve_reference(ref: ModelRef, purpose: str, config: Config) -> Target:
    """Find the provider and the model that *ref* names.

    Raises:
        ConfigError: If it names something that does not exist, or cannot be used here.
    """
    route = locate(ref, config)
    provider = find_provider(route.provider, config)
    if not route.model:
        return _pick(provider, purpose, config)
    return _served(provider, route.model, purpose, config)


def locate(ref: ModelRef, config: Config) -> RouteConfig:
    """Tell which provider *ref* means, and which of its models.

    A text is, in this order: an alias; a provider, which then picks the model;
    ``provider/model``, cut at the first slash because models have slashes too; or else
    a model of the default provider.

    Raises:
        ConfigError: If it cannot be the name of a model.
    """
    if isinstance(ref, str):
        ref = config.aliases.get(ref, ref)
    if isinstance(ref, RouteConfig):
        return ref
    if ref in config.profiles:
        raise ConfigError(
            f"{ref} is a profile, not a model.",
            hint=f"Use it with --profile {ref}, or with `devtool use {ref}`.",
        )
    if config.provider(ref):
        return RouteConfig(ref)
    name, slash, model = ref.partition("/")
    if slash and not model:
        raise ConfigError(f"{ref} is not complete.", hint=f"Write {name}/<model>.")
    if slash and not is_text(model):
        raise ConfigError(
            f"{ref!r} does not name a model.",
            hint=f"Write {name}/<model>, without spaces around the slash.",
        )
    if config.provider(name):
        return RouteConfig(name, model)
    default = config.default_provider
    if ref in PURPOSES and ref != SERVED_MODEL:
        raise ConfigError(
            f"{ref} is a purpose, not a model.",
            hint=f"Write {ref}=<model> to choose its model. If you meant a model called "
            f"{ref}, write {default}/{ref}.",
        )
    return RouteConfig(default, ref)


def pin(ref: ModelRef, config: Config) -> ModelRef:
    """Write *ref* so that it can never mean another provider, whatever the config says.

    An alias keeps its name: what it stands for is for the config to say.

    Raises:
        ConfigError: If it cannot be the name of a model.
    """
    return ref if ref in config.aliases else locate(ref, config)


def find_alias(name: str, config: Config) -> ModelRef:
    """Return what the alias called *name* stands for.

    Raises:
        ConfigError: If there is none.
    """
    if name in config.aliases:
        return config.aliases[name]
    known = ", ".join(sorted(config.aliases)) or "none"
    raise ConfigError(
        f"The alias {name!r} is not defined.",
        hint=f"Yours: {known}. Add others under [aliases] in .devtool.toml.",
    )


def find_provider(name: str, config: Config) -> ProviderConfig:
    """Return the provider called *name*.

    Raises:
        ConfigError: If there is none.
    """
    provider = config.provider(name)
    if provider:
        return provider
    if name in config.aliases:
        raise ConfigError(
            f"{name} is an alias, not a provider.", hint=f"Use -m {name}."
        )
    if name in config.profiles:
        raise ConfigError(
            f"{name} is a profile, not a provider.", hint=f"Use --profile {name}."
        )
    known = ", ".join(sorted({BUILTIN_PROVIDER, *config.providers}))
    raise ConfigError(
        f"The provider {name!r} is not defined.",
        hint=f"Yours: {known}. Add others under [providers.<name>] in .devtool.toml.",
    )


def find_profile(name: str, config: Config) -> Mapping[str, ModelRef]:
    """Return the models of the profile called *name*.

    Raises:
        ConfigError: If there is none.
    """
    if name in config.profiles:
        return config.profiles[name]
    known = ", ".join(sorted(config.profiles)) or "none"
    raise ConfigError(
        f"The profile {name!r} is not defined.",
        hint=f"Yours: {known}. Add others under [profiles.<name>] in .devtool.toml.",
    )


def provider_target(name: str, purpose: str, config: Config) -> Target:
    """Return the provider called *name*, with its own model for *purpose*."""
    return _pick(find_provider(name, config), purpose, config)


def config_route(purpose: str, config: Config) -> tuple[ProviderConfig, str, str]:
    """Return what the config files choose for *purpose*, and which part of them does.

    What the file in ``DEVTOOL_CONFIG`` decides is final. For the others, the active
    profile comes first, then ``[models]``, then the default provider. In
    ``[models]``, ``default`` stands in for a generation purpose that is listed neither
    there nor by the default provider. Without an embedding model anywhere, embeddings
    stay on the built-in provider.
    """
    if purpose in config.final:
        ref, origin = config.final[purpose]
        provider, model = resolve_reference(ref, purpose, config)
        return provider, model, origin
    profile = config.profiles.get(config.profile, {})
    if purpose in profile:
        origin = _name_origin(
            config, ("routing", "profile"), ("profiles", config.profile, purpose)
        )
        origin = f"{origin}, profile {config.profile}"
        provider, model = resolve_reference(profile[purpose], purpose, config)
        return provider, model, origin
    provider = find_provider(config.default_provider, config)
    listed = purpose
    if purpose != "embedding" and not {purpose} & {*config.models, *provider.models}:
        listed = "default"
    if listed in config.models:
        origin = _name_origin(config, ("models", listed))
        provider, model = resolve_reference(config.models[listed], purpose, config)
        return provider, model, origin
    decisive: list[KeyPath] = [("routing", "default_provider")]
    if purpose == "embedding" and not provider.model_for(purpose):
        provider, decisive = find_provider(BUILTIN_PROVIDER, config), []
    is_set = provider.name in config.providers or bool({*decisive} & {*config.origins})
    table = ("providers", provider.name)
    decisive += [(*table, key) for key in ("type", "preset", "base_url")]
    decisive += [(*table, "models", key) for key in (purpose, "default")]
    origin = _name_origin(config, *decisive) if is_set else "built-in"
    provider, model = _pick(provider, purpose, config)
    return provider, model, origin


def _name_origin(config: Config, *paths: KeyPath) -> str:
    """Tell whose config decides. A project comes first: its settings are not mine."""
    files = {config.origins.get(path) for path in paths}
    return "project config" if files & {*config.project_files} else "config"


def _refuse_text(provider: ProviderConfig, purpose: str) -> None:
    """Refuse to write text with a model that only runs inside of devtool."""
    if provider.type == "inprocess" and purpose != "embedding":
        raise ConfigError(
            f"{provider.name} only computes embeddings, so it cannot do the work of "
            f"'{purpose}'.",
            provider_name=provider.name,
            hint=f"Choose another model for it, with -m {purpose}=<model>.",
        )


def _served(
    provider: ProviderConfig, model: str, purpose: str, config: Config
) -> Target:
    """Replace the model ``default``, which leaves the choice to the provider."""
    _refuse_embeddings(provider, purpose)
    _refuse_text(provider, purpose)
    if model != SERVED_MODEL:
        return provider, model
    if not provider.model_for(purpose) and provider.type != "ollama":
        return provider, SERVED_MODEL
    return _pick(provider, purpose, config)


def _pick(provider: ProviderConfig, purpose: str, config: Config) -> Target:
    """Return *provider* with its own model for *purpose*."""
    _refuse_embeddings(provider, purpose)
    _refuse_text(provider, purpose)
    pick = provider.model_for(purpose)
    if pick:
        return provider, pick
    hint = (
        f"Name one: {provider.name}/<model>. Or add {purpose} to its models, under "
        f"[providers.{provider.name}] in .devtool.toml."
    )
    if provider.name not in config.providers:  # "mistral" is a vendor, and a model
        hint += (
            f" If you meant a model called {provider.name}, write "
            f"{config.default_provider}/{provider.name}."
        )
    raise ConfigError(
        f"{provider.name} has no model for the purpose '{purpose}'.", hint=hint
    )


def _refuse_embeddings(provider: ProviderConfig, purpose: str) -> None:
    """Refuse to index with a provider that only writes text."""
    if purpose == "embedding" and provider.bridge:
        raise ConfigError(
            f"{provider.name} cannot be used for embeddings: {provider.bridge.title} "
            "only writes text.",
            hint=f"Choose another model for them, such as "
            f"embedding={BUILTIN_PROVIDER}/<model>.",
        )
