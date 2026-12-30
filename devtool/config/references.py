"""From the name of a model to a provider and one of its models (RFC 028 §5)."""

from ..errors import ConfigError
from .model import BUILTIN_PROVIDER, Config, ModelRef, RouteConfig
from .providers import SERVED_MODEL, ProviderConfig

Target = tuple[ProviderConfig, str]


def resolve_reference(ref: ModelRef, purpose: str, config: Config) -> Target:
    """Find the provider and the model that *ref* names.

    A text is, in this order: an alias; a provider, meaning its model for *purpose*;
    ``provider/model``, cut at the first slash because models have slashes too; or else
    a model of the default provider.

    Raises:
        ConfigError: If it names something that does not exist, or cannot be used here.
    """
    if isinstance(ref, str):
        ref = config.aliases.get(ref, ref)
    if isinstance(ref, RouteConfig):
        return _served(find_provider(ref.provider, config), ref.model, purpose)
    if ref in config.profiles:
        raise ConfigError(
            f"{ref} is a profile, not a model.", hint=f"Use --profile {ref}."
        )
    provider = config.provider(ref)
    if provider:
        return _pick(provider, purpose)
    name, _, model = ref.partition("/")
    provider = config.provider(name) if model else None
    if provider:
        return _served(provider, model, purpose)
    return find_provider(config.default_provider, config), ref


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


def provider_target(name: str, purpose: str, config: Config) -> Target:
    """Return the provider called *name*, with its own model for *purpose*."""
    return _pick(find_provider(name, config), purpose)


def config_route(purpose: str, config: Config) -> tuple[ProviderConfig, str, str]:
    """Return what the config files choose for *purpose*, and which part of them does.

    The active profile comes first, then ``[models]``, then the default provider. In
    ``[models]``, ``default`` stands in for a generation purpose that is listed neither
    there nor by the default provider. Without an embedding model anywhere, embeddings
    stay on the built-in provider.
    """
    profile = config.profiles.get(config.profile, {})
    if purpose in profile:
        origin = f"config, profile {config.profile}"
        return *resolve_reference(profile[purpose], purpose, config), origin
    provider = find_provider(config.default_provider, config)
    listed = purpose
    if purpose != "embedding" and not {purpose} & {*config.models, *provider.models}:
        listed = "default"
    if listed in config.models:
        by_project = config.origins.get(("models", listed)) in config.project_files
        origin = "project config" if by_project else "config"
        return *resolve_reference(config.models[listed], purpose, config), origin
    if purpose == "embedding" and not provider.model_for(purpose):
        provider = find_provider(BUILTIN_PROVIDER, config)
    origin = "config" if provider.name in config.providers else "built-in"
    return *_pick(provider, purpose), origin


def _served(provider: ProviderConfig, model: str, purpose: str) -> Target:
    """Replace the model ``default``, which leaves the choice to the provider."""
    if model != SERVED_MODEL:
        return provider, model
    if not provider.model_for(purpose) and provider.type != "ollama":
        return provider, SERVED_MODEL
    return _pick(provider, purpose)


def _pick(provider: ProviderConfig, purpose: str) -> Target:
    """Return *provider* with its own model for *purpose*."""
    pick = provider.model_for(purpose)
    if pick:
        return provider, pick
    raise ConfigError(
        f"{provider.name} has no model for the purpose '{purpose}'.",
        hint=f"Name one: {provider.name}/<model>. Or add {purpose} to its models, "
        f"under [providers.{provider.name}] in .devtool.toml.",
    )
