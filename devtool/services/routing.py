"""Decides which model does each kind of work, and whether it may (RFC 028 §5.1).

Everything here is pure: the config and the selections are read elsewhere.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

from ..config.model import (
    BUILTIN_OPTIONS,
    BUILTIN_PROVIDER,
    PURPOSES,
    Config,
    Selection,
    Source,
)
from ..config.providers import OLLAMA_CLOUD, ProviderConfig
from ..config.references import (
    Target,
    config_route,
    find_alias,
    find_names,
    find_profile,
    pin,
    provider_target,
    resolve_reference,
)
from ..config.selections import SETTINGS
from ..errors import CloudConsentRequired, ConfigError, DevtoolError, PolicyError
from ..interfaces import GenerationOptions, Locality

# How a route says that it comes from a saved choice.
SAVED: Mapping[Source, str] = {
    "repo": "devtool use, this repository",
    "global": "devtool use, global",
}
# How to undo a choice that was made earlier, when it does not work anymore.
_UNDO: Mapping[Source, str] = {
    "env": "This choice comes from a DEVTOOL_… variable.",
    "repo": "To forget this choice: `devtool use --reset --here`.",
    "global": "To forget this choice: `devtool use --reset`.",
}


@dataclass(frozen=True)
class Route:
    """The model for one purpose, and what chose it.

    ``undo`` says how to undo that choice, if it was made before this command.
    """

    purpose: str
    provider: ProviderConfig
    model: str
    options: GenerationOptions
    origin: str
    undo: str = ""

    @property
    def label(self) -> str:
        """The unambiguous name of the model, which ``-m`` also accepts."""
        return f"{self.provider.name}/{self.model}"

    @property
    def locality(self) -> Locality:
        """Where the code goes: a server on this machine may pass it on to a cloud."""
        is_forwarded = self.provider.forwards(self.model)
        return "cloud" if is_forwarded else self.provider.locality

    @property
    def host(self) -> str:
        """The host where the model runs."""
        is_forwarded = self.provider.forwards(self.model)
        return OLLAMA_CLOUD if is_forwarded else self.provider.host

    @property
    def is_auto_routed(self) -> bool:
        """Whether it is only decided at each request which company runs the model."""
        return self.provider.is_auto_routed(self.model)


def resolve_route(
    purpose: str, config: Config, selections: Sequence[Selection] = ()
) -> Route:
    """Find the model for *purpose*. This does not check that it may be used.

    Args:
        purpose: The kind of work.
        config: The merged config, which decides if no selection does.
        selections: What the user asks for instead, the strongest first.

    Raises:
        ConfigError: If a name leads nowhere.
    """
    undo = ""
    for selection in selections:
        undo = _UNDO.get(selection.source, "")
        try:
            chosen = _choose(selection, purpose, config)
        except ConfigError as error:
            error.hint = _join(error.hint, undo)
            raise
        if chosen:
            (provider, model), part = chosen
            origin = _name_origin(selection, part)
            break
    else:
        provider, model, origin = config_route(purpose, config)
        undo = ""
    options = _merge_options(purpose, provider, model, config)
    return Route(purpose, provider, model, options, origin, undo)


def check_route(route: Route, config: Config) -> None:
    """Refuse a route that cannot work, or that the privacy rules forbid.

    Raises:
        ConfigError: If the provider cannot be used.
        PolicyError: If the work may not go there.
        CloudConsentRequired: If the user has not allowed cloud providers.
    """
    try:
        route.provider.check()
        _check_place(route, config)
    except DevtoolError as error:
        error.hint = _join(error.hint, route.undo)
        raise


def check_download(host: str, config: Config) -> None:
    """Refuse to get anything from *host* if no other machine may be asked.

    Raises:
        PolicyError: If that is so.
    """
    rule = config.privacy.local_only_by
    if rule:
        raise PolicyError(
            f"{rule} refuses every other machine, so devtool downloads nothing from "
            f"{host}.",
            hint="Run this command once without that rule, for example in another folder. "
            "Then the model is there for all your projects.",
        )


def _check_place(route: Route, config: Config) -> None:
    """Apply the privacy rules to the place where the work would go."""
    provider, privacy = route.provider, config.privacy
    where, details = route.locality, {"provider_name": provider.name}
    is_forwarded = provider.forwards(route.model)
    is_open_gateway = provider.gateway and provider.may_be_nearer
    place = "is in the cloud" if where == "cloud" else "is on another machine"
    if is_open_gateway:
        place = f"may be in the cloud, because {provider.name} is a gateway"
    local_model = _suggest_local_model(route.purpose, config)
    if privacy.local_only_by and where != "local":
        raise PolicyError(
            f"{route.label} {place}. {privacy.local_only_by} allows only models on this "
            f"machine (purpose: {route.purpose}).",
            hint=_join(local_model, _correct_place(provider, "local", config)),
            **details,
        )
    if where != "cloud":
        return
    if privacy.cloud_forbidden_by:
        raise PolicyError(
            f"{route.label} {place}. {privacy.cloud_forbidden_by} forbids that "
            f"(purpose: {route.purpose}).",
            hint=_join(local_model, _correct_place(provider, "lan", config)),
            **details,
        )
    if route.purpose == "embedding":
        raise PolicyError(
            f"{route.label} {place}. An index sends whole repositories, so devtool "
            "computes embeddings only on this machine or your network.",
            hint=_join(local_model, _correct_place(provider, "lan", config)),
            **details,
        )
    if not privacy.cloud_allowed:
        hint = (
            "To allow it, add --allow-cloud for this run, or set allow_cloud = true under "
            "[privacy] in your own config."
        )
        default = config.default_provider
        if provider.name not in {*config.providers, default} and not is_forwarded:
            # Several providers have models such as "openai/gpt-oss-20b".
            hint += (
                f" If you meant a model of {default}, write {default}/{route.label}."
            )
        goal = "" if is_open_gateway else f": your code would go to {route.host}"
        if provider.declared_locality and not is_forwarded:
            goal += ", which counts as cloud in your config"
        raise CloudConsentRequired(
            f"{route.label} {place}{goal}.",
            hint=_join(hint, _correct_place(provider, "lan", config)),
            **details,
        )


def _suggest_local_model(purpose: str, config: Config) -> str:
    ollama = config.provider(BUILTIN_PROVIDER)
    name = BUILTIN_PROVIDER if ollama and ollama.locality == "local" else "<provider>"
    choice = f"{purpose}={name}/<model>"
    return (
        f"Choose a model on this machine, with -m {choice} or `devtool use {choice}`."
    )


def _correct_place(provider: ProviderConfig, place: Locality, config: Config) -> str:
    """Say what to do if a provider is nearer than devtool can know."""
    if not provider.may_be_nearer:
        return ""
    whose = "this machine" if place == "local" else "your own server"
    condition = f"If {provider.host} is {whose}"
    if provider.gateway:
        whose = "this machine" if place == "local" else "your own machines"
        condition = f"If {provider.name} only uses models on {whose}"
    origin = config.origins.get(("providers", provider.name, "base_url"))
    if origin in config.project_files:  # the word of the project is not enough
        return (
            f"{condition}, define it in your own config too: its type, its base_url, and "
            f'locality = "{place}".'
        )
    return (
        f'{condition}, set locality = "{place}" under [providers.{provider.name}] in '
        "your own config."
    )


def _join(*sentences: str) -> str:
    return " ".join(filter(None, sentences))


def amend(current: Selection, asked: Selection, config: Config) -> Selection:
    """Return what to remember when the user asks for *asked* from now on.

    A name replaces the whole choice, while ``purpose=model`` only changes that purpose.
    The model for embeddings only changes when it is named, also if a profile chose it: an
    index does not work with another one.

    Raises:
        ConfigError: If a name cannot be that of a model.
    """
    models = {purpose: pin(ref, config) for purpose, ref in asked.models.items()}
    if not asked.model:
        return replace(current, models={**current.models, **models})
    if asked.model in config.profiles:
        chosen = Selection(asked.source, models, profile=str(asked.model))
    else:
        chosen = Selection(asked.source, models, pin(asked.model, config))
    before, after = (
        config.profiles.get(choice.profile, {}) for choice in (current, chosen)
    )
    kept = current.models.get("embedding")
    if not kept and "embedding" in before:
        kept = pin(before["embedding"], config)
    if kept and "embedding" not in after:
        chosen = replace(chosen, models={"embedding": kept, **models})
    return chosen


def refuse_foreign_names(asked: Selection, user: Config, here: Config) -> None:
    """Refuse to use everywhere what only the config of this project defines.

    Args:
        asked: What the user asks for.
        user: The config that applies everywhere.
        here: The config that applies in the current folder.

    Raises:
        ConfigError: If a name would mean something else in the other folders.
    """
    for ref in (asked.model, *asked.models.values()):
        for name in (find_names(ref) & here.names) - user.names:
            raise ConfigError(
                f"Only the config of this project defines {name}.",
                hint="Add --here to use it in this repository.",
            )


def find_covered(selection: Selection, config: Config) -> list[str]:
    """List the purposes that *selection* decides about."""
    return [p for p in PURPOSES if _choose_part(selection, p, config)]


def find_unused(
    selection: Selection, purposes: Iterable[str], config: Config
) -> list[str]:
    """List the flags that change nothing for a command which uses *purposes*."""
    used = {_choose_part(selection, purpose, config) for purpose in purposes}
    flags = {
        **{name: f"-m {name}={ref}" for name, ref in selection.models.items()},
        "model": f"-m {selection.model}" if selection.model else "",
        "provider": f"--provider {selection.provider}" if selection.provider else "",
        "profile": f"--profile {selection.profile}" if selection.profile else "",
    }
    return [flag for part, flag in flags.items() if flag and part not in used]


# ── One selection ────────────────────────────────────────────────────────────


def _choose_part(selection: Selection, purpose: str, config: Config) -> str:
    """Tell which part of *selection* decides for *purpose*, or return ""."""
    if purpose in selection.models:
        return purpose
    if purpose != "embedding":  # an index only works with the model that built it
        if selection.model:
            return "model"
        if selection.provider:
            return "provider"
    if selection.profile and purpose in find_profile(selection.profile, config):
        return "profile"
    return ""


def _name_origin(selection: Selection, part: str) -> str:
    if selection.source in SAVED:
        return SAVED[selection.source]
    by_model, by_provider, by_profile = SETTINGS[selection.source]
    if part == "profile":
        return f"{by_profile} {selection.profile}"
    return by_provider if part == "provider" else by_model


def _choose(
    selection: Selection, purpose: str, config: Config
) -> tuple[Target, str] | None:
    part = _choose_part(selection, purpose, config)
    if not part:
        return None
    if part == "provider":
        return provider_target(selection.provider, purpose, config), part
    if part == "profile":
        ref = find_profile(selection.profile, config)[purpose]
        return resolve_reference(ref, purpose, config), part
    ref = selection.model if part == "model" else selection.models[purpose]
    if selection.source in SAVED and isinstance(ref, str):
        ref = find_alias(ref, config)
    return resolve_reference(ref, purpose, config), part


def _merge_options(
    purpose: str, provider: ProviderConfig, model: str, config: Config
) -> GenerationOptions:
    """Combine the options field by field. The purpose decides first, then the model.

    ``[options]`` wins over all others: this is where the messages tell to raise a limit.
    """
    options = config.options.get(purpose, GenerationOptions())
    builtin = BUILTIN_OPTIONS.get(purpose, GenerationOptions())
    if not provider.takes_window:
        builtin = replace(builtin, context_window=None)
    for weaker in (
        provider.purpose_options.get(purpose),
        config.model_options.get(f"{provider.name}/{model}"),
        provider.options,
        builtin,
    ):
        options = options.with_defaults(weaker or GenerationOptions())
    window, limit = options.context_window, options.max_output_tokens
    if window and limit and limit > window // 2 and not provider.takes_window:
        # Some servers refuse a text that does not fit together with the longest answer.
        # The budget leaves half of the window to the answer, so no more is asked for.
        options = replace(options, max_output_tokens=max(1, window // 2))
    return options
