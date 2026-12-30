"""Judges what the commands find out about providers and models (RFC 028 §8).

Everything here is pure: the commands ask the servers, and show what is wrong.
"""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

from ..config.model import Config
from ..config.providers import ProviderConfig
from ..errors import (
    DevtoolError,
    InvalidRequestError,
    ModelNotFoundError,
    PolicyError,
    ProviderResponseError,
)
from ..interfaces import GenerationOptions, ModelInfo
from ..utils.index_files import StoredIndex
from ..utils.providers.catalog import (
    ListedModel,
    find_model,
    install_command,
    is_open_choice,
    suggest_name,
    tell_presence,
)
from .routing import Route, check_route

# The share of the memory that the weights of a model can have. The rest is for the text
# that it works on, and for everything else that runs.
_MAX_SHARE = 0.75


@dataclass(frozen=True)
class Finding:
    """Something that was checked, and what to do about it."""

    mark: Literal["good", "doubtful", "wrong"]
    text: str
    advice: str = ""

    @classmethod
    def from_error(cls, error: DevtoolError, provider_name: str = "") -> "Finding":
        """Report an expected failure, and which provider it is about."""
        name, text = provider_name or error.provider_name, error.message
        if name and not text.startswith((f"{name} ", f"{name}/")):
            text = f"{name}: {text}"
        return cls("wrong", text, error.hint)


def check_consent(provider: ProviderConfig, config: Config) -> None:
    """Refuse a provider that cannot be used, or that may not see any code.

    Raises:
        DevtoolError: With the reason, and what the user can do about it.
    """
    model = provider.model_for("default")
    if not model or provider.forwards(model):  # this is about the provider itself
        model = "<model>"
    check_route(
        Route("default", provider, model, GenerationOptions(), origin=""), config
    )


def check_contact(provider: ProviderConfig, config: Config) -> None:
    """Refuse a provider that may not even be asked for its models.

    This sends no code, so it does not need the consent of the user. But nothing at all may
    leave the machine if only models on it are allowed.

    Raises:
        PolicyError: If it may not be asked.
    """
    strict = config.privacy.local_only_by
    if strict and provider.locality != "local":
        raise PolicyError(
            f"{provider.name} is not asked: it is on another machine, which {strict} does "
            "not allow.",
            provider_name=provider.name,
        )


def judge_presence(provider: ProviderConfig) -> Finding:
    """Report that a provider is there, and how to find out more about a program."""
    advice = ""
    if provider.bridge:
        advice = f"`devtool providers test {provider.name}` tells if you are signed in."
    return Finding("good", f"{tell_presence(provider)}.", advice)


def judge_failure(provider: ProviderConfig, error: DevtoolError) -> Finding:
    """Judge why a provider did not name its models when it was asked.

    Not every server can do that. So one that answered may still be able to work.
    """
    if isinstance(
        error, (InvalidRequestError, ModelNotFoundError, ProviderResponseError)
    ):
        text = f"{provider.name} does not tell which models it has: {error.message}"
        return Finding("doubtful", text, error.hint or "")
    return Finding.from_error(error, provider.name)


def is_missing(route: Route, models: Sequence[ListedModel]) -> bool:
    """Tell whether the provider of *route* certainly does not have its model.

    Only a list that shows what is installed is complete. Other servers may run a model
    that they do not list.
    """
    is_listed = find_model(route.provider, route.model, models) is not None
    return not is_listed and bool(install_command(route.provider, route.model))


def judge_models(
    routes: Sequence[Route], models: Sequence[ListedModel]
) -> list[Finding]:
    """Tell whether a provider has the models that *routes* need. They all lead there."""
    users: dict[str, list[Route]] = {}
    for route in routes:
        users.setdefault(route.model, []).append(route)
    return [_judge_model(needed_by, models) for needed_by in users.values()]


def _judge_model(routes: Sequence[Route], models: Sequence[ListedModel]) -> Finding:
    """Tell whether a provider has the one model that all *routes* have in common."""
    provider, model = routes[0].provider, routes[0].model
    purposes = ", ".join(route.purpose for route in routes)
    if is_open_choice(provider, model):
        who = provider.bridge.title if provider.bridge else provider.name
        return Finding("good", f"{who} chooses the model itself ({purposes}).")
    found = find_model(provider, model, models)
    if found:
        return Finding("good", f"{provider.name} has {found.name} ({purposes}).")
    question = suggest_name(model, models)
    if is_missing(routes[0], models):
        text = f"{provider.name} does not have {model} ({purposes})."
        advice = f"Run `{install_command(provider, model)}`. {question}"
        return Finding("wrong", text, advice.strip())
    text = f"{provider.name} does not list {model} ({purposes})."
    advice = f"{question} Not every server lists all the models that it can run."
    return Finding("doubtful", text, advice.strip())


def judge_memory(model: ListedModel, memory: int) -> Finding:
    """Compare the size of a model with the memory of the machine that runs it.

    Args:
        model: A model whose size is known.
        memory: What the machine has in all, in bytes.
    """
    needed, there = (f"{size / 2**30:.1f} GiB" for size in (model.size, memory))
    text = f"{model.name} takes {needed} of the {there} of memory of this machine."
    if model.size <= memory * _MAX_SHARE:
        return Finding("good", text)
    advice = "It may be very slow, or not start at all. A smaller model is safer."
    return Finding("doubtful", text, advice)


def judge_privacy(config: Config) -> Finding:
    """Say how far the code may go, and who decided that."""
    privacy = config.privacy
    if privacy.local_only_by:
        text = f"Your code stays on this machine: {privacy.local_only_by} says so."
        return Finding("good", text)
    if privacy.cloud_allowed:
        rules = config.written.get("privacy", {})
        setting = "mode" if rules.get("mode") == "cloud-allowed" else "allow_cloud"
        file = config.origins.get(("privacy", setting)) if rules.get(setting) else ""
        who = file or "--allow-cloud"
        return Finding("good", f"Your code may go to the cloud: {who} allows it.")
    who = "you have not allowed it"
    if privacy.cloud_forbidden_by:
        who = f"{privacy.cloud_forbidden_by} forbids it"
    return Finding(
        "good", f"Your code may go to your own network, but not to the cloud: {who}."
    )


def judge_protection(config: Config, log: str) -> Iterator[Finding]:
    """Say what happens to a text before it goes to another machine.

    Args:
        config: The merged config.
        log: The file that lists what was sent.
    """
    privacy = config.privacy
    if privacy.local_only_by:
        return
    steps = ["devtool does not send a text with a secret in it"]
    if privacy.scan_secrets == "redact":
        steps = ["devtool removes the secrets from a text"]
    if privacy.anonymize:
        steps.append("replaces names and addresses")
    steps.append(f"asks you above {privacy.confirm_above_tokens:,} tokens")
    text = f"For other machines, {', '.join(steps[:-1])}, and {steps[-1]}."
    yield Finding("good", text)
    if privacy.audit_log:
        yield Finding("good", f"What goes to another machine is listed in {log}.")
    else:
        text = "Nothing is written down about what goes to another machine."
        advice = "To list it, remove audit_log = false under [privacy]."
        yield Finding("doubtful", text, advice)


def judge_indexes(
    indexes: Iterable[StoredIndex], model: ModelInfo, backend: str
) -> Finding:
    """Tell whether one of the indexes of a folder is for the current embedding model."""
    others = []
    for index in indexes:
        if index.backend != backend or not index.may_be_for(model):
            others.append(f"{index.label} ({index.backend})")
        elif problem := index.find_problem():
            text = f"The index of this folder cannot be used: {problem}."
            return Finding("doubtful", text, "`devtool index` makes a new one.")
        else:
            when = f"{index.updated.astimezone():%Y-%m-%d %H:%M}"
            text = f"This folder has an index of {index.label}, from {when}."
            return Finding("good", text)
    if not others:
        text = "This folder has no index. Only `devtool ask` and --use-rag need one."
        return Finding("good", text, "`devtool index` makes it.")
    text = f"This folder has an index of {' and of '.join(others)}, but none of "
    text += f"{model.provider_name}/{model.model} ({backend})."
    advice = "`devtool index` makes it. `devtool ask` and --use-rag need it."
    return Finding("doubtful", text, advice)
