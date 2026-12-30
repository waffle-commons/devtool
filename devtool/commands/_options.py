"""The options of every command that asks a model (RFC 028 §5.1 and §8)."""

import inspect
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import Annotated, Any, Optional

import typer

from .. import container
from ..config.model import PrivacyFlags
from ._completion import complete_model, complete_profile, complete_provider
from ._errors import handle_errors, show_detail, show_warning

ModelOption = Annotated[
    Optional[list[str]],
    typer.Option(
        "--model",
        "-m",
        metavar="[PURPOSE=]MODEL",
        help="Model to use for this run: an alias, a provider, provider/model, or a "
        "model. With PURPOSE= (default, fast, coding, review, embedding), only for that "
        "one. Repeatable.",
        show_default=False,
        autocompletion=complete_model,
    ),
]
ProviderOption = Annotated[
    Optional[str],
    typer.Option(
        "--provider",
        metavar="NAME",
        help="Use the models of this provider for this run.",
        show_default=False,
        autocompletion=complete_provider,
    ),
]
ProfileOption = Annotated[
    Optional[str],
    typer.Option(
        "--profile",
        metavar="NAME",
        help="Use this profile of the config for this run.",
        show_default=False,
        autocompletion=complete_profile,
    ),
]
LocalOnlyOption = Annotated[
    bool,
    typer.Option(
        "--local-only", help="Refuse every model on another machine, for this run."
    ),
]
AllowCloudOption = Annotated[
    bool,
    typer.Option("--allow-cloud", help="Allow cloud providers for this run."),
]
AnonymizeOption = Annotated[
    bool,
    typer.Option(
        "--anonymize",
        help="Replace e-mail addresses, domains and the terms of "
        "~/.devtool-dictionary.toml in what goes to another machine.",
    ),
]
YesOption = Annotated[
    bool,
    typer.Option("--yes", help="Send large texts to another machine without asking."),
]
VerboseOption = Annotated[
    bool,
    typer.Option(
        "--verbose",
        help="Show where each request goes and how long it takes. DEVTOOL_DEBUG=1 does "
        "the same.",
    ),
]
# Each option, and its value if the user does not write it.
_OPTIONS: dict[str, tuple[Any, Any]] = {
    "model": (ModelOption, None),
    "provider": (ProviderOption, None),
    "profile": (ProfileOption, None),
    "local_only": (LocalOnlyOption, False),
    "allow_cloud": (AllowCloudOption, False),
    "anonymize": (AnonymizeOption, False),
    "yes": (YesOption, False),
    "verbose": (VerboseOption, False),
}


def show_config_warnings() -> None:
    """Load the config, and show what the user should know about it."""
    for warning in container.get_config().warnings:
        show_warning(warning)


def show_timings(*, is_over: bool = False) -> None:
    """Show how the last requests went, if ``--verbose`` asks for it.

    Args:
        is_over: Whether the command is over. See ``container.take_timings``.
    """
    for route, timing in container.take_timings(is_over=is_over):
        place = f" at {route.host}" if route.host else ""  # devtool runs some itself
        parts = [f"{route.purpose} → {route.label}{place}"]
        if timing.requests > 1:
            parts.append(f"{timing.requests} requests")
        if timing.first_event is not None:
            parts.append(f"first word after {timing.first_event:.1f}s")
        parts.append(f"{timing.seconds:.1f}s in all")
        if timing.usage:
            tokens = timing.usage
            parts.append(f"{tokens.input_tokens} in / {tokens.output_tokens} out")
        show_detail(" · ".join([*parts, timing.outcome]))


def uses_models(target: str = "") -> Callable[[Callable[..., None]], Any]:
    """Add the options above to a command, and report its errors.

    The config is loaded before the command starts: a mistake in it stops the command
    before it does anything.

    Args:
        target: The parameter that names the file or folder to work on, if there is one.
            The privacy rules of its project apply, wherever the command runs.
    """

    def decorate(command: Callable[..., None]) -> Any:
        signature = inspect.signature(command, eval_str=True)

        @wraps(command)
        def wrapper(
            *args: Any,
            model: list[str] | None = None,
            provider: str | None = None,
            profile: str | None = None,
            local_only: bool = False,
            allow_cloud: bool = False,
            anonymize: bool = False,
            yes: bool = False,
            verbose: bool = False,
            **kwargs: Any,
        ) -> None:
            path = signature.bind_partial(*args, **kwargs).arguments.get(target)
            container.apply_overrides(
                models=model or (),
                provider=provider,
                profile=profile,
                privacy=PrivacyFlags(local_only, allow_cloud, anonymize, yes),
                verbose=verbose,
                target=Path(path) if path else None,
            )
            show_config_warnings()
            try:
                command(*args, **kwargs)
            finally:
                show_timings(is_over=True)

        options = [
            inspect.Parameter(
                name, inspect.Parameter.KEYWORD_ONLY, default=default, annotation=option
            )
            for name, (option, default) in _OPTIONS.items()
        ]
        parameters = [*signature.parameters.values(), *options]
        wrapper.__signature__ = signature.replace(  # type: ignore[attr-defined]
            parameters=parameters
        )
        return handle_errors(wrapper)

    return decorate
