"""The options that choose a model, the same for every command (RFC 028 §5.1)."""

import inspect
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import Annotated, Any, Optional

import typer

from .. import container
from ._errors import handle_errors, show_warning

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
    ),
]
ProviderOption = Annotated[
    Optional[str],
    typer.Option(
        "--provider",
        metavar="NAME",
        help="Use the models of this provider for this run.",
        show_default=False,
    ),
]
ProfileOption = Annotated[
    Optional[str],
    typer.Option(
        "--profile",
        metavar="NAME",
        help="Use this profile of the config for this run.",
        show_default=False,
    ),
]
_OPTIONS = {
    "model": ModelOption,
    "provider": ProviderOption,
    "profile": ProfileOption,
}


def show_config_warnings() -> None:
    """Load the config, and show what the user should know about it."""
    for warning in container.get_config().warnings:
        show_warning(warning)


def uses_models(target: str = "") -> Callable[[Callable[..., None]], Any]:
    """Add the options that choose a model to a command, and report its errors.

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
            **kwargs: Any,
        ) -> None:
            path = signature.bind_partial(*args, **kwargs).arguments.get(target)
            container.apply_overrides(
                models=model or (),
                provider=provider or "",
                profile=profile or "",
                target=Path(path) if path else None,
            )
            show_config_warnings()
            command(*args, **kwargs)

        options = [
            inspect.Parameter(
                name, inspect.Parameter.KEYWORD_ONLY, default=None, annotation=option
            )
            for name, option in _OPTIONS.items()
        ]
        parameters = [*signature.parameters.values(), *options]
        wrapper.__signature__ = signature.replace(  # type: ignore[attr-defined]
            parameters=parameters
        )
        return handle_errors(wrapper)

    return decorate
