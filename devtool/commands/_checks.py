"""Steps shared by the commands that check providers and models (RFC 028 §8)."""

from collections.abc import Iterable

from rich.console import Console
from rich.markup import escape
from rich.text import Text

from .. import container
from ..config import PURPOSES, Config, ProviderConfig
from ..config.model import BUILTIN_PROVIDER
from ..errors import ConfigError, DevtoolError
from ..services.diagnosis import Finding, check_consent, check_contact
from ..services.routing import Route
from ..utils.model_lists import keep_list
from ..utils.providers import check_settings
from ..utils.providers.catalog import ListedModel, read_list
from ._errors import err_console, make_visible, show_warning

PLACES = {"local": "local", "lan": "network", "cloud": "☁ cloud"}
_MARKS = {
    "good": ("✓", "green"),
    "doubtful": ("⚠", "yellow"),
    "wrong": ("✗", "red"),
}


def name_place(route: Route) -> str:
    """Say where the model of *route* runs, and whether that is only decided later."""
    return PLACES[route.locality] + (", auto-routed" if route.is_auto_routed else "")


def show_finding(console: Console, finding: Finding) -> None:
    """Print one line with a mark, and what to do about it below.

    A long line is left to the terminal, so that a command in it can be copied.
    """
    mark, style = _MARKS[finding.mark]
    line = Text(f"  {mark} ", style=style)
    line.append(make_visible(finding.text), style="default")
    console.print(line, soft_wrap=True)
    if finding.advice:
        advice = Text(f"    → {make_visible(finding.advice)}", style="yellow")
        console.print(advice, soft_wrap=True)


def list_own(config: Config) -> list[ProviderConfig]:
    """List the built-in provider and those that *config* declares."""
    names = dict.fromkeys([BUILTIN_PROVIDER, *config.providers])
    return [provider for name in names if (provider := config.provider(name))]


def list_used(routes: Iterable[Route]) -> list[ProviderConfig]:
    """List the providers that *routes* lead to, each one once."""
    return list({route.provider.name: route.provider for route in routes}.values())


def find_routes() -> list[Route]:
    """Return the model of each purpose. Those that lead nowhere are only reported."""
    routes = []
    for purpose in PURPOSES:
        try:
            routes.append(container.find_route(purpose))
        except ConfigError as error:
            show_warning(f"{purpose}: {error.message} {error.hint}".strip())
    return routes


def find_obstacle(provider: ProviderConfig, *, gets_code: bool) -> DevtoolError | None:
    """Return what prevents using a provider, as far as one can tell without asking it.

    Args:
        provider: The provider.
        gets_code: Whether it would see code, which can need the consent of the user.
    """
    check = check_consent if gets_code else check_contact
    try:
        check(provider, container.get_config())
        check_settings(provider)
    except DevtoolError as error:
        return error
    return None


def ask_for_models(provider: ProviderConfig) -> list[ListedModel]:
    """Return the models of a provider, and keep their names for shell completion.

    Raises:
        DevtoolError: If the provider does not tell.
    """
    with err_console.status(f"[dim]Asking {escape(provider.name)}...[/dim]"):
        models = read_list(container.list_models(provider))
    try:
        keep_list(provider, models)
    except DevtoolError as error:  # what was asked for is there all the same
        show_warning(error.message)
    return models
