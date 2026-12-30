"""doctor command — checks the config, the providers in use and their models (RFC 028 §8)."""

from collections.abc import Iterator
from pathlib import Path

import typer
from rich.console import Console
from rich.text import Text

from .. import container
from ..config import PURPOSES
from ..config.files import user_config_path
from ..errors import DevtoolError
from ..services.diagnosis import (
    Finding,
    judge_failure,
    judge_indexes,
    judge_memory,
    judge_models,
    judge_presence,
    judge_privacy,
    judge_protection,
)
from ..services.routing import Route, check_route
from ..utils.discovery import find_servers
from ..utils.egress_log import log_path
from ..utils.index_files import list_indexes
from ..utils.machine import total_memory
from ..utils.path_utils import short_path
from ..utils.providers.catalog import ListedModel, find_model
from ._checks import (
    PLACES,
    ask_for_models,
    find_obstacle,
    list_own,
    list_used,
    show_finding,
)
from ._errors import show_warning
from ._options import uses_models

console = Console()


@uses_models()
def doctor_cmd() -> None:
    """Check your settings, the providers in use and their models."""
    _run_checks()


@uses_models()
def replaced_cmd(context: typer.Context) -> None:
    """Do the same as ``devtool doctor``, which replaces this command."""
    show_warning(f"`devtool doctor` replaces `devtool {context.info_name}`.")
    _run_checks()


def _run_checks() -> None:
    """Show what works and what does not, one part after the other.

    Raises:
        typer.Exit: If something does not work.
    """
    marks = set()
    for title, findings in _Checkup().list_parts():
        for number, finding in enumerate(findings):
            if number == 0:
                console.print(Text(f"\n{title}", style="bold"))
            show_finding(console, finding)
            marks.add(finding.mark)
    if "wrong" in marks:
        raise typer.Exit(code=1)


class _Checkup:
    """Looks at one part after the other. The later ones need what the first ones find."""

    def __init__(self) -> None:
        self._config = container.get_config()
        self._routes: list[Route] = []
        self._lists: dict[str, list[ListedModel]] = {}

    def list_parts(self) -> Iterator[tuple[str, Iterator[Finding]]]:
        """Return the title of each part, and what there is to say about it."""
        yield "Settings", self._check_settings()
        yield "Models in use", self._check_routes()
        yield "Providers in use", self._check_providers()
        yield "Memory", self._check_memory()
        yield "Index of this folder", self._check_index()
        yield "Other servers on this machine", self._check_servers()

    def _check_settings(self) -> Iterator[Finding]:
        """Name the files that count. A mistake in one of them stops every command."""
        own = user_config_path()
        files = [short_path(own)] if own.is_file() else []
        files += self._config.project_files
        if files:
            yield Finding("good", f"No mistake in {' and '.join(files)}.")
        else:
            text = "There is no config file, so the built-in settings apply."
            yield Finding("good", text)
        yield judge_privacy(self._config)
        yield from judge_protection(self._config, short_path(log_path()))

    def _check_routes(self) -> Iterator[Finding]:
        """Show the model of each purpose, or why there is none."""
        findings: dict[Finding, list[str]] = {}  # and the purposes that they are about
        for purpose in PURPOSES:
            try:
                route = container.find_route(purpose)
                self._routes.append(route)
                check_route(route, self._config)
                details = f"{PLACES[route.locality]}, {route.origin}"
                finding = Finding("good", f"{route.label} ({details})")
            except DevtoolError as error:
                finding = Finding.from_error(error)
            findings.setdefault(finding, []).append(purpose)
        for finding, purposes in findings.items():
            text = f"{', '.join(purposes)} → {finding.text}"
            yield Finding(finding.mark, text, finding.advice)

    def _check_providers(self) -> Iterator[Finding]:
        """Ask each provider in use for its models, also if it may not get any code."""
        for provider in list_used(self._routes):
            if provider.problem:  # the part above says it
                continue
            obstacle = find_obstacle(provider, gets_code=False)
            if obstacle:
                yield Finding.from_error(obstacle)
                continue
            try:
                models = ask_for_models(provider)
            except DevtoolError as error:
                yield judge_failure(provider, error)
                continue
            self._lists[provider.name] = models
            yield judge_presence(provider)
            yield from judge_models(
                [r for r in self._routes if r.provider.name == provider.name], models
            )

    def _check_memory(self) -> Iterator[Finding]:
        """Compare the models that run here with the memory of this machine."""
        memory = total_memory()
        found = {
            find_model(r.provider, r.model, self._lists.get(r.provider.name, []))
            for r in self._routes
            if r.locality == "local"
        }
        for model in sorted(filter(None, found), key=lambda model: model.name):
            if memory and model.size:
                yield judge_memory(model, memory)

    def _check_index(self) -> Iterator[Finding]:
        """Tell whether searches in this folder have an index that they can use."""
        try:
            model = container.get_embedding_model().info
        except DevtoolError:  # the parts above have shown why
            return
        indexes = list_indexes(Path.cwd())
        yield judge_indexes(indexes, model, self._config.index_backend)

    def _check_servers(self) -> Iterator[Finding]:
        """Find the servers on this machine that devtool could use, but does not know."""
        known = [*list_own(self._config), *list_used(self._routes)]
        servers = [server for server in find_servers() if not server.is_one_of(known)]
        for server in servers:
            advice = ""
            if server is servers[-1]:
                advice = "`devtool providers discover` shows how to use what is here."
            text = f"{server.title} answers at {server.base_url}."
            yield Finding("good", text, advice)
