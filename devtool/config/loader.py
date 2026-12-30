"""Loads the configuration: the user's own file, and those of the project (RFC 028 §5)."""

from dataclasses import replace
from pathlib import Path

from ..utils.trust_store import read_trusted
from .building import Merged, build
from .files import (
    find_project_files,
    is_config_chosen,
    list_notes,
    raise_problems,
    read_project_file,
    read_user_file,
)
from .model import Config
from .projects import describe_refused, find_written_keys, is_trusted, restrict, tighten


def load_user_config() -> Config:
    """Read the user's own file only: what applies in every folder.

    Raises:
        ConfigError: If the file is not valid.
    """
    return build(Merged(read_user_file()))


def load_config(target: Path | None = None) -> Config:
    """Read the user's file and those of the current project, then merge them.

    Args:
        target: What the command works on. If its project allows local models only, that
            holds even when the command is run from another folder.

    Raises:
        ConfigError: If a file is not valid. Guessing could send code to the wrong place.
    """
    user_file = read_user_file()
    user = build(Merged(user_file))
    here = find_project_files(Path.cwd())
    there = [f for f in find_project_files(target) if f not in here] if target else []
    projects = [read_project_file(path, user) for path in here]

    warnings = list(user.warnings)
    trusted = read_trusted()
    # A file that DEVTOOL_CONFIG names was asked for just now, so it has the last word.
    is_last = is_config_chosen()
    merged = Merged()
    if user_file and not is_last:
        merged.add(user_file, user_file.data)
    for project in projects:
        data = project.data
        refused: dict[str, str] = {}
        if is_trusted(project, trusted):
            raise_problems(find_written_keys(project), project.locate)
        else:
            data, refused = restrict(project, user)
        warnings += [*list_notes(project), *describe_refused(project, refused)]
        merged.add(project, {k: v for k, v in data.items() if k != "privacy"})
    if user_file and is_last:
        merged.add(user_file, user_file.data, whole_providers=True)

    watched = [*projects, *(read_project_file(path, user) for path in there)]
    privacy, loosened = tighten(user.privacy, watched)
    config = build(merged)
    return replace(
        config,
        privacy=privacy,
        warnings=tuple(dict.fromkeys([*warnings, *loosened])),
        project_files=tuple(project.label for project in projects),
    )
