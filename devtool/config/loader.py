"""Loads the configuration: the user's own file, and those of the project (RFC 028 §5)."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from ..utils.trust_store import read_trusted
from .building import Merged, build
from .files import (
    ConfigFile,
    find_project_files,
    find_rules,
    is_config_chosen,
    list_notes,
    raise_problems,
    read_project_file,
    read_user_file,
)
from .model import Config
from .projects import (
    correct_places,
    describe_refused,
    find_choices,
    find_written_keys,
    is_trusted,
    restrict,
    tighten,
    use_own_names,
)


def load_user_config() -> Config:
    """Read the user's own file only: what applies in every folder.

    Raises:
        ConfigError: If the file is not valid.
    """
    return build(Merged(read_user_file()))


def load_config(*targets: Path, old_rules: Sequence[ConfigFile] = ()) -> Config:
    """Read the user's file and those of the current project, then merge them.

    Args:
        targets: The files and folders that the command works on. If a folder around one
            of them allows local models only, that holds wherever the command runs.
        old_rules: Files of older commits. Only their privacy rules count.

    Raises:
        ConfigError: If a file is not valid. Guessing could send code to the wrong place.
    """
    user_file = read_user_file()
    user = build(Merged(user_file))
    here = find_project_files()
    around = [path for path in find_rules([Path.cwd(), *targets]) if path not in here]
    projects = [read_project_file(path) for path in here]

    warnings = list(user.warnings)
    trusted = read_trusted()
    # A file that DEVTOOL_CONFIG names was asked for just now, so it has the last word.
    is_last = is_config_chosen()
    merged = Merged()
    if user_file and not is_last:
        merged.add(user_file, user_file.data)
    for project in projects:
        data = use_own_names(project.data, user)
        refused: dict[str, str] = {}
        if is_trusted(project, trusted):
            raise_problems(find_written_keys(project), project.locate)
        else:
            data, refused = restrict(data, user)
        warnings += [*list_notes(project), *describe_refused(project, refused)]
        merged.add(project, {k: v for k, v in data.items() if k != "privacy"})
    if user_file and is_last:
        merged.add(user_file, user_file.data, whole=True)

    watched = [*projects, *map(read_project_file, around), *old_rules]
    privacy, loosened = tighten(user.privacy, watched)
    config = build(merged)
    labels = tuple(project.label for project in projects)
    corrected = correct_places(config, user, labels)
    for name, place, warning in corrected:
        merged.forget(("providers", name, "locality"))
        if user_file and place:
            merged.add(user_file, {"providers": {name: {"locality": place}}})
        warnings += [warning] if warning else []
    if corrected:
        config = build(merged)
    return replace(
        config,
        privacy=privacy,
        warnings=tuple(dict.fromkeys([*warnings, *loosened])),
        project_files=labels,
        final=find_choices(user) if is_last else {},
    )
