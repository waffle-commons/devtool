"""Adds servers to the user's own config, and leaves the rest as it is (RFC 028 §6.2.4)."""

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Any

from ..errors import ConfigError
from ..utils.discovery import FoundServer
from ..utils.path_utils import short_path
from ..utils.private_files import replace_file, write_private
from ..utils.toml_writer import Inline, dumps
from .building import Merged, build
from .files import check_user_text, read_user_file, user_config_path
from .model import Config
from .providers import PRESETS, SERVED_MODEL
from .schema import SCHEMA_VERSION

_MAX_LISTED = 5
_UNKNOWN = """\
# devtool does not know this server. It may send your code on to other machines, so it
# counts as being in the cloud. If it runs the models itself, remove the line "locality".
"""


def describe_servers(servers: Iterable[FoundServer], config: Config) -> str:
    """Write the settings that add *servers* to a config, with comments."""
    taken = {*config.providers, *config.aliases, *config.profiles}
    parts = []
    for server in servers:
        name = _find_free_name(server.runtime or f"server-{server.port}", taken)
        taken.add(name)
        comment = "" if server.runtime else _UNKNOWN
        if len(server.models) > 1:
            comment += f"# Its models: {_list_names(server.models)}\n"
        parts.append(comment + dumps({"providers": {name: _to_settings(name, server)}}))
    return "\n".join(parts)


def _to_settings(name: str, server: FoundServer) -> dict[str, Any]:
    is_known, address = bool(server.runtime), {"base_url": server.base_url}
    settings: dict[str, Any] = {} if is_known else {"type": "openai_compat"}
    if is_known and name != server.runtime:
        settings["preset"] = server.runtime
    settings |= address if is_known else {**address, "locality": "cloud"}
    models = _pick_models(server.models)
    preset = PRESETS.get(server.runtime)
    serves_one = preset is not None and SERVED_MODEL in preset.models.values()
    if models and not (serves_one and len(server.models) == 1):
        settings["models"] = Inline(models)
    return settings


def _pick_models(names: Sequence[str]) -> dict[str, str]:
    """Choose a model to start with. Only its name tells what a model can do."""
    vectors = [name for name in names if "embed" in name.lower()]
    writers = [name for name in names if name not in vectors]
    picks = {"default": writers[:1], "embedding": vectors[:1]}
    return {purpose: found[0] for purpose, found in picks.items() if found}


def _list_names(names: Sequence[str]) -> str:
    more = f" and {len(names) - _MAX_LISTED} more" if len(names) > _MAX_LISTED else ""
    return ", ".join(names[:_MAX_LISTED]) + more


def _find_free_name(name: str, taken: Collection[str]) -> str:
    if name not in taken:
        return name
    return next(free for n in count(2) if (free := f"{name}-{n}") not in taken)


@dataclass(frozen=True)
class LongerFile:
    """The user's own file with more settings at its end, not written yet."""

    path: Path
    text: str

    def write(self) -> None:
        """Replace the file. Its permissions stay the same, and a new one is private.

        Raises:
            ConfigError: If it cannot be written. It is then unchanged.
        """
        try:
            if self.path.exists():
                replace_file(self.path, self.text)
            else:
                write_private(self.path, self.text)
        except OSError as error:
            raise ConfigError(
                f"{short_path(self.path)} cannot be written: {error.strerror}."
            ) from error


def extend_user_file(addition: str) -> LongerFile:
    """Prepare to add settings to the user's own file. What it contains stays as it is.

    Raises:
        ConfigError: If the file has the old format, or if the result is not valid.
    """
    file, path = read_user_file(), user_config_path()
    label = short_path(path)
    if file and file.legacy:
        raise ConfigError(
            f"{label} is in the old format, which cannot describe other servers.",
            hint="Run `devtool config migrate` first.",
        )
    before = file.text if file else f"schema_version = {SCHEMA_VERSION}\n"
    if before and not before.endswith("\n"):
        before += "\n"
    text = f"{before}\n{addition}"
    try:
        build(Merged(check_user_text(path, text)))
    except ConfigError as error:
        raise ConfigError(
            f"{label} would not be valid anymore with these lines at its end.",
            hint="It has not changed. Add them yourself, next to your other providers.",
        ) from error
    return LongerFile(path, text)
