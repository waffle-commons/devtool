"""Finds the servers with models that run on this machine (RFC 028 §6.2.4).

It only looks at 127.0.0.1, at the ports that such servers usually have, and only sends
``GET`` requests. Looking around in a network could be taken for an attack.
"""

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from ..config.providers import PRESETS, ProviderConfig
from ..errors import DevtoolError
from .http_transport import HttpTransport, classify_host
from .providers.catalog import read_list
from .providers.ollama import OllamaLanguageModel
from .providers.openai_compat import OpenAICompatLanguageModel

_HOST = "127.0.0.1"
_TIMEOUT = 0.3  # seconds: on the same machine, an answer comes at once
# Who owns a model, in the words of each runtime, and the preset for that runtime. From
# their source code on 2026-12-30, except LM Studio: there, from a list in a bug report.
_OWNERS = {
    "docker": "docker-model-runner",
    "humanity": "gpt4all",
    "koboldcpp": "koboldcpp",
    "llama.cpp": "jan",
    "llamacpp": "llamacpp",
    "localai": "localai",
    "organization_owner": "lmstudio",
    "sglang": "sglang",
    "tabbyAPI": "tabbyapi",
    "vllm": "vllm",
    "xinference": "xinference",
}


@dataclass(frozen=True)
class FoundServer:
    """A server on this machine.

    ``runtime`` is the name of the preset for it. It is empty if the server cannot be
    recognized: then it may as well be a gateway, which sends the work somewhere else.
    """

    base_url: str
    models: tuple[str, ...]
    runtime: str = ""

    @property
    def title(self) -> str:
        """What it is, for messages."""
        return self.runtime or "An unknown server"

    @property
    def port(self) -> int | None:
        """The port where it answers."""
        return urlsplit(self.base_url).port

    def is_one_of(self, providers: Iterable[ProviderConfig]) -> bool:
        """Tell whether one of *providers* is at the same place."""
        me = ProviderConfig("", "", self.base_url)
        return any(me.is_same_place(provider) for provider in providers)


def _usual_places() -> dict[int, ProviderConfig]:
    """Return the ports to look at, each with the first preset that has it."""
    places: dict[int, ProviderConfig] = {}
    for preset in PRESETS.values():
        port = urlsplit(preset.base_url).port
        # The host decides, and not the locality: a gateway is on this machine too.
        if port and classify_host(preset.host) == "local":
            places.setdefault(port, preset)
    return places


def list_ports() -> list[int]:
    """Return the ports that ``find_servers`` looks at."""
    return sorted(_usual_places())


def find_servers() -> list[FoundServer]:
    """Look at the usual ports, all at the same time. No answer means no server."""
    presets = _usual_places().values()
    with ThreadPoolExecutor(max_workers=len(presets)) as pool:
        found = list(pool.map(_look, presets))
    return [server for server in found if server]


def _look(preset: ProviderConfig) -> FoundServer | None:
    """Ask who answers at the address of a preset, which can be any other server too."""
    parts = urlsplit(preset.base_url)
    http = HttpTransport(
        f"http://{_HOST}:{parts.port}{parts.path}",
        read_timeout=_TIMEOUT,
        connect_timeout=_TIMEOUT,
        locality="local",
        sleep=lambda seconds: None,  # who is not there now is not worth waiting for
    )
    try:
        if preset.type == "ollama":
            return _look_for_ollama(http, preset)
        entries = OpenAICompatLanguageModel(http, "").list_models()
    except DevtoolError:
        return None
    finally:
        http.close()
    names = tuple(model.name for model in read_list(entries))
    return FoundServer(preset.base_url, names, _recognize(entries)) if names else None


def _look_for_ollama(http: HttpTransport, preset: ProviderConfig) -> FoundServer | None:
    if "version" not in http.request_json("GET", "/api/version"):
        return None
    entries = OllamaLanguageModel(http, "").list_models()
    names = tuple(model.name for model in read_list(entries))
    return FoundServer(preset.base_url, names, preset.name)


def _recognize(entries: list[dict[str, Any]]) -> str:
    """Return the preset for a server, or an empty string if this is not certain.

    All its models must have the same owner: Jan also lists models of cloud providers.
    """
    owners = {str(entry.get("owned_by")) for entry in entries if entry}
    return _OWNERS.get(owners.pop(), "") if len(owners) == 1 else ""
