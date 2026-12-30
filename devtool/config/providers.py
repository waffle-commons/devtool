"""Providers: where models run, and the ones devtool knows by name (RFC 028 §5, §6.2.1).

A preset works without being declared. Its data comes from the documentation or the source
code of each runtime and vendor, read again on 2026-12-30. What was checked with a real
server is in ``tests/fixtures/providers/README.md``.
"""

import os
import re
from dataclasses import dataclass, field, replace
from typing import Iterable, Mapping, get_args
from urllib.parse import urlsplit

from ..errors import ConfigError
from ..interfaces import AccessMode, GenerationOptions, Locality
from ..utils.http_transport import classify_host
from .bridges import BRIDGES, Bridge

# The types that have an adapter: all of them. One that only a later version supports goes
# into the second list, so that a config written for that version still loads.
AVAILABLE_TYPES = ("ollama", "openai_compat", "anthropic", "inprocess", *BRIDGES)
PROVIDER_TYPES = AVAILABLE_TYPES

# As a model name: whatever the server serves. Most local servers run a single model.
SERVED_MODEL = "default"
OLLAMA_CLOUD = "ollama.com"
HF_ROUTER = "router.huggingface.co"

# Fields of a chat request that some servers with an OpenAI-compatible API refuse.
OPTIONAL_FIELDS = ("stream_options", "reasoning_effort")


@dataclass(frozen=True)
class ProviderConfig:
    """Where models run, and how to reach them.

    ``models`` is the provider's pick per purpose. ``api_key`` stays as written in the
    config, often a reference such as ``ENV:HF_TOKEN``, until the provider is used. So do
    the values of ``extra_headers``, which are sent with every request.
    ``allow_insecure_http`` accepts that others can read what is sent on its way.

    ``auth_header`` and ``auth_scheme`` are for servers that want the key in another place
    or form than usual. ``supports`` lists the ``OPTIONAL_FIELDS`` that the server knows.
    ``max_context`` is what all its models can read, in tokens, if its API does not tell.
    ``binary`` and ``accept_terms`` are for a bridge, which starts a program instead.
    ``revision`` is for models that devtool runs itself: the commit that they come from.
    """

    name: str
    type: str
    base_url: str = ""
    api_key: str = field(default="", repr=False)
    declared_locality: Locality | None = None
    gateway: bool = False
    models: Mapping[str, str] = field(default_factory=dict)
    options: GenerationOptions = GenerationOptions()
    keep_alive: str | int | None = None
    request_timeout: float | None = None
    max_tokens_field: str = "max_tokens"
    auth_header: str = ""
    auth_scheme: str | None = None
    extra_headers: Mapping[str, str] = field(default_factory=dict, repr=False)
    supports: tuple[str, ...] = ()
    max_context: int | None = None
    allow_insecure_http: bool = False
    revision: str = ""
    binary: str = ""
    accept_terms: bool = False

    @property
    def bridge(self) -> Bridge | None:
        """The command line tool that this provider starts, if it is a bridge."""
        return BRIDGES.get(self.type)

    @property
    def host(self) -> str:
        """The host of the endpoint, or an empty string."""
        if self.bridge:
            return self.bridge.host
        return urlsplit(self.base_url).hostname or ""

    @property
    def address(self) -> tuple[str, str, int | None, str]:
        """The endpoint in a form that can be compared: many spellings mean the same."""
        parts = urlsplit(self.base_url)
        port = parts.port or {"http": 80, "https": 443}.get(parts.scheme)
        return parts.scheme, self.host.rstrip("."), port, parts.path.rstrip("/")

    def is_same_server(self, other: "ProviderConfig") -> bool:
        """Tell whether *other* has the same API at the same address."""
        return (self.type, self.address) == (other.type, other.address)

    def is_same_place(self, other: "ProviderConfig") -> bool:
        """Tell whether *other* sends code to the same port of the same machine."""
        places = []
        for server in (self, other):
            _, host, port, _ = server.address
            is_here = classify_host(host) == "local"
            places.append(("localhost" if is_here else host, port))
        has_address = bool(self.host) and not self.bridge
        return has_address and places[0] == places[1]

    def as_far_as(self, others: Iterable["ProviderConfig"]) -> "ProviderConfig":
        """Return this server, no nearer than *others* that are at the same place."""
        there = [other for other in others if other.is_same_place(self)]
        place = max([self, *there], key=lambda server: distance(server.locality))
        if place.locality == self.locality:
            return self
        return replace(self, declared_locality=place.locality)

    @property
    def locality(self) -> Locality:
        """Where the code goes. A gateway counts as cloud, because it may forward it."""
        if (
            self.bridge
        ):  # the program is here, but the model is not, whatever is declared
            return "cloud"
        if self.type == "inprocess":
            return "local"
        if self.declared_locality:
            return self.declared_locality
        return "cloud" if self.gateway else classify_host(self.host)

    def forwards(self, model: str) -> bool:
        """Tell whether this server is nearby, and passes the work for *model* on."""
        return self.locality != "cloud" and is_cloud_model(model)

    def is_auto_routed(self, model: str) -> bool:
        """Tell whether Hugging Face decides which company runs *model*.

        It does unless the name ends in one, as in ``openai/gpt-oss-120b:groq``. The
        endings ``:fastest`` and ``:cheapest`` only say how to decide.
        """
        company = model.partition(":")[2]
        return self.host == HF_ROUTER and company in ("", "fastest", "cheapest")

    @property
    def may_be_nearer(self) -> bool:
        """Whether it counts as cloud only because nothing tells where the code ends."""
        if self.bridge or self.declared_locality or self.locality != "cloud":
            return False
        return self.gateway or self.host not in {"", *_VENDOR_HOSTS}

    @property
    def access_mode(self) -> AccessMode:
        """How the work is paid for. On one's own machines, it costs nothing."""
        if self.bridge:
            return "subscription"
        return "api" if self.locality == "cloud" else "local"

    @property
    def problem(self) -> str:
        """Why this provider cannot be used, or an empty string."""
        if self.type not in AVAILABLE_TYPES:
            return f"this version of devtool has no support for the type {self.type}."
        if self.bridge:
            return "" if self.accept_terms else self._ask_for_consent(self.bridge)
        if self.type == "inprocess":
            if self.revision and self.model_for("embedding"):
                return ""
            return (
                "it needs a model for embeddings, and its revision, which is the hash of "
                "a commit on Hugging Face."
            )
        if self.base_url.startswith("ENV:"):
            variable = self.base_url.removeprefix("ENV:")
            return f"its base_url is in the variable {variable}, which is not set."
        if not self.base_url:
            return "it has no fixed address, so it needs a base_url."
        return ""

    def _ask_for_consent(self, bridge: Bridge) -> str:
        return (
            f"you have not accepted the terms for using {bridge.title} this way. Read "
            f"{bridge.terms}, then write under [providers.{self.name}] in your own "
            f'config: type = "{self.type}" and accept_terms = true. In the file of a '
            "project it does not count."
        )

    def check(self) -> None:
        """Make sure that this provider can be used.

        Raises:
            ConfigError: If it cannot, with the reason.
        """
        if self.problem:
            raise ConfigError(
                f"{self.name} cannot be used: {self.problem}",
                provider_name=self.name,
                hint=f"See [providers.{self.name}] in .devtool.toml.",
            )

    def model_for(self, purpose: str) -> str:
        """Return this provider's pick for *purpose*, or an empty string.

        ``default`` stands in for the generation purposes that are not listed, but never
        for ``embedding``: a chat model cannot do that.
        """
        pick = self.models.get(purpose, "")
        if not pick and purpose != "embedding":
            pick = self.models.get("default", "")
        return pick


def distance(place: Locality) -> int:
    """Rank the places where code can go: a higher number is farther away."""
    return get_args(Locality).index(place)


def is_cloud_model(model: str) -> bool:
    """Tell whether an Ollama server sends the work for *model* to Ollama's own cloud.

    The tag of these models is ``cloud`` or ends in ``-cloud``: ``gpt-oss:120b-cloud``.
    """
    return bool(re.search(r":([^/]*-)?cloud$", model.lower()))


def expand(value: str) -> str:
    """Replace ``ENV:NAME`` by the variable, or leave it if the variable is not set."""
    if not value.startswith("ENV:"):
        return value
    return os.environ.get(value.removeprefix("ENV:")) or value


def api_root(url: str) -> str:
    """Return the root of the OpenAI-compatible API at *url*, version included.

    ``http://localhost:8000`` becomes ``http://localhost:8000/v1``. An address that has a
    path of its own is left alone: whoever wrote it knows where the API is. So is the
    address of a preset.
    """
    url = url.rstrip("/")
    is_known = any(
        url == preset.base_url and preset.type == "openai_compat"
        for preset in PRESETS.values()
    )
    return url if is_known or urlsplit(url).path else f"{url}/v1"


def _runtime(
    name: str,
    base_url: str,
    *supports: str,
    one_model: bool = False,
    gateway: bool = False,
) -> ProviderConfig:
    """Describe a server that people run themselves."""
    models = {"default": SERVED_MODEL} if one_model else {}
    return ProviderConfig(
        name,
        "openai_compat",
        base_url,
        gateway=gateway,
        models=models,
        supports=supports,
    )


def _vendor(
    name: str,
    base_url: str,
    variable: str,
    *supports: str,
    max_tokens_field: str = "max_tokens",
    max_context: int | None = None,
) -> ProviderConfig:
    """Describe a cloud API, and the variable that usually holds its key."""
    return ProviderConfig(
        name,
        "openai_compat",
        base_url,
        api_key=f"ENV:{variable}",
        max_tokens_field=max_tokens_field,
        supports=supports,
        max_context=max_context,
    )


_USAGE, _EFFORT = OPTIONAL_FIELDS
_NEW_LIMIT = "max_completion_tokens"  # OpenAI and those who follow it call it so now
_OPENAI_CONTEXT = 128_000  # what all its models since gpt-4-turbo can read, or more


# Subscription bridges are missing on purpose: they are never implicit (RFC 028, R4).
PRESETS: Mapping[str, ProviderConfig] = {
    preset.name: preset
    for preset in (
        ProviderConfig(
            "ollama",
            "ollama",
            "http://localhost:11434",
            keep_alive="10m",
            models={"default": "gemma4", "embedding": "nomic-embed-text"},
        ),
        _runtime("ollama-openai", "http://localhost:11434/v1", _USAGE, _EFFORT),
        # Older versions of llama.cpp use the port 8080, and llamafile still does.
        _runtime(
            "llamacpp", "http://localhost:9931/v1", _USAGE, _EFFORT, one_model=True
        ),
        _runtime(
            "llamafile", "http://localhost:8080/v1", _USAGE, _EFFORT, one_model=True
        ),
        _runtime("transformers-serve", "http://localhost:8000/v1", _USAGE),
        # The next two are on port 3000 by themselves, and on 8080 in all their examples.
        _runtime("tei", "http://localhost:8080/v1"),
        _runtime("tgi", "http://localhost:8080/v1", _USAGE, one_model=True),
        _runtime("lmstudio", "http://localhost:1234/v1", _USAGE, _EFFORT),
        # It lists every model on the disk. This name means the one it was started with.
        replace(
            _runtime("mlx", "http://localhost:8080/v1", _USAGE),
            models={"default": "default_model"},
        ),
        _runtime("vllm", "http://localhost:8000/v1", _USAGE, _EFFORT, one_model=True),
        _runtime(
            "sglang", "http://localhost:30000/v1", _USAGE, _EFFORT, one_model=True
        ),
        _runtime("localai", "http://localhost:8080/v1", _USAGE, _EFFORT),
        _runtime("xinference", "http://localhost:9997/v1", _USAGE, _EFFORT),
        _runtime("jan", "http://localhost:1337/v1"),
        _runtime("gpt4all", "http://localhost:4891/v1"),
        _runtime(
            "koboldcpp", "http://localhost:5001/v1", _USAGE, _EFFORT, one_model=True
        ),
        _runtime("textgen-webui", "http://localhost:5000/v1", _USAGE, _EFFORT),
        _runtime("tabbyapi", "http://localhost:5000/v1", _USAGE, _EFFORT),
        _runtime("docker-model-runner", "http://localhost:12434/engines/v1"),
        _runtime("ramalama", "http://localhost:8080/v1", _USAGE, one_model=True),
        _runtime("nim", "http://localhost:8000/v1", one_model=True),
        _runtime("foundry-local", ""),  # its port changes at every start
        _runtime("litellm-proxy", "http://localhost:4000/v1", gateway=True),
        _runtime("open-webui", "http://localhost:3000/api", gateway=True),
        _runtime("privaite", "http://localhost:8000/v1", gateway=True),
        ProviderConfig(
            "anthropic",
            "anthropic",
            "https://api.anthropic.com",
            api_key="ENV:ANTHROPIC_API_KEY",
            models={"default": "claude-sonnet-5-6", "fast": "claude-haiku-5-5"},
            # These models reason first, and the limit includes that. The usual limits
            # are for the answer alone: they would often leave no room for it.
            options=GenerationOptions(max_output_tokens=-1),
        ),
        _vendor(
            "openai",
            "https://api.openai.com/v1",
            "OPENAI_API_KEY",
            _USAGE,
            _EFFORT,
            max_tokens_field=_NEW_LIMIT,
            max_context=_OPENAI_CONTEXT,
        ),
        # Every customer has an address of their own, and names the models too.
        ProviderConfig(
            "azure-openai",
            "openai_compat",
            max_tokens_field=_NEW_LIMIT,
            auth_header="api-key",
            supports=(_USAGE, _EFFORT),
            max_context=_OPENAI_CONTEXT,
        ),
        _vendor(
            "gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "GEMINI_API_KEY",
            _USAGE,
            _EFFORT,
            max_context=1_000_000,
        ),
        _vendor("huggingface", f"https://{HF_ROUTER}/v1", "HF_TOKEN", _USAGE, _EFFORT),
        # Those without _USAGE send the token counts anyway, or do not describe the field.
        _vendor("mistral", "https://api.mistral.ai/v1", "MISTRAL_API_KEY", _EFFORT),
        _vendor(
            "groq",
            "https://api.groq.com/openai/v1",
            "GROQ_API_KEY",
            _USAGE,
            _EFFORT,
            max_tokens_field=_NEW_LIMIT,
        ),
        _vendor(
            "openrouter",
            "https://openrouter.ai/api/v1",
            "OPENROUTER_API_KEY",
            _EFFORT,
            max_tokens_field=_NEW_LIMIT,
        ),
        _vendor(
            "deepseek", "https://api.deepseek.com", "DEEPSEEK_API_KEY", _USAGE, _EFFORT
        ),
        _vendor(
            "xai",
            "https://api.x.ai/v1",
            "XAI_API_KEY",
            _USAGE,
            _EFFORT,
            max_tokens_field=_NEW_LIMIT,
        ),
        _vendor(
            "together",
            "https://api.together.ai/v1",
            "TOGETHER_API_KEY",
            _EFFORT,
            max_context=128_000,
        ),
        _vendor(
            "fireworks",
            "https://api.fireworks.ai/inference/v1",
            "FIREWORKS_API_KEY",
            _EFFORT,
        ),
        _vendor(
            "cerebras",
            "https://api.cerebras.ai/v1",
            "CEREBRAS_API_KEY",
            _EFFORT,
            max_tokens_field=_NEW_LIMIT,
            max_context=64_000,  # without a paid plan
        ),
    )
}
_VENDOR_HOSTS = {preset.host for preset in PRESETS.values()} - {"localhost"}
