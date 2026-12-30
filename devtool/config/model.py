"""What a configuration says, once read and checked (RFC 028 §5)."""

from dataclasses import dataclass, field, replace
from typing import Any, Literal, Mapping

from ..interfaces import GenerationOptions
from .providers import PRESETS, ProviderConfig

PURPOSES = ("default", "fast", "coding", "review", "embedding")
GENERATION_PURPOSES = PURPOSES[:-1]

BUILTIN_PROVIDER = "ollama"
# For local models on ordinary hardware: enough context for the task, no endless answer.
BUILTIN_OPTIONS: Mapping[str, GenerationOptions] = {
    "default": GenerationOptions(max_output_tokens=4096, context_window=8192),
    "fast": GenerationOptions(max_output_tokens=512, context_window=4096),
    "coding": GenerationOptions(max_output_tokens=4096, context_window=8192),
    "review": GenerationOptions(max_output_tokens=4096, context_window=12288),
}

PrivacyMode = Literal["local-only", "local-first", "cloud-allowed"]
ScanMode = Literal["block", "redact"]
Source = Literal["flags", "env", "repo", "global"]


@dataclass(frozen=True)
class RouteConfig:
    """A model of a given provider, written ``{ provider = "x", model = "y" }``.

    Without a model, the provider picks its own for each purpose. The config files do not
    use that: there, the name of the provider says the same.
    """

    provider: str
    model: str = ""


# A name to look up (alias, provider, "provider/model", model), or the explicit form.
ModelRef = str | RouteConfig


def to_ref(value: Any) -> ModelRef:
    """Read a reference as the files write it."""
    if isinstance(value, dict):
        return RouteConfig(value["provider"], value.get("model", ""))
    return str(value)


@dataclass(frozen=True)
class PrivacyConfig:
    """What may leave this machine, and in which form.

    ``local_only_by`` names the file, variable or option that allows only models on this
    machine, and ``cloud_forbidden_by`` the project file that forbids the cloud. Both win
    over the user's consent.

    The other rules are about texts for a model on another machine. One that contains a
    secret is not sent, or sent without the secret, as ``scan_secrets`` says. With
    ``anonymize``, names and addresses are replaced too. A text of more than
    ``confirm_above_tokens`` needs a confirmation. ``stricter_by`` has the project file for
    each of these rules that is stricter because of it.
    """

    mode: PrivacyMode = "local-first"
    allow_cloud: bool = False
    local_only_by: str = ""
    cloud_forbidden_by: str = ""
    scan_secrets: ScanMode = "block"
    anonymize: bool = False
    audit_log: bool = True
    confirm_above_tokens: int = 50_000
    stricter_by: Mapping[str, str] = field(default_factory=dict)

    @property
    def cloud_allowed(self) -> bool:
        """Whether code may go to cloud providers."""
        consent = self.allow_cloud or self.mode == "cloud-allowed"
        return consent and not (self.local_only_by or self.cloud_forbidden_by)


@dataclass(frozen=True)
class PrivacyFlags:
    """What the command line says about privacy, for this run only.

    ``confirmed`` means that the user agrees to send large texts.
    """

    local_only: bool = False
    allow_cloud: bool = False
    anonymize: bool = False
    confirmed: bool = False

    def add(self, other: "PrivacyFlags") -> "PrivacyFlags":
        """Combine the options in front of a command with those behind it."""
        mine, theirs = vars(self), vars(other)
        return PrivacyFlags(**{name: mine[name] or theirs[name] for name in mine})

    def apply(self, privacy: PrivacyConfig) -> PrivacyConfig:
        """Return the rules for this run. What forbids the cloud stays in force."""
        if self.local_only and not privacy.local_only_by:
            privacy = replace(privacy, mode="local-only", local_only_by="--local-only")
        return replace(
            privacy,
            allow_cloud=privacy.allow_cloud or self.allow_cloud,
            anonymize=privacy.anonymize or self.anonymize,
        )


@dataclass(frozen=True)
class Selection:
    """What one source, such as the command line, asks to use instead of the config.

    For a given purpose, ``models`` wins over ``model``, then ``provider``, then
    ``profile``. In what ``devtool use`` has saved, a text is always the name of an alias.
    """

    source: Source
    models: Mapping[str, ModelRef] = field(default_factory=dict)
    model: ModelRef = ""
    provider: str = ""
    profile: str = ""

    def __bool__(self) -> bool:
        return bool(self.models or self.model or self.provider or self.profile)


@dataclass(frozen=True)
class Config:
    """The merged configuration. Without any file, everything runs on a local Ollama.

    ``warnings`` are for the user. ``written`` has the settings of all files, merged but
    otherwise as written, ``origins`` maps the path of each one to its file, and
    ``project_files`` are the files that belong to a project. ``final`` has the routes
    that no other setting can change, each with the part of the file that decides it.
    """

    providers: Mapping[str, ProviderConfig] = field(default_factory=dict)
    default_provider: str = BUILTIN_PROVIDER
    profile: str = ""
    models: Mapping[str, ModelRef] = field(default_factory=dict)
    profiles: Mapping[str, Mapping[str, ModelRef]] = field(default_factory=dict)
    aliases: Mapping[str, ModelRef] = field(default_factory=dict)
    options: Mapping[str, GenerationOptions] = field(default_factory=dict)
    model_options: Mapping[str, GenerationOptions] = field(default_factory=dict)
    privacy: PrivacyConfig = PrivacyConfig()
    show_thoughts: bool = True
    request_timeout: float = 300
    index_backend: str = "faiss"
    warnings: tuple[str, ...] = ()
    written: Mapping[str, Any] = field(default_factory=dict, repr=False)
    origins: Mapping[tuple[str, ...], str] = field(default_factory=dict)
    project_files: tuple[str, ...] = ()
    final: Mapping[str, tuple[ModelRef, str]] = field(default_factory=dict)

    @property
    def names(self) -> set[str]:
        """Everything that a reference can name, besides a model."""
        return {*self.aliases, *self.profiles, *self.providers, *PRESETS}

    def provider(self, name: str) -> ProviderConfig | None:
        """Return the provider called *name*: a declared one, or else a preset.

        A preset can be a server that is declared under another name, for instance as one
        in the cloud. What is said about it there holds here too.
        """
        if name in self.providers or name not in PRESETS:
            return self.providers.get(name)
        return PRESETS[name].as_far_as(self.providers.values())
