"""Embeddings without a server: devtool runs the model itself (RFC 028 §6.6).

The engine is fastembed, an optional package. It gets the folder of a model that is already
on this machine, so nothing goes to the network. Only ``devtool models fetch`` does that, with
``measure`` and ``download``.

A model comes from strangers. Its files hold numbers and settings, never code, and the
revision in the config tells exactly which files they are.
"""

import hashlib
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ...config.model_cache import find_model_cache
from ...config.providers import ProviderConfig
from ...errors import (
    ConfigError,
    ModelNotFoundError,
    ProviderResponseError,
    ProviderUnavailable,
)
from ...interfaces import Capabilities, IEmbeddingModel, ModelInfo
from ..http_transport import EgressRecord

# Files with other endings, such as .bin, can contain code that runs when they are read.
_WEIGHTS = (".onnx", ".onnx_data", ".safetensors")
_TOKENIZER = ("tokenizer.json", "tokenizer_config.json")
_IF_THERE = ("config.json", "special_tokens_map.json", "preprocessor_config.json")


@dataclass(frozen=True)
class ModelFiles:
    """What a model consists of, and where that comes from.

    Attributes:
        needed: The files without which the model does not work.
        license: The license of the model, as fastembed knows it.
    """

    provider_name: str
    model: str
    repository: str
    revision: str
    needed: tuple[str, ...]
    license: str

    @property
    def names(self) -> tuple[str, ...]:
        """Every file that the engine reads."""
        return self.needed + _IF_THERE

    @property
    def address(self) -> str:
        """The page of the model, where its files come from."""
        return f"{_import_hub(self.provider_name).constants.ENDPOINT}/{self.repository}"

    @property
    def host(self) -> str:
        """The machine that a download asks."""
        return urlsplit(self.address).hostname or ""

    def find_folder(self) -> Path | None:
        """Return the folder of the model on this machine, if it is complete."""
        find = _import_hub(self.provider_name).try_to_load_from_cache
        paths = [
            find(self.repository, name, find_model_cache(), self.revision)
            for name in self.needed
        ]
        # The last one is not in a folder of its own, as an ONNX file can be.
        return (
            Path(paths[-1]).parent if all(isinstance(p, str) for p in paths) else None
        )


def describe(provider: ProviderConfig) -> ModelFiles:
    """Tell which files the model of *provider* consists of.

    Raises:
        ConfigError: If the config is not complete, or if the engine is not installed, or
            does not know the model.
    """
    provider.check()
    model = provider.model_for("embedding")
    known = {
        entry["model"].lower(): entry
        for entry in _import_engine(provider.name).list_supported_models()
    }
    entry = known.get(model.lower())
    if entry is None:
        raise ConfigError(
            f"fastembed cannot run the model {model}.",
            provider_name=provider.name,
            hint="It knows these: "
            "https://qdrant.github.io/fastembed/examples/Supported_Models/",
        )
    weights = (entry["model_file"], *entry["additional_files"])
    if not all(name.endswith(_WEIGHTS) for name in weights):
        raise ConfigError(
            f"{model} has files that can contain code: {', '.join(weights)}.",
            provider_name=provider.name,
            hint="Choose a model that has ONNX or safetensors files.",
        )
    return ModelFiles(
        provider_name=provider.name,
        model=entry["model"],
        repository=entry["sources"]["hf"],
        revision=provider.revision,
        needed=(*weights, *_TOKENIZER),
        license=entry["license"],
    )


def list_models(provider: ProviderConfig) -> list[dict[str, Any]]:
    """Return the model of *provider*, if it is on this machine.

    Raises:
        ConfigError: If it cannot run at all.
    """
    files = describe(provider)
    return [{"id": files.model}] if files.find_folder() else []


class InProcessEmbeddingModel(IEmbeddingModel):
    """An embedding model that runs inside of devtool.

    It reads only the start of a text that is too long for the model, without saying so.

    Args:
        provider: What the config says about it.
        model: The model that the user asks for.

    Raises:
        ConfigError: If the config, or the installation of devtool, is not complete.
        ModelNotFoundError: If the model is not on this machine.
    """

    def __init__(self, provider: ProviderConfig, model: str) -> None:
        files = describe(provider)
        if model.lower() != files.model.lower():
            raise ConfigError(
                f"{provider.name} cannot run {model}: its revision is for {files.model}.",
                provider_name=provider.name,
                hint=f"Add a provider for {model}, with a revision of its own.",
            )
        folder = files.find_folder()
        if folder is None:
            raise ModelNotFoundError(
                f"{files.model} is not on this machine, at the revision {files.revision}.",
                provider_name=provider.name,
                hint=f"To download it, run `devtool models fetch {provider.name}`.",
            )
        self._folder = folder
        self.info = ModelInfo(
            provider_name=provider.name,
            provider_type=provider.type,
            model=files.model,
            locality="local",
            access_mode="local",
            capabilities=Capabilities(embeddings=True),
            revision=files.revision,
        )

    def embed(self, text: str) -> list[float]:
        """Return a vector embedding for *text*."""
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per text, in the same order."""
        engine = self._engine
        try:
            return [vector.tolist() for vector in engine.embed(list(texts))]
        except Exception as error:  # the errors of onnxruntime have no class in common
            raise ProviderResponseError(
                f"{self.info.model} failed: {error}",
                provider_name=self.info.provider_name,
                model=self.info.model,
            ) from error

    @cached_property
    def _engine(self) -> Any:
        """The model, loaded when it is needed: many commands only ask for its name."""
        engine = _import_engine(self.info.provider_name)
        try:
            return engine(
                self.info.model,
                cache_dir=str(find_model_cache()),
                specific_model_path=str(self._folder),
                local_files_only=True,
            )
        except Exception as error:  # see embed_batch
            raise ProviderUnavailable(
                f"{self.info.model} cannot be loaded: {error}",
                provider_name=self.info.provider_name,
                model=self.info.model,
                hint="If a file is damaged, download the model again: `devtool models "
                f"fetch {self.info.provider_name} --force`.",
            ) from error


# ── Downloading ──────────────────────────────────────────────────────────────


def measure(
    files: ModelFiles, on_egress: Callable[[EgressRecord], None]
) -> dict[str, int]:
    """Ask Hugging Face how large the files of a model are.

    Args:
        files: The files.
        on_egress: Called before that. If it raises, nothing is sent.

    Returns:
        The size of each file that there is to download, in bytes.

    Raises:
        DevtoolError: If it does not answer, or does not have them.
    """
    hub = _import_hub(files.provider_name)
    on_egress(_describe_request(files))
    with _explain_failure(files):
        found = hub.HfApi().model_info(
            files.repository, revision=files.revision, files_metadata=True, token=False
        )
    sizes = {file.rfilename: file.size or 0 for file in found.siblings}
    missing = [name for name in files.needed if name not in sizes]
    if missing:
        raise ConfigError(
            f"{files.address} has no {' and no '.join(missing)} at the revision "
            f"{files.revision}.",
            provider_name=files.provider_name,
            hint=f"Choose another one: {files.address}/commits/main",
        )
    return {name: sizes[name] for name in files.names if name in sizes}


def download(
    files: ModelFiles, on_egress: Callable[[EgressRecord], None], *, again: bool = False
) -> None:
    """Download a model into the cache of Hugging Face.

    Args:
        files: What to download.
        on_egress: See ``measure``. All files together count as one request.
        again: Replace the files that are there already.

    Raises:
        DevtoolError: If that fails.
    """
    hub = _import_hub(files.provider_name)
    on_egress(_describe_request(files))
    with _explain_failure(files):
        hub.snapshot_download(
            files.repository,
            revision=files.revision,
            cache_dir=find_model_cache(),
            allow_patterns=list(files.names),
            force_download=again,
            token=False,  # these models are public: nobody needs to know who asks
        )


def _describe_request(files: ModelFiles) -> EgressRecord:
    """Tell what leaves: like every request that only asks for a file, it has no content."""
    return EgressRecord(files.host, 0, hashlib.sha256(b"").hexdigest())


@contextmanager
def _explain_failure(files: ModelFiles) -> Iterator[None]:
    hub = _import_hub(files.provider_name)
    try:
        yield
    except hub.errors.RevisionNotFoundError:
        raise ConfigError(
            f"{files.address} has no revision {files.revision}.",
            provider_name=files.provider_name,
            hint=f"Choose another one: {files.address}/commits/main",
        ) from None
    except (
        Exception
    ) as error:  # of the library, of the one it uses for HTTP, or the disk
        reason = (str(error).splitlines() or [type(error).__name__])[0]
        raise ProviderUnavailable(
            f"{files.address} cannot be downloaded: {reason}",
            provider_name=files.provider_name,
            model=files.model,
        ) from error


# ── Optional packages ────────────────────────────────────────────────────────


def _import_engine(provider_name: str) -> Any:
    try:
        from fastembed import TextEmbedding
    except ImportError as error:
        raise _missing_package(provider_name, error) from None
    return TextEmbedding


def _import_hub(provider_name: str) -> Any:
    """Return the library of Hugging Face, which comes with fastembed."""
    try:
        import huggingface_hub
    except ImportError as error:
        raise _missing_package(provider_name, error) from None
    # Otherwise it also tells the site which AI agent runs devtool, for example.
    huggingface_hub.constants.HF_HUB_DISABLE_TELEMETRY = True
    return huggingface_hub


def _missing_package(provider_name: str, error: ImportError) -> ConfigError:
    return ConfigError(
        f"{provider_name} needs the optional package fastembed, and it cannot be loaded: "
        f"{error}.",
        provider_name=provider_name,
        # Not "pip install devtool[local-embed]": on PyPI, devtool is another project.
        hint="Try: pipx inject devtool fastembed",
    )
