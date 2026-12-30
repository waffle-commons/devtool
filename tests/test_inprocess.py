"""Tests for the models that devtool runs itself, and for their download (RFC 028 §6.6).

The packages that this needs are optional, so small ones take their place here.
"""

import json
import re
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner, Result

from devtool.config.model_cache import find_model_cache
from devtool.config.providers import ProviderConfig
from devtool.errors import (
    ConfigError,
    ModelNotFoundError,
    ProviderResponseError,
    ProviderUnavailable,
)
from devtool.interfaces import ModelInfo
from devtool.main import app
from devtool.utils.egress_log import log_path
from devtool.utils.index_files import list_indexes
from devtool.utils.providers import build_embedding_model, list_models

from .terminal import flat

REVISION = "0123456789abcdef0123456789abcdef01234567"
OWN = ProviderConfig(
    "own", "inprocess", models={"embedding": "org/Tiny"}, revision=REVISION
)
CONFIG = f"""
[providers.own]
type = "inprocess"
engine = "fastembed"
revision = "{REVISION}"
models = {{ embedding = "org/Tiny" }}
[models]
embedding = "own"
"""
NEEDED = ("onnx/model.onnx", "tokenizer.json", "tokenizer_config.json")
ENTRY = {
    "model": "org/Tiny",
    "sources": {"hf": "Maker/tiny-onnx"},
    "model_file": "onnx/model.onnx",
    "additional_files": [],
    "license": "mit",
}
SITE = {  # what the repository has, and how large it is
    **dict.fromkeys(NEEDED, 1_000_000),
    "config.json": 500,
    "pytorch_model.bin": 9_000_000,
    "modeling.py": 100,
    "README.md": 100,
}

runner = CliRunner()


class TextEmbedding:
    """Stands for the class of fastembed."""

    models: list[dict[str, Any]] = [ENTRY]
    loaded: list[dict[str, Any]] = []
    broken = ""

    def __init__(self, model_name: str, **options: Any) -> None:
        if self.broken == "model":
            raise RuntimeError("Protobuf parsing failed")
        self.loaded.append({"model_name": model_name, **options})

    @classmethod
    def list_supported_models(cls) -> list[dict[str, Any]]:
        return cls.models

    def embed(self, documents: Sequence[str]) -> Iterator[np.ndarray]:
        for text in documents:
            if self.broken == text:
                raise RuntimeError("out of memory")
            yield np.array([len(text), 1], dtype=np.float32)


class RevisionNotFoundError(Exception):
    """Stands for the error of the same name."""


class Hub:
    """Stands for huggingface_hub: its cache on disk, and its site."""

    errors = SimpleNamespace(RevisionNotFoundError=RevisionNotFoundError)

    def __init__(self) -> None:
        self.constants = SimpleNamespace(
            ENDPOINT="https://hub.example.com", HF_HUB_DISABLE_TELEMETRY=False
        )
        self.site = dict(SITE)
        self.requests: list[dict[str, Any]] = []
        self.error: Exception | None = None

    def try_to_load_from_cache(
        self, repo_id: str, filename: str, cache_dir: Path, revision: str
    ) -> str | None:
        folder = Path(cache_dir) / f"models--{repo_id.replace('/', '--')}"
        path = folder / "snapshots" / revision / filename
        return str(path) if path.exists() else None

    def _answer(self, repo_id: str, **options: Any) -> None:
        assert self.constants.HF_HUB_DISABLE_TELEMETRY
        self.requests.append({"repo_id": repo_id, **options})
        if self.error:
            raise self.error

    def HfApi(self) -> "Hub":
        return self

    def model_info(self, repo_id: str, **options: Any) -> SimpleNamespace:
        self._answer(repo_id, **options)
        files = [
            SimpleNamespace(rfilename=name, size=size)
            for name, size in self.site.items()
        ]
        return SimpleNamespace(siblings=files)

    def snapshot_download(self, repo_id: str, **options: Any) -> None:
        self._answer(repo_id, **options)
        folder = Path(options["cache_dir"]) / f"models--{repo_id.replace('/', '--')}"
        for name in self.site:
            if name in options["allow_patterns"]:
                path = folder / "snapshots" / options["revision"] / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("")


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> Hub:
    """Both packages, without any model on this machine."""
    hub = Hub()
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    engine = SimpleNamespace(TextEmbedding=TextEmbedding)
    monkeypatch.setitem(sys.modules, "fastembed", engine)
    monkeypatch.setattr(TextEmbedding, "loaded", [])
    monkeypatch.setenv("COLUMNS", "300")
    return hub


@pytest.fixture
def folder(hub: Hub) -> Path:
    """The model itself, where a download puts it."""
    hub.constants.HF_HUB_DISABLE_TELEMETRY = True
    hub.snapshot_download(
        "Maker/tiny-onnx",
        cache_dir=find_model_cache(),
        revision=REVISION,
        allow_patterns=NEEDED,
    )
    hub.requests.clear()
    hub.constants.HF_HUB_DISABLE_TELEMETRY = False
    return find_model_cache() / "models--Maker--tiny-onnx" / "snapshots" / REVISION


# ── Computing ────────────────────────────────────────────────────────────────


def test_a_model_without_a_server(hub: Hub, folder: Path) -> None:
    model = build_embedding_model(OWN, "org/tiny", timeout=1)
    assert model.info == ModelInfo(
        "own",
        "inprocess",
        "org/Tiny",  # however the user writes it: the index has this name
        "local",
        "local",
        replace(model.info.capabilities, embeddings=True),
        REVISION,
    )
    assert TextEmbedding.loaded == []  # many commands only ask for the name
    assert model.embed_batch(["abc", "a"]) == [[3, 1], [1, 1]]
    assert model.embed("ab") == [2, 1]
    [options] = TextEmbedding.loaded
    assert options == {
        "model_name": "org/Tiny",
        "cache_dir": str(find_model_cache()),
        "specific_model_path": str(folder),  # so there is nothing to look for
        "local_files_only": True,
    }
    assert hub.requests == []


def test_the_time_that_it_takes(folder: Path, project: Path, user_file: Path) -> None:
    """There is no host to name."""
    user_file.write_text(CONFIG)
    (project / "a.py").write_text("x = 1")
    result = runner.invoke(app, ["index", "--verbose"])
    assert result.exit_code == 0
    [line] = [line for line in result.stderr.splitlines() if "in all" in line]
    assert re.fullmatch(r"embedding → own/org/Tiny · \d+\.\ds in all · end", line)


@pytest.mark.parametrize("missing", [*NEEDED, "all of them"])
def test_a_model_that_is_not_there_is_not_downloaded(
    hub: Hub, folder: Path, missing: str
) -> None:
    for name in NEEDED if missing == "all of them" else [missing]:
        (folder / name).unlink()
    with pytest.raises(ModelNotFoundError) as caught:
        build_embedding_model(OWN, "org/Tiny", timeout=1)
    assert f"at the revision {REVISION}" in caught.value.message
    assert "`devtool models fetch own`" in caught.value.hint
    assert hub.requests == []


def test_another_revision_is_another_model(hub: Hub, folder: Path) -> None:
    other = replace(OWN, revision="f" * 40)
    with pytest.raises(ModelNotFoundError, match="is not on this machine"):
        build_embedding_model(other, "org/Tiny", timeout=1)


@pytest.mark.parametrize("package", ["fastembed", "huggingface_hub"])
def test_the_packages_are_optional(
    hub: Hub, monkeypatch: pytest.MonkeyPatch, package: str
) -> None:
    monkeypatch.setitem(sys.modules, package, None)
    with pytest.raises(ConfigError) as caught:
        build_embedding_model(OWN, "org/Tiny", timeout=1)
    assert "own needs the optional package fastembed" in caught.value.message
    assert caught.value.hint == "Try: pipx inject devtool fastembed"


def test_the_revision_is_for_one_model(hub: Hub, folder: Path) -> None:
    with pytest.raises(ConfigError, match="its revision is for org/Tiny"):
        build_embedding_model(OWN, "org/Other", timeout=1)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"model": "org/Other"}, "fastembed cannot run the model org/Tiny"),
        ({"model_file": "pytorch_model.bin"}, "can contain code: pytorch_model.bin"),
        ({"additional_files": ["a.onnx_data", "b.pkl"]}, "can contain code: .*b.pkl"),
    ],
)
def test_a_model_that_cannot_be_used(
    hub: Hub, monkeypatch: pytest.MonkeyPatch, changes: dict[str, Any], message: str
) -> None:
    monkeypatch.setattr(TextEmbedding, "models", [{**ENTRY, **changes}])
    with pytest.raises(ConfigError, match=message):
        build_embedding_model(OWN, "org/Tiny", timeout=1)


def test_files_that_are_damaged(
    hub: Hub, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(TextEmbedding, "broken", "model")
    model = build_embedding_model(OWN, "org/Tiny", timeout=1)
    with pytest.raises(ProviderUnavailable, match="Protobuf parsing failed") as caught:
        model.embed("a")
    assert "`devtool models fetch own --force`" in caught.value.hint


def test_a_text_that_makes_the_model_fail(
    hub: Hub, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(TextEmbedding, "broken", "too much")
    model = build_embedding_model(OWN, "org/Tiny", timeout=1)
    with pytest.raises(ProviderResponseError, match="out of memory"):
        model.embed_batch(["a", "too much"])
    assert model.embed("a") == [1, 1]


def test_the_list_of_models(hub: Hub, folder: Path) -> None:
    assert list_models(OWN) == [{"id": "org/Tiny"}]
    (folder / "tokenizer.json").unlink()
    assert list_models(OWN) == []


# ── The config ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("changes", [{"revision": ""}, {"models": {}}])
def test_the_config_must_be_complete(hub: Hub, changes: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match="needs a model for embeddings, and its rev"):
        build_embedding_model(replace(OWN, **changes), "org/Tiny", timeout=1)


@pytest.mark.parametrize("declared", [None, "lan", "cloud"])
def test_it_is_always_on_this_machine(declared: Any) -> None:
    provider = replace(OWN, declared_locality=declared, gateway=True)
    assert provider.locality == "local"


@pytest.mark.parametrize(
    "command",
    [
        ("mock-data", "x", "-m", "own"),
        ("mock-data", "x", "-m", "own/org/Tiny"),
        ("mock-data", "x", "-m", "own/default"),
        ("mock-data", "x", "--provider", "own"),
    ],
)
def test_it_cannot_write_text(user_file: Path, command: tuple[str, ...]) -> None:
    user_file.write_text(CONFIG)
    result = runner.invoke(app, list(command))
    assert result.exit_code == 1
    message = "own only computes embeddings, so it cannot do the work of 'default'."
    assert message in flat(result.stderr)
    assert "-m default=<model>" in flat(result.stderr)


def test_the_cache_is_the_one_of_hugging_face(monkeypatch: pytest.MonkeyPatch) -> None:
    home = Path.home()
    for name in ("HF_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    assert find_model_cache() == home / ".cache/huggingface/hub"
    for name, value, expected in (  # each one comes before those above it
        ("XDG_CACHE_HOME", "/caches", Path("/caches/huggingface/hub")),
        ("HF_HOME", "~/hf", home / "hf/hub"),
        ("HF_HUB_CACHE", "~/models", home / "models"),
    ):
        monkeypatch.setenv(name, value)
        assert find_model_cache() == expected


# ── devtool models fetch ─────────────────────────────────────────────────────


@pytest.fixture
def fetch(hub: Hub, project: Path, user_file: Path) -> Callable[..., Result]:
    """Run the command, with "y" as the answer unless the test gives another one."""
    user_file.write_text(CONFIG)

    def run(name: str = "own", *options: str, answer: str = "y\n") -> Result:
        return runner.invoke(app, ["models", "fetch", name, *options], input=answer)

    return run


def test_fetch_then_index(
    hub: Hub, fetch: Callable[..., Result], project: Path
) -> None:
    (project / "a.py").write_text("x = 1")
    result = runner.invoke(app, ["index"])
    assert result.exit_code == 1
    assert "`devtool models fetch own`" in flat(result.stderr)

    result = fetch()
    assert result.exit_code == 0
    shown = result.stdout.partition("Download it?")[0]
    for part in (
        "org/Tiny (license: mit)",
        "https://hub.example.com/Maker/tiny-onnx",
        REVISION,
        "onnx/model.onnx, tokenizer.json, tokenizer_config.json, config.json",
        "3 MB",
        "~/.cache/huggingface/hub",
    ):
        assert part in shown
    assert "org/Tiny is ready" in result.stdout
    question, download = hub.requests
    assert question["repo_id"] == download["repo_id"] == "Maker/tiny-onnx"
    assert question["revision"] == download["revision"] == REVISION
    assert (
        question["token"] is download["token"] is False
    )  # nobody has to know who asks
    files = [path.name for path in find_model_cache().rglob("*") if path.is_file()]
    assert sorted(files) == sorted(
        ["model.onnx", "tokenizer.json", "tokenizer_config.json", "config.json"]
    )

    hub.requests.clear()
    result = runner.invoke(app, ["index"])
    assert result.exit_code == 0
    [index] = list_indexes(project)
    assert index.label == "own/org/Tiny@0123456"
    assert index.manifest and index.manifest.revision == REVISION
    assert "is already in ~/.cache/huggingface/hub/models--Maker" in fetch().stdout
    assert hub.requests == []


@pytest.mark.parametrize("complete", [True, False])
def test_a_download_can_replace_what_is_there(
    hub: Hub, fetch: Callable[..., Result], folder: Path, complete: bool
) -> None:
    """Otherwise, a file that is damaged would stay for ever."""
    if not complete:
        (folder / "tokenizer.json").unlink()
    options = [] if not complete else ["--force"]
    result = fetch("own", *options)
    assert "org/Tiny is ready" in result.stdout
    assert hub.requests[-1]["force_download"] is complete


def test_a_download_is_in_the_list_of_what_leaves(
    hub: Hub, fetch: Callable[..., Result], user_file: Path
) -> None:
    assert fetch().exit_code == 0
    entries = [json.loads(line) for line in log_path().read_text().splitlines()]
    assert len(entries) == len(hub.requests) == 2  # the sizes, then the files
    for entry in entries:
        about = {name: entry[name] for name in ("purpose", "provider", "model", "host")}
        assert about == {
            "purpose": "download",
            "provider": "own",
            "model": "org/Tiny",
            "host": "hub.example.com",
        }
        assert entry["bytes"] == 0

    user_file.write_text(f"{CONFIG}[privacy]\naudit_log = false\n")
    assert fetch("own", "--force").exit_code == 0
    assert len(log_path().read_text().splitlines()) == 2


def test_nothing_is_asked_if_that_list_cannot_be_written(
    hub: Hub, fetch: Callable[..., Result]
) -> None:
    log_path().mkdir(parents=True)
    result = fetch()
    assert result.exit_code == 1
    assert "Nothing was sent, because ~/.devtool/egress.log" in flat(result.stderr)
    assert hub.requests == []


@pytest.mark.parametrize("rule", ["the config", "the variable", "the option"])
def test_no_download_if_no_other_machine_may_be_asked(
    hub: Hub,
    fetch: Callable[..., Result],
    user_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    rule: str,
) -> None:
    command = ["models", "fetch", "own"]
    if rule == "the config":
        user_file.write_text(f'{CONFIG}[privacy]\nmode = "local-only"\n')
        name = "~/.devtool.toml"
    elif rule == "the variable":
        monkeypatch.setenv("DEVTOOL_LOCAL_ONLY", "1")
        name = "DEVTOOL_LOCAL_ONLY"
    else:
        command.insert(0, "--local-only")
        name = "--local-only"
    result = runner.invoke(app, command, input="y\n")
    assert result.exit_code == 1
    message = "refuses every other machine, so devtool downloads nothing from hub."
    assert f"{name} {message}" in flat(result.stderr)
    assert "once without that rule" in flat(result.stderr)
    assert "change nothing" not in result.stderr
    assert hub.requests == []


def test_a_model_that_is_there_needs_no_other_machine(
    hub: Hub, fetch: Callable[..., Result], folder: Path, monkeypatch
) -> None:
    monkeypatch.setenv("DEVTOOL_LOCAL_ONLY", "1")
    result = fetch()
    assert result.exit_code == 0
    assert "is already in" in result.stdout
    assert hub.requests == []


def test_nothing_is_downloaded_without_consent(
    hub: Hub, fetch: Callable[..., Result]
) -> None:
    result = fetch(answer="n\n")
    assert result.exit_code == 1
    assert "Nothing has changed." in result.stdout
    assert len(hub.requests) == 1  # the size
    assert not find_model_cache().exists()


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (RevisionNotFoundError("404"), "tiny-onnx has no revision 0123456789"),
        (OSError("No route\nto host"), "tiny-onnx cannot be downloaded: No route"),
        (OSError(), "tiny-onnx cannot be downloaded: OSError"),
    ],
)
@pytest.mark.parametrize("after_consent", [False, True])
def test_a_download_that_fails(
    hub: Hub,
    fetch: Callable[..., Result],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    message: str,
    after_consent: bool,
) -> None:
    if after_consent:
        monkeypatch.setattr(hub, "snapshot_download", _raise(error))
    else:
        hub.error = error
    result = fetch()
    assert result.exit_code == 1
    assert message in flat(result.stderr)
    assert ("Download it?" in result.stdout) is after_consent
    assert "is ready" not in result.stdout


def _raise(error: Exception) -> Callable[..., None]:
    def fail(*args: Any, **options: Any) -> None:
        raise error

    return fail


def test_a_revision_without_the_files(hub: Hub, fetch: Callable[..., Result]) -> None:
    """It is from before the model had this format, for example."""
    del hub.site["onnx/model.onnx"]
    result = fetch()
    assert result.exit_code == 1
    assert "has no onnx/model.onnx at the revision" in flat(result.stderr)
    assert "Download it?" not in result.stdout


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("ollama", "ollama is a server, which has its own models"),
        ("unknown", "The provider 'unknown' is not defined"),
    ],
)
def test_only_for_models_that_devtool_runs(
    hub: Hub, fetch: Callable[..., Result], name: str, message: str
) -> None:
    result = fetch(name)
    assert result.exit_code == 1
    assert message in flat(result.stderr)
    assert hub.requests == []
