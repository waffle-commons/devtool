"""Shared pytest fixtures for devtool test suite.

Provides mock implementations of all external dependencies (Ollama, Git, FAISS)
so tests never hit the network or filesystem.
"""

from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest
import requests

from devtool.config import Config
from devtool.interfaces import IEmbeddingModel, IIndexStore, ModelInfo

from .http_fakes import ScriptedAdapter
from .llm_fakes import FakeLanguageModel


def pytest_sessionstart() -> None:
    """Keep the output of the commands plain, whatever colors the shell or CI forces.

    Rich reads these variables when a console is created: when a command is imported.
    """
    for name in ("FORCE_COLOR", "TTY_COMPATIBLE"):
        os.environ.pop(name, None)


# ── Config fixture ───────────────────────────────────────────────────────────


@pytest.fixture
def config() -> Config:
    """Return the config of someone who has no config file."""
    return Config()


# ── Mock ILanguageModel ─────────────────────────────────────────────────────

FAKE_MODEL_INFO = ModelInfo(
    provider_name="fake",
    provider_type="fake",
    model="fake-model",
    locality="local",
    access_mode="local",
)


@pytest.fixture
def fake_llm() -> FakeLanguageModel:
    return FakeLanguageModel("fake-model", "fake response")


# ── Mock IEmbeddingModel ────────────────────────────────────────────────────


class FakeEmbeddingModel(IEmbeddingModel):
    """Returns deterministic embeddings based on text hash."""

    info = FAKE_MODEL_INFO
    DIMENSION = 8  # small dimension for fast tests

    def embed(self, text: str) -> list[float]:
        # Deterministic pseudo-embedding from text hash
        h = hash(text) & 0xFFFFFFFF
        return [float((h >> i) & 0xFF) / 255.0 for i in range(self.DIMENSION)]


@pytest.fixture
def fake_embedder() -> FakeEmbeddingModel:
    return FakeEmbeddingModel()


# ── Mock IIndexStore ────────────────────────────────────────────────────────


class FakeIndexStore(IIndexStore):
    """In-memory vector store (no FAISS dependency)."""

    def __init__(self):
        self._storage: dict[str, tuple[list[list[float]], list[dict]]] = {}

    def save(
        self, vectors: list[list[float]], metadata: list[dict], store_path: str
    ) -> None:
        self._storage[store_path] = (vectors, metadata)

    def load(self, store_path: str) -> tuple[object, list[dict]]:
        vectors, metadata = self._storage[store_path]
        return vectors, metadata  # return raw list as the "index"

    def search(
        self, index: object, query_vector: list[float], top_k: int
    ) -> list[tuple[float, int]]:
        vectors = index  # type: list[list[float]]
        if not vectors:
            return []
        # Brute-force L2 search
        distances: list[tuple[float, int]] = []
        for i, vec in enumerate(vectors):
            dist = sum((a - b) ** 2 for a, b in zip(query_vector, vec))
            distances.append((dist, i))
        distances.sort(key=lambda x: x[0])
        return distances[:top_k]

    def exists(self, store_path: str) -> bool:
        return store_path in self._storage


@pytest.fixture
def fake_store() -> FakeIndexStore:
    return FakeIndexStore()


# ── Git mocks ────────────────────────────────────────────────────────────────


@pytest.fixture
def mock_git(mocker):
    """Patch all git_utils functions with sensible defaults."""
    git = mocker.patch("devtool.utils.git_utils")
    git.has_staged_changes.return_value = True
    git.get_staged_diff.return_value = "diff --git a/foo.py\n+print('hello')"
    git.apply_commit.return_value = True
    git.get_current_branch.return_value = "feature/test"
    git.branch_exists.return_value = True
    git.get_branch_diff.return_value = ("diff --git a/bar.py\n+x = 1", "main")
    git.is_diff_massive.return_value = False
    git.truncate_diff.return_value = ("diff --git a/bar.py\n+x = 1", False)
    git.get_modified_files.return_value = []
    return git


# ── Hermetic test environment (RFC 028 P0) ──────────────────────────────────


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path_factory, monkeypatch):
    """Keep the developer's settings out of every test: files, saved choices, variables."""
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
    for name in [name for name in os.environ if name.startswith("DEVTOOL_")]:
        monkeypatch.delenv(name)


@pytest.fixture
def user_file() -> Path:
    """The user's own config file, which does not exist yet."""
    return Path.home() / ".devtool.toml"


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    """The current folder: the root of a git repository without a config file."""
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    monkeypatch.chdir(root)
    return root


@pytest.fixture
def server(monkeypatch) -> ScriptedAdapter:
    """Answer every HTTP request from ``server.script``, without retries."""
    adapter = ScriptedAdapter()
    monkeypatch.setattr(requests.Session, "get_adapter", lambda self, url: adapter)
    monkeypatch.setattr("devtool.utils.http_transport.MAX_ATTEMPTS", 1)
    return adapter


@pytest.fixture(autouse=True)
def _fresh_container():
    """Start every test with an empty DI cache, so no config or service leaks between tests."""
    from devtool import container

    container.reset()
    yield
    container.reset()


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Refuse every TCP connection, localhost included: tests must mock each LLM endpoint."""
    real_connect = socket.socket.connect

    def _guarded(sock: socket.socket, address: object) -> None:
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            raise RuntimeError(
                f"Network access is blocked in tests (tried {address!r}); mock the client instead."
            )
        real_connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", _guarded)
