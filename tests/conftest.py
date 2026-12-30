"""Shared pytest fixtures for devtool test suite.

Provides mock implementations of all external dependencies (Ollama, Git, FAISS)
so tests never hit the network or filesystem.
"""

from __future__ import annotations

import os
import socket
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
import requests

from devtool.config import Config
from devtool.interfaces import IEmbeddingModel, ModelInfo
from devtool.utils.subprocess_runner import SubprocessRunner

from .fake_servers import FakeServer
from .http_fakes import ScriptedAdapter
from .llm_fakes import FakeLanguageModel
from .program_fakes import Clock, FakeProgram, write_launcher


def pytest_sessionstart() -> None:
    """Keep the output of the commands plain, whatever colors the shell or CI forces.

    The width of the screen is the usual one, too. Rich reads these variables when a
    console is created: when a command is imported. Typer has its own for help pages.
    """
    colors = ("FORCE_COLOR", "TTY_COMPATIBLE", "GITHUB_ACTIONS", "PY_COLORS")
    for name in (*colors, "COLUMNS", "TERMINAL_WIDTH"):
        os.environ.pop(name, None)


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Leave out the tests that ask a real service, unless ``-m`` names them.

    A default for ``-m`` in pyproject.toml is not enough: any other ``-m`` replaces it.
    """
    live = [item for item in items if item.get_closest_marker("live")]
    if live and "live" not in config.getoption("markexpr"):
        config.hook.pytest_deselected(items=live)
        items[:] = [item for item in items if item not in live]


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
    """Keep the developer's settings out of every test: files, saved choices, variables.

    devtool also looks for rules in the folders around the current one, so that is an
    empty one too.
    """
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
    monkeypatch.chdir(tmp_path_factory.mktemp("folder"))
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
def _no_network(request, monkeypatch):
    """Refuse every TCP connection, localhost included: tests must mock each LLM endpoint.

    Only the tests marked ``live`` may connect. They do not run by default.
    """
    if request.node.get_closest_marker("live"):
        return
    real_connect = socket.socket.connect

    def _guarded(sock: socket.socket, address: object) -> None:
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            raise RuntimeError(
                f"Network access is blocked in tests (tried {address!r}); mock the client instead."
            )
        real_connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", _guarded)


@pytest.fixture
def connections(monkeypatch, _no_network) -> list[tuple[str, int]]:
    """Allow connections to 127.0.0.1, where a test has its own servers, and list them."""
    opened: list[tuple[str, int]] = []

    def _connect(sock: socket.socket, address: Any) -> None:
        if sock.family != socket.AF_UNIX:
            assert address[0] == "127.0.0.1", f"tried to reach {address!r}"
            opened.append(address[:2])
        super(socket.socket, sock).connect(address)

    monkeypatch.setattr(socket.socket, "connect", _connect)
    return opened


@pytest.fixture
def start(connections) -> Iterator[Callable[[Mapping[str, Any]], FakeServer]]:
    """Return a function that starts a server on this machine with the answers it has."""
    servers: list[FakeServer] = []

    def _start(answers: Mapping[str, Any]) -> FakeServer:
        servers.append(FakeServer(answers))
        return servers[-1]

    yield _start
    for server in servers:
        server.close()


# ── Programs that work on a plan of the user ─────────────────────────────────


@pytest.fixture(scope="session")
def _launcher(tmp_path_factory) -> Path:
    return write_launcher(tmp_path_factory.mktemp("programs") / "launcher")


@pytest.fixture
def make_program(tmp_path, _launcher) -> Callable[[str], FakeProgram]:
    """Create a program with the given name. It only does what the test says."""
    return lambda name: FakeProgram(tmp_path / "tools" / name, _launcher)


@pytest.fixture
def clock(monkeypatch) -> Clock:
    """The clock of the limits for a program."""
    clock = Clock()
    monkeypatch.setattr("devtool.utils.subprocess_runner.time", clock)
    return clock


@pytest.fixture(autouse=True)
def _no_real_program(monkeypatch, tmp_path_factory):
    """Refuse the programs that are installed here: they would use a real account."""
    find_program = SubprocessRunner.find_program
    made_here = tmp_path_factory.getbasetemp().resolve()

    def _guarded(runner: SubprocessRunner) -> str:
        program = find_program(runner)
        if not Path(program).resolve().is_relative_to(made_here):
            raise AssertionError(f"{program} was not made by a test")
        return program

    monkeypatch.setattr(SubprocessRunner, "find_program", _guarded)


@pytest.fixture(autouse=True)
def _fresh_bridge_usage(monkeypatch):
    """Start every test as a new run: no call counted, and nobody who listens."""
    monkeypatch.setattr("devtool.utils.bridge_usage._calls", Counter())
    monkeypatch.setattr("devtool.utils.bridge_usage._listeners", [])
