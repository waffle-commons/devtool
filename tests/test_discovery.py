"""Tests for devtool.utils.discovery — finding the servers of this machine."""

import socket
import threading
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import pytest

from devtool.config.providers import PRESETS, ProviderConfig
from devtool.utils.discovery import FoundServer, find_servers, list_ports
from devtool.utils.http_transport import HttpTransport

from .fake_servers import FakeServer, ollama, openai

Look = Callable[..., FoundServer | None]


@pytest.fixture
def look(
    start: Callable[[Mapping[str, Any]], FakeServer], monkeypatch: pytest.MonkeyPatch
) -> Look:
    """Look at a server with these answers, at the port of a preset."""

    def _look(answers: Mapping[str, Any], preset: str = "vllm") -> FoundServer | None:
        base_url = PRESETS[preset].base_url.rpartition(":")[0]
        path = "" if preset == "ollama" else "/v1"
        here = f"{base_url}:{start(answers).port}{path}"
        presets = {preset: replace(PRESETS[preset], base_url=here)}
        monkeypatch.setattr("devtool.utils.discovery.PRESETS", presets)
        found = find_servers()
        assert len(found) <= 1
        assert all(server.base_url == here for server in found)
        return found[0] if found else None

    return _look


def test_it_only_looks_at_this_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """All ports at the same time, with a short time limit, and nothing else."""
    ports = list_ports()
    everybody_is_here = threading.Barrier(len(ports), timeout=10)
    seen = []

    def _connect(sock: socket.socket, address: tuple[str, int]) -> None:
        seen.append((*address, sock.gettimeout()))
        everybody_is_here.wait()  # fails if they come one after the other
        raise ConnectionRefusedError

    monkeypatch.setattr(socket.socket, "connect", _connect)
    assert find_servers() == []
    assert set(seen) == {("127.0.0.1", port, 0.3) for port in ports}


def test_the_ports_are_those_of_the_servers_that_people_run_themselves() -> None:
    ports = list_ports()
    assert {11434, 1234, 8000, 4000} <= set(ports)  # the last one is of a gateway
    assert {9931, 8080} <= set(ports)  # llama.cpp, and its versions before the move
    assert 443 not in ports
    assert ports == sorted(set(ports))


def test_it_never_waits_between_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    def _refuse(sock: socket.socket, address: object) -> None:
        raise ConnectionRefusedError

    monkeypatch.setattr(socket.socket, "connect", _refuse)
    monkeypatch.setitem(
        HttpTransport.__init__.__kwdefaults__,
        "sleep",
        lambda seconds: pytest.fail("waited"),
    )
    assert find_servers() == []


@pytest.mark.parametrize(
    "owner, runtime",
    [
        ("vllm", "vllm"),
        ("llamacpp", "llamacpp"),
        ("tabbyAPI", "tabbyapi"),
        ("organization_owner", "lmstudio"),
        ("humanity", "gpt4all"),
        ("docker", "docker-model-runner"),
        ("openai", ""),  # a gateway would say that
        (None, ""),
    ],
)
def test_the_owner_of_the_models_tells_the_runtime(
    look: Look, owner: str | None, runtime: str
) -> None:
    """The port does not: many runtimes have the same one."""
    server = look(openai("a", "b", owner=owner))
    assert server
    assert (server.runtime, server.models) == (runtime, ("a", "b"))


def test_every_known_owner_has_a_preset() -> None:
    from devtool.utils.discovery import _OWNERS

    assert set(_OWNERS.values()) <= set(PRESETS)


def test_one_model_from_elsewhere_makes_a_server_unknown(look: Look) -> None:
    """Jan has its own models, and passes others on to providers in the cloud."""
    entries = [{"id": "a", "owned_by": "llama.cpp"}, {"id": "b", "owned_by": "remote"}]
    server = look({"GET /v1/models": {"data": entries}})
    assert server and server.runtime == ""


def test_ollama_is_recognized_by_its_own_api(look: Look) -> None:
    server = look(ollama(gemma4__latest=6), "ollama")
    assert server
    assert (server.runtime, server.models) == ("ollama", ("gemma4:latest",))


def test_ollama_without_a_model_is_found_too(look: Look) -> None:
    server = look(ollama(), "ollama")
    assert server and server.models == ()


@pytest.mark.parametrize(
    "answers",
    [
        {},
        {"GET /v1/models": (401, {"error": "no key"})},
        {"GET /v1/models": (500, b"")},
        {"GET /v1/models": b"<html>Welcome</html>"},
        {"GET /v1/models": {"data": []}},
        {"GET /v1/models": {"data": "none"}},
        {"GET /v1/models": {"data": [{"id": "a\nb"}, {"id": 1}, "c"]}},
    ],
)
def test_other_programs_are_left_out(look: Look, answers: Mapping[str, Any]) -> None:
    assert look(answers) is None


@pytest.mark.parametrize(
    "answers", [{}, {"GET /api/version": {"name": "a server of another kind"}}]
)
def test_not_everything_on_the_port_of_ollama_is_ollama(
    look: Look, answers: Mapping[str, Any]
) -> None:
    assert look(answers, "ollama") is None


def test_only_get_requests_are_sent(
    start: Callable[[Mapping[str, Any]], FakeServer], monkeypatch: pytest.MonkeyPatch
) -> None:
    servers = {"ollama": start(ollama(a=1)), "vllm": start(openai("a", owner="vllm"))}
    presets = {
        name: replace(PRESETS[name], base_url=server.url + path)
        for (name, server), path in zip(servers.items(), ("", "/v1"), strict=True)
    }
    monkeypatch.setattr("devtool.utils.discovery.PRESETS", presets)
    assert [server.runtime for server in find_servers()] == ["ollama", "vllm"]
    asked = [request for server in servers.values() for request in server.asked]
    assert asked == ["GET /api/version", "GET /api/tags", "GET /v1/models"]
    assert [key for server in servers.values() for key in server.keys] == [None] * 3


@pytest.mark.parametrize(
    "base_url, is_known",
    [
        ("http://localhost:8000/v1", True),
        ("http://127.0.0.1:8000", True),  # the same place, written in another way
        ("http://localhost:8001/v1", False),
        ("http://10.0.0.5:8000/v1", False),
        ("", False),
    ],
)
def test_a_known_server_is_recognized_by_its_place(
    base_url: str, is_known: bool
) -> None:
    server = FoundServer("http://localhost:8000/v1", ("a",))
    known = ProviderConfig("mine", "openai_compat", base_url)
    assert server.is_one_of([known]) is is_known
    assert server.port == 8000
    assert server.title == "An unknown server"
    assert replace(server, runtime="vllm").title == "vllm"
