"""Tests for devtool.commands.providers — providers list, test and discover."""

import socket
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from devtool.config import load_config
from devtool.config.providers import PRESETS
from devtool.main import app
from devtool.utils.discovery import FoundServer
from devtool.utils.egress_log import log_path

from .fake_servers import FakeServer, ollama, openai
from .terminal import flat

Start = Callable[[Mapping[str, Any]], FakeServer]

SECRETS = ("not-a-real-key", "not-a-real-one")
CLOUD = """
[providers.shop]
type = "openai_compat"
base_url = "https://me:not-a-real-one@api.shop.example/v1"
api_key = "ENV:SHOP_KEY"
models = { default = "m" }
"""


def _run(*arguments: str, answer: str = "") -> Result:
    result = CliRunner().invoke(
        app, ["providers", *arguments], input=answer, catch_exceptions=False
    )
    assert not any(secret in result.output for secret in SECRETS)
    return result


def _row(result: Result, name: str) -> list[str]:
    """Return the cells of a provider in the table."""
    rows = [line.split() for line in result.stdout.splitlines()]
    return next(row for row in rows if row[:1] == [name])


@pytest.fixture(autouse=True)
def wide(monkeypatch: pytest.MonkeyPatch) -> None:
    """A terminal in which every table fits."""
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr("devtool.commands.providers.console.width", 200, raising=False)


# ── providers list ───────────────────────────────────────────────────────────


def test_the_built_in_provider_is_always_there() -> None:
    result = _run("list")
    assert result.exit_code == 0, result.output
    row = ["ollama", "ollama", "local", "free", "ready", "http://localhost:11434"]
    assert _row(result, "ollama") == row
    assert result.stderr == ""


def test_the_state_says_what_is_missing(
    user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_file.write_text(f"""
[providers.gpu]
type = "ollama"
base_url = "http://10.0.0.5:11434"
[providers.foundry-local]
models = {{ default = "m" }}
{CLOUD}""")
    result = _run("list")
    assert result.exit_code == 0
    assert _row(result, "gpu")[2:5] == ["network", "free", "ready"]
    assert _row(result, "foundry-local")[6:8] == ["not", "usable"]
    row = ["shop", "openai_compat", "☁", "cloud", "API", "key", "not", "allowed"]
    assert _row(result, "shop") == [*row, "https://(hidden)@api.shop.example/v1"]
    for reason in (
        "foundry-local cannot be used: it has no fixed address",
        "your code would go to api.shop.example",
        "add --allow-cloud for this run",
    ):
        assert reason in flat(result.stderr)

    user_file.write_text(CLOUD + "[privacy]\nallow_cloud = true\n")
    result = _run("list")
    assert _row(result, "shop")[6:8] == ["no", "key"]
    assert result.stderr.startswith("⚠ shop needs an API key")
    monkeypatch.setenv("SHOP_KEY", "not-a-real-key€")  # HTTP cannot send this
    result = _run("list")
    assert _row(result, "shop")[6:8] == ["not", "usable"]
    assert result.stderr.startswith("⚠ shop: The value of Authorization contains")
    monkeypatch.setenv("SHOP_KEY", "not-a-real-key")
    result = _run("list")
    assert _row(result, "shop")[6] == "ready"
    assert result.stderr == ""


def test_an_address_that_others_could_read_is_not_ready(user_file: Path) -> None:
    user_file.write_text("""
[providers.far]
type = "ollama"
base_url = "http://gpu.example:11434"
[privacy]
allow_cloud = true
""")
    result = _run("list")
    assert _row(result, "far")[6:8] == ["not", "allowed"]
    assert "over plain HTTP" in flat(result.stderr)


def test_all_adds_the_presets_that_work(user_file: Path) -> None:
    user_file.write_text("[providers.vllm]\nbase_url = 'http://10.0.0.5:8000/v1'")
    names = [line.split(" ")[0] for line in _run("list").stdout.splitlines()]
    assert names[1:3] == ["ollama", "vllm"]
    assert "lmstudio" not in names

    result = _run("list", "--all")
    names = [line.split(" ")[0] for line in result.stdout.splitlines()]
    assert names[1:3] == ["ollama", "vllm"]
    assert names.count("vllm") == 1
    assert "lmstudio" in names
    assert "foundry-local" not in names  # it needs an address
    assert _row(result, "openai")[6:8] == ["not", "allowed"]
    reason = "Your code may go to your own network, but not to the cloud"
    assert result.stderr.count(reason) == 1


def test_a_mistake_in_the_config_is_reported(user_file: Path) -> None:
    user_file.write_text("[routing]\ndefault_provider = 1")
    for arguments in (["list"], ["test"], ["discover"]):
        result = _run(*arguments)
        assert result.exit_code == 1
        assert result.stdout == ""
        assert "default_provider" in result.stderr


# ── providers test ───────────────────────────────────────────────────────────


@pytest.fixture
def box(start: Start, user_file: Path) -> FakeServer:
    """A server on this machine that does everything, embeddings included."""
    server = start(openai("m", "vectors"))
    user_file.write_text(f"""
[routing]
default_provider = "box"
[providers.box]
type = "openai_compat"
base_url = "{server.url}/v1"
models = {{ default = "m", embedding = "vectors" }}
""")
    return server


def test_a_provider_that_works(box: FakeServer) -> None:
    result = _run("test")
    assert result.exit_code == 0, result.output
    for shown in (
        f"box  {box.url}/v1",
        "✓ box answers, and has 2 models.",
        "✓ box has m (default, fast, coding, review).",
        "✓ box has vectors (embedding).",
        "✓ m writes answers (streaming, reasoning).",
        "✓ vectors computes embeddings (4 numbers each).",
    ):
        assert shown in result.stdout
    assert box.asked == [  # one question, whatever the number of purposes
        "GET /v1/models",
        "POST /v1/chat/completions",
        "POST /v1/embeddings",
    ]
    assert not log_path().exists()  # nothing has left this machine


def test_the_token_counts_are_shown_if_there_are_any(
    start: Start, user_file: Path
) -> None:
    server = start(ollama(gemma4__latest=6, nomic_embed_text__latest=1))
    server.answers["GET /api/tags"]["models"][1]["name"] = "nomic-embed-text:latest"
    user_file.write_text(f"[providers.ollama]\nbase_url = '{server.url}'")
    result = _run("test", "ollama")
    assert result.exit_code == 0, result.output
    assert "ollama/gemma4 · 9 in / 2 out · " in result.stdout
    assert "✓ gemma4 writes answers (streaming, token counts)." in result.stdout


def test_a_test_goes_through_the_privacy_rules(
    start: Start, user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = start(openai("m"))
    user_file.write_text(f"""
[providers.shop]
type = "openai_compat"
base_url = "{server.url}/v1"
locality = "cloud"
api_key = "ENV:SHOP_KEY"
models = {{ default = "m" }}
""")
    result = _run("test", "shop")
    assert result.exit_code == 1
    assert "✗ shop/m is in the cloud" in result.stdout
    assert "→ To allow it, add --allow-cloud for this run" in result.stdout
    result = _run("test", "shop", "--allow-cloud")
    assert "✗ shop needs an API key" in result.stdout
    assert server.asked == []

    monkeypatch.setenv("SHOP_KEY", "not-a-real-key")
    result = _run("test", "shop", "--allow-cloud")
    assert result.exit_code == 0, result.output
    assert "☁ fast → shop/m · 14 B · secrets ✓" in result.stdout
    assert set(server.keys) == {"Bearer not-a-real-key"}
    assert log_path().read_text().count('"purpose": "fast"') == 1


def test_only_a_provider_that_is_named_is_tested_if_nothing_uses_it(
    box: FakeServer, start: Start, user_file: Path
) -> None:
    """Without any use for it, it chooses its models itself."""
    other = start(openai("n", "v"))
    user_file.write_text(user_file.read_text() + f"""
[providers.other]
type = "openai_compat"
base_url = "{other.url}/v1"
models = {{ default = "n", embedding = "v" }}
""")
    assert _run("test").exit_code == 0
    assert other.asked == []
    asked = len(box.asked)
    result = _run("test", "other")
    assert "✓ n writes answers" in result.stdout
    assert "✓ v computes embeddings" in result.stdout
    assert len(other.asked) == 3
    assert len(box.asked) == asked


def test_a_provider_without_a_model_is_only_asked_for_its_list(
    box: FakeServer, start: Start, user_file: Path
) -> None:
    other = start(openai("n"))
    user_file.write_text(
        user_file.read_text() + f'[providers.other]\ntype = "openai_compat"\n'
        f'base_url = "{other.url}/v1"\n'
    )
    result = _run("test", "other")
    assert result.exit_code == 0
    assert "other has no model in your config" in flat(result.stderr)
    assert "✓ other answers, and has 1 model." in result.stdout
    assert other.asked == ["GET /v1/models"]
    result = _run("test", "other", "-m", "other/n")
    assert result.stderr == ""
    assert "✓ n writes answers" in result.stdout


def test_what_is_missing_is_not_asked(start: Start, user_file: Path) -> None:
    server = start(ollama(gemma4__e4b=6))
    user_file.write_text(f"[providers.ollama]\nbase_url = '{server.url}'")
    result = _run("test")
    assert result.exit_code == 1
    pull = f"→ Run `OLLAMA_HOST={server.url} ollama pull gemma4`."
    assert f"{pull} Did you mean gemma4:e4b?" in result.stdout
    assert "ollama pull nomic-embed-text`." in result.stdout
    assert server.asked == ["GET /api/tags"]


def test_an_unknown_model_gets_a_suggestion(box: FakeServer, user_file: Path) -> None:
    """A list does not have to be complete, so the server itself has to say it."""
    box.answers["POST /v1/chat/completions"] = (404, {"error": "no such model"})
    box.answers["POST /v1/embeddings"] = (404, {"error": "no such model"})
    text = user_file.read_text().replace('"vectors"', '"vector"')
    user_file.write_text(text.replace('default = "m"', 'default = "M"'))
    result = _run("test")
    assert result.exit_code == 1
    assert "⚠ box does not list M" in result.stdout
    assert result.stdout.count("→ Did you mean m? ") == 2
    assert result.stdout.count("→ Did you mean vectors? ") == 2


@pytest.mark.parametrize(
    "answer, mark, text",
    [
        ((404, b""), "⚠", "box does not tell which models it has: 127.0.0.1 answered"),
        ((200, b"<html>"), "⚠", "box does not tell which models it has: "),
        ((401, {"error": "wrong key"}), "✗", "box: "),
    ],
)
def test_a_provider_that_does_not_tell_its_models(
    box: FakeServer, answer: Any, mark: str, text: str
) -> None:
    """Some have no such list. But a key that is refused stops the test."""
    box.answers["GET /v1/models"] = answer
    result = _run("test")
    assert f"{mark} {text}" in result.stdout
    works = mark == "⚠"
    assert result.exit_code == (0 if works else 1)
    assert ("writes answers" in result.stdout) is works


def test_one_provider_that_fails_does_not_hide_the_others(
    box: FakeServer, user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("devtool.utils.http_transport.MAX_ATTEMPTS", 1)
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        port = unused.getsockname()[1]
    user_file.write_text(
        user_file.read_text() + f'[providers.down]\ntype = "openai_compat"\n'
        f'base_url = "http://127.0.0.1:{port}/v1"\nmodels = {{ default = "x" }}\n'
        '[models]\ndefault = "down"\nreview = "box"\n'
    )
    result = _run("test")
    failure = result.stdout.index("✗ down: Could not reach 127.0.0.1")
    assert failure < result.stdout.index("✓ m writes answers")
    assert result.exit_code == 1  # also if the last one works


def test_an_unknown_name_is_refused(box: FakeServer) -> None:
    result = _run("test", "bx")
    assert result.exit_code == 1
    assert "'bx' is not defined" in result.stderr
    assert box.asked == []


def test_a_route_that_leads_nowhere_is_reported(
    box: FakeServer, user_file: Path
) -> None:
    text = user_file.read_text().replace(', embedding = "vectors"', "")
    user_file.write_text(text + '[models]\nembedding = "box"\n')
    result = _run("test")
    assert result.exit_code == 0, result.output
    assert "embedding: box has no model for the purpose" in flat(result.stderr)


def test_nothing_to_test_is_no_success(user_file: Path) -> None:
    user_file.write_text(
        "[models]\n"
        + "".join(
            f"{purpose} = 'lmstudio'\n"
            for purpose in ("default", "fast", "coding", "review", "embedding")
        )
    )
    result = _run("test")
    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr.count("⚠") == 5


# ── providers discover ───────────────────────────────────────────────────────

OWN = '# Mine.\n[providers.box]  # big\nbase_url = "http://10.0.0.5:1/v1"\ntype = "openai_compat"\n'


@pytest.fixture
def here(start: Start, monkeypatch: pytest.MonkeyPatch) -> dict[str, FakeServer]:
    """This machine has the built-in provider, vLLM, and a server that nobody knows."""
    servers = {
        "ollama": start(ollama(gemma4__latest=6)),
        "vllm": start(openai("org/m", owner="vllm")),
        "llamacpp": start(openai("a", "b", owner="a-company")),
    }
    presets = {
        name: replace(
            PRESETS[name],
            base_url=server.url.replace("127.0.0.1", "localhost")
            + ("" if name == "ollama" else "/v1"),
        )
        for name, server in servers.items()
    }
    monkeypatch.setattr("devtool.utils.discovery.PRESETS", presets)
    monkeypatch.setitem(PRESETS, "ollama", presets["ollama"])  # type: ignore[index]
    return servers


def test_what_is_new_is_shown_and_nothing_is_written(
    here: dict[str, FakeServer], user_file: Path, connections: list[tuple[str, int]]
) -> None:
    user_file.write_text(OWN)
    before = {path: path.read_bytes() for path in Path.home().iterdir()}
    result = _run("discover")
    assert result.exit_code == 0, result.output
    port = {name: server.port for name, server in here.items()}
    for shown in (
        f"✓ ollama answers at http://localhost:{port['ollama']}, with 1 model. "
        "You have it already.",
        f"✓ vllm answers at http://localhost:{port['vllm']}/v1, with 1 model.\n",
        f"✓ An unknown server answers at http://localhost:{port['llamacpp']}/v1, with 2 ",
        "To use what is new, ~/.devtool.toml needs:",
        f'[providers.vllm]\nbase_url = "http://localhost:{port["vllm"]}/v1"\n',
        f"[providers.server-{port['llamacpp']}]",
        'locality = "cloud"',
        "devtool providers discover --write",
    ):
        assert shown in result.stdout
    assert {host for host, _ in connections} == {"127.0.0.1"}
    assert {path: path.read_bytes() for path in Path.home().iterdir()} == before


def test_write_adds_it_after_a_yes(
    here: dict[str, FakeServer], user_file: Path, project: Path
) -> None:
    """The file of a project stays as it is: it is not only for this machine."""
    (project / ".devtool.toml").write_text('[models]\nfast = "ollama/small"\n')
    user_file.write_text(OWN)
    result = _run("discover", "--write", answer="n\n")
    assert result.exit_code == 1
    assert "Add it to ~/.devtool.toml?" in result.stdout
    assert "Nothing has changed." in result.stdout
    assert user_file.read_text() == OWN

    result = _run("discover", "--write", answer="y\n")
    assert result.exit_code == 0, result.output
    assert user_file.read_text().startswith(OWN)
    added = f"server-{here['llamacpp'].port}"
    assert list(load_config().providers) == ["box", "vllm", added]
    assert (project / ".devtool.toml").read_text().count("\n") == 2
    assert {path.name for path in Path.home().iterdir()} == {".devtool.toml"}

    result = _run("discover", "--write", answer="y\n")  # there is nothing new anymore
    assert result.stdout.count("You have it already.") == 3
    assert "There is nothing to add." in result.stdout


def test_what_was_changed_during_the_question_is_kept(
    here: dict[str, FakeServer], user_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_file.write_text(OWN)

    def _confirm(question: str) -> bool:
        user_file.write_text(OWN + "\n[general]\nshow_thoughts = false\n")
        return True

    monkeypatch.setattr("typer.confirm", _confirm)
    assert _run("discover", "--write").exit_code == 0
    config = load_config()
    assert config.show_thoughts is False
    assert "vllm" in config.providers


def test_an_old_config_has_to_be_converted_first(
    here: dict[str, FakeServer], user_file: Path
) -> None:
    old = "[ollama]\nnum_ctx = 4096\n"
    user_file.write_text(old)
    for arguments in (["discover"], ["discover", "--write"]):
        result = _run(*arguments, answer="y\n")
        assert result.exit_code == 1
        assert "Run `devtool config migrate` first." in flat(result.stderr)
        assert "Add it to" not in result.stdout
        assert user_file.read_text() == old


def test_nothing_is_there(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("devtool.commands.providers.find_servers", list)
    result = _run("discover", "--write")
    assert result.exit_code == 0
    assert (
        "There is nothing to add. devtool looked at the ports 1234, " in result.stdout
    )


def test_a_server_that_only_the_project_knows_is_new(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The user does not have it in the other folders."""
    (project / ".devtool.toml").write_text(
        '[providers.box]\ntype = "openai_compat"\nbase_url = "http://localhost:7/v1"\n'
    )
    server = FoundServer("http://localhost:7/v1", ("m",))
    monkeypatch.setattr("devtool.commands.providers.find_servers", lambda: [server])
    assert "[providers.server-7]" in _run("discover").stdout
