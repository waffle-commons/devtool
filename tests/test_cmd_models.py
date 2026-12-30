"""Tests for choosing a model on the command line, and for the line that shows it."""

import json
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import typer
from typer.testing import CliRunner, Result

from devtool.main import WITHOUT_MODELS, app
from devtool.utils.index_files import list_indexes
from devtool.utils.signatures import sign

from .http_fakes import ScriptedAdapter, reply
from .terminal import flat

runner = CliRunner()

CHAT = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
LLM_COMMANDS = (
    "commit",
    "review",
    "sec-audit",
    "docgen",
    "testgen",
    "repo-analysis",
    "index",
    "ask",
    "mock-data",
    "debug-ollama",
)


def _run(*arguments: str) -> Result:
    return runner.invoke(app, list(arguments))


@pytest.fixture
def ask_model(
    server: ScriptedAdapter, project: Path, monkeypatch: pytest.MonkeyPatch
) -> Any:
    """Run a command that asks the default model something, whatever API it has."""
    monkeypatch.setenv("COLUMNS", "200")
    (project / "schema.sql").write_text("CREATE TABLE t (id INT);")

    def run(*options: str, before: tuple[str, ...] = ()) -> Result:
        server.script = [reply(body={"message": {"content": "ok"}, **CHAT})]
        return _run(*before, "mock-data", "schema.sql", *options)

    return run


# ── Options ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("command", [(), *((name,) for name in LLM_COMMANDS)])
def test_every_command_has_the_options(
    command: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COLUMNS", "200")
    result = _run(*command, "--help")
    assert result.exit_code == 0
    for option in ("--model", "-m", "--provider", "--profile"):
        assert option in result.output


def test_the_model_of_a_run(ask_model: Any, server: ScriptedAdapter) -> None:
    assert ask_model().exit_code == 0
    assert server.payload()["model"] == "gemma4"
    result = ask_model("-m", "llama3")
    assert result.exit_code == 0
    assert "default → ollama/llama3 (-m)" in result.output
    assert server.payload()["model"] == "llama3"
    assert "default → ollama/gemma4" in ask_model().output  # nothing is remembered


def test_options_also_work_before_the_command(
    ask_model: Any, server: ScriptedAdapter
) -> None:
    assert ask_model(before=("-m", "llama3")).exit_code == 0
    assert server.payload()["model"] == "llama3"
    assert ask_model("-m", "phi4", before=("-m", "llama3")).exit_code == 0
    assert server.payload()["model"] == "phi4"


def test_a_provider_and_a_profile(
    ask_model: Any, server: ScriptedAdapter, user_file: Path
) -> None:
    user_file.write_text("""
[providers.box]
type = "openai_compat"
base_url = "http://localhost:9000/v1"
models = { default = "qwen" }
[profiles.quick]
default = "ollama/tiny"
""")
    result = ask_model("--provider", "box")
    assert "default → box/qwen (--provider)" in result.output
    assert server.sent[-1][0].url == "http://localhost:9000/v1/chat/completions"
    result = ask_model("--profile", "quick")
    assert "default → ollama/tiny (--profile quick)" in result.output


@pytest.mark.parametrize("before", [True, False])
def test_an_option_that_makes_no_sense(ask_model: Any, before: bool) -> None:
    options = ("-m", "reviw=x")
    result = ask_model(before=options) if before else ask_model(*options)
    assert result.exit_code == 1
    assert "reviw" in result.output
    assert "Traceback" not in result.output


def test_an_option_without_effect_is_reported(ask_model: Any) -> None:
    result = ask_model("-m", "review=x", "-m", "llama3")
    assert result.exit_code == 0
    warning = "-m review=x changes nothing here: this command uses default."
    assert warning in result.stderr
    assert "-m llama3" not in result.stderr


def test_an_option_that_only_counts_without_an_index(
    server: ScriptedAdapter, project: Path, user_file: Path
) -> None:
    """The analysis falls back on ``fast`` if there is no index: then the flag counts."""
    (project / "a.py").write_text("x = 1")
    server.script = [reply(body={"message": {"content": "ok"}})]
    result = _run("repo-analysis", ".", "--use-rag", "-m", "fast=tiny")
    assert "no index found" in result.output
    assert "fast → ollama/tiny (-m)" in result.output
    assert "changes nothing" not in result.output
    assert server.payload()["model"] == "gemma4"
    assert server.payload(0)["model"] == "tiny"

    user_file.write_text("""
[providers.box]
type = "openai_compat"
base_url = "http://localhost:9000/v1"
api_key = "ENV:BOX_KEY"
[models]
embedding = "box/x"
""")
    server.sent.clear()
    result = _run("repo-analysis", ".", "--use-rag")
    assert result.exit_code == 1
    assert "BOX_KEY" in result.stderr
    assert server.sent == []


@pytest.mark.parametrize("name", ["config", "anonymize"])
def test_options_in_front_of_a_command_that_asks_no_model(
    name: str, project: Path
) -> None:
    (project / "a.py").write_text("x = 1")
    command = {"config": ["config", "show"], "anonymize": ["anonymize", "a.py"]}[name]
    assert "change nothing" not in _run(*command).stderr
    for options in (["-m", "x"], ["--provider", "ollama"], ["--profile", "x"]):
        result = _run(*options, *command)
        assert result.exit_code == 0
        assert f"The options in front of {name} change nothing" in result.stderr


def test_every_other_command_has_these_options() -> None:
    commands = typer.main.get_command(app).commands
    commands |= {"providers": commands["providers"].commands["test"]}
    with_options = {
        name
        for name, command in commands.items()
        if {"model", "provider", "profile"} <= {p.name for p in command.params}
    }
    # "models" asks no model, but in front of it these options change what it marks.
    assert set(commands) - with_options == {*WITHOUT_MODELS, "models", "use"}


@pytest.mark.parametrize("option", ["--provider", "--profile", "-m"])
def test_an_empty_name_is_refused(
    ask_model: Any, server: ScriptedAdapter, option: str
) -> None:
    for arguments in ({}, {"before": (option, "")}):
        result = ask_model(*([] if arguments else [option, ""]), **arguments)
        assert result.exit_code == 1
        assert f"{option} needs the name of a" in result.stderr
    assert server.sent == []


def test_a_provider_never_moves_the_index(
    server: ScriptedAdapter, project: Path, user_file: Path
) -> None:
    user_file.write_text("""
[providers.box]
type = "ollama"
base_url = "http://localhost:9000"
""")
    result = _run("index", "--provider", "box")
    assert "embedding → ollama/nomic-embed-text (built-in)" in result.output
    assert "--provider box changes nothing here" in result.stderr


# ── The config ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("command", LLM_COMMANDS)
def test_a_mistake_in_the_config_stops_every_command_at_once(
    command: str,
    server: ScriptedAdapter,
    project: Path,
    user_file: Path,
    mocker: Any,
) -> None:
    git: MagicMock = mocker.patch("devtool.utils.git_utils.stage_all")
    user_file.write_text("[models]\nreviw = 'x'")
    argument = {"ask": ["?"], "mock-data": ["x"], "testgen": ["x"], "docgen": ["x"]}
    result = _run(command, *argument.get(command, []))
    assert result.exit_code == 1
    assert "line 2, models.reviw" in result.stderr
    assert result.stdout == ""
    git.assert_not_called()
    assert server.sent == []


def test_other_commands_work_with_a_broken_config(
    project: Path, user_file: Path
) -> None:
    user_file.write_text("[models")
    (project / "a.py").write_text("x = 1")
    assert _run("anonymize", "a.py").exit_code == 0
    assert _run("--help").exit_code == 0


def test_warnings_about_the_config_do_not_stop_a_command(
    ask_model: Any, user_file: Path
) -> None:
    user_file.write_text('[ollama]\nendpoint = "http://localhost:11434"')
    result = ask_model()
    assert result.exit_code == 0
    assert "in the old format" in result.stderr
    assert "in the old format" not in result.stdout
    # First of all: it may explain what follows.
    assert result.output.index("in the old format") < result.output.index("default →")


@pytest.mark.parametrize(
    "command",
    [
        ("sec-audit", "CODE"),
        ("docgen", "CODE", "--type", "reference"),
        ("testgen", "CODE"),
        ("mock-data", "CODE"),
        ("repo-analysis", "FOLDER"),
        ("index", "FOLDER"),
        ("ask", "?", "--dir", "FOLDER"),
    ],
    ids=lambda command: command[0],
)
def test_the_rules_of_a_project_hold_from_any_folder(
    command: tuple[str, ...],
    server: ScriptedAdapter,
    project: Path,
    tmp_path: Path,
    user_file: Path,
) -> None:
    """Code of a client who forbids other machines stays here, wherever I call from."""
    user_file.write_text("""
[providers.ollama]
base_url = "http://10.0.0.5:11434"
""")
    client = tmp_path / "client"
    (client / ".git").mkdir(parents=True)
    (client / "app.py").write_text("x = 1")
    (client / ".devtool.toml").write_text('[privacy]\nmode = "local-only"')
    places = {"CODE": str(client / "app.py"), "FOLDER": str(client)}
    result = _run(*(places.get(argument, argument) for argument in command))
    assert result.exit_code == 1
    assert "allows only models on this machine" in flat(result.stderr)
    assert server.sent == []


# ── The line that shows the route ────────────────────────────────────────────

ELSEWHERE = """
[privacy]
allow_cloud = true
[providers.box]
type = "ollama"
base_url = "http://10.0.0.5:11434"
[providers.shop]
type = "openai_compat"
base_url = "https://api.shop.example/v1"
"""


def test_a_model_on_another_machine_is_marked(ask_model: Any, user_file: Path) -> None:
    user_file.write_text(ELSEWHERE)
    result = ask_model("-m", "box/x")
    assert "default → box/x (network) (-m)" in result.output
    assert "☁" not in result.output


@pytest.mark.parametrize("name", ["shop/x", "ollama/kimi:cloud"])
def test_a_model_in_the_cloud_is_marked(
    ask_model: Any, user_file: Path, name: str
) -> None:
    """Also one that the Ollama of this machine passes on."""
    user_file.write_text(ELSEWHERE)
    result = ask_model("-m", name)
    assert result.exit_code == 0
    assert f"default → {name} ☁ (-m)" in result.output
    assert f"☁ default → {name} · 24 B · secrets ✓" in result.output


@pytest.mark.parametrize(
    ("model", "place"), [("org/x", "☁ auto-routed"), ("org/x:groq", "☁")]
)
def test_it_says_when_hugging_face_picks_the_company(
    ask_model: Any,
    user_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    place: str,
) -> None:
    """Nobody can know then who gets the code, so the user must see it."""
    monkeypatch.setenv("HF_TOKEN", "a-made-up-token")
    user_file.write_text("[privacy]\nallow_cloud = true\n")
    result = ask_model("-m", f"huggingface/{model}")
    assert result.exit_code == 0
    assert f"default → huggingface/{model} {place} (-m)" in result.output


def test_a_name_is_never_read_as_markup(ask_model: Any) -> None:
    result = ask_model("-m", "ollama/[/x]")
    assert result.exit_code == 0
    assert "default → ollama/[/x] (-m)" in result.output


@pytest.mark.parametrize(
    ("command", "purposes"),
    [
        (["review", "--compare", "main"], ["review"]),
        (["review", "--compare", "main", "--use-rag"], ["review", "embedding"]),
        (["sec-audit", "."], ["review"]),
        (["sec-audit", ".", "--use-rag"], ["review", "fast", "embedding"]),
        (["docgen", "a.py"], ["coding"]),
        (["testgen", "a.py"], ["coding"]),
        (["testgen", "a.py", "--use-rag"], ["coding", "embedding"]),
        (["repo-analysis", "."], ["fast", "default"]),
        (["index"], ["embedding"]),
        (["ask", "?"], ["embedding", "default"]),
        (["mock-data", "a.sql"], ["default"]),
        (["commit"], ["fast"]),
    ],
)
def test_a_command_that_lacks_a_key_does_nothing(
    command: list[str],
    purposes: list[str],
    server: ScriptedAdapter,
    project: Path,
    user_file: Path,
    mocker: Any,
) -> None:
    """All that it needs is checked first, even what it would only use at the end."""
    git = mocker.patch("devtool.utils.git_utils.stage_all")
    for purpose in purposes:
        models = {"default": "ollama/gemma4", purpose: "box/x"}
        user_file.write_text("""
[providers.box]
type = "openai_compat"
base_url = "http://localhost:9000/v1"
api_key = "ENV:BOX_KEY"
[models]
""" + "\n".join(f'{name} = "{model}"' for name, model in models.items()))
        result = _run(*command)
        assert result.exit_code == 1
        assert f"{purpose} → box/x (config)" in result.stdout
        assert "BOX_KEY" in result.stderr
        assert result.stdout.count(" → ") == len(purposes)
    git.assert_not_called()
    assert server.sent == []


# ── Answers that reached their limit ─────────────────────────────────────────


@pytest.mark.parametrize(("reason", "warned"), [("length", True), ("stop", False)])
@pytest.mark.parametrize(
    ("command", "purpose"),
    [
        (("docgen", "a.py", "--type", "reference"), "coding"),
        (("ask", "?"), "default"),
        (("mock-data", "a.py"), "default"),
        (("repo-analysis", "."), "fast"),
        (("commit",), "fast"),
    ],
)
def test_an_answer_that_was_cut_is_reported(
    server: ScriptedAdapter,
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: tuple[str, ...],
    purpose: str,
    reason: str,
    warned: bool,
) -> None:
    monkeypatch.setenv("COLUMNS", "200")
    subprocess.run(["git", "init", "-q"], check=True)
    (project / "a.py").write_text("x = 1")
    if "ask" in command:
        server.script = [reply(body={"embeddings": [[0.1, 0.2]]}) for _ in range(2)]
        assert _run("index").exit_code == 0
    end = {"message": {"content": "- a"}, "done": True, "done_reason": reason}
    server.script.append(reply(body=end))
    if "repo-analysis" in command:  # the report itself is complete
        server.script.append(reply(body={**end, "done_reason": "stop"}))
    result = runner.invoke(app, list(command), input="n\n")
    assert result.exit_code == (1 if warned and "mock-data" in command else 0)
    setting = f"max_output_tokens under [options.{purpose}]"
    assert (setting in result.stderr) is warned
    assert ("\n⚠ The " in result.output or "⚠ 1 of 1" in result.output) is warned


# ── One index per embedding model ────────────────────────────────────────────


@pytest.mark.parametrize(
    ("options", "model"),
    [((), "nomic-embed-text"), (("-m", "embedding=ollama/bge-m3"), "bge-m3")],
)
def test_hints_about_an_index_work_when_they_are_followed(
    server: ScriptedAdapter,
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: tuple[str, ...],
    model: str,
) -> None:
    """The folder and the model of the command belong to the one that a hint shows."""
    monkeypatch.setenv("COLUMNS", "300")
    (project / "my code").mkdir()
    (project / "my code/a.py").write_text("x = 1")

    def _hint(*command: str) -> str:
        shown = flat(_run(*command, *options).output)
        [hint] = re.findall("(devtool index .*?)[`.]", shown)
        return hint

    build = shlex.join(["devtool", "index", "my code", *options])
    assert _hint("index", "my code", "--update") == build
    assert _hint("index", "my code", "--list") == build
    assert _hint("ask", "?", "--dir", "my code") == build
    server.script = [reply(body={"message": {"content": "ok"}}) for _ in range(2)]
    assert _hint("repo-analysis", "my code", "--use-rag") == build

    server.script = [reply(body={"embeddings": [[0.1, 0.2]]}) for _ in range(2)]
    assert _run(*shlex.split(build)[1:]).exit_code == 0
    [index] = list_indexes(project / "my code")
    assert index.label == f"ollama/{model}:latest"
    manifest = index.folder / "manifest.json"
    content = json.loads(manifest.read_text())
    manifest.write_text(json.dumps({**content, "updated": "2025-01-01T00:00:00+00:00"}))
    sign(index.folder)
    ask = ("ask", "?", "--dir", "my code", *options)
    server.script.append(reply(body={"message": {"content": "ok"}}))
    update = _hint(*ask[:4])
    assert update == shlex.join(["devtool", "index", "my code", "--update", *options])
    assert _run(*shlex.split(update)[1:]).exit_code == 0
    server.script = [
        reply(body={"embeddings": [[0.1, 0.2]]}),
        reply(body={"message": {"content": "ok"}}),
    ]
    result = _run(*ask)
    assert result.exit_code == 0
    assert "stale" not in result.output


def test_every_embedding_model_has_its_index(
    server: ScriptedAdapter, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COLUMNS", "200")
    (project / "a.py").write_text("x = 1")

    def _embed(vector: list[float]) -> None:
        server.script = [reply(body={"embeddings": [vector]})]

    _embed([0.1, 0.2])
    assert _run("index").exit_code == 0
    result = _run("ask", "?", "-m", "embedding=ollama/bge-m3")
    assert result.exit_code == 1
    assert "no index for ollama/bge-m3, only for ollama/nomic" in result.stderr
    assert "devtool index" in result.stderr

    _embed([0.1, 0.2, 0.3])
    assert _run("index", "-m", "embedding=ollama/bge-m3").exit_code == 0
    for options in ([], ["-m", "embedding=ollama/bge-m3"]):
        size = 3 if options else 2
        _embed([0.1, 0.2, 0.3][:size])
        server.script.append(
            reply(body=b'{"message":{"content":"It is 1."},"done":true}\n')
        )
        result = _run("ask", "?", *options)
        assert result.exit_code == 0
        assert "It is 1." in result.output


def test_an_index_is_never_built_in_the_cloud(
    server: ScriptedAdapter, project: Path, user_file: Path
) -> None:
    user_file.write_text("[privacy]\nallow_cloud = true")
    (project / "a.py").write_text("x = 1")
    result = _run("index", "-m", "embedding=mistral/mistral-embed")
    assert result.exit_code == 1
    assert "only on this machine or your network" in result.stderr
    assert server.sent == []


# ── The example of RFC 017 ───────────────────────────────────────────────────


def test_reviewing_on_a_remote_ollama(
    server: ScriptedAdapter, project: Path, user_file: Path, mocker: Any
) -> None:
    """The old config accepted this, then still asked the local server."""
    user_file.write_text("""
[ollama]
endpoint = "http://localhost:11434"
[models]
default = "gemma4"
fast = "qwen:0.5b"
review = { provider = "ollama", endpoint = "http://10.0.0.5:11434", model = "big:70b" }
""")
    git = "devtool.utils.git_utils"
    mocker.patch(f"{git}.get_branch_diff", return_value=("+x = 1", "main"))
    mocker.patch(f"{git}.get_branch_files", return_value=[project / "a.py"])
    mocker.patch("devtool.container.read_old_files", return_value=[])
    server.script = [reply(body=b'{"message":{"content":"Fine."},"done":true}\n')]
    result = _run("review", "--compare", "main")
    assert result.exit_code == 0
    assert "Fine." in result.output
    [(request, _)] = server.sent
    assert request.url == "http://10.0.0.5:11434/api/chat"
    assert server.payload()["model"] == "big:70b"
