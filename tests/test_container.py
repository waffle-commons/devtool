"""Tests for devtool.container — which model each kind of work gets, and when."""

from collections.abc import Callable
from pathlib import Path

import pytest

from devtool import container
from devtool.config import Selection
from devtool.config.model import RouteConfig
from devtool.errors import CloudConsentRequired, ConfigError, PolicyError
from devtool.services.faiss_store import FaissIndexStore
from devtool.services.linear_store import LinearIndexStore
from devtool.utils.state_store import write_selection

from .http_fakes import ScriptedAdapter, reply

CONFIG = """
[general]
request_timeout = 42

[providers.ollama]
base_url = "http://localhost:1"
models = { default = "gemma4", fast = "small", coding = "coder" }

[options]
default = { context_window = 4, max_output_tokens = 8 }
fast = { context_window = 1, max_output_tokens = 5 }
coding = { context_window = 2, max_output_tokens = 6 }
review = { context_window = 3, max_output_tokens = 7 }
"""


@pytest.mark.parametrize(
    ("purpose", "model", "num_ctx", "num_predict"),
    [
        ("fast", "small", 1, 5),
        ("coding", "coder", 2, 6),
        ("review", "gemma4", 3, 7),
        ("default", "gemma4", 4, 8),
    ],
)
def test_each_purpose_has_its_model_and_options(
    server: ScriptedAdapter,
    user_file: Path,
    purpose: str,
    model: str,
    num_ctx: int,
    num_predict: int,
) -> None:
    user_file.write_text(CONFIG)
    server.script = [reply(body={"message": {"content": "Hello"}, "done": True})]
    llm = container.get_language_model(purpose)
    assert llm.generate("question", "system") == "Hello"
    request, options = server.sent[0]
    assert request.url == "http://localhost:1/api/chat"
    assert options["timeout"] == (10, 42)
    payload = server.payload()
    assert payload["model"] == llm.info.model == model
    assert payload["options"] == {"num_ctx": num_ctx, "num_predict": num_predict}


def test_the_model_of_the_index(server: ScriptedAdapter, user_file: Path) -> None:
    user_file.write_text('[models]\nembedding = "ollama/other"')
    server.script = [reply(body={"embeddings": [[0.1]]})]
    assert container.get_embedding_model().embed("text") == [0.1]
    assert server.payload()["model"] == "other"
    assert server.sent[0][1]["timeout"] == (10, 300)


def test_a_server_for_one_purpose_really_gets_its_requests(
    server: ScriptedAdapter, user_file: Path
) -> None:
    """In the old format too. All requests went to the default server once (F4)."""
    user_file.write_text("""
[ollama]
endpoint = "http://localhost:1"
[models]
default = "a"
review = { provider = "ollama", endpoint = "http://10.0.0.5:2", model = "b" }
embedding = { provider = "ollama", endpoint = "http://10.0.0.6:3", model = "c" }
""")
    answer = {"message": {"content": "ok"}, "embeddings": [[0.1]]}
    server.script = [reply(body=answer)] * 3
    container.get_language_model("default").generate("question", "system")
    container.get_language_model("review").generate("question", "system")
    container.get_embedding_model().embed("text")
    assert [request.url for request, _ in server.sent] == [
        "http://localhost:1/api/chat",
        "http://10.0.0.5:2/api/chat",
        "http://10.0.0.6:3/api/embed",
    ]
    assert [server.payload(i)["model"] for i in range(3)] == ["a", "b", "c"]


@pytest.mark.parametrize(
    ("route", "message"),
    [
        (
            '{ provider = "openai", endpoint = "ENV:MISSING", model = "x" }',
            "MISSING, which is not set",
        ),
        ('{ provider = "openai", endpoint = "http://h" }', "models.review"),
        ('{ provider = "opnai", model = "x" }', "models.review"),
    ],
)
def test_a_route_that_cannot_be_read_is_an_error(
    user_file: Path, route: str, message: str
) -> None:
    """The text of the whole table was once taken for the name of the model (F7)."""
    user_file.write_text(f'[models]\ndefault = "a"\nreview = {route}\n')
    with pytest.raises(ConfigError, match=message):
        container.get_language_model("review")


def test_only_what_is_used_has_to_work(user_file: Path) -> None:
    user_file.write_text("""
[privacy]
allow_cloud = true
[models]
review = "groq/llama"
coding = "later/m"
default = "ollama/gemma4"
[providers.later]
type = "openai_compat"
""")
    assert container.get_language_model("fast").info.model == "gemma4"
    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        container.get_language_model("review")
    with pytest.raises(ConfigError, match="later cannot be used: .* needs a base_url"):
        container.get_language_model("coding")


def test_everything_is_built_once() -> None:
    for get in (
        container.get_config,
        container.get_embedding_model,
        container.get_generation_service,
        container.get_index_store,
        container.get_rag_service,
    ):
        assert get() is get()
    model = container.get_language_model("review")
    assert model is container.get_language_model("review")
    assert model is not container.get_language_model("fast")


@pytest.mark.parametrize(
    ("backend", "store"), [("faiss", FaissIndexStore), ("linear", LinearIndexStore)]
)
def test_the_store_of_the_index(user_file: Path, backend: str, store: type) -> None:
    user_file.write_text(f'[rag]\nindex_backend = "{backend}"')
    assert type(container.get_index_store()) is store


def test_code_goes_to_the_cloud_only_with_consent(user_file: Path) -> None:
    user_file.write_text('[models]\nreview = "groq/llama"')
    assert container.find_route("review").label == "groq/llama"  # to show it
    for use in (container.get_route, container.get_language_model):
        with pytest.raises(CloudConsentRequired):
            use("review")


def test_nobody_else_is_asked_for_models_if_only_this_machine_is_allowed(
    server: ScriptedAdapter, user_file: Path
) -> None:
    user_file.write_text("""
[privacy]
mode = "local-only"
[providers.gpu]
type = "ollama"
base_url = "http://10.0.0.5:11434"
""")
    config = container.get_config()
    server.script = [reply(body={"models": [{"name": "gemma4"}]})]
    with pytest.raises(PolicyError, match="gpu is not asked"):
        container.list_models(config.providers["gpu"])
    assert server.sent == []
    [listed] = container.list_models(config.provider("ollama"))
    assert listed["name"] == "gemma4"


@pytest.mark.parametrize(
    ("used", "expected"),
    [
        ([], True),  # nobody knows yet who will read it
        (["fast"], False),
        (["review"], True),
        (["coding"], True),
        (["fast", "review"], True),
    ],
)
def test_whether_the_text_of_an_index_leaves_this_machine(
    user_file: Path, used: list[str], expected: bool
) -> None:
    """Where its vectors are computed does not matter: that only gets the question."""
    user_file.write_text("""
[privacy]
allow_cloud = true
[providers.gpu]
type = "ollama"
base_url = "http://10.0.0.5:11434"
[models]
review = "gpu/big"
coding = "ollama/kimi:cloud"
embedding = "gpu/vectors"
""")
    service = container.get_rag_service()
    for purpose in used:
        container.get_route(purpose)
    assert service._is_sent() is expected


# ── The command line ─────────────────────────────────────────────────────────


def test_every_selection_counts_and_the_strongest_wins(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _review() -> tuple[str, str]:
        route = container.get_route("review")
        return route.model, route.origin

    container.apply_overrides(models=["flags"])
    monkeypatch.setenv("DEVTOOL_MODEL", "env")
    write_selection(Selection("repo", model=RouteConfig("ollama", "here")), project)
    write_selection(Selection("global", model=RouteConfig("ollama", "everywhere")))

    assert _review() == ("flags", "-m")
    container.reset()
    assert _review() == ("env", "DEVTOOL_MODEL")
    monkeypatch.delenv("DEVTOOL_MODEL")
    container.reset()
    assert _review() == ("here", "devtool use, this repository")
    monkeypatch.chdir(project.parent)
    container.reset()
    assert _review() == ("everywhere", "devtool use, global")


def test_flags_add_up_and_the_last_one_wins(user_file: Path) -> None:
    user_file.write_text("[profiles.quick]\nfast = 'ollama/tiny'")
    container.apply_overrides(models=["review=a", "fast=b"], profile="quick")
    container.apply_overrides(models=["review=c"])
    container.apply_overrides(provider="ollama")
    flags = container.get_selections()[0]
    assert flags.models == {"review": "c", "fast": "b"}
    assert (flags.provider, flags.profile) == ("ollama", "quick")
    container.reset()
    assert not container.get_selections()[0]


def test_flags_that_make_no_sense_change_nothing() -> None:
    container.apply_overrides(models=["review=a"])
    with pytest.raises(ConfigError):
        container.apply_overrides(models=["reviw=b"])
    assert container.get_route("review").model == "a"


@pytest.mark.parametrize("name", ["app.py", ""])
def test_the_rules_of_the_project_worked_on_apply(
    project: Path, tmp_path: Path, user_file: Path, name: str
) -> None:
    """Even if the command runs in another folder."""
    user_file.write_text("[privacy]\nallow_cloud = true")
    theirs = tmp_path / "theirs"
    (theirs / ".git").mkdir(parents=True)
    (theirs / "app.py").touch()
    (theirs / ".devtool.toml").write_text("[privacy]\nallow_cloud = false")
    container.apply_overrides(models=["groq/llama"])
    assert container.get_route("review").provider.name == "groq"
    container.apply_overrides(target=theirs / name)
    with pytest.raises(PolicyError):
        container.get_route("review")


@pytest.mark.parametrize("apply", [container.reset, container.apply_overrides])
def test_the_config_is_read_again_for_the_next_command(
    user_file: Path, apply: Callable[[], None]
) -> None:
    assert container.get_route("review").model == "gemma4"
    user_file.write_text('[models]\nreview = "other"')
    assert container.get_route("review").model == "gemma4"
    apply()
    assert container.get_route("review").model == "other"


# ── How much a model can read ────────────────────────────────────────────────

WINDOWS = """
[privacy]
allow_cloud = true
[providers.box]
type = "openai_compat"
base_url = "http://localhost:8000/v1"
[models]
default = "openai/gpt-5"
review = "anthropic/claude-sonnet-5-6"
coding = "box/m"
"""


@pytest.fixture
def _keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, "not-a-real-key")


@pytest.mark.usefixtures("_keys")
@pytest.mark.parametrize(
    ("purpose", "setting", "expected"),
    [
        ("default", "", (128_000, "assumption")),
        ("default", "context_window = 400_000", (400_000, "setting")),
        ("review", "", (650_000, "model")),
        ("review", "context_window = 50_000", (50_000, "setting")),
        ("review", "context_window = 1_000_000", (650_000, "model")),
    ],
)
def test_a_careful_guess_does_not_win_over_the_settings(
    user_file: Path, purpose: str, setting: str, expected: tuple[int, str]
) -> None:
    user_file.write_text(f"{WINDOWS}[options.{purpose}]\n{setting}\n")
    budget = container.get_budget(purpose, 10**9)
    assert (budget.window, budget.source) == expected


def test_a_small_server_of_ones_own_is_asked_in_time(
    server: ScriptedAdapter, user_file: Path
) -> None:
    """Text that fits into a usual window can be too long for it."""
    user_file.write_text(WINDOWS)
    server.script = [reply(body={"data": [{"id": "m", "max_model_len": 4096}]})]
    assert container.get_budget("coding", 1000).room > 1000
    assert server.sent == []
    budget = container.get_budget("coding", 2000)
    assert (budget.window, budget.source) == (4096, "model")
    assert budget.room < 2000
