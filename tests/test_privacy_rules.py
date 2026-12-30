"""Tests for the privacy rules, from the options of a command to what is sent and logged.

The parts have tests of their own. Here, whole commands run against a scripted server.
"""

import codecs
import itertools
import json
import subprocess
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from devtool import container
from devtool.config.model import PrivacyConfig, PrivacyFlags
from devtool.errors import (
    CloudConsentRequired,
    ConfigError,
    PolicyError,
    SecretsDetectedError,
)
from devtool.interfaces import ChatRequest
from devtool.main import app
from devtool.utils.egress_log import log_path
from devtool.utils.git_utils import get_branch_diff

from .http_fakes import ScriptedAdapter, reply
from .terminal import flat

runner = CliRunner()

SERVERS = {
    "local": "http://localhost:9000/v1",
    "lan": "http://10.0.0.5:9000/v1",
    "cloud": "https://api.shop.example/v1",
}
USAGE = {"prompt_tokens": 1234, "completion_tokens": 56}
ANSWER = {
    "choices": [{"message": {"content": "- done"}, "finish_reason": "stop"}],
    "usage": USAGE,
}
STREAM = {
    "choices": [{"delta": {"content": "- done"}, "finish_reason": "stop"}],
    "usage": USAGE,
}
KEY = "AKIAIOSFODNN7EXAMPLE"


def _config(place: str = "cloud", privacy: str = "allow_cloud = true") -> str:
    return f"""
[routing]
default_provider = "shop"
[privacy]
{privacy}
[models]
embedding = "ollama/nomic-embed-text"
[providers.shop]
type = "openai_compat"
base_url = "{SERVERS[place]}"
models = {{ default = "m" }}
"""


def _run(*arguments: str, answer: str = "n\n") -> Result:
    return runner.invoke(app, list(arguments), input=answer)


def _entries() -> list[dict[str, Any]]:
    if not log_path().exists():
        return []
    return [json.loads(line) for line in log_path().read_text().splitlines()]


@pytest.fixture
def wide(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLUMNS", "300")


# ── Where work may go ────────────────────────────────────────────────────────

MODES = {
    "": False,
    'mode = "local-only"': False,
    'mode = "local-first"\nallow_cloud = false': False,
    "allow_cloud = true": True,
    'mode = "cloud-allowed"': True,
}


@pytest.mark.parametrize(
    ("place", "rules", "flag"),
    list(itertools.product(SERVERS, MODES, ["", "local_only", "allow_cloud"])),
)
def test_who_may_get_the_code(
    user_file: Path, place: str, rules: str, flag: str
) -> None:
    user_file.write_text(_config(place, rules))
    is_local_only = "local-only" in rules or flag == "local_only"
    has_consent = MODES[rules] or flag == "allow_cloud"
    allowed = {
        "local": True,
        "lan": not is_local_only,
        "cloud": has_consent and not is_local_only,
    }[place]
    flags = PrivacyFlags(**{flag: True}) if flag else PrivacyFlags()
    container.apply_overrides(privacy=flags)
    if allowed:
        assert container.get_route("review").locality == place
        return
    with pytest.raises(PolicyError) as caught:
        container.get_route("review")
    assert isinstance(caught.value, CloudConsentRequired) is not is_local_only
    if flag == "local_only" and "local-only" not in rules:
        assert "--local-only allows only models on this machine" in str(caught.value)


@pytest.mark.parametrize("rule", ["allow_cloud = false", 'mode = "local-only"'])
def test_the_option_does_not_lift_the_rule_of_a_project(
    user_file: Path, project: Path, rule: str
) -> None:
    user_file.write_text(_config(privacy=""))
    (project / ".devtool.toml").write_text(f"schema_version = 2\n[privacy]\n{rule}")
    container.apply_overrides(privacy=PrivacyFlags(allow_cloud=True))
    with pytest.raises(PolicyError, match=".devtool.toml") as caught:
        container.get_route("review")
    assert not isinstance(caught.value, CloudConsentRequired)


def test_a_prohibition_wins_over_consent() -> None:
    assert PrivacyConfig(allow_cloud=True).cloud_allowed
    for rule in ("local_only_by", "cloud_forbidden_by"):
        rules = PrivacyConfig("cloud-allowed", allow_cloud=True, **{rule: "a.toml"})
        assert not rules.cloud_allowed


@pytest.mark.parametrize(("place", "is_removed"), [("lan", True), ("local", False)])
def test_an_index_on_another_machine_gets_no_secrets(
    repo: Path, server: ScriptedAdapter, user_file: Path, place: str, is_removed: bool
) -> None:
    config = _config(place, privacy="")
    user_file.write_text(config.replace("ollama/nomic-embed-text", "shop/vectors"))
    (repo / "a.py").write_text(f'def canary():\n    return "{KEY}"\n')
    _script(server)
    assert _run("index").exit_code == 0
    sent = b"".join(request.body for request, _ in server.sent).decode()
    assert "canary" in sent
    assert (KEY not in sent) is is_removed


def test_an_index_never_goes_to_the_cloud(user_file: Path) -> None:
    user_file.write_text(_config().replace("ollama/nomic-embed-text", "shop/e"))
    container.apply_overrides(privacy=PrivacyFlags(allow_cloud=True))
    with pytest.raises(PolicyError, match="An index sends whole repositories"):
        container.get_embedding_model()


def test_options_that_contradict_each_other() -> None:
    container.apply_overrides(privacy=PrivacyFlags(local_only=True))
    with pytest.raises(ConfigError, match="contradict"):
        container.apply_overrides(privacy=PrivacyFlags(allow_cloud=True))


# ── What every command does ──────────────────────────────────────────────────


def _git(*arguments: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", *identity, *arguments], check=True, capture_output=True)


def _write(text: str) -> None:
    """Change the file in two steps, of which only the first one is committed."""
    Path("a.py").write_text(text)
    _git("add", "a.py")
    _git("commit", "-m", "change")
    Path("a.py").write_text(text + text)


@pytest.fixture
def repo(project: Path, user_file: Path, wide: None) -> Path:
    """A repository on a branch, with changes that are committed and others."""
    _git("init", "-b", "main")
    (project / "a.py").write_text("x = 1\n")
    _git("add", "a.py")
    _git("commit", "-m", "start")
    _git("checkout", "-b", "topic")
    _write("canary_two = 2\n")
    user_file.write_text(_config())
    return project


COMMANDS = {
    "commit": (("commit",), ["fast"]),
    "review": (("review", "--compare", "main"), ["review"]),
    "review with the index": (
        ("review", "--compare", "main", "--use-rag"),
        ["review"],
    ),
    "sec-audit": (("sec-audit", "a.py"), ["review"]),
    "sec-audit with the index": (
        ("sec-audit", "a.py", "--use-rag"),
        ["fast", "review"],
    ),
    "docgen": (("docgen", "a.py", "--type", "reference"), ["coding"]),
    "docgen, all four": (("docgen", "a.py"), ["coding"] * 4),
    "testgen": (("testgen", "a.py"), ["coding"]),
    "repo-analysis": (("repo-analysis", "."), ["fast", "default"]),
    "ask": (("ask", "canary_question"), ["default"]),
    "mock-data": (("mock-data", "a.py"), ["default"]),
}


@pytest.fixture
def indexed(repo: Path, server: ScriptedAdapter) -> ScriptedAdapter:
    _script(server)
    assert _run("index").exit_code == 0
    server.script, server.sent = [], []
    assert _entries() == []  # the index was made on this machine
    return server


class _Endless(list[Any]):
    """Answers whatever comes: a question with text, each text of an index with a vector."""

    def __init__(self, server: ScriptedAdapter) -> None:
        super().__init__()
        self._server = server

    def pop(self, index: Any = -1) -> Any:
        if self._server.sent[-1][0].method == "GET":  # what models are there?
            return reply(body={"data": []})
        payload = self._server.payload()
        if payload.get("stream"):
            events = f"data: {json.dumps(STREAM)}\n\ndata: [DONE]\n\n"
            return reply(body=events.encode())
        vectors = [[0.1, 0.2] for _ in payload.get("input", ())]
        listed = [{"index": n, "embedding": v} for n, v in enumerate(vectors)]
        return reply(body={**ANSWER, "embeddings": vectors, "data": listed})


def _script(server: ScriptedAdapter) -> None:
    server.script = _Endless(server)


@pytest.mark.parametrize("name", COMMANDS)
def test_every_command_shows_and_logs_what_it_sends(
    indexed: ScriptedAdapter, name: str
) -> None:
    arguments, purposes = COMMANDS[name]
    _script(indexed)
    result = _run(*arguments)
    assert "Traceback" not in result.output
    assert result.exit_code == (1 if arguments[0] == "sec-audit" else 0), result.output
    sent = [r for r, _ in indexed.sent if r.url.startswith("https://")]
    assert len(sent) == len(purposes)
    for purpose in set(purposes):
        assert f"☁ {purpose} → shop/m · " in result.output
    amount = "B in 4 requests" if len(purposes) == 4 else "B"
    assert f"{amount} · secrets ✓" in result.output
    assert "shop/m · 1.2k in / 56 out · " in result.output

    entries = _entries()
    assert [entry["purpose"] for entry in entries] == purposes
    for entry, request in zip(entries, sent, strict=True):
        assert set(entry) == {
            *("time", "purpose", "provider", "model", "host", "bytes", "sha256")
        }
        assert (entry["provider"], entry["model"]) == ("shop", "m")
        assert entry["host"] == "api.shop.example"
        assert entry["bytes"] == len(request.body)
    assert "canary" in b"".join(request.body for request in sent).decode()
    assert "canary" not in log_path().read_text()


def test_an_index_that_another_machine_computes(
    repo: Path, server: ScriptedAdapter, user_file: Path
) -> None:
    """It gets several texts at a time, all without their secrets, and in order."""
    config = _config("lan", privacy="")
    user_file.write_text(config.replace("ollama/nomic-embed-text", "shop/e"))
    texts = {"a.py": "a = 1", "b.py": f'b = "{KEY}"', "c.py": "c = 3"}
    for name, text in texts.items():
        (repo / name).write_text(text)
    vectors = {0: [1.0, 0.0, 0.0], 1: [0.0, 1.0, 0.0], 2: [0.0, 0.0, 1.0]}
    data = [{"index": place, "embedding": vectors[place]} for place in (2, 0, 1)]
    server.script = [reply(body={"data": data})]
    assert _run("index").exit_code == 0
    assert server.payload()["input"] == ["a = 1", 'b = "[aws_key]"', "c = 3"]
    [entry], [(request, _)] = _entries(), server.sent
    assert (entry["purpose"], entry["model"]) == ("embedding", "e")
    assert entry["bytes"] == len(request.body)

    search = container.get_rag_service().search
    for place, (name, text) in enumerate(texts.items()):
        server.script = [reply(body={"data": [{"embedding": vectors[place]}]})]
        if KEY in text:  # nobody knows here which model will get what is found
            with pytest.raises(SecretsDetectedError, match="aws_key in line 1 of b.py"):
                search(f"{KEY}?", top_k=1)
        else:
            [found] = search(f"{KEY}?", top_k=1)
            assert (found["file"], found["text"]) == (name, text)
            assert found["score"] == "1.0000"
        assert server.payload(-1)["input"] == ["[aws_key]?"]


@pytest.mark.parametrize("place", ["local", "lan"])
def test_what_stays_near_is_not_in_the_cloud(
    repo: Path, server: ScriptedAdapter, user_file: Path, place: str
) -> None:
    user_file.write_text(_config(place, privacy=""))
    _script(server)
    result = _run("mock-data", "a.py")
    assert result.exit_code == 0
    assert "☁" not in result.output
    is_near = place == "local"
    assert ("default → shop/m (network) · " in result.output) is not is_near
    assert ("secrets ✓" in result.output) is not is_near
    assert len(_entries()) == (0 if is_near else 1)


@pytest.mark.parametrize("name", COMMANDS)
def test_no_command_sends_a_secret(
    indexed: ScriptedAdapter, repo: Path, name: str
) -> None:
    arguments, _ = COMMANDS[name]
    if name == "ask":
        arguments = ("ask", f"what is {KEY}?")
    else:
        _write(f'canary_two = "{KEY}"\n')
    _script(indexed)
    result = _run(*arguments)
    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert "aws_key" in result.output
    assert not [r for r, _ in indexed.sent if r.url.startswith("https://")]
    assert _entries() == []


@pytest.mark.parametrize("place", ["lan", "cloud"])
def test_the_model_itself_gets_no_secret(
    server: ScriptedAdapter, user_file: Path, place: str
) -> None:
    """Even if a command forgets to check a text first."""
    user_file.write_text(_config(place))
    model = container.get_language_model("default")
    with pytest.raises(SecretsDetectedError):
        model.complete(ChatRequest.single_turn("", f'key = "{KEY}"'))
    assert server.sent == []


def test_a_secret_in_one_file_does_not_stop_the_others(
    indexed: ScriptedAdapter, repo: Path
) -> None:
    (repo / "b.py").write_text("canary = 1\n")
    _git("add", "b.py")
    (repo / "a.py").write_text(f'key = "{KEY}"\n')
    _script(indexed)
    result = _run("testgen")
    assert result.exit_code == 1
    assert "Discovered 2 modified target(s)" in result.output
    assert "aws_key in line 1 of a.py" in flat(result.output)
    [(request, _)] = indexed.sent
    assert b"canary" in request.body


def test_an_existing_document_is_checked_too(
    repo: Path, server: ScriptedAdapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    document = repo / "docs/howto/a.md"
    document.parent.mkdir(parents=True)
    document.write_text(f"Use {KEY}.")
    result = _run("docgen", "a.py")
    assert result.exit_code == 1
    assert "aws_key in line 1 of docs/howto/a.md" in flat(result.output)
    assert server.sent == []
    document.chmod(0)  # it is reported when its turn comes, and then left alone
    _script(server)
    result = _run("docgen", "a.py")
    document.chmod(0o600)
    assert result.exit_code == 1
    assert "Error reading docs/howto/a.md" in result.output
    assert len(server.sent) == 3
    assert document.read_text() == f"Use {KEY}."


PEM = "\n".join(
    ["-----BEGIN PRIVATE KEY-----"]
    + [sha256(bytes([number])).hexdigest() for number in range(40)]
    + ["-----END PRIVATE KEY-----"]
)


def _pieces(payloads: Iterable[Any]) -> list[int]:
    """Say which lines of the private key are in what was sent."""
    sent = json.dumps([*payloads])
    lines = PEM.splitlines()[1:-1]
    return [number for number, line in enumerate(lines) if line[8:40] in sent]


@pytest.fixture
def account(repo: Path) -> Path:
    """A file whose private key is longer than a chunk of an index."""
    file = repo / "service-account.json"
    file.write_text(
        json.dumps({"canary": "shop", "private_key": PEM, "id": 1}, indent=1)
    )
    return file


def test_an_index_gets_no_piece_of_a_key(
    account: Path, server: ScriptedAdapter, user_file: Path
) -> None:
    """The middle of a long key does not look like one, but it is most of it."""
    config = _config("lan", privacy="").replace("ollama/nomic-embed-text", "shop/e")
    user_file.write_text(config)
    _script(server)
    assert _run("index").exit_code == 0
    account.write_text(account.read_text().replace("shop", "store"))
    assert _run("index", "--update").exit_code == 0
    texts = [
        text for n in range(len(server.sent)) for text in server.payload(n)["input"]
    ]
    assert len(texts) > 6 and "canary" in str(texts)
    assert _pieces(texts) == []


def test_a_question_sends_no_piece_of_a_key(
    account: Path, server: ScriptedAdapter, user_file: Path
) -> None:
    """The index was made here, and has all of it. The answer comes from the cloud."""
    _script(server)
    assert _run("index").exit_code == 0
    server.sent.clear()
    result = _run("ask", "canary_question", "--top-k", "9")
    assert result.exit_code == 1
    assert "private_key in line 3 of service-account.json" in flat(result.output)
    assert not [r for r, _ in server.sent if r.url.startswith("https://")]
    rules = 'allow_cloud = true\nscan_secrets = "redact"'
    user_file.write_text(_config(privacy=rules))
    assert _run("ask", "canary_question", "--top-k", "9").exit_code == 0
    sent = server.payload(-1)
    assert "[private_key]" in str(sent) and "canary" in str(sent)
    assert _pieces([sent]) == []


def test_a_question_about_a_diff_sends_no_half_of_a_key(
    indexed: ScriptedAdapter, repo: Path, user_file: Path
) -> None:
    """Only the start of a diff is searched for, and that can end inside of a key."""
    config = _config().replace("ollama/nomic-embed-text", "gpu/e")
    gpu = '[providers.gpu]\ntype = "ollama"\nbase_url = "http://10.0.0.5:11434"\n'
    user_file.write_text(config + gpu)
    _script(indexed)
    assert _run("index").exit_code == 0
    code = f'\nkey = "{KEY}"\n' + "y = 2\n" * 99
    _write("#" * 300 + code)
    start = (get_branch_diff("main")[0] or "").index(KEY)
    for missing in (0, 1, len(KEY) - 5):  # how much of the key is behind the cut
        _write("#" * (300 + 500 - len(KEY) - start + missing) + code)
        assert (get_branch_diff("main")[0] or "").index(KEY) == 480 + missing
        indexed.sent.clear()
        assert "aws_key" in _run("review", "--compare", "main", "--use-rag").output
        [(request, _)] = indexed.sent
        assert request.url.startswith("http://10.0.0.5")
        assert b"####" in request.body and b"AKIA" not in request.body


@pytest.mark.parametrize("name", ["sec-audit", "docgen", "ask", "repo-analysis"])
@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-be"])
def test_a_secret_in_a_file_of_windows(
    repo: Path, server: ScriptedAdapter, name: str, encoding: str
) -> None:
    mark = b"" if encoding == "utf-16" else codecs.BOM_UTF16_BE
    code = f'canary = "größer"\r\nkey = "{KEY}"\r\n'
    (repo / "a.py").write_bytes(mark + code.encode(encoding))
    _script(server)
    assert _run("index").exit_code == 0
    result = _run(*COMMANDS[name][0])
    assert result.exit_code == 1
    assert "aws_key" in result.output
    assert not [r for r, _ in server.sent if r.url.startswith("https://")]
    (repo / "a.py").write_bytes(mark + code.replace(KEY, "none").encode(encoding))
    assert _run("index").exit_code == 0
    _run(*COMMANDS[name][0])
    sent = [
        server.payload(n)
        for n, (r, _) in enumerate(server.sent)
        if r.url.startswith("https://")
    ]
    assert 'canary = \\"größer\\"' in json.dumps(sent, ensure_ascii=False)


@pytest.mark.parametrize("place", ["home", "root", "here"])
@pytest.mark.parametrize("command", [("commit",), ("sec-audit", "--staged")])
def test_what_the_user_calls_harmless(
    repo: Path,
    server: ScriptedAdapter,
    user_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: tuple[str, ...],
    place: str,
) -> None:
    """These two look for secrets even if the model is on this machine."""
    user_file.write_text(_config("local"))
    (repo / "a.py").write_text(f'key = "{KEY}"\n')
    _git("add", ".")
    folder = repo / "src"
    folder.mkdir()
    monkeypatch.chdir(folder)
    _script(server)
    assert "Secrets detected" in _run(*command).output
    assert server.sent == []
    where = {"home": Path.home(), "root": repo, "here": folder}[place]
    (where / ".devtool-ignore-secrets").write_text("EXAMPLE$\n")
    assert "Secrets detected" not in _run(*command).output
    assert KEY in str(server.payload())


def test_a_model_on_this_machine_may_see_a_secret(
    repo: Path, server: ScriptedAdapter, user_file: Path
) -> None:
    user_file.write_text(_config("local"))
    (repo / "a.py").write_text(f'key = "{KEY}"\n')
    _script(server)
    assert _run("mock-data", "a.py").exit_code == 0
    assert KEY in str(server.payload())


def test_a_secret_can_be_removed_instead(
    repo: Path, server: ScriptedAdapter, user_file: Path
) -> None:
    rules = 'allow_cloud = true\nscan_secrets = "redact"'
    user_file.write_text(_config(privacy=rules))
    (repo / "a.py").write_text(f'key = "{KEY}"\n')
    _script(server)
    result = _run("mock-data", "a.py")
    assert result.exit_code == 0
    assert "default → shop/m · 18 B · 1 secret removed" in result.output
    assert 'key = "[aws_key]"' in json.dumps(server.payload()).replace("\\", "")
    assert KEY not in str(server.payload())


def test_a_fix_needs_the_code_as_it_is(
    repo: Path, server: ScriptedAdapter, user_file: Path
) -> None:
    rules = 'allow_cloud = true\nscan_secrets = "redact"'
    user_file.write_text(_config(privacy=rules))
    _write(f'key = "{KEY}"\n')
    result = _run("review", "--compare", "main", "--fix")
    assert result.exit_code == 1
    assert "Secrets detected" in result.output
    _write("y = 1\n")
    for command in (("review", "--compare", "main"), ("sec-audit", "a.py")):
        result = _run(*command, "--fix", "--anonymize")
        assert result.exit_code == 1
        assert "--fix does not work with anonymized code" in flat(result.output)
    assert server.sent == []
    _script(server)
    assert _run("review", "--compare", "main", "--anonymize").exit_code == 0
    user_file.write_text(_config("local"))
    result = _run("review", "--compare", "main", "--fix", "--anonymize")
    assert result.exit_code == 0


def test_names_can_be_replaced(repo: Path, server: ScriptedAdapter) -> None:
    (repo / "a.py").write_text('import os.path\nowner = "bob@acme.com"\n')
    dictionary = Path.home() / ".devtool-dictionary.toml"
    dictionary.write_text('redact_terms = ["owner"]')
    _script(server)
    result = _run("--anonymize", "mock-data", "a.py")
    assert result.exit_code == 0
    assert "secrets ✓ · anonymized" in result.output
    sent = str(server.payload())
    assert "import os.path" in sent and "[EMAIL_1]" in sent
    assert "acme" not in sent and "owner" not in sent


def test_names_that_end_with_a_sign(repo: Path, server: ScriptedAdapter) -> None:
    (repo / "a.py").write_text('canary = "Zyxo Inc. (Zeus) uses DB1.SHOP.INTERNAL"\n')
    dictionary = Path.home() / ".devtool-dictionary.toml"
    dictionary.write_text('redact_terms = ["Zyxo Inc.", "(Zeus)"]')
    _script(server)
    assert _run("--anonymize", "mock-data", "a.py").exit_code == 0
    sent = str(server.payload())
    assert "canary" in sent
    assert "Zyxo" not in sent and "Zeus" not in sent and "SHOP" not in sent


@pytest.mark.parametrize("name", ["commit", "review", "docgen", "ask", "mock-data"])
def test_names_in_an_old_encoding(
    repo: Path, server: ScriptedAdapter, name: str
) -> None:
    """The list of names does not know what is left of one if a letter gets lost."""
    dictionary = Path.home() / ".devtool-dictionary.toml"
    dictionary.write_text('redact_terms = ["Zyxmüller"]', encoding="utf-8")
    code = 'canary = "größer, by Zyxmüller"\n'.encode("cp1252")
    (repo / "a.py").write_bytes(code)
    _git("commit", "-am", "old")
    (repo / "a.py").write_bytes(code + code)
    _script(server)
    assert _run("index").exit_code == 0
    _run("--anonymize", *COMMANDS[name][0])
    asked = [n for n, (r, _) in enumerate(server.sent) if "https://" in str(r.url)]
    sent = json.dumps([server.payload(n) for n in asked], ensure_ascii=False)
    assert "größer" in sent and "[COMPANY_NAME_1]" in sent
    assert "Zyxm" not in sent


@pytest.mark.parametrize(
    "content",
    [b'redact_terms = ["Acme"', b"\xff\xfe", b'redact_terms = "Acme"', b"a = 1"],
)
def test_a_mistake_in_the_list_of_names(
    repo: Path, server: ScriptedAdapter, content: bytes
) -> None:
    """Without the list, names would be sent. It only matters if they are replaced."""
    (Path.home() / ".devtool-dictionary.toml").write_bytes(content)
    _script(server)
    assert _run("mock-data", "a.py").exit_code == 0
    server.sent.clear()
    result = _run("--anonymize", "mock-data", "a.py")
    assert result.exit_code == 1
    assert "~/.devtool-dictionary.toml" in result.output
    assert "Traceback" not in result.output
    assert server.sent == []


# ── Large texts ──────────────────────────────────────────────────────────────


@pytest.fixture
def large(repo: Path, server: ScriptedAdapter, user_file: Path) -> ScriptedAdapter:
    rules = "allow_cloud = true\nconfirm_above_tokens = 2000"
    user_file.write_text(_config(privacy=rules))
    (repo / "a.py").write_text("x = 1\n" * 1000)
    _script(server)
    return server


def test_a_large_text_is_not_sent_by_itself(large: ScriptedAdapter) -> None:
    result = _run("mock-data", "a.py", answer="")
    assert result.exit_code == 1
    assert "Confirmation required" in result.output
    # The file has 3,000, and the instructions of devtool can take 1,200.
    assert "about 4,200 tokens to shop/m. Above 2,000" in flat(result.output)
    assert large.sent == []


@pytest.mark.parametrize(
    "arguments", [("mock-data", "a.py", "--yes"), ("--yes", "mock-data", "a.py")]
)
def test_the_user_can_agree_beforehand(
    large: ScriptedAdapter, arguments: tuple[str, ...]
) -> None:
    assert _run(*arguments).exit_code == 0
    assert len(large.sent) == 1


@pytest.mark.parametrize(("answer", "is_sent"), [("y\n", True), ("n\n", False)])
def test_the_user_is_asked(
    large: ScriptedAdapter,
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
    is_sent: bool,
) -> None:
    monkeypatch.setattr("devtool.commands._llm_helpers._can_ask", lambda: True)
    result = _run("mock-data", "a.py", answer=answer)
    assert "Send about 4,200 tokens to shop/m? [y/N]" in result.output
    assert result.exit_code == (0 if is_sent else 1)
    assert len(large.sent) == is_sent
    assert ("Nothing was sent." in result.output) is not is_sent


def test_the_user_is_asked_only_once(
    large: ScriptedAdapter, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guard in front of the model then lets the same text through."""
    monkeypatch.setattr("devtool.commands._llm_helpers._can_ask", lambda: True)
    (repo / "a.py").write_text("x = 1\n" * 1500)
    result = _run("mock-data", "a.py", answer="y\n")
    assert result.exit_code == 0, result.output
    assert len([request for request, _ in large.sent if request.body]) == 1


def test_a_repository_counts_as_a_whole(large: ScriptedAdapter, repo: Path) -> None:
    """Also if each of its files is small."""
    for number in range(3):
        (repo / f"b{number}.py").write_text("x = 1\n" * 400)
    (repo / "a.py").unlink()
    result = _run("repo-analysis", ".", answer="")
    assert result.exit_code == 1
    assert "Confirmation required" in result.output
    assert large.sent == []


# ── Transport ────────────────────────────────────────────────────────────────


def test_plain_http_to_the_cloud_is_refused(
    repo: Path, server: ScriptedAdapter, user_file: Path
) -> None:
    unsafe = _config().replace("https://api", "http://api")
    user_file.write_text(unsafe)
    result = _run("mock-data", "a.py")
    assert result.exit_code == 1
    assert "Insecure transport" in result.output
    assert "[providers.shop]" in flat(result.output)
    assert server.sent == []
    _script(server)
    user_file.write_text(f"{unsafe}allow_insecure_http = true\n")
    assert _run("mock-data", "a.py").exit_code == 0
    # The user knows better where a server is than its name tells.
    user_file.write_text(f'{unsafe}locality = "lan"\n')
    assert _run("mock-data", "a.py").exit_code == 0


def test_an_old_file_keeps_its_plain_http(
    repo: Path, server: ScriptedAdapter, user_file: Path
) -> None:
    """The old format did not object, and only asks to be converted."""
    user_file.write_text("""
[inference.default]
provider = "openai"
endpoint = "http://gpu-box:8000"
[models]
default = "m"
""")
    _script(server)
    assert _run("mock-data", "a.py").exit_code == 0
    assert server.sent[0][0].url == "http://gpu-box:8000/v1/chat/completions"
    assert _run("config", "migrate", answer="y\n").exit_code == 0
    assert "allow_insecure_http = true" in user_file.read_text()


def test_nothing_is_sent_that_cannot_be_logged(
    repo: Path, server: ScriptedAdapter, user_file: Path
) -> None:
    log_path().mkdir(parents=True)
    _script(server)
    result = _run("mock-data", "a.py")
    assert result.exit_code == 1
    assert "Nothing was sent" in flat(result.output)
    assert server.sent == []
    user_file.write_text(_config(privacy="allow_cloud = true\naudit_log = false"))
    assert _run("mock-data", "a.py").exit_code == 0


# ── The rules of a project ───────────────────────────────────────────────────


def test_a_project_can_only_make_the_rules_stricter(
    user_file: Path, project: Path, wide: None
) -> None:
    mine = 'scan_secrets = "redact"\naudit_log = false\nconfirm_above_tokens = 1000'
    user_file.write_text(_config(privacy=mine))
    theirs = project / ".devtool.toml"
    theirs.write_text("""
schema_version = 2
[privacy]
scan_secrets = "block"
audit_log = true
anonymize = true
confirm_above_tokens = 10
""")
    privacy = container.get_config().privacy
    assert (privacy.scan_secrets, privacy.audit_log) == ("block", True)
    assert (privacy.anonymize, privacy.confirm_above_tokens) == (True, 10)
    shown = _run("config", "show").output
    for setting in ('scan_secrets = "block"', "confirm_above_tokens = 10"):
        [line] = [line for line in shown.splitlines() if setting in line]
        assert "repo/.devtool.toml" in line or ".devtool.toml" in line

    container.reset()
    strict = "confirm_above_tokens = 1000\nanonymize = true"
    user_file.write_text(_config(privacy=strict))
    theirs.write_text("""
schema_version = 2
[privacy]
scan_secrets = "redact"
audit_log = false
anonymize = false
confirm_above_tokens = 90000
""")
    config = container.get_config()
    privacy = config.privacy
    assert (privacy.scan_secrets, privacy.audit_log) == ("block", True)
    assert (privacy.anonymize, privacy.confirm_above_tokens) == (True, 1000)
    warned = " ".join(config.warnings)
    for name in ("scan_secrets", "audit_log", "confirm_above_tokens"):
        assert f"cannot loosen {name}" in warned
    assert "cannot loosen anonymize" not in warned  # the example says the same


def test_a_project_cannot_accept_plain_http(user_file: Path, project: Path) -> None:
    unsafe = _config().replace("https://api", "http://api")
    user_file.write_text(unsafe)
    (project / ".devtool.toml").write_text("""
schema_version = 2
[providers.shop]
allow_insecure_http = true
""")
    config = container.get_config()
    assert "providers.shop.allow_insecure_http" in " ".join(config.warnings)
    with pytest.raises(PolicyError, match="plain HTTP"):
        container.get_language_model("review")
