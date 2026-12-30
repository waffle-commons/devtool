"""What a command must never do: damage a file of the user, or throw work away.

Whole commands run against a scripted server. ``shop`` is a model in the cloud, and ``near``
one on this machine.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from devtool.main import app
from devtool.utils import git_utils

from .http_fakes import ScriptedAdapter, refused, reply
from .terminal import flat

KEY = "AKIAIOSFODNN7EXAMPLE"
DOCUMENTS = [
    Path("docs", kind, "a.md")
    for kind in ("tutorial", "howto", "reference", "explanation")
]
SUMMARIES = Path(".devtool", "summaries.md")
HERE = 'fast = "near/small"'  # the summaries of repo-analysis, but not its report


class _Answers(list[Any]):
    """Answers whatever comes. ``near`` and ``far`` are what the two models say."""

    def __init__(self, server: ScriptedAdapter) -> None:
        super().__init__()
        self._server = server
        self.near = "A module."
        self.far: str | Exception = "- done"

    def pop(self, index: Any = -1) -> Any:
        request = self._server.sent[-1][0]
        if request.method == "GET":  # what models are there?
            return reply(body={"data": []})
        payload = self._server.payload()
        if "input" in payload:
            places = range(len(payload["input"]))
            data = [{"index": place, "embedding": [0.1, 0.2]} for place in places]
            return reply(body={"data": data})
        text = self.near if "localhost" in str(request.url) else self.far
        if isinstance(text, Exception):
            return text
        kind = "delta" if payload.get("stream") else "message"
        answer = {"choices": [{kind: {"content": text}, "finish_reason": "stop"}]}
        if kind == "message":
            return reply(body=answer)
        return reply(body=f"data: {json.dumps(answer)}\n\ndata: [DONE]\n\n".encode())


@pytest.fixture
def answers(
    server: ScriptedAdapter, project: Path, monkeypatch: pytest.MonkeyPatch
) -> _Answers:
    """The two models, and a folder with one small file."""
    Path("a.py").write_text("x = 1\n")
    monkeypatch.setenv("COLUMNS", "300")
    server.script = _Answers(server)
    return server.script


def _configure(rules: str = "", models: str = "", options: str = "") -> None:
    (Path.home() / ".devtool.toml").write_text(f"""
schema_version = 2
[routing]
default_provider = "shop"
[privacy]
allow_cloud = true
{rules}
[models]
{models}
[providers.near]
type = "openai_compat"
base_url = "http://localhost:9000/v1"
[providers.box]
type = "openai_compat"
base_url = "http://10.0.0.5:9000/v1"
[providers.shop]
type = "openai_compat"
base_url = "https://api.shop.example/v1"
models = {{ default = "m" }}
{options}
""")


def _run(*arguments: str, answer: str = "") -> Result:
    result = CliRunner().invoke(app, list(arguments), input=answer)
    assert result.exception is None or isinstance(result.exception, SystemExit)
    return result


def _questions(server: ScriptedAdapter, host: str = "shop.example") -> list[str]:
    """Return all that each request to a model said."""
    asked = [request for request, _ in server.sent if host in str(request.url)]
    bodies = [json.loads(request.body or "{}") for request in asked]
    return [str(body["messages"]) for body in bodies if "messages" in body]


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _change(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    """Let git say that these files are changed, in this order."""
    monkeypatch.setattr(git_utils, "get_modified_files", lambda: [*names])
    monkeypatch.setattr(git_utils, "get_branch_files", lambda base: map(Path, names))
    monkeypatch.setattr(git_utils, "get_branch_diff", lambda base: ("+x = 1", "main"))
    monkeypatch.setattr("devtool.container.read_old_files", lambda name, base: [])


def _sit_at_a_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("devtool.commands._llm_helpers._can_ask", lambda: True)


# ── No placeholders in the files of the user ─────────────────────────────────

REPLACED = {
    "a name": (
        "anonymize = true",
        "Ask bob@acme.com.",
        "the names and addresses in it",
    ),
    "a secret": (
        'scan_secrets = "redact"',
        f"The key:\n{KEY}",
        "what looks like a secret (aws_key in line 2)",
    ),
}
replaced = pytest.mark.parametrize(
    ("rule", "text", "reason"), REPLACED.values(), ids=REPLACED
)


@replaced
def test_a_document_never_gets_placeholders(
    server: ScriptedAdapter, answers: _Answers, rule: str, text: str, reason: str
) -> None:
    """It is left alone, and only this one: the other three are written."""
    _configure(rule)
    tutorial, howto, *others = DOCUMENTS
    _write(tutorial, "Old.")
    _write(howto, text)
    message = f"shop/m cannot update docs/howto/a.md: it would not see {reason}, and"
    result = _run("docgen", "a.py")
    assert result.exit_code == 1
    assert message in flat(result.output)
    assert howto.read_text() == text
    assert [path.read_text() for path in (tutorial, *others)] == ["- done"] * 3
    assert "B in 3 requests · secrets ✓" in result.output
    assert len(_questions(server)) == 3

    server.sent.clear()
    result = _run("docgen", "a.py", "--type", "howto", answer="y\n\n")
    assert result.exit_code == 1
    assert message in flat(result.output)
    for path in DOCUMENTS:
        _write(path, text)
    result = _run("docgen", "a.py")
    assert result.exit_code == 1
    assert result.output.count("cannot update") == 4
    assert "☁ coding → shop/m · " not in result.output  # nothing is about to leave
    assert {path.read_text() for path in DOCUMENTS} == {text}
    assert server.sent == []


@replaced
def test_a_test_file_never_gets_placeholders(
    server: ScriptedAdapter,
    answers: _Answers,
    monkeypatch: pytest.MonkeyPatch,
    rule: str,
    text: str,
    reason: str,
) -> None:
    _configure(rule)
    Path("b.py").write_text("y = 1\n")
    Path("test_a.py").write_text(text)
    _change(monkeypatch, "a.py", "b.py")
    result = _run("testgen", answer="y\n\n")
    assert result.exit_code == 1
    assert f"shop/m cannot update test_a.py: it would not see {reason}" in flat(
        result.output
    )
    assert Path("test_a.py").read_text() == text
    assert Path("test_b.py").read_text() == "- done"
    assert len(_questions(server)) == 1


def test_a_model_on_this_machine_updates_every_document(answers: _Answers) -> None:
    """It sees them as they are."""
    _configure("anonymize = true", 'coding = "near/m"')
    for path in DOCUMENTS:
        _write(path, "Ask bob@acme.com.")
    assert _run("docgen", "a.py").exit_code == 0
    assert {path.read_text() for path in DOCUMENTS} == {"A module."}


@pytest.mark.parametrize("command", [("review",), ("sec-audit", ".")])
def test_a_folder_inside_can_rule_out_a_fix(
    server: ScriptedAdapter,
    answers: _Answers,
    monkeypatch: pytest.MonkeyPatch,
    command: tuple[str, ...],
) -> None:
    """Its rule is known before anything is sent, also to find code in the index."""
    _configure(models='embedding = "near/vectors"')
    assert _run("index").exit_code == 0
    server.sent.clear()
    _write(Path("client/mail.py"), 'SENDER = "bob@acme.com"\n')
    rule = "schema_version = 2\n[privacy]\nanonymize = true\n"
    _write(Path("client/.devtool.toml"), rule)
    _change(monkeypatch, "client/mail.py")
    result = _run(*command, "--fix", "--use-rag")
    assert result.exit_code == 1
    assert "--fix does not work with anonymized code: the patches of shop/m" in flat(
        result.output
    )
    assert server.sent == []


def test_a_rule_that_only_the_search_finds_rules_out_a_fix_too(
    server: ScriptedAdapter, answers: _Answers, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure(models='embedding = "near/vectors"')
    _write(Path("client/mail.py"), 'SENDER = "bob@acme.com"\n')
    assert _run("index").exit_code == 0
    rule = "schema_version = 2\n[privacy]\nanonymize = true\n"
    _write(Path("client/.devtool.toml"), rule)
    _change(monkeypatch, "a.py")
    result = _run("review", "--fix", "--use-rag")
    assert result.exit_code == 1
    assert "--fix does not work with anonymized code" in flat(result.output)
    assert _questions(server) == []


def test_a_fix_does_not_depend_on_where_the_embeddings_are(
    answers: _Answers, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the model that writes the patches has to see the code as it is."""
    _configure("anonymize = true", 'review = "near/m"\nembedding = "box/vectors"')
    assert _run("index").exit_code == 0
    _change(monkeypatch, "a.py")
    result = _run("review", "--fix", "--use-rag")
    assert result.exit_code == 0, result.output
    assert "Injected 1 architectural context chunk(s)" in result.output


# ── No work is lost ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("is_asked", [True, False])
def test_a_large_file_does_not_stop_the_others(
    server: ScriptedAdapter,
    answers: _Answers,
    monkeypatch: pytest.MonkeyPatch,
    is_asked: bool,
) -> None:
    """Whether the user does not want to send it, or nobody can be asked."""
    _configure("confirm_above_tokens = 2000")
    Path("a.py").write_text("x = 1\n" * 1000)
    Path("b.py").write_text("y = 1\n")
    _change(monkeypatch, "a.py", "b.py")
    if is_asked:
        _sit_at_a_terminal(monkeypatch)
    result = _run("testgen", answer="n\ny\n\n" if is_asked else "y\n\n")
    assert result.exit_code == 1
    assert ("Nothing was sent." in result.output) is is_asked
    assert ("Confirmation required" in result.output) is not is_asked
    assert not Path("test_a.py").exists()
    assert Path("test_b.py").read_text() == "- done"
    assert len(_questions(server)) == 1


def test_a_secret_that_a_summary_quotes_is_left_out(
    server: ScriptedAdapter, answers: _Answers
) -> None:
    """The rules say that nothing is sent, but the work of an hour is not in vain."""
    _configure(models=HERE)
    Path(f"{KEY}.py").write_text("y = 1\n")
    answers.near = f"It uses {KEY}."
    assert _run("repo-analysis", answer="n\n").exit_code == 0
    [question] = _questions(server)
    assert question.count("It uses [aws_key].") == 2
    assert KEY not in question

    _configure(models=f'{HERE}\ndefault = "near/m"')
    assert _run("repo-analysis", answer="n\n").exit_code == 0
    assert f"It uses {KEY}." in _questions(server, "localhost")[-1]


@pytest.mark.parametrize("is_asked", [True, False])
def test_a_large_report_is_announced_before_the_work(
    server: ScriptedAdapter,
    answers: _Answers,
    monkeypatch: pytest.MonkeyPatch,
    is_asked: bool,
) -> None:
    _configure("confirm_above_tokens = 2000", HERE)
    for number in range(9):
        Path(f"m{number}.py").write_text("y = 1\n")
    if is_asked:
        _sit_at_a_terminal(monkeypatch)
    result = _run("repo-analysis", answer="n\n")
    assert result.exit_code == 1
    assert "The report needs the summaries of 10 files." in result.output
    assert ("Nothing was sent." in result.output) is is_asked
    assert ("Confirmation required" in result.output) is not is_asked
    assert not _questions(server) and not _questions(server, "localhost")
    assert not SUMMARIES.exists()
    result = _run("repo-analysis", "--yes", answer="n\n")
    assert result.exit_code == 0
    assert "The report needs" not in result.output


def test_the_user_is_asked_once_about_a_report(
    server: ScriptedAdapter, answers: _Answers, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure("confirm_above_tokens = 2000", HERE)
    for number in range(9):
        Path(f"m{number}.py").write_text("y = 1\n")
    answers.near = "word " * 300
    _sit_at_a_terminal(monkeypatch)
    result = _run("repo-analysis", answer="y\nn\n")
    assert result.exit_code == 0, result.output
    assert result.output.count("Send about") == 1
    assert len(_questions(server)) == 1


def test_nobody_is_asked_about_a_report_that_is_written_here(
    server: ScriptedAdapter, answers: _Answers
) -> None:
    _configure("confirm_above_tokens = 2000", f'{HERE}\ndefault = "near/m"')
    for number in range(9):
        Path(f"m{number}.py").write_text("y = 1\n")
    assert _run("repo-analysis", answer="n\n").exit_code == 0
    assert len(_questions(server, "localhost")) == 11


def test_a_report_is_not_larger_than_what_its_model_reads(answers: _Answers) -> None:
    """However many files there are, so there is nothing to ask about."""
    window = "[options.default]\ncontext_window = 1000"
    _configure("confirm_above_tokens = 2000", HERE, window)
    for number in range(9):
        Path(f"m{number}.py").write_text("y = 1\n")
    assert _run("repo-analysis", answer="n\n").exit_code == 0


@pytest.mark.parametrize("end", ["the user says no", "nobody is there", "a failure"])
def test_the_summaries_are_kept_if_there_is_no_report(
    server: ScriptedAdapter,
    answers: _Answers,
    monkeypatch: pytest.MonkeyPatch,
    end: str,
) -> None:
    """All of them, as they may be shown to others."""
    is_failure = end == "a failure"
    limit = 50_000 if is_failure else 2000
    _configure(f"confirm_above_tokens = {limit}", HERE)
    answers.near = f"{'word ' * 9000}{KEY}"
    answers.far = refused()
    if end == "the user says no":
        _sit_at_a_terminal(monkeypatch)
    result = _run("repo-analysis", answer="n\n")
    assert result.exit_code == 1
    reasons = {
        "the user says no": "Nothing was sent.",
        "nobody is there": "Above 2,000, devtool asks first.",
        "a failure": "Provider unavailable",
    }
    assert reasons[end] in result.output
    assert f"The summaries of the files are in {SUMMARIES}." in flat(result.output)
    kept = SUMMARIES.read_text()
    assert kept.startswith("### a.py\nword word")
    assert kept.endswith(" [aws_key]")
    assert kept.count("word") == 9000
    assert len(_questions(server)) == is_failure


@pytest.mark.parametrize("is_failure", [True, False])
def test_an_index_has_no_summaries_to_keep(
    answers: _Answers, monkeypatch: pytest.MonkeyPatch, is_failure: bool
) -> None:
    limit = 50_000 if is_failure else 1000
    _configure(f"confirm_above_tokens = {limit}", 'embedding = "near/vectors"')
    assert _run("index").exit_code == 0
    answers.far = refused()
    _sit_at_a_terminal(monkeypatch)
    result = _run("repo-analysis", "--use-rag", answer="n\n")
    assert result.exit_code == 1
    reason = "Provider unavailable" if is_failure else "Nothing was sent."
    assert reason in result.output
    assert "summaries of the files" not in result.output
    assert not SUMMARIES.exists()


def test_a_link_does_not_lead_the_summaries_elsewhere(answers: _Answers) -> None:
    """A repository could come with one."""
    _configure(models=HERE)
    answers.far = refused()
    mine = Path.home() / "mine.txt"
    mine.write_text("important")
    SUMMARIES.parent.mkdir()
    SUMMARIES.symlink_to(mine)
    assert _run("repo-analysis").exit_code == 1
    assert mine.read_text() == "important"
    assert SUMMARIES.read_text() == "### a.py\nA module."


def test_summaries_that_cannot_be_saved_do_not_hide_the_failure(
    answers: _Answers,
) -> None:
    _configure(models=HERE)
    answers.far = refused()
    SUMMARIES.parent.write_text("not a folder")
    result = _run("repo-analysis")
    assert result.exit_code == 1
    assert "Provider unavailable" in result.output
    assert "The summaries of the files could not be saved: " in flat(result.output)


# ── The size that is announced ───────────────────────────────────────────────


def test_each_document_counts_once(server: ScriptedAdapter, answers: _Answers) -> None:
    """Each request has the code, and only its own document."""
    Path("a.py").write_text("x = 1\n" * 100)  # 300 tokens
    for path in DOCUMENTS:
        _write(path, "zeta " * 800)
    in_all = 4 * (300 + 1200) + 4 * 800
    _configure(f"confirm_above_tokens = {in_all - 1}")
    result = _run("docgen", "a.py")
    assert result.exit_code == 1
    assert f"This would send about {in_all:,} tokens to shop/m." in flat(result.output)
    assert _questions(server) == []

    _configure(f"confirm_above_tokens = {in_all}")
    result = _run("docgen", "a.py")
    assert result.exit_code == 0
    assert "☁ coding → shop/m · 18.4 KB in 4 requests · secrets ✓" in result.output
    questions = _questions(server)
    assert [question.count("zeta ") for question in questions] == [800] * 4
    assert [question.count("x = 1") for question in questions] == [100] * 4


def test_a_document_that_cannot_be_read_does_not_count(
    server: ScriptedAdapter, answers: _Answers
) -> None:
    """It gets no request, because it would be lost."""
    _configure()
    old = "Zoé".encode("latin-1")
    _write(DOCUMENTS[0], "Old.")
    _write(DOCUMENTS[1], "")
    DOCUMENTS[1].write_bytes(old)
    result = _run("docgen", "a.py")
    assert result.exit_code == 1
    assert "Error reading docs/howto/a.md" in result.output
    assert "☁ coding → shop/m · 22 B in 3 requests" in result.output
    assert len(_questions(server)) == 3
    assert DOCUMENTS[1].read_bytes() == old


# ── Files that are not text ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    "command",
    [("mock-data",), ("docgen",), ("docgen", "--type", "howto"), ("testgen",)],
)
def test_a_source_in_another_encoding_is_read(
    server: ScriptedAdapter, answers: _Answers, command: tuple[str, ...]
) -> None:
    _configure()
    answers.far = "[]"
    Path("a.py").write_bytes("name = 'Zoé'\n".encode("latin-1"))
    result = _run(*command, "a.py", answer="n\n")
    assert result.exit_code == 0
    assert "Zoé" in _questions(server)[0]


def test_an_old_test_file_in_another_encoding_is_not_lost(
    server: ScriptedAdapter, answers: _Answers
) -> None:
    _configure()
    old = "name = 'Zoé'\n".encode("latin-1")
    Path("test_a.py").write_bytes(old)
    result = _run("testgen", "a.py", answer="y\n\ny\n")
    assert result.exit_code == 1
    assert "Error reading test_a.py: it is not a text in UTF-8." in flat(result.output)
    assert Path("test_a.py").read_bytes() == old
    assert server.sent == []


def test_a_folder_is_not_a_schema(answers: _Answers) -> None:
    _configure()
    result = _run("mock-data", ".")
    assert result.exit_code == 1
    assert "Error reading .: Is a directory." in flat(result.output)
