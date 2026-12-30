"""Tests for the context budget (RFC 028 §7): nothing is sent that the model cannot read."""

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from devtool.interfaces import GenerationOptions
from devtool.services.budget import (
    Budget,
    cut,
    estimate_tokens,
    fit_payload,
    make_budget,
    shorten,
)

from .http_fakes import ScriptedAdapter
from .terminal import flat
from .test_privacy_rules import (  # noqa: F401 - fixtures
    COMMANDS,
    _config,
    _run,
    _script,
    _write,
    indexed,
    repo,
    wide,
)

LONG = 10**9
MARK = "[The rest is left out: it does not fit.]"


@pytest.mark.parametrize(
    ("text", "counted"),
    [
        ("def get_user_name(user_id: int) -> str:\n    return names[user_id]\n", 28),
        ("Reads the settings of the user, and checks that they are right. " * 4, 65),
        ('hash = "sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822c"', 54),
        ("-12.5,307.25,0.75,19\n" * 10, 211),
        ("利用者の設定を読み込み、正しい値かどうかを確認します。" * 4, 60),
        ("Diese Funktion prüft, ob die Einstellungen gültig sind. " * 4, 65),
    ],
    ids=["code", "English", "checksum", "numbers", "Japanese", "German"],
)
def test_the_estimate_is_close_to_what_models_count(text: str, counted: int) -> None:
    """The most that one of Qwen 2.5, Gemma 4 and CodeGemma really needs for it."""
    assert 0.9 * counted <= estimate_tokens(text) <= 1.3 * counted


def test_nothing_takes_no_tokens() -> None:
    assert estimate_tokens("") == 0


def test_a_very_long_text_is_only_counted_in_part() -> None:
    """Four places are enough, and the time does not grow with the text anymore."""
    code, numbers = "word " * 100_000, "1" * 500_000
    exact = 100_000 + 500_000
    assert estimate_tokens(code + numbers) == pytest.approx(exact, rel=0.01)


@pytest.mark.parametrize(
    ("window", "answer", "limit", "expected"),
    [
        # What the settings say counts, unless the model has a smaller window.
        (4096, 512, None, Budget(4096, 3072, "setting")),
        (4096, 512, 2048, Budget(2048, 1280, "model")),
        (4096, 512, 200_000, Budget(4096, 3072, "setting")),
        (4096, 512, 4096, Budget(4096, 3072, "model")),  # a higher setting is no help
        # Without a setting: what the model has, or a careful guess.
        (None, 512, 200_000, Budget(200_000, 198_288, "model")),
        (None, 512, None, Budget(8192, 6656, "assumption")),
        # The answer takes half of the window at most, and a quarter if it has no limit.
        (4096, 9999, None, Budget(4096, 1536, "setting")),
        (4096, None, None, Budget(4096, 2560, "setting")),
        (4096, -1, None, Budget(4096, 2560, "setting")),
    ],
)
def test_how_much_fits(
    window: int | None, answer: int | None, limit: int | None, expected: Budget
) -> None:
    options = GenerationOptions(context_window=window, max_output_tokens=answer)
    assert make_budget(options, lambda: limit, LONG) == expected


def test_what_a_model_can_read_at_least_is_no_limit_for_the_settings() -> None:
    options = GenerationOptions(max_output_tokens=512)
    guess = make_budget(options, lambda: None, LONG, least=128_000)
    assert (guess.window, guess.source) == (128_000, "assumption")
    known = make_budget(options, lambda: 64_000, LONG, least=128_000)
    assert (known.window, known.source) == (64_000, "model")
    larger = GenerationOptions(max_output_tokens=512, context_window=400_000)
    chosen = make_budget(larger, lambda: None, LONG, least=128_000)
    assert (chosen.window, chosen.source) == (400_000, "setting")


@pytest.mark.parametrize(
    ("window", "own_server", "short"),
    [
        (None, False, 6656),
        (None, True, 3072),  # it may be set up for less than usual
        (20_000, True, 6656),
    ],
)
def test_the_server_is_only_asked_about_a_long_text(
    window: int | None, own_server: bool, short: int
) -> None:
    def ask() -> int:
        raise AssertionError("asked")

    options = GenerationOptions(max_output_tokens=512, context_window=window)
    assert make_budget(options, ask, short, own_server=own_server).room == short
    with pytest.raises(AssertionError):
        make_budget(options, ask, short + 1, own_server=own_server)


def test_a_text_is_shortened_with_a_mark() -> None:
    assert shorten("word " * 100, 100) == "word " * 100
    short = shorten("word " * 101, 100)
    assert estimate_tokens(short) == 100
    assert short.startswith("word word") and short.endswith(MARK)


def test_a_cut_never_goes_through_a_secret() -> None:
    """The rest of a key would not look like one anymore, so nothing could stop it."""
    secret = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYzEXAMPLEKE"
    before = "x = 1\n" * 20
    text = f"{before}aws_secret_access_key = {secret}\n" + "y = 2\n" * 200
    for length in range(len(before), len(before) + 100):
        start = cut(text, length)
        assert len(start) <= length and text.startswith(start)
        assert secret in start or "wJalr" not in start
    for tokens in range(60, 140):
        start = shorten(text, tokens)
        assert secret in start or "wJalr" not in start
        assert start.endswith("it does not fit.]")
    assert cut(text, len(text)) == text


def test_a_dense_start_counts_as_what_it_is() -> None:
    """In a diff, package-lock.json comes before the code."""
    text = "0123456789" * 100 + "word " * 10_000
    short = shorten(text, 1100)
    assert estimate_tokens(short) == 1100
    assert 1000 + 50 * 5 < len(short) < 1000 + 100 * 5 + len(MARK)


@pytest.mark.parametrize("tokens", [-5, 0, 3])
def test_without_any_room_only_the_mark_is_left(tokens: int) -> None:
    assert shorten("word " * 100, tokens).strip() == f"... {MARK}"


@pytest.mark.parametrize(
    ("lengths", "expected"),
    [
        ((400, 300, 300), [400, 300, 300]),
        ((900, 100), [900, 100]),
        ((2000, 100), [900, 100]),  # a short one stays whole
        ((2000, 2000), [750, 250]),
        ((100, 2000), [100, 900]),  # what the first one leaves
        ((2000, 2000, 2000), [500, 250, 250]),
        ((100, 2000, 100), [100, 800, 100]),
        ((2000,), [1000]),
    ],
)
def test_the_first_text_gets_the_most_room(
    lengths: tuple[int, ...], expected: list[int]
) -> None:
    fitting = fit_payload(["word " * length for length in lengths], 1000)
    assert [estimate_tokens(text) for text in fitting] == expected


# ── The commands ─────────────────────────────────────────────────────────────

SMALL = "".join(
    f"[options.{purpose}]\ncontext_window = 3000\nmax_output_tokens = 500\n"
    for purpose in ("fast", "default", "coding", "review")
)


def _list_payloads(server: ScriptedAdapter) -> list[dict[str, Any]]:
    """Return what the model on the other machine got, without questions about it."""
    return [
        json.loads(request.body)
        for request, _ in server.sent
        if request.body and str(request.url).startswith("https://")
    ]


@pytest.mark.parametrize("name", COMMANDS)
def test_no_command_sends_more_than_the_model_can_read(
    indexed: ScriptedAdapter,  # noqa: F811
    user_file: Path,
    repo: Path,  # noqa: F811
    name: str,
) -> None:
    arguments, purposes = COMMANDS[name]
    user_file.write_text(_config() + SMALL)
    _script(indexed)
    body = '    return "' + 480 * "x" + '"\n'
    large = "".join(f"def canary_{number}():\n{body}" for number in range(40))
    _write(large)
    if arguments[0] == "ask":
        assert _run("index").exit_code == 0
        arguments = (*arguments, "--top-k", "20", "--threshold", "2")
    indexed.sent = []
    result = _run(*arguments)
    assert "Traceback" not in result.output
    sent = _list_payloads(indexed)
    assert len(sent) == len(purposes)
    for payload in sent:
        texts = [message["content"] for message in payload["messages"]]
        assert sum(map(estimate_tokens, texts)) <= 3000 - 500
    assert any(MARK in str(payload) for payload in sent), result.output
    printed = flat(result.output)
    assert "because of a context window of 3,000 tokens" in printed
    assert f"raise context_window under [options.{purposes[0]}]" in printed


@pytest.mark.parametrize(
    ("arguments", "document"),
    [
        (("docgen", "a.py", "--type", "reference"), "docs/reference/a.md"),
        (("docgen", "a.py"), "docs/explanation/a.md"),
        (("testgen", "a.py"), "test_a.py"),
    ],
)
def test_a_document_is_updated_as_a_whole_or_not_at_all(
    repo: Path,  # noqa: F811
    server: ScriptedAdapter,
    user_file: Path,
    arguments: tuple[str, ...],
    document: str,
) -> None:
    """Rewritten from its start only, it would lose the rest."""
    user_file.write_text(_config() + SMALL)
    path = repo / document
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("old words\n" * 800)
    _script(server)
    result = _run(*arguments, answer="y\n\n")
    assert result.exit_code == 1
    assert f"{document} is too long to be rewritten as a whole" in flat(result.output)
    assert _list_payloads(server) == []
    assert path.read_text() == "old words\n" * 800

    path.write_text("old words\n" * 500)  # the code is shortened instead
    (repo / "a.py").write_text("x = 1\n" * 1000)
    result = _run(*arguments, answer="n\n")
    assert "does not fit" in flat(result.output)
    assert max(str(sent).count("old words") for sent in _list_payloads(server)) == 500


def test_one_file_with_a_long_test_does_not_stop_the_others(
    repo: Path, server: ScriptedAdapter, user_file: Path  # noqa: F811
) -> None:
    user_file.write_text(_config() + SMALL)
    (repo / "test_a.py").write_text("old words\n" * 800)
    (repo / "b.py").write_text("x = 1\n")
    subprocess.run(["git", "add", "b.py"], check=True)
    _script(server)
    result = _run("testgen")
    assert result.exit_code == 1
    assert "test_a.py is too long" in flat(result.output)
    assert len(_list_payloads(server)) == 1
