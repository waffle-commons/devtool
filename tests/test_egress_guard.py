"""Tests for devtool.services.egress_guard — what may leave this machine, and how."""

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from devtool import container, prompts
from devtool.config.model import PrivacyConfig
from devtool.errors import (
    CloudConsentRequired,
    ConfirmationRequired,
    ContextLengthExceededError,
    PlaceholderError,
    PolicyError,
    SecretsDetectedError,
)
from devtool.interfaces import ChatRequest, IEmbeddingModel, Message
from devtool.services.budget import estimate_tokens
from devtool.services.egress_guard import (
    EgressGuard,
    GuardedEmbeddingModel,
    GuardedLanguageModel,
)
from devtool.utils.anonymizer import Anonymizer
from devtool.utils.secrets_scanner import SecretsScanner

from .llm_fakes import FakeLanguageModel

KEY = "AKIAIOSFODNN7EXAMPLE"
CODE = f'x = 1\nkey = "{KEY}"\n'


def _guard(
    *, confirmed: bool = False, ignored: Iterable[str] = (), **rules: Any
) -> EgressGuard:
    return EgressGuard(
        PrivacyConfig(**rules),
        SecretsScanner(ignored),
        Anonymizer(ignored=ignored),
        is_confirmed=lambda: confirmed,
    )


def _allow() -> None:
    pass


# ── Secrets ──────────────────────────────────────────────────────────────────


def test_a_secret_stops_everything() -> None:
    with pytest.raises(SecretsDetectedError) as caught:
        _guard().screen({"the diff": CODE, "the context": "fine"}, "shop/x")
    assert caught.value.message == (
        "Nothing was sent to shop/x, because this looks like a secret: aws_key in line 2 "
        "of the diff."
    )
    assert KEY not in caught.value.message + caught.value.hint
    assert "~/.devtool-ignore-secrets" in caught.value.hint
    assert 'scan_secrets = "redact"' in caught.value.hint
    assert "of the project" not in caught.value.hint


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be"])
def test_a_secret_with_zeros_in_between(encoding: str) -> None:
    """A file in UTF-16 that is read as UTF-8. A model can still read it."""
    text = CODE.encode(encoding).decode("utf-8")
    assert KEY not in text
    with pytest.raises(SecretsDetectedError, match="aws_key in line 2 of the code"):
        _guard().screen({"the code": text}, "shop/x")
    outgoing = _guard(scan_secrets="redact").screen({"the code": text}, "shop/x")
    assert outgoing.texts["the code"] == CODE.replace(KEY, "[aws_key]")
    assert _guard().clean(text) == CODE.replace(KEY, "[aws_key]")


def test_parts_of_a_file_are_checked_with_all_of_it() -> None:
    parts = [CODE[:-8], CODE[-16:], "x = 1"]
    assert not any(SecretsScanner([]).scan(part) for part in parts)
    clean = ['x = 1\nkey = "[aws_key]', '[aws_key]"\n', "x = 1"]
    assert _guard().clean_parts(CODE, parts) == clean
    assert _guard(scan_secrets="redact").screen_parts("a.py", CODE, parts) == clean
    with pytest.raises(SecretsDetectedError) as caught:
        _guard().screen_parts("a.py", CODE, parts)
    assert caught.value.message == (
        "Nothing was sent, because this looks like a secret: aws_key in line 2 of a.py."
    )
    assert _guard().screen_parts("a.py", CODE, parts[2:]) == ["x = 1"]


def test_many_secrets_are_not_all_listed() -> None:
    with pytest.raises(SecretsDetectedError) as caught:
        _guard().screen({"the diff": CODE * 8}, "shop/x")
    assert caught.value.message.count("aws_key") == 5
    assert caught.value.message.endswith(" and 3 more.")


def test_a_secret_can_be_left_out() -> None:
    outgoing = _guard(scan_secrets="redact").screen({"the diff": CODE}, "shop/x")
    assert outgoing.texts == {"the diff": 'x = 1\nkey = "[aws_key]"\n'}
    assert outgoing.secrets == 1


def test_nothing_is_left_out_of_what_must_stay_as_it_is() -> None:
    """The patches of ``--fix`` would replace the key by its placeholder."""
    with pytest.raises(SecretsDetectedError) as caught:
        _guard(scan_secrets="redact").screen({"the diff": CODE}, "s/x", exact=True)
    assert "redact" not in caught.value.hint


def test_what_the_user_calls_harmless_may_leave() -> None:
    outgoing = _guard(ignored=["EXAMPLE$"]).screen({"the diff": CODE}, "shop/x")
    assert outgoing.texts == {"the diff": CODE}
    assert outgoing.secrets == 0


def test_a_project_cannot_say_what_is_harmless(user_file: Path, project: Path) -> None:
    """Its own list counts for ``commit``, but not for what leaves this machine."""
    (project / ".devtool-ignore-secrets").write_text(".\n")
    with pytest.raises(SecretsDetectedError, match="aws_key") as caught:
        container.get_egress_guard().screen({"the diff": CODE}, "shop/x")
    assert "The one of the project does not count" in caught.value.hint
    user_file.with_name(".devtool-ignore-secrets").write_text("\nEXAMPLE$\n")
    container.reset()
    assert not container.get_egress_guard().screen({"it": CODE}, "shop/x").secrets


def test_no_prompt_of_devtool_looks_like_a_secret() -> None:
    texts = [
        *prompts.commit_prompt("x"),
        *prompts.pre_review_prompt("x", rag_context="y", fix_mode=True),
        *prompts.sec_audit_prompt("x", rag_context="y", fix_mode=True),
        *prompts.identify_external_calls_prompt("x"),
        *prompts.docgen_prompt("x", "reference", "Python", "y", "z"),
        *prompts.gen_test_prompt("x", "Python", "pytest", "y", "z"),
        *prompts.summarize_file_prompt("x"),
        *prompts.repo_architect_prompt("x", "y"),
        *prompts.rag_ask_prompt("x", "y"),
        prompts.MOCK_DATA_SYSTEM_PROMPT,
    ]
    guard = _guard(anonymize=True)
    named = {str(number): text for number, text in enumerate(texts)}
    assert guard.screen(named, "shop/x").texts == named


# ── Names and addresses ──────────────────────────────────────────────────────


def test_names_are_replaced_the_same_way_every_time() -> None:
    guard = _guard(anonymize=True)
    texts = {"a": "mail bob@acme.com", "b": 'see "https://acme.com" or bob@acme.com'}
    outgoing = guard.screen(texts, "shop/x")
    assert outgoing.anonymized
    assert outgoing.texts == {
        "a": "mail [EMAIL_1]",
        "b": 'see "[DOMAIN_1]" or [EMAIL_1]',
    }
    assert guard.screen({"c": "bob@acme.com"}, "shop/x").texts == {"c": "[EMAIL_1]"}
    assert _guard().screen(texts, "shop/x").texts == texts


# ── Files that a model updates ───────────────────────────────────────────────


def test_a_file_is_not_updated_if_something_in_it_is_replaced() -> None:
    files = {"a.md": "mail bob@acme.com", "b.md": CODE, "c.md": "fine", "d.md": None}
    refused = _guard(anonymize=True, scan_secrets="redact").find_changes(files, "s/x")
    assert [*refused] == ["a.md", "b.md"]
    assert all(isinstance(error, PlaceholderError) for error in refused.values())
    names, secret = refused.values()
    assert names.message == (
        "s/x cannot update a.md: it would not see the names and addresses in it, and "
        "write placeholders into your file."
    )
    assert "on this machine, or leave out --anonymize" in names.hint
    assert "b.md: it would not see what looks like a secret (aws_key in line 2)" in (
        secret.message
    )
    assert KEY not in secret.message + secret.hint
    assert "remove it from the file" in secret.hint
    assert "~/.devtool-ignore-secrets" in secret.hint
    assert not _guard().find_changes({"a.md": "mail bob@acme.com"}, "s/x")


def test_a_secret_in_a_file_stops_everything_if_the_rules_say_so() -> None:
    with pytest.raises(SecretsDetectedError, match="aws_key in line 2 of b.md"):
        _guard().find_changes({"a.md": "fine", "b.md": CODE}, "s/x")


# ── Size ─────────────────────────────────────────────────────────────────────


def test_a_large_text_needs_a_confirmation() -> None:
    guard = _guard(confirm_above_tokens=100)
    small = guard.screen({"a": "word " * 100}, "shop/x")
    assert (small.size, small.tokens) == (500, 100)
    guard.refuse_unconfirmed(small, "shop/x")
    assert guard.needs_confirmation(replace(small, added=1))
    large = guard.screen({"a": "word " * 100, "b": "é"}, "shop/x")
    assert large.size == 502
    with pytest.raises(ConfirmationRequired) as caught:
        guard.refuse_unconfirmed(large, "shop/x")
    assert "about 101 tokens to shop/x. Above 100, devtool asks" in caught.value.message
    assert "--yes" in caught.value.hint
    sure = _guard(confirm_above_tokens=100, confirmed=True)
    sure.refuse_unconfirmed(large, "shop/x")
    assert not sure.needs_confirmation(replace(large, added=1000))


def test_what_is_sent_several_times_counts_several_times() -> None:
    guard = _guard(confirm_above_tokens=100)
    outgoing = guard.screen({"a": "word " * 30}, "shop/x", requests=4)
    assert outgoing.tokens == 4 * estimate_tokens("word " * 30)
    assert guard.needs_confirmation(outgoing)
    twice = guard.screen({"a": "word " * 10}, "shop/x", requests=2)
    assert twice.size == 100
    assert not guard.needs_confirmation(replace(twice, added=40))
    assert guard.needs_confirmation(replace(twice, added=41))


def test_what_only_one_request_has_counts_once() -> None:
    """The question shows the same number that is compared with the limit."""
    guard = _guard(confirm_above_tokens=100)
    texts = {"code": "word " * 10, "one": "word " * 20, "two": "word " * 15}
    screened = guard.screen(texts, "shop/x", requests=4)
    outgoing = replace(screened, once=frozenset({"one", "two"}), added=5)
    assert outgoing.size == 5 * (4 * 10 + 20 + 15)
    assert outgoing.tokens == 4 * (10 + 5) + 20 + 15
    assert not guard.needs_confirmation(outgoing)
    more = replace(outgoing, added=7)
    assert guard.needs_confirmation(more)
    assert "about 103 tokens" in guard.ask_for_consent(more, "shop/x").message


# ── In front of a model ──────────────────────────────────────────────────────


def _request(*contents: str, system: str = "rules") -> ChatRequest:
    return ChatRequest(system, tuple(Message("user", text) for text in contents))


def test_a_model_gets_the_request_as_it_may_be_sent() -> None:
    inner = FakeLanguageModel("m")
    guard = _guard(scan_secrets="redact")
    model = GuardedLanguageModel(inner, lambda: guard, "shop/m", _allow)
    assert model.info is inner.info
    assert model.complete(_request("a", CODE, "")).text == "ok"
    assert [event.text for event in model.stream_events(_request(system=CODE))]
    first, second = inner.requests
    assert first == _request("a", 'x = 1\nkey = "[aws_key]"\n', "")
    assert second.system == 'x = 1\nkey = "[aws_key]"\n'


@pytest.mark.parametrize("ask", ["complete", "stream_events", "generate", "stream"])
def test_a_refused_request_never_reaches_the_model(ask: str) -> None:
    """The refusal comes before the first event, so before any live display."""
    inner = FakeLanguageModel("m")
    model = GuardedLanguageModel(inner, _guard, "shop/m", _allow)
    with pytest.raises(SecretsDetectedError, match="line 2 of message 1"):
        if ask in ("complete", "stream_events"):
            getattr(model, ask)(_request(CODE))
        else:
            list(getattr(model, ask)(CODE, "rules"))
    with pytest.raises(SecretsDetectedError, match="the instructions"):
        model.complete(_request("a", system=CODE))
    guard = _guard(confirm_above_tokens=1)
    model = GuardedLanguageModel(inner, lambda: guard, "shop/m", _allow)
    with pytest.raises(ConfirmationRequired):
        model.stream_events(_request("a long question"))
    assert inner.requests == []


def test_the_rules_are_checked_for_every_request() -> None:
    """A command can learn about stricter rules after it got its model."""
    inner = FakeLanguageModel("m")
    refusals: list[PolicyError] = []

    def check() -> None:
        if refusals:
            raise refusals[0]

    model = GuardedLanguageModel(inner, _guard, "shop/m", check)
    model.complete(_request("a"))
    refusals.append(CloudConsentRequired("no"))
    with pytest.raises(CloudConsentRequired):
        model.complete(_request("a"))
    assert len(inner.requests) == 1


class _Embedder(IEmbeddingModel):
    def __init__(self) -> None:
        self.info = FakeLanguageModel("m").info
        self.texts: list[str] = []

    def embed(self, text: str) -> list[float]:
        self.texts.append(text)
        return [1.0]


def test_an_embedding_never_contains_a_secret() -> None:
    """To refuse would make it impossible to index a repository with one test key."""
    inner = _Embedder()
    model = GuardedEmbeddingModel(inner, _guard, _allow)
    assert model.info is inner.info
    assert model.embed(CODE) == [1.0]
    assert model.embed_batch(["a", CODE]) == [[1.0], [1.0]]
    clean = 'x = 1\nkey = "[aws_key]"\n'
    assert inner.texts == [clean, "a", clean]

    def refuse() -> None:
        raise PolicyError("no")

    model = GuardedEmbeddingModel(inner, _guard, refuse)
    for ask in (
        lambda: model.embed("a"),
        lambda: model.embed_batch(["a"]),
        lambda: model.embed_start("a"),
    ):
        with pytest.raises(PolicyError):
            ask()
    assert len(inner.texts) == 3


def test_a_text_is_cleaned_before_it_is_shortened() -> None:
    """Half of a key does not look like a key, so it would be sent."""

    class Small(_Embedder):
        def embed(self, text: str) -> list[float]:
            super().embed(text)
            if len(text) > 150:
                raise ContextLengthExceededError("too long")
            return [1.0]

    inner = Small()
    model = GuardedEmbeddingModel(inner, _guard, _allow)
    around = 150 - len(KEY) // 2
    text = "a" * around + f" {KEY} " + "b" * around
    assert model.embed_start(text) == ([1.0], True)
    assert model.embed_start("short") == ([1.0], False)
    assert len(inner.texts) == 3
    assert KEY not in text[: len(text) // 2]  # but the first half of it is
    assert not [sent for sent in inner.texts if KEY[:6] in sent]
