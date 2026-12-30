"""Tests for devtool.services.diagnosis — what the checks of the commands mean."""

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from devtool.config import Config, ProviderConfig, load_config
from devtool.config.model import PrivacyConfig, PrivacyFlags
from devtool.errors import (
    AuthenticationError,
    CloudConsentRequired,
    ConfigError,
    DevtoolError,
    InvalidRequestError,
    ModelNotFoundError,
    PolicyError,
    ProviderResponseError,
    ProviderUnavailable,
)
from devtool.interfaces import GenerationOptions, ModelInfo
from devtool.services.diagnosis import (
    Finding,
    check_consent,
    check_contact,
    is_missing,
    judge_failure,
    judge_indexes,
    judge_memory,
    judge_models,
    judge_privacy,
    judge_protection,
)
from devtool.services.routing import Route
from devtool.utils.index_files import Manifest, StoredIndex
from devtool.utils.providers.catalog import ListedModel

OLLAMA = ProviderConfig(
    "ollama", "ollama", "http://localhost:11434", models={"default": "m:120b-cloud"}
)
BOX = ProviderConfig("box", "openai_compat", "http://10.0.0.5:8000/v1")
SHOP = ProviderConfig("shop", "openai_compat", "https://api.shop.example/v1")
MODEL = ModelInfo("ollama", "ollama", "nomic-embed-text", "local", "local")


def _route(purpose: str, model: str, provider: ProviderConfig = OLLAMA) -> Route:
    return Route(purpose, provider, model, GenerationOptions(), "config")


# ── May it be used ───────────────────────────────────────────────────────────


def test_a_provider_in_the_cloud_needs_consent_for_code_but_not_for_its_list() -> None:
    config = Config()
    with pytest.raises(CloudConsentRequired, match="shop/<model> is in the cloud"):
        check_consent(SHOP, config)
    check_contact(SHOP, config)
    check_consent(BOX, config)
    check_consent(SHOP, replace(config, privacy=PrivacyConfig(allow_cloud=True)))


def test_this_is_about_the_provider_and_not_about_one_of_its_models() -> None:
    """Its default model runs in the cloud, but others run here."""
    check_consent(OLLAMA, Config())


def test_nothing_is_asked_elsewhere_if_only_this_machine_is_allowed() -> None:
    config = Config(privacy=PrivacyFlags(local_only=True).apply(PrivacyConfig()))
    for provider in (BOX, SHOP):
        with pytest.raises(PolicyError, match="which --local-only does not allow"):
            check_contact(provider, config)
    check_contact(OLLAMA, config)


# ── The models of a provider ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    "error", [InvalidRequestError, ModelNotFoundError, ProviderResponseError]
)
def test_a_provider_without_a_list_may_still_work(error: type[DevtoolError]) -> None:
    text = "box does not tell which models it has: HTTP 404."
    finding = judge_failure(BOX, error("HTTP 404.", hint="Check the address."))
    assert finding == Finding("doubtful", text, "Check the address.")


@pytest.mark.parametrize(
    "error", [ProviderUnavailable, AuthenticationError, ConfigError, PolicyError]
)
def test_other_failures_are_reported_as_they_are(error: type[DevtoolError]) -> None:
    finding = judge_failure(BOX, error("No answer.", hint="Start it."))
    assert finding == Finding("wrong", "box: No answer.", "Start it.")


@pytest.mark.parametrize(
    "name, message, text",
    [
        ("box", "No answer.", "box: No answer."),
        ("box", "boxes are full.", "box: boxes are full."),
        ("box", "box needs a key.", "box needs a key."),
        ("box", "box/m is in the cloud.", "box/m is in the cloud."),
        ("", "No answer.", "No answer."),
    ],
)
def test_a_failure_names_its_provider_once(name: str, message: str, text: str) -> None:
    error = DevtoolError(message, provider_name=name, hint="Try again.")
    assert Finding.from_error(error) == Finding("wrong", text, "Try again.")


def test_each_model_is_judged_once_with_all_that_needs_it() -> None:
    routes = [_route("default", "Gemma4"), _route("fast", "q"), _route("review", "q")]
    models = [ListedModel("gemma4:latest"), ListedModel("q:8b")]
    assert judge_models(routes, models) == [
        Finding("good", "ollama has gemma4:latest (default)."),
        Finding(
            "wrong",
            "ollama does not have q (fast, review).",
            "Run `ollama pull q`. Did you mean q:8b?",
        ),
    ]
    assert [is_missing(route, models) for route in routes] == [False, True, True]


@pytest.mark.parametrize(
    "provider, model, who",
    [
        (ProviderConfig("plan", "claude_code"), "default", "Claude Code"),
        (BOX, "default_model", "box"),
    ],
)
def test_a_provider_that_chooses_the_model_needs_no_list(
    provider: ProviderConfig, model: str, who: str
) -> None:
    """Such a name is in no list, which is no reason for a warning."""
    routes = [_route("fast", model, provider), _route("review", model, provider)]
    for models in ([], [ListedModel("a")]):
        text = f"{who} chooses the model itself (fast, review)."
        assert judge_models(routes, models) == [Finding("good", text)]


def test_a_list_does_not_have_to_be_complete() -> None:
    """A router in the cloud runs more models than it lists."""
    route, models = _route("default", "org/model", BOX), [ListedModel("org/model-2")]
    assert not is_missing(route, models)
    [finding] = judge_models([route], models)
    assert finding.mark == "doubtful"
    assert finding.advice.startswith("Did you mean org/model-2? Not every server")
    [finding] = judge_models([route], [])
    assert finding.advice.startswith("Not every server")


# ── Memory ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("size, mark", [(12, "good"), (13, "doubtful")])
def test_a_model_must_leave_some_memory_to_others(size: int, mark: str) -> None:
    finding = judge_memory(ListedModel("m", size * 2**30), 16 * 2**30)
    text = f"m takes {size}.0 GiB of the 16.0 GiB of memory of this machine."
    assert (finding.mark, finding.text) == (mark, text)
    assert bool(finding.advice) is (mark == "doubtful")


# ── Privacy ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text, who",
    [
        ("[privacy]\nallow_cloud = true", "~/.devtool.toml allows it"),
        ('[privacy]\nmode = "cloud-allowed"', "~/.devtool.toml allows it"),
    ],
)
def test_the_consent_names_its_file(user_file: Path, text: str, who: str) -> None:
    user_file.write_text(text)
    sentence = f"Your code may go to the cloud: {who}."
    assert judge_privacy(load_config()).text == sentence


def test_the_consent_can_be_for_one_run(user_file: Path) -> None:
    user_file.write_text("[privacy]\nallow_cloud = false")
    config = load_config()
    privacy = PrivacyFlags(allow_cloud=True).apply(config.privacy)
    text = judge_privacy(replace(config, privacy=privacy)).text
    assert text == "Your code may go to the cloud: --allow-cloud allows it."


@pytest.mark.parametrize(
    "privacy, end",
    [
        (PrivacyConfig(), "but not to the cloud: you have not allowed it."),
        (
            PrivacyConfig(allow_cloud=True, cloud_forbidden_by="./.devtool.toml"),
            "but not to the cloud: ./.devtool.toml forbids it.",
        ),
        (
            PrivacyConfig(allow_cloud=True, local_only_by="DEVTOOL_LOCAL_ONLY"),
            "stays on this machine: DEVTOOL_LOCAL_ONLY says so.",
        ),
    ],
)
def test_what_forbids_the_cloud_is_named(privacy: PrivacyConfig, end: str) -> None:
    finding = judge_privacy(Config(privacy=privacy))
    assert finding.mark == "good"
    assert finding.text.endswith(end)


@pytest.mark.parametrize(
    "changes, sentence",
    [
        (
            {},
            "For other machines, devtool does not send a text with a secret in it, and "
            "asks you above 50,000 tokens.",
        ),
        (
            {"scan_secrets": "redact", "anonymize": True, "confirm_above_tokens": 9},
            "For other machines, devtool removes the secrets from a text, replaces names "
            "and addresses, and asks you above 9 tokens.",
        ),
    ],
)
def test_what_happens_to_a_text_is_told(changes: Any, sentence: str) -> None:
    findings = [*judge_protection(Config(privacy=PrivacyConfig(**changes)), "~/log")]
    assert findings == [
        Finding("good", sentence),
        Finding("good", "What goes to another machine is listed in ~/log."),
    ]


def test_a_missing_log_is_doubtful() -> None:
    config = Config(privacy=PrivacyConfig(audit_log=False))
    assert [f.mark for f in judge_protection(config, "~/log")] == ["good", "doubtful"]


def test_nothing_is_told_about_what_cannot_leave() -> None:
    config = Config(privacy=PrivacyConfig(local_only_by="./.devtool.toml"))
    assert [*judge_protection(config, "~/log")] == []


# ── The index of a folder ────────────────────────────────────────────────────


def _index(model: str | None, backend: str = "faiss") -> StoredIndex:
    updated = datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc)
    if model is None:
        return StoredIndex(Path("x"), updated, backend, None)
    manifest = Manifest("ollama", "ollama", model, 8, backend, "l2", 1, chunks=3)
    return StoredIndex(Path("x"), updated, backend, manifest)


@pytest.mark.parametrize(
    "indexes, mark, text",
    [
        ([], "good", "This folder has no index."),
        (
            [_index("other"), _index("nomic-embed-text:latest")],
            "good",
            "This folder has an index of ollama/nomic-embed-text:latest, from 2026-01-",
        ),
        ([_index(None)], "doubtful", "The index of this folder cannot be used: old."),
        (
            [_index("other"), _index("nomic-embed-text", "linear")],
            "doubtful",
            "This folder has an index of ollama/other:latest (faiss) and of "
            "ollama/nomic-embed-text:latest (linear), but none of "
            "ollama/nomic-embed-text (faiss).",
        ),
    ],
)
def test_an_index_must_fit_the_model(
    monkeypatch: pytest.MonkeyPatch, indexes: list[StoredIndex], mark: str, text: str
) -> None:
    monkeypatch.setattr(
        StoredIndex, "find_problem", lambda index: "" if index.manifest else "old"
    )
    finding = judge_indexes(indexes, MODEL, "faiss")
    assert finding.mark == mark
    assert finding.text.startswith(text)
    is_fine = "has an index of" in text and mark == "good"
    assert ("`devtool index`" in finding.advice) is not is_fine
