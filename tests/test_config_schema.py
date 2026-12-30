"""Tests for the settings a config file may contain, and for finding a wrong one."""

import tomllib
from urllib.parse import unquote, urlsplit

import pytest
import requests
from urllib3.util import parse_url

from devtool.config.schema import (
    SCHEMA,
    find_line,
    find_problems,
    format_path,
    is_address,
)

LAYOUT = '''\
schema_version = 2

[routing]
default_provider = "gpu"   # a comment

[ providers . gpu ]
"base_url" = "http://gpu:8000"
models = { default = "x", review = "y" }

[providers.'my server']
note = """
[models]
review = "not a setting"
"""
type = "ollama"

[models]
review.provider = "gpu"
review.model = "big"

[model_options."gpu/x"]
context_window = 1
'''


@pytest.mark.parametrize(
    ("path", "line"),
    [
        (("schema_version",), 1),
        (("routing",), 3),
        (("routing", "default_provider"), 4),
        (("providers", "gpu"), 6),
        (("providers", "gpu", "base_url"), 7),
        (("providers", "gpu", "models", "review"), 8),
        (("providers", "my server", "type"), 15),
        (("models", "review", "model"), 19),
        (("model_options", "gpu/x", "context_window"), 22),
        (("providers", "gpu", "missing"), 6),
        (("missing",), None),
    ],
)
def test_find_line(path: tuple[str, ...], line: int | None) -> None:
    tomllib.loads(LAYOUT)  # the layouts above are valid
    assert find_line(LAYOUT, path) == line


def _problems(text: str) -> list[tuple[str, str]]:
    found = find_problems(tomllib.loads(text), SCHEMA)
    return [(format_path(problem.path), problem.message) for problem in found]


@pytest.mark.parametrize(
    ("text", "path", "message"),
    [
        ("schema_version = 3", "schema_version", "It must be 2."),
        ("models = 1", "models", "It must be a table."),
        ("[modles]", "modles", "no such setting. Did you mean models?"),
        ("[models]\nreviews = 'x'", "models.reviews", "Did you mean review?"),
        ("[models]\nreview = 1", "models.review", "It must be a model such as"),
        ("[models]\nreview = ''", "models.review", "It must be a model"),
        ("[models]\nreview = {model = 'x'}", "models.review", "It must be a model"),
        ('[models]\nreview = "\\u001b[2J"', "models.review", "It must be a model"),
        ("[providers.x]\ntype = 'olama'", "providers.x.type", '"ollama" or'),
        ("[providers.x]\nbase_url = 'gpu:80'", "providers.x.base_url", "an address"),
        ("[providers.x]\nbase_url = 'http://h:p'", "providers.x.base_url", "address"),
        (
            "[providers.x]\nbase_url = 'https://api.\u043epenai.com/v1'",
            "providers.x.base_url",
            "in plain letters",
        ),
        (
            "[providers.x]\nbase_url = 'http://h/v1?a=b'",
            "providers.x.base_url",
            'without "?"',
        ),
        ("[providers.x]\nbase_url = 'ENV:A B'", "providers.x.base_url", "address"),
        ("[providers.x]\napi_key = 'CMD:pass'", "providers.x.api_key", "never run"),
        ("[providers.x]\napi_key = 'ENV:'", "providers.x.api_key", "a reference"),
        ("[providers.x]\napi_key = 'KEYCHAIN:a'", "providers.x.api_key", "reference"),
        ("[providers.x]\nmodels = {review = {}}", "providers.x.models.review", "text"),
        ("[providers.x]\nengine = 'torch'", "providers.x.engine", '"fastembed"'),
        ("[providers.x]\nrevision = 'main'", "providers.x.revision", "full hash"),
        ("[providers.x]\nrevision = 'aa8f8b0'", "providers.x.revision", "full hash"),
        ("[providers.x]\nauth_header = 'a b'", "providers.x.auth_header", "name of"),
        ("[providers.x]\nauth_scheme = 1", "providers.x.auth_scheme", 'or "" for none'),
        (
            "[providers.x]\nextra_headers = {A = 'CMD:pass'}",
            "providers.x.extra_headers.A",
            "never run",
        ),
        ("[providers.x]\nsupports = ['tools']", "providers.x.supports", "a list with"),
        (
            "[providers.x]\nsupports = 'stream_options'",
            "providers.x.supports",
            "a list",
        ),
        ("[providers.'a b']\nx = 1", 'providers."a b".x', "no such setting"),
        (
            "[options.fast]\ncontext_window = 0",
            "options.fast.context_window",
            "above 0",
        ),
        ("[options.fast]\ncontext_window = true", "options.fast.context_window", "0"),
        (
            "[options.fast]\nmax_output_tokens = 0",
            "options.fast.max_output_tokens",
            "-1",
        ),
        ("[options.fast]\ntemperature = 3", "options.fast.temperature", "from 0 to 2"),
        ("[options.embedding]", "options.embedding", "no such setting"),
        ("[general]\nrequest_timeout = inf", "general.request_timeout", "seconds"),
        ("[general]\nrequest_timeout = 1e9", "general.request_timeout", "seconds"),
        ("[general]\nshow_thoughts = 'no'", "general.show_thoughts", "true or false"),
        ("[privacy]\nmode = 'local'", "privacy.mode", '"local-only" or'),
        ("[rag]\nindex_backend = 'chroma'", "rag.index_backend", '"faiss" or "linear"'),
    ],
)
def test_wrong_settings_are_named(text: str, path: str, message: str) -> None:
    [(found, said)] = _problems(text)
    assert found == path
    assert message in said


def test_every_problem_is_listed_at_once() -> None:
    assert len(_problems("[models]\na = 1\n[rag]\nb = 2\n")) == 2


def test_the_full_example_of_the_rfc_is_valid() -> None:
    """It names types and settings that only later versions use."""
    text = """
schema_version = 2
[routing]
default_provider = "ollama"
profile = "hybrid"
[privacy]
mode = "local-first"
allow_cloud = true
scan_secrets = "block"
audit_log = true
confirm_above_tokens = 50000
[providers.ollama]
type = "ollama"
base_url = "http://localhost:11434"
keep_alive = "10m"
models = { default = "gemma3n:e4b", embedding = "nomic-embed-text:latest" }
[providers.llamacpp]
type = "openai_compat"
preset = "llamacpp"
models = { default = "default" }
[providers.claude]
type = "anthropic"
api_key = "ENV:ANTHROPIC_API_KEY"
models = { default = "claude-sonnet-5-5" }
[providers.claude-sub]
type = "claude_code"
binary = "claude"
accept_terms = true
[profiles.hybrid]
default = "sonnet"
[aliases]
sonnet = "claude/claude-sonnet-5-5"
[options.review]
max_output_tokens = 8192
reasoning = "medium"
[model_options."ollama/gemma3n:e4b"]
context_window = 32768
"""
    assert _problems(text) == []


@pytest.mark.parametrize(
    ("address", "host"),
    [
        ("http://localhost:11434", "localhost"),
        ("HTTP://my_gpu-box.lan./v1/", "my_gpu-box.lan."),
        ("http://user:p%40ss@10.0.0.5:1/v1", "10.0.0.5"),
        ("http://[::1]:11434", "::1"),
        ("http://[fe80::1%25en0]:1/", "fe80::1%25en0"),
        ("https://xn--bcher-kva.example/v1", "xn--bcher-kva.example"),
    ],
)
def test_the_host_of_an_address_is_the_one_that_is_called(
    address: str, host: str
) -> None:
    """What an address says about the place must be true for the library that calls it."""
    assert is_address(address)
    assert urlsplit(address).hostname == host
    called = parse_url(requests.Request("POST", address).prepare().url or "").host
    assert unquote((called or "").strip("[]")) == unquote(host)


@pytest.mark.parametrize(
    "address",
    [
        "http://evil.com\\@localhost/",  # this one calls evil.com
        "http://localhost/\\x",
        "http://evil.com#@localhost/",
        "http://h h/",
        "http://h%20h/",
        "http://h;x/",
        "http://h:1:2/",
        "http://[::1/",
        "http://\u2100.com",
        "http://:80",
        "http://",
        "https://me.openai.azure.com/openai/deployments/gpt?api-version=2024-10-21",
        "http://h/#v1",
        "ftp://h",
        "localhost:11434",
    ],
)
def test_an_address_that_is_not_clear(address: str) -> None:
    assert not is_address(address)
