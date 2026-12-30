"""Tests for looking up API keys (RFC 028 §5)."""

import sys
from types import SimpleNamespace

import pytest

from devtool.config.providers import ProviderConfig
from devtool.config.secrets import hide_password, resolve_key
from devtool.errors import ConfigError


def _key(reference: str) -> str:
    return resolve_key(ProviderConfig("gpu", "openai_compat", api_key=reference))


def _fake_keyring(monkeypatch: pytest.MonkeyPatch, entries: dict[str, str]) -> None:
    def get_password(service: str, account: str) -> str | None:
        if service == "locked":
            raise RuntimeError("secret detail")
        return entries.get(f"{service}/{account}")

    monkeypatch.setitem(
        sys.modules, "keyring", SimpleNamespace(get_password=get_password)
    )


@pytest.mark.parametrize(
    ("url", "shown"),
    [
        ("http://localhost:11434", "http://localhost:11434"),
        ("https://me:p@ss@gpu.lan:1/v1?a=@", "https://(hidden)@gpu.lan:1/v1?a=@"),
        ("http://token@gpu.lan", "http://(hidden)@gpu.lan"),
        ("ENV:MY_URL", "ENV:MY_URL"),
        ("", ""),
    ],
)
def test_an_address_is_shown_without_its_password(url: str, shown: str) -> None:
    assert hide_password(url) == shown


def test_keys_that_need_no_lookup() -> None:
    assert (_key(""), _key("sk-123")) == ("", "sk-123")


def test_a_key_in_a_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GPU_KEY", " sk-123\n")
    assert _key("ENV:GPU_KEY") == "sk-123"


@pytest.mark.parametrize("value", [None, "", " "])
def test_a_variable_without_a_key(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    monkeypatch.delenv("GPU_KEY", raising=False)
    if value is not None:
        monkeypatch.setenv("GPU_KEY", value)
    with pytest.raises(ConfigError) as caught:
        _key("ENV:GPU_KEY")
    assert caught.value.message == (
        "gpu needs an API key, and the variable GPU_KEY is not set."
    )
    assert caught.value.hint == "Try: export GPU_KEY=…"


@pytest.mark.parametrize("url", ["http://localhost:1/v1", "http://10.0.0.5/v1"])
def test_a_server_of_my_own_may_need_no_key(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    """The variable is there, but empty: that is an answer, unlike a missing one."""
    gpu = ProviderConfig("gpu", "openai_compat", url, api_key="ENV:GPU_KEY")
    monkeypatch.setenv("GPU_KEY", "")
    assert resolve_key(gpu) == ""
    monkeypatch.delenv("GPU_KEY")
    with pytest.raises(ConfigError, match="GPU_KEY is not set"):
        resolve_key(gpu)


def test_a_key_in_the_keychain(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_keyring(monkeypatch, {"devtool/me@home/x": "sk-123"})
    assert _key("KEYCHAIN:devtool/me@home/x") == "sk-123"
    with pytest.raises(ConfigError, match="no entry for devtool/you") as caught:
        _key("KEYCHAIN:devtool/you")
    assert caught.value.hint == "Try: keyring set devtool you"


def test_a_locked_keychain(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_keyring(monkeypatch, {})
    with pytest.raises(ConfigError, match=r"cannot be read \(RuntimeError\)") as caught:
        _key("KEYCHAIN:locked/me")
    assert "secret detail" not in str(caught.value)


def test_the_keychain_needs_an_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "keyring", None)
    with pytest.raises(ConfigError, match="needs an optional package") as caught:
        _key("KEYCHAIN:devtool/me")
    # On PyPI, the name devtool belongs to another project: never install it from there.
    # Without --include-apps, the next hint would name a command that is not there.
    assert caught.value.hint == "Try: pipx inject --include-apps devtool keyring"
