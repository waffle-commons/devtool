"""API keys, looked up only when a provider is used (RFC 028 §5).

A missing key must not break the commands that do not need it.
"""

import os
import shlex
from urllib.parse import urlsplit

from ..errors import ConfigError
from .providers import ProviderConfig

HIDDEN = "(hidden)"
_ENV = "ENV:"
_KEYCHAIN = "KEYCHAIN:"


def is_key_reference(key: str) -> bool:
    """Tell whether *key* only says where the key is."""
    return key.startswith((_ENV, _KEYCHAIN))


def hide_password(url: str) -> str:
    """Return *url* as it can be shown: without the password that it may contain."""
    netloc = urlsplit(url).netloc
    if "@" not in netloc:
        return url
    return url.replace(netloc, f"{HIDDEN}@{netloc.rpartition('@')[2]}", 1)


def resolve_key(provider: ProviderConfig) -> str:
    """Return the API key of *provider*, or an empty string if it has none.

    Raises:
        ConfigError: If the key is not where the config says.
    """
    key = provider.api_key
    if key.startswith(_ENV):
        variable = key.removeprefix(_ENV)
        value = os.environ.get(variable)
        if value and value.strip():
            return value.strip()
        if value is not None and provider.locality != "cloud":
            return ""  # emptied on purpose: a server of one's own may need no key
        raise _missing(
            provider, f"the variable {variable} is not set", f"export {variable}=…"
        )
    if key.startswith(_KEYCHAIN):
        service, _, account = key.removeprefix(_KEYCHAIN).partition("/")
        return _read_keychain(provider, service, account)
    return key


def _read_keychain(provider: ProviderConfig, service: str, account: str) -> str:
    try:
        import keyring
    except ImportError:
        raise _missing(
            provider,
            "reading the keychain needs an optional package",
            # Not "pip install devtool[keyring]": on PyPI, devtool is another project.
            "pipx inject --include-apps devtool keyring",
        ) from None
    try:
        value = keyring.get_password(service, account)
    except Exception as error:  # each backend of keyring has its own errors
        reason = f"the keychain cannot be read ({type(error).__name__})"
        command = shlex.join(["keyring", "get", service, account])
        raise _missing(provider, reason, command) from None
    if value:
        return str(value)
    raise _missing(
        provider,
        f"the keychain has no entry for {service}/{account}",
        shlex.join(["keyring", "set", service, account]),
    )


def _missing(provider: ProviderConfig, reason: str, command: str) -> ConfigError:
    return ConfigError(
        f"{provider.name} needs an API key, and {reason}.",
        provider_name=provider.name,
        hint=f"Try: {command}",
    )
