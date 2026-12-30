"""Typed errors shared by every layer (RFC 028 §4.2).

Infrastructure and services raise these instead of printing. The command layer renders
them in one place: the title, the message, then the hint.
"""

from typing import ClassVar


class DevtoolError(Exception):
    """An expected failure that the user can act on.

    Args:
        message: What went wrong. Never contains our credentials, nor request text
            that devtool put there; a server's own message is quoted as is.
        provider_name: The provider involved, as named in the config.
        model: The model involved.
        hint: What the user can do about it.
    """

    title: ClassVar[str] = "Error"

    def __init__(
        self,
        message: str,
        *,
        provider_name: str = "",
        model: str = "",
        hint: str = "",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.provider_name = provider_name
        self.model = model
        self.hint = hint


class ConfigError(DevtoolError):
    """The configuration, or a name given on the command line, cannot be used."""

    title = "Configuration error"


class UnreadableFileError(DevtoolError):
    """A file that the command works on cannot be read."""

    title = "File not readable"


# ── Provider errors: the model could not answer ──────────────────────────────


class ProviderError(DevtoolError):
    """The provider could not be reached, or refused or failed the request."""

    title = "Provider error"

    def __init__(
        self,
        message: str,
        *,
        provider_name: str = "",
        model: str = "",
        hint: str = "",
        status_code: int | None = None,
    ) -> None:
        super().__init__(message, provider_name=provider_name, model=model, hint=hint)
        self.status_code = status_code


class ProviderUnavailable(ProviderError):
    """The server cannot be reached, or the vendor binary is missing."""

    title = "Provider unavailable"


class ProviderTimeout(ProviderError):
    """The provider did not answer in time."""

    title = "Provider timeout"


class AuthenticationError(ProviderError):
    """The credentials were refused (401/403), or the vendor CLI is not logged in."""

    title = "Authentication failed"


class RateLimitedError(ProviderError):
    """Too many requests. ``retry_after`` is in seconds, when the provider gives it."""

    title = "Rate limited"

    def __init__(
        self,
        message: str,
        *,
        provider_name: str = "",
        model: str = "",
        hint: str = "",
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(
            message,
            provider_name=provider_name,
            model=model,
            hint=hint,
            status_code=status_code,
        )
        self.retry_after = retry_after


class QuotaExceededError(ProviderError):
    """A billing or subscription limit is reached. Never retried."""

    title = "Quota exceeded"


class ModelNotFoundError(ProviderError):
    """The provider does not have the requested model."""

    title = "Model not found"


class ContextLengthExceededError(ProviderError):
    """The request does not fit in the model's context window."""

    title = "Context window exceeded"


class InvalidRequestError(ProviderError):
    """The provider rejected the request, or the endpoint is misconfigured."""

    title = "Invalid request"


class RequestRefusedError(InvalidRequestError):
    """The provider works, but does not accept what this request contains."""

    title = "Request refused"


class ProviderResponseError(ProviderError):
    """The answer is unusable: malformed, cut off, or a server error after retries."""

    title = "Unusable provider response"


class EmptyAnswerError(ProviderResponseError):
    """The model stopped without writing an answer, reasoning aside."""

    title = "Empty answer"


# These depend on what was sent, so the next request may still work. After any other
# error, every request would fail the same way.
REQUEST_SPECIFIC_ERRORS = (
    ContextLengthExceededError,
    ProviderResponseError,
    ProviderTimeout,
    RequestRefusedError,
)


# ── Policy errors: devtool refused to send the request ───────────────────────


class PolicyError(DevtoolError):
    """devtool itself refused to send the request."""

    title = "Blocked by policy"


class CloudConsentRequired(PolicyError):
    """The route leaves the machine and the user has not allowed that."""

    title = "Cloud use not allowed"


class SecretsDetectedError(PolicyError):
    """The payload contains secrets."""

    title = "Secrets detected"


class ConfirmationRequired(PolicyError):
    """The payload is large enough to need an explicit confirmation."""

    title = "Confirmation required"


class PlaceholderError(PolicyError):
    """A file of the user would get placeholders in the place of what is in it."""

    title = "File not changed"


# These depend on what is in a text, so the next one may still be sent.
TEXT_SPECIFIC_ERRORS = (ConfirmationRequired, PlaceholderError, SecretsDetectedError)


class InsecureTransportError(PolicyError):
    """Plain HTTP to a host that is neither loopback nor on the local network."""

    title = "Insecure transport"


class IndexMismatchError(PolicyError):
    """The vector index was built with another embedding model."""

    title = "Index mismatch"
