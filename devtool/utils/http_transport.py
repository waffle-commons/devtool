"""The only way devtool talks HTTP to a model provider (RFC 028 §4.3).

One choke point for retries, timeouts, proxy rules, redirects, credential redaction and
the egress hook. It raises typed errors and never prints.
"""

import base64
import hashlib
import ipaddress
import json
import math
import random
import re
import time
from contextlib import closing, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Iterator, Mapping
from urllib.parse import unquote, urlsplit, urlunsplit

import requests

from ..errors import (
    AuthenticationError,
    ContextLengthExceededError,
    InsecureTransportError,
    InvalidRequestError,
    ModelNotFoundError,
    ProviderError,
    ProviderResponseError,
    ProviderTimeout,
    ProviderUnavailable,
    QuotaExceededError,
    RateLimitedError,
    RequestRefusedError,
)
from ..interfaces import Locality
from .sse import iter_lines

MAX_ATTEMPTS = 3
MAX_RETRY_WAIT = 60.0  # seconds; a longer retry-after is reported, not slept through
CONNECT_TIMEOUT = 10.0
_BACKOFF_BASE = 0.5
_CHUNK_SIZE = 512
_MAX_ERROR_BODY = 64 * 1024
_MAX_ERROR_DETAIL = 500
_RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504, 529})
_SENSITIVE_HEADERS = frozenset(
    {"authorization", "proxy-authorization", "x-api-key", "api-key", "x-goog-api-key"}
)
_REDACTED = "[redacted]"
_LONGEST_FLAG = len("false")  # some headers are switches: such a value is no secret
_LAN_NETWORKS = tuple(
    ipaddress.ip_network(network)
    for network in (
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "169.254.0.0/16",
        "fc00::/7",
        "fe80::/10",
    )
)
_CONTEXT_MARKERS = (
    "context_length_exceeded",
    "context length",
    "context window",
    "context size",
    "prompt is too long",
)
# Not every server answers 404 if it does not have the model.
_UNKNOWN_MODEL_CODES = ("model_not_found", "model_not_supported", "invalid_model")
# Where an error says what happened: the first one that has a text counts.
_ERROR_FIELDS = ("error", "detail", "message", "msg", "code", "type")
# Ollama reports an embedding input that is too long as HTTP 500. Any other 5xx answer
# that mentions the context may be about the memory of the server.
_INPUT_TOO_LONG = "exceeds the context length"
_CONTEXT_HINT = "Send less code, or use a model with a larger context window."
_SERVER_HINT = "The server failed. Check its logs, or try again later."
# Some vendors use the status of a bad request, or of a rate limit, for these.
_QUOTA_MARKERS = (
    "insufficient_quota",
    "spend_limit_reached",
    "credit balance is too low",
    "api usage limits",
)
# The same for a wrong key: Gemini and xAI.
_WRONG_KEY_MARKERS = ("api key not valid", "api_key_invalid", "incorrect api key")
# A stream begins with HTTP 200. What fails after that has the name of the error only.
_STATUS_OF_ERROR = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "invalid_api_key": 401,
    "billing_error": 402,
    "insufficient_quota": 402,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "rate_limit_exceeded": 429,
    "overloaded_error": 529,
}


def classify_host(host: str) -> Locality:
    """Tell where *host* is, from its name alone.

    Only ``localhost`` and literal addresses can be local or LAN. Any other name counts
    as cloud: a name proves nothing about where it resolves.

    Args:
        host: Host name or IP literal, without brackets or port.

    Returns:
        ``"local"`` (loopback), ``"lan"`` (private or link-local) or ``"cloud"``.
    """
    if host.lower() == "localhost":
        return "local"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return "cloud"
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    if address.is_loopback or address.is_unspecified:  # 0.0.0.0 leads to this machine
        return "local"
    in_lan = any(
        address in network
        for network in _LAN_NETWORKS
        if network.version == address.version
    )
    return "lan" if in_lan else "cloud"


def redact_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of *headers* that is safe to log."""
    return {
        name: _REDACTED if name.lower() in _SENSITIVE_HEADERS else value
        for name, value in headers.items()
    }


@dataclass(frozen=True)
class EgressRecord:
    """What is about to leave: metadata only, never content."""

    host: str
    payload_bytes: int
    payload_sha256: str


class _AttemptFailed(Exception):
    """One failed attempt: the error to report, and whether trying again can help.

    ``retry_after`` is how long the server asks to wait first, in seconds.
    """

    def __init__(
        self,
        error: ProviderError,
        *,
        retryable: bool,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(str(error))
        self.error = error
        self.retryable = retryable
        self.retry_after = retry_after


def _keep_our_headers(
    request: requests.PreparedRequest,
) -> requests.PreparedRequest:
    """A no-op auth: without one, ``requests`` lets ~/.netrc replace Authorization."""
    return request


def _parse_retry_after(value: str | None) -> float | None:
    """Read a ``Retry-After`` header, given in seconds or as an HTTP date."""
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (ValueError, OverflowError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        seconds = (when - datetime.now(timezone.utc)).total_seconds()
    return max(0.0, seconds) if math.isfinite(seconds) else None


def _format_wait(seconds: float) -> str:
    """Write a wait that is longer than a minute, rounded up."""
    minutes = math.ceil(seconds / 60)
    return f"{minutes} minutes" if minutes < 120 else f"{math.ceil(minutes / 60)} hours"


def _mentions_context(body: str) -> bool:
    """Tell whether an error body blames the length of the input."""
    lowered = body.lower()
    return any(marker in lowered for marker in _CONTEXT_MARKERS)


def _explain(status: int, body: str) -> tuple[type[ProviderError], str]:
    """Tell what an HTTP error means, and what the user can do about it."""
    lowered = body.lower()
    if status == 402 or (
        status in (400, 403, 429) and any(m in lowered for m in _QUOTA_MARKERS)
    ):
        return QuotaExceededError, "Check the plan and billing of this account."
    if status in (401, 403) or (
        status == 400 and any(m in lowered for m in _WRONG_KEY_MARKERS)
    ):
        return AuthenticationError, "Check the API key, and that it may use this model."
    if status == 429:
        return RateLimitedError, "Wait before trying again."
    if status == 408:
        return ProviderTimeout, "The server gave up waiting. Try again."
    if (
        status == 413
        or _INPUT_TOO_LONG in lowered
        or (status < 500 and _mentions_context(body))
    ):
        return ContextLengthExceededError, _CONTEXT_HINT
    if (status == 404 and "model" in lowered) or (
        status == 400 and any(code in lowered for code in _UNKNOWN_MODEL_CODES)
    ):
        return ModelNotFoundError, "Check the model name in .devtool.toml."
    if status in (400, 422):
        return RequestRefusedError, (
            "Check the model in .devtool.toml, or leave out the content that the server "
            "refuses."
        )
    if status == 529:
        return ProviderResponseError, "The server is too busy. Try again later."
    if status >= 500:
        return ProviderResponseError, _SERVER_HINT
    return InvalidRequestError, "Check the endpoint and the model in .devtool.toml."


def _status_of(error: Any) -> int:
    """Return the HTTP status that stands for an error reported inside an answer."""
    if not isinstance(error, dict):
        return 500
    code = error.get("code")
    if isinstance(code, int) and 400 <= code < 600:
        return code
    # The code first: for OpenAI, a wrong key is also an "invalid_request_error".
    known = (_STATUS_OF_ERROR.get(str(name)) for name in (code, error.get("type")))
    return next(filter(None, known), 500)


def _error_detail(body: str) -> str:
    """Find the message in an error body, whatever shape the server uses."""
    try:
        return _message_of(json.loads(body))
    except ValueError:
        # A proxy in front of the server answers with a page for browsers.
        title = re.search(r"<title>(.*?)</title>", body, re.DOTALL | re.IGNORECASE)
        return " ".join(title[1].split()) if title else body.strip()


def _message_of(error: Any) -> str:
    """Return the readable part of an error, or an empty string.

    Only known message fields are quoted: validation errors also echo the rejected input,
    which is the user's code.
    """
    if isinstance(error, str):
        return error.strip()
    if isinstance(error, list):
        return "; ".join(filter(None, map(_message_of, error)))
    if not isinstance(error, dict):
        return ""
    texts = (_message_of(error.get(field)) for field in _ERROR_FIELDS)
    message = next(filter(None, texts), "")
    place = _name_field(error)
    return f"{place}: {message}" if message and place not in message else message


def _name_field(error: Mapping[str, Any]) -> str:
    """Return the field of the request that an error is about, or an empty string."""
    place = error.get("param")
    if isinstance(error.get("loc"), list):
        place = ".".join(str(step) for step in error["loc"] if step != "body")
    return place if isinstance(place, str) else ""


class HttpTransport:
    """HTTP client bound to one provider endpoint.

    ``base_url`` can be shown: it has no credentials.

    Args:
        base_url: Endpoint root; request paths are appended to it. Credentials in the
            URL are used for basic auth and never appear in errors.
        provider_name: Name used in errors, as given in the config.
        model: Model used in errors.
        headers: Sent with every request, typically the credentials.
        read_timeout: Seconds to wait for data. While streaming, this is the longest
            silence allowed between two chunks.
        connect_timeout: Seconds to wait for the connection.
        locality: Where the endpoint is, if its host name alone does not tell.
        allow_insecure_http: Accept plain HTTP to a host outside the local network.
        on_egress: Called before every attempt. If it raises, nothing is sent.
        session: The ``requests`` session to use.
        sleep: Waits between attempts.

    Raises:
        InvalidRequestError: If the endpoint is not a usable HTTP(S) URL.
        InsecureTransportError: If it is plain HTTP to a cloud host.
    """

    def __init__(
        self,
        base_url: str,
        *,
        provider_name: str = "",
        model: str = "",
        headers: Mapping[str, str] | None = None,
        read_timeout: float = 300,
        connect_timeout: float = CONNECT_TIMEOUT,
        locality: Locality | None = None,
        allow_insecure_http: bool = False,
        on_egress: Callable[[EgressRecord], None] | None = None,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.provider_name = provider_name
        self._model = model
        self._headers = dict(headers or {})
        self._timeout = (connect_timeout, read_timeout)
        self._on_egress = on_egress
        self._session = session or requests.Session()
        self._sleep = sleep
        self._auth: Any = _keep_our_headers
        self.base_url, self.host = self._parse_base_url(base_url)
        self._check_headers()
        self._secrets = self._collect_secrets(base_url)
        self.locality: Locality = locality or classify_host(self.host)
        # A gateway on this machine counts as cloud, but nobody can listen on the way there.
        is_exposed = self.locality == classify_host(self.host) == "cloud"
        if self.base_url.startswith("http:") and is_exposed and not allow_insecure_http:
            raise InsecureTransportError(
                f"Refusing to send data to {self.host} over plain HTTP.",
                provider_name=provider_name,
                model=model,
                hint="Others could read it on its way. Use the https:// address. If the "
                'server is on your own network, set locality = "lan" under '
                f"[providers.{provider_name}] in your own config. If you accept the "
                "risk, allow_insecure_http = true.",
            )

    def request_json(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
        *,
        list_field: str = "",
    ) -> dict[str, Any]:
        """Send a request and return the JSON object it answers with.

        Args:
            method: HTTP method.
            path: Path under the base URL.
            payload: JSON body, if any.
            list_field: Where a list belongs that some servers send without an object
                around it.

        Returns:
            The decoded JSON object.

        Raises:
            ProviderError: The matching subclass, once retries are exhausted.
        """
        attempt = 1
        while True:
            try:
                response = self._attempt(method, path, payload, stream=False)
                break
            except _AttemptFailed as failure:
                self._wait_or_raise(failure, attempt)
                attempt += 1
        try:
            answer = response.json()
        except ValueError as exc:
            raise self.malformed_answer() from exc
        if list_field and isinstance(answer, list):
            answer = {list_field: answer}
        return self.check_answer(answer)

    def stream_lines(
        self, method: str, path: str, payload: Mapping[str, Any] | None = None
    ) -> Iterator[str]:
        """Send a request and yield the answer line by line, as it arrives.

        A failed attempt is retried only while nothing has been yielded: after that, a
        retry would repeat output.

        Args:
            method: HTTP method.
            path: Path under the base URL.
            payload: JSON body, if any.

        Yields:
            Decoded lines, blank ones included (they delimit server-sent events).

        Raises:
            ProviderError: The matching subclass.
        """
        attempt = 1
        while True:
            started = False
            try:
                response = self._attempt(method, path, payload, stream=True)
                with closing(response):
                    try:
                        # Without chunked encoding, a read waits for its full size.
                        live = getattr(response.raw, "chunked", False)
                        size = _CHUNK_SIZE if live else 1
                        for line in iter_lines(response.iter_content(size)):
                            started = True
                            yield line
                    except requests.RequestException as exc:
                        raise self._connection_failure(exc, started=started) from exc
                return
            except _AttemptFailed as failure:
                if started:
                    raise failure.error from failure.__cause__
                self._wait_or_raise(failure, attempt)
                attempt += 1

    def check_answer(self, answer: Any) -> dict[str, Any]:
        """Return *answer* if it is usable. HTTP 200 does not prove that.

        Args:
            answer: A decoded JSON value: a whole answer, or one part of a stream.

        Returns:
            The same value, known to be a JSON object that reports no error.

        Raises:
            ProviderError: If it is not an object, or if it describes a failure.
        """
        if not isinstance(answer, dict):
            raise self.malformed_answer()
        if not answer.get("error"):
            return answer
        body = json.dumps(answer)
        detail = self._quote(body)
        message = f"{self.host} failed to answer" + (f": {detail}" if detail else ".")
        if _mentions_context(body):
            raise self._error(ContextLengthExceededError, message, _CONTEXT_HINT)
        kind, hint = _explain(_status_of(answer["error"]), body)
        raise self._error(kind, message, hint)

    def malformed_answer(self) -> ProviderError:
        """Return the error for an answer that is not in the provider's format."""
        return self._error(
            ProviderResponseError,
            f"{self.host} answered in an unexpected format.",
            "Check that the endpoint is an LLM API, and of the configured type.",
        )

    def cut_answer(self) -> ProviderError:
        """Return the error for an answer that stops before its end."""
        return self._error(
            ProviderResponseError,
            f"The connection to {self.host} was lost in the middle of the answer.",
            "Try again. If it keeps happening, check the logs of the server.",
        )

    def refused_answer(self, reason: str) -> ProviderError:
        """Return the error for a request that the model declines to answer.

        Args:
            reason: What the server says about it, or an empty string.
        """
        said = self._clean(reason)
        return self._error(
            RequestRefusedError,
            "The model declined to answer" + (f": {said}" if said else "."),
            "Use another model for this, or leave out the content that it declines.",
        )

    def close(self) -> None:
        """Release the pooled connections."""
        self._session.close()

    # ── One attempt ──────────────────────────────────────────────────────────

    def _attempt(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None,
        *,
        stream: bool,
    ) -> requests.Response:
        if self._on_egress is not None:
            # Same serialization as requests' own `json=`, so the digest is exact.
            body = b"" if payload is None else json.dumps(payload).encode()
            self._on_egress(
                EgressRecord(self.host, len(body), hashlib.sha256(body).hexdigest())
            )
        # Loopback traffic must never reach a proxy, whatever the environment says.
        proxies: Any = (
            {"http": None, "https": None, "all": None}
            if self.locality == "local"
            else None
        )
        try:
            response = self._session.request(
                method,
                f"{self.base_url}/{path.lstrip('/')}",
                json=payload,
                headers=self._headers,
                timeout=self._timeout,
                stream=stream,
                proxies=proxies,
                auth=self._auth,
                # A redirect could carry the payload to a host nobody approved.
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise self._connection_failure(exc) from exc
        except OSError as exc:
            # Raised unwrapped by requests when a certificate file does not exist.
            error = self._error(
                InvalidRequestError,
                f"The request to {self.host} could not be sent: {exc}",
                "Check REQUESTS_CA_BUNDLE and CURL_CA_BUNDLE.",
            )
            raise _AttemptFailed(error, retryable=False) from exc
        except ValueError:
            # Raised unwrapped by requests and urllib3, for example on a malformed
            # Location header. Not chained: such errors can quote our headers.
            error = self._error(
                InvalidRequestError,
                f"The exchange with {self.host} is not valid HTTP.",
                "Check the endpoint in .devtool.toml.",
            )
            raise _AttemptFailed(error, retryable=False) from None
        if response.status_code >= 300:
            with closing(response):
                raise self._status_failure(response)
        return response

    def _wait_or_raise(self, failure: _AttemptFailed, attempt: int) -> None:
        """Sleep before the next attempt, or raise when there should not be one."""
        backoff = _BACKOFF_BASE * 2 ** (attempt - 1) * random.uniform(0.5, 1.0)
        delay = max(backoff, failure.retry_after or 0.0)
        if not failure.retryable or attempt >= MAX_ATTEMPTS or delay > MAX_RETRY_WAIT:
            raise failure.error from failure.__cause__
        self._sleep(delay)

    # ── Error mapping ────────────────────────────────────────────────────────

    def _connection_failure(
        self, exc: requests.RequestException, *, started: bool = False
    ) -> _AttemptFailed:
        """Map a failure to connect, or to keep the connection.

        Args:
            exc: What requests raised.
            started: Whether a part of the answer had already arrived.
        """
        # requests reports a silent stream as ConnectionError(ReadTimeoutError(...)).
        cause = type(exc.args[0]).__name__ if exc.args else ""
        if isinstance(exc, requests.ReadTimeout) or cause == "ReadTimeoutError":
            error = self._error(
                ProviderTimeout,
                f"{self.host} sent nothing for {self._timeout[1]:g} seconds.",
                "The model may still be loading or reasoning, or the input is too large. "
                "Raise request_timeout in .devtool.toml, under [general] or, for this "
                f"provider only, under [providers.{self.provider_name}].",
            )
            return _AttemptFailed(error, retryable=False)
        if started:  # the server works, and so does TLS: only this answer is lost
            return _AttemptFailed(self.cut_answer(), retryable=False)
        if isinstance(exc, requests.exceptions.SSLError):
            error = self._error(
                ProviderUnavailable,
                f"The TLS connection to {self.host} failed.",
                "Check the certificate. Behind a company proxy, set REQUESTS_CA_BUNDLE.",
            )
            return _AttemptFailed(error, retryable=False)
        if isinstance(
            exc, (requests.ConnectionError, requests.exceptions.ChunkedEncodingError)
        ):
            error = self._error(
                ProviderUnavailable,
                f"Could not reach {self.host}, or the connection was lost.",
                "Is the server running? Check the endpoint in .devtool.toml.",
            )
            return _AttemptFailed(error, retryable=True)
        error = self._error(
            InvalidRequestError,
            f"The request to {self.host} failed: {type(exc).__name__}.",
            "Check the endpoint in .devtool.toml.",
        )
        return _AttemptFailed(error, retryable=False)

    def _status_failure(self, response: requests.Response) -> _AttemptFailed:
        """Map an HTTP error status."""
        status = response.status_code
        if status < 400:
            error = self._error(
                InvalidRequestError,
                f"{self.host} answered with a redirect (HTTP {status}).",
                "Redirects are not followed. Set the final URL as the endpoint.",
                status_code=status,
            )
            return _AttemptFailed(error, retryable=False)
        body = self._read_error_body(response)
        detail = self._quote(body)
        message = f"{self.host} answered HTTP {status}" + (
            f": {detail}" if detail else "."
        )
        kind, hint = _explain(status, body)
        retry_after = None
        if status in _RETRYABLE_STATUS:
            retry_after = _parse_retry_after(response.headers.get("Retry-After"))
        if retry_after and retry_after > MAX_RETRY_WAIT:
            hint += f" The server asks to wait {_format_wait(retry_after)}."
        error = self._error(kind, message, hint, status_code=status)
        if isinstance(error, RateLimitedError):
            error.retry_after = retry_after
        return _AttemptFailed(
            error,
            retryable=status in _RETRYABLE_STATUS
            and kind not in (QuotaExceededError, ContextLengthExceededError)
            and response.headers.get("X-Should-Retry") != "false",
            retry_after=retry_after,
        )

    def _read_error_body(self, response: requests.Response) -> str:
        """Read a bounded part of an error body; an unreadable one counts as empty."""
        body = b""
        with suppress(requests.RequestException):
            for chunk in response.iter_content(_CHUNK_SIZE):
                body += chunk
                if len(body) >= _MAX_ERROR_BODY:
                    break
        return body.decode("utf-8", errors="replace")

    def _quote(self, body: str) -> str:
        """Extract what an error body says, safe to print."""
        return self._clean(_error_detail(body))

    def _clean(self, text: str) -> str:
        """Make a text of the server safe to print.

        Some APIs echo the key back, and control codes could clear the user's screen.
        """
        for secret in self._secrets:
            text = text.replace(secret, _REDACTED)
        text = "".join(c if c.isprintable() or c == "\n" else " " for c in text)
        return text[:_MAX_ERROR_DETAIL]

    def _error(
        self,
        kind: type[ProviderError],
        message: str,
        hint: str,
        *,
        status_code: int | None = None,
    ) -> ProviderError:
        return kind(
            message,
            provider_name=self.provider_name,
            model=self._model,
            hint=hint,
            status_code=status_code,
        )

    # ── Setup ────────────────────────────────────────────────────────────────

    def _check_headers(self) -> None:
        """Refuse values HTTP cannot carry, before an error could quote them."""
        values = dict(self._headers)
        if isinstance(self._auth, tuple):
            values["endpoint credentials"] = "".join(self._auth)
        for name, value in values.items():
            sendable = all(" " <= c <= "\xff" and c != "\x7f" for c in value)
            if not sendable or value != value.strip():
                raise self._error(
                    InvalidRequestError,
                    f"The value of {name} contains a character that HTTP cannot send.",
                    "Copy the key again: it may contain a space, a line break or an "
                    "invisible character.",
                )

    def _collect_secrets(self, base_url: str) -> list[str]:
        """List every form of our credentials a server could echo, longest first."""
        secrets: set[str] = set()
        for name, value in self._headers.items():
            parts = {value, value.partition(" ")[2].strip()}
            if name.lower() not in _SENSITIVE_HEADERS:
                parts = {part for part in parts if len(part) > _LONGEST_FLAG}
            secrets |= parts
        if isinstance(self._auth, tuple):
            pair = ":".join(self._auth).encode("latin-1")
            raw_password = urlsplit(base_url).password or ""
            secrets |= {self._auth[1], raw_password, base64.b64encode(pair).decode()}
        return sorted(filter(None, secrets), key=len, reverse=True)

    def _parse_base_url(self, base_url: str) -> tuple[str, str]:
        """Validate the endpoint; return it without credentials, and its host."""
        try:
            parts = urlsplit(base_url)
            host = parts.hostname
            valid = parts.scheme in ("http", "https") and bool(host)
            _ = parts.port  # raises ValueError when out of range
            if host and ":" not in host:
                host.encode("idna")  # raises UnicodeError on an empty or long label
        except ValueError:
            valid, host = False, None
        # URL parsers disagree on backslashes, which could disguise the real host.
        if not valid or not host or "\\" in base_url:
            raise self._error(
                InvalidRequestError,
                "The endpoint is not a valid http:// or https:// URL.",
                "Check the endpoint in .devtool.toml.",
            )
        if parts.username is not None:
            self._auth = (unquote(parts.username), unquote(parts.password or ""))
        netloc = parts.netloc.rpartition("@")[2]
        return urlunsplit((parts.scheme, netloc, parts.path.rstrip("/"), "", "")), host
