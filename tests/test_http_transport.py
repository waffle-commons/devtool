"""Tests for devtool.utils.http_transport — the single HTTP egress point."""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import pytest
import requests
import urllib3

from devtool.errors import (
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
from devtool.utils.http_transport import (
    HttpTransport,
    classify_host,
    redact_headers,
)

from .http_fakes import Raw, make, refused, reply

KEY = "sk-very-secret"


class TestClassifyHost:
    @pytest.mark.parametrize(
        ("host", "expected"),
        [
            ("localhost", "local"),
            ("LOCALHOST", "local"),
            ("127.0.0.1", "local"),
            ("127.8.8.8", "local"),
            ("::1", "local"),
            ("::ffff:127.0.0.1", "local"),
            ("10.1.2.3", "lan"),
            ("172.16.0.1", "lan"),
            ("172.32.0.1", "cloud"),
            ("192.168.1.20", "lan"),
            ("169.254.1.1", "lan"),
            ("fd00::1", "lan"),
            ("fe80::1", "lan"),
            ("8.8.8.8", "cloud"),
            ("0.0.0.0", "local"),  # a server listens there, a client reaches itself
            ("::", "local"),
            ("192.0.2.1", "cloud"),
            ("api.example.com", "cloud"),
            ("localhost.example.com", "cloud"),
            ("gpu-server", "cloud"),
            ("127.1", "cloud"),
            ("2130706433", "cloud"),
        ],
    )
    def test_locality(self, host, expected):
        assert classify_host(host) == expected


class TestEndpoint:
    @pytest.mark.parametrize(
        "url",
        [
            "",
            "localhost:11434",
            "ftp://localhost",
            "http://",
            "http://localhost:99999",
            "http://[::1",
            "http://evil.example\\@localhost",
            "https://api..example.com",
            f"https://{'a' * 64}.example.com",
        ],
    )
    def test_unusable_urls_are_refused(self, url):
        with pytest.raises(InvalidRequestError):
            HttpTransport(url)

    def test_plain_http_to_the_cloud_is_refused(self):
        with pytest.raises(InsecureTransportError):
            HttpTransport("http://api.example.com")

    @pytest.mark.parametrize(
        "url", ["http://localhost", "http://192.168.1.2", "https://api.example.com"]
    )
    def test_safe_transports_are_accepted(self, url):
        HttpTransport(url)

    def test_plain_http_can_be_allowed_explicitly(self):
        HttpTransport("http://gpu-server", allow_insecure_http=True)

    @pytest.mark.parametrize(
        "base", ["http://localhost:1/v1", "http://localhost:1/v1/"]
    )
    def test_paths_are_appended_to_the_base(self, base):
        transport, adapter, _ = make(reply(), url=base)
        transport.request_json("GET", "/models")
        assert adapter.sent[0][0].url == "http://localhost:1/v1/models"

    def test_url_credentials_become_basic_auth_and_stay_out_of_errors(self):
        script = [reply(400, {"error": "bad"})]
        transport, adapter, _ = make(*script, url="http://me:p%40ss@localhost:1")
        with pytest.raises(InvalidRequestError) as caught:
            transport.request_json("GET", "x")
        request = adapter.sent[0][0]
        assert request.url == "http://localhost:1/x"
        assert request.headers["Authorization"] == requests.auth._basic_auth_str(
            "me", "p@ss"
        )
        assert "p@ss" not in str(caught.value) and "p%40ss" not in str(caught.value)


class TestProxiesAndCredentials:
    @pytest.fixture(autouse=True)
    def _proxy_env(self, monkeypatch):
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            monkeypatch.setenv(name, "http://proxy.corp:3128")
            monkeypatch.setenv(name.lower(), "http://proxy.corp:3128")
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)

    @pytest.mark.parametrize(
        "url", ["http://localhost:1", "http://127.0.0.1:1", "http://[::1]:1"]
    )
    def test_loopback_never_goes_through_a_proxy(self, url):
        transport, adapter, _ = make(reply(), url=url)
        transport.request_json("POST", "x", {})
        assert not adapter.sent[0][1]["proxies"]

    def test_cloud_honors_the_proxy(self):
        transport, adapter, _ = make(reply(), url="https://api.example.com")
        transport.request_json("POST", "x", {})
        assert adapter.sent[0][1]["proxies"]["https"] == "http://proxy.corp:3128"

    def test_netrc_does_not_replace_our_credentials(self, tmp_path, monkeypatch):
        netrc = tmp_path / "netrc"
        netrc.write_text("machine api.example.com login other password other\n")
        monkeypatch.setenv("NETRC", str(netrc))
        transport, adapter, _ = make(
            reply(),
            url="https://api.example.com",
            headers={"Authorization": f"Bearer {KEY}"},
        )
        transport.request_json("POST", "x", {})
        assert adapter.sent[0][0].headers["Authorization"] == f"Bearer {KEY}"

    def test_redact_headers(self):
        headers = {
            "Authorization": KEY,
            "X-API-Key": KEY,
            "api-key": KEY,
            "x-goog-api-key": KEY,
            "Accept": "application/json",
        }
        safe = redact_headers(headers)
        assert KEY not in str(safe)
        assert safe["Accept"] == "application/json"
        assert headers["Authorization"] == KEY

    @pytest.mark.parametrize("bad", ["\u2013", "\u200b", "\n", "\x00", " "])
    def test_an_unsendable_key_is_refused_without_quoting_it(self, bad):
        with pytest.raises(InvalidRequestError) as caught:
            HttpTransport("http://localhost", headers={"Authorization": KEY + bad})
        assert KEY not in str(caught.value)
        assert caught.value.__cause__ is None and caught.value.__context__ is None

    def test_an_unsendable_url_password_is_refused_without_quoting_it(self):
        with pytest.raises(InvalidRequestError) as caught:
            HttpTransport("http://me:hunter2%E2%98%83@localhost")
        assert "hunter2" not in str(caught.value)

    @pytest.mark.parametrize("scheme", ["Bearer ", "bearer ", "Token ", ""])
    def test_an_echoed_key_is_redacted_whatever_the_scheme(self, scheme):
        headers = {"Authorization": scheme + KEY}
        transport, _, _ = make(reply(401, {"error": f"bad key {KEY}"}), headers=headers)
        with pytest.raises(AuthenticationError) as caught:
            transport.request_json("POST", "x", {})
        assert KEY not in str(caught.value)

    @pytest.mark.parametrize("echo", ["p@ss", "p%40ss", "bWU6cEBzcw=="])
    def test_echoed_url_credentials_are_redacted(self, echo):
        body = {"error": f"bad login {echo}"}
        transport, _, _ = make(reply(401, body), url="http://me:p%40ss@localhost")
        with pytest.raises(AuthenticationError) as caught:
            transport.request_json("POST", "x", {})
        assert echo not in str(caught.value)

    @pytest.mark.parametrize("name", ["X-Team", "cookie"])
    def test_every_header_that_we_set_may_be_a_secret(self, name):
        headers = {name: KEY, "X-Beta": "true"}
        body = {"error": f"it is true that {KEY} is wrong"}
        transport, _, _ = make(reply(401, body), headers=headers)
        with pytest.raises(AuthenticationError, match="it is true that .redacted. is"):
            transport.request_json("POST", "x", {})

    def test_a_key_echoed_by_the_server_is_redacted(self):
        transport, _, _ = make(
            reply(401, {"error": {"message": f"Incorrect API key: {KEY}"}}),
            headers={"Authorization": f"Bearer {KEY}"},
        )
        with pytest.raises(AuthenticationError) as caught:
            transport.request_json("POST", "x", {})
        assert KEY not in str(caught.value)
        assert "Incorrect API key" in str(caught.value)


class TestStatusMapping:
    @pytest.mark.parametrize(
        ("status", "body", "expected"),
        [
            (400, {"error": "bad field"}, RequestRefusedError),
            (422, {"error": "bad field"}, RequestRefusedError),
            (400, {"error": {"code": "context_length_exceeded"}}, ContextLengthExceededError),
            (401, {}, AuthenticationError),
            (400, [{"error": {"message": "API key not valid. Please pass a valid API key."}}], AuthenticationError),
            (400, {"error": "Incorrect API key provided: ab***yz."}, AuthenticationError),
            (402, {}, QuotaExceededError),
            (403, {}, AuthenticationError),
            (404, {"error": "model 'x' not found"}, ModelNotFoundError),
            (404, b"404 page not found", InvalidRequestError),
            (400, {"error": {"code": "model_not_found"}}, ModelNotFoundError),
            (400, {"error": {"code": "model_not_supported"}}, ModelNotFoundError),
            (400, {"type": "invalid_model", "message": "?"}, ModelNotFoundError),
            (413, {}, ContextLengthExceededError),
            (429, {"error": {"code": "insufficient_quota"}}, QuotaExceededError),
            (429, {"error": {"details": {"error_code": "contract_spend_limit_reached"}}}, QuotaExceededError),
            (403, {"error": {"code": "insufficient_quota"}}, QuotaExceededError),
            (400, {"error": "Your credit balance is too low."}, QuotaExceededError),
            (400, {"error": "You have reached your specified API usage limits."}, QuotaExceededError),
            (500, {"error": "the input length exceeds the context length"}, ContextLengthExceededError),
        ],
    )  # fmt: skip
    def test_final_errors_are_not_retried(self, status, body, expected):
        transport, adapter, waits = make(reply(status, body))
        with pytest.raises(expected) as caught:
            transport.request_json("POST", "x", {})
        assert type(caught.value) is expected
        error = caught.value
        assert (error.provider_name, error.model) == ("work", "m1")
        assert error.status_code == status
        assert error.hint
        assert (len(adapter.sent), waits) == (1, [])

    @pytest.mark.parametrize(
        ("status", "expected"),
        [
            (408, ProviderTimeout),
            (429, RateLimitedError),
            (500, ProviderResponseError),
            (502, ProviderResponseError),
            (503, ProviderResponseError),
            (504, ProviderResponseError),
            (529, ProviderResponseError),
        ],
    )
    def test_transient_errors_are_tried_three_times(self, status, expected):
        transport, adapter, waits = make(*(reply(status) for _ in range(3)))
        with pytest.raises(expected):
            transport.request_json("POST", "x", {})
        assert (len(adapter.sent), len(waits)) == (3, 2)
        assert 0 < waits[0] <= 0.5 <= waits[1] <= 1.0

    def test_a_server_can_say_that_another_try_is_useless(self):
        final, transient = {"x-should-retry": "false"}, {"x-should-retry": "true"}
        transport, adapter, _ = make(reply(503, headers=final))
        with pytest.raises(ProviderResponseError):
            transport.request_json("POST", "x", {})
        assert len(adapter.sent) == 1
        transport, adapter, _ = make(reply(503, headers=transient), reply())
        assert transport.request_json("POST", "x", {}) == {}
        assert len(adapter.sent) == 2

    def test_a_server_short_of_memory_does_not_blame_the_input(self):
        body = {"error": "failed to allocate memory for context size 131072"}
        transport, _, _ = make(*(reply(500, body) for _ in range(3)))
        with pytest.raises(ProviderResponseError):
            transport.request_json("POST", "x", {})

    @pytest.mark.parametrize(
        "body",
        [
            {"error": {"message": "why"}},
            {"error": "why"},
            {"detail": "why"},
            {"detail": [{"msg": "why"}]},
            {"message": "why"},
            {"error": True, "message": "why"},
            [{"error": {"code": 400, "message": "why", "status": "INVALID"}}],
            {"object": "error", "message": {"detail": [{"type": "x", "msg": "why"}]}},
            {"error": {"message": None, "type": "why"}},
            b"<html><head><TITLE>\n why </title></head><body>nginx</body></html>",
            b"why",
        ],
    )
    def test_the_reason_is_found_in_any_body_shape(self, body):
        transport, _, _ = make(reply(400, body))
        with pytest.raises(InvalidRequestError, match=": why$"):
            transport.request_json("POST", "x", {})

    @pytest.mark.parametrize(
        ("body", "said"),
        [
            ({"error": {"message": "too low", "param": "top_p"}}, "top_p: too low"),
            ({"error": {"message": "bad top_p", "param": "top_p"}}, "bad top_p"),
            (
                {"detail": [{"loc": ["body", "messages", 0, "x"], "msg": "extra"}]},
                "messages.0.x: extra",
            ),
        ],
    )
    def test_the_reason_names_the_field(self, body, said):
        transport, _, _ = make(reply(422, body))
        with pytest.raises(RequestRefusedError) as caught:
            transport.request_json("POST", "x", {})
        assert caught.value.message == f"localhost answered HTTP 422: {said}"

    @pytest.mark.parametrize(
        "body",
        [
            {"detail": [{"msg": "too short", "input": {"content": "PRIVATE"}}]},
            {"error": {"code": "bad", "param": {"content": "PRIVATE"}}},
            {"request": {"content": "PRIVATE"}},
        ],
    )
    def test_rejected_input_is_not_quoted(self, body):
        transport, _, _ = make(reply(422, body))
        with pytest.raises(InvalidRequestError) as caught:
            transport.request_json("POST", "x", {})
        assert "PRIVATE" not in str(caught.value)

    def test_an_error_that_requests_does_not_wrap_is_still_typed(self):
        transport, adapter, _ = make(ValueError(f"cannot parse {KEY}"))
        with pytest.raises(InvalidRequestError) as caught:
            transport.request_json("POST", "x", {})
        assert KEY not in str(caught.value)
        assert caught.value.__cause__ is None
        assert len(adapter.sent) == 1

    def test_server_text_cannot_control_the_terminal(self):
        text = "bad\x1b[2J \x9b8m \x1b]0;title\x07 \u202eti\nsecond line, é"
        transport, _, _ = make(reply(400, {"error": text}))
        with pytest.raises(RequestRefusedError) as caught:
            transport.request_json("POST", "x", {})
        shown = caught.value.message
        assert all(c.isprintable() or c == "\n" for c in shown)
        assert "bad" in shown and "\nsecond line, é" in shown

    def test_a_huge_error_body_is_cut(self):
        transport, _, _ = make(reply(400, b"x" * 1_000_000))
        with pytest.raises(InvalidRequestError) as caught:
            transport.request_json("POST", "x", {})
        assert len(str(caught.value)) < 600

    @pytest.mark.parametrize("status", [301, 302, 307, 308])
    def test_redirects_are_not_followed(self, status):
        location = {"Location": "https://elsewhere.example/x"}
        transport, adapter, _ = make(reply(status, b"", location))
        with pytest.raises(InvalidRequestError, match="redirect"):
            transport.request_json("POST", "x", {"code": "private"})
        assert len(adapter.sent) == 1

    @pytest.mark.parametrize("body", [b"<html>", b"", [1, 2], "text", None])
    def test_an_answer_that_is_not_a_json_object(self, body):
        transport, _, _ = make(reply(200, body))
        with pytest.raises(ProviderResponseError, match="unexpected format"):
            transport.request_json("GET", "x")

    @pytest.mark.parametrize(
        ("error", "expected"),
        [
            ({"message": f"upstream refused {KEY}"}, ProviderResponseError),
            ("model runner crashed", ProviderResponseError),
            ({"message": "Maximum context length is 4096"}, ContextLengthExceededError),
            ({"message": "m", "type": "invalid_request_error"}, RequestRefusedError),
            ({"message": "m", "type": "authentication_error"}, AuthenticationError),
            ({"message": "m", "type": "permission_error"}, AuthenticationError),
            ({"message": "m", "type": "billing_error"}, QuotaExceededError),
            ({"message": "model: x", "type": "not_found_error"}, ModelNotFoundError),
            ({"message": "m", "type": "request_too_large"}, ContextLengthExceededError),
            ({"message": "m", "type": "rate_limit_error"}, RateLimitedError),
            ({"message": "m", "type": "overloaded_error"}, ProviderResponseError),
            ({"message": "m", "type": ["what?"]}, ProviderResponseError),
            ({"message": "m", "code": 429}, RateLimitedError),
            ({"message": "m", "code": 1300}, ProviderResponseError),
            # A number of the vendor is not a status: the type decides.
            (
                {"message": "m", "type": "rate_limit_error", "code": 1300},
                RateLimitedError,
            ),
            # The names of OpenAI, which come as a code, as a type, or as both.
            ({"message": "m", "type": "insufficient_quota"}, QuotaExceededError),
            (
                {"message": "m", "type": "requests", "code": "rate_limit_exceeded"},
                RateLimitedError,
            ),
            (
                {
                    "message": "m",
                    "type": "invalid_request_error",
                    "code": "invalid_api_key",
                },
                AuthenticationError,
            ),
        ],
    )
    def test_a_failure_reported_with_http_200(self, error, expected):
        headers = {"Authorization": f"Bearer {KEY}"}
        transport, adapter, _ = make(reply(200, {"error": error}), headers=headers)
        with pytest.raises(expected) as caught:
            transport.request_json("POST", "x", {})
        assert type(caught.value) is expected
        assert caught.value.status_code is None  # there was none
        said = error if isinstance(error, str) else error["message"]
        assert said.replace(KEY, "[redacted]") in str(caught.value)
        assert (caught.value.provider_name, caught.value.model) == ("work", "m1")
        assert caught.value.hint
        assert len(adapter.sent) == 1

    @pytest.mark.parametrize("nothing", [None, "", {}, False])
    def test_an_empty_error_field_is_not_a_failure(self, nothing):
        transport, _, _ = make(reply(200, {"error": nothing, "ok": 1}))
        assert transport.request_json("GET", "x")["ok"] == 1


class TestRetries:
    def test_recovers_from_a_refused_connection(self):
        transport, adapter, _ = make(refused(), reply(200, {"ok": True}))
        assert transport.request_json("POST", "x", {}) == {"ok": True}
        assert len(adapter.sent) == 2

    def test_gives_up_after_three_refused_connections(self):
        transport, adapter, _ = make(refused(), refused(), refused())
        with pytest.raises(ProviderUnavailable) as caught:
            transport.request_json("POST", "x", {})
        assert len(adapter.sent) == 3
        assert isinstance(caught.value.__cause__, requests.ConnectionError)

    @pytest.mark.parametrize(
        ("failure", "expected"),
        [
            (requests.ReadTimeout("slow"), ProviderTimeout),
            (requests.exceptions.SSLError("bad cert"), ProviderUnavailable),
            (requests.exceptions.ContentDecodingError("gzip"), InvalidRequestError),
        ],
    )
    def test_failures_that_would_come_back_are_not_retried(self, failure, expected):
        transport, adapter, _ = make(failure)
        with pytest.raises(expected):
            transport.request_json("POST", "x", {})
        assert len(adapter.sent) == 1

    def test_a_missing_certificate_file_is_explained(self):
        """requests raises a bare OSError for it."""
        transport, adapter, _ = make(OSError("invalid path: /missing/ca.pem"))
        with pytest.raises(InvalidRequestError, match="/missing/ca.pem") as caught:
            transport.request_json("POST", "x", {})
        assert "REQUESTS_CA_BUNDLE" in caught.value.hint
        assert len(adapter.sent) == 1

    @pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504, 529])
    def test_retry_after_in_seconds_is_honored(self, status):
        busy = reply(status, headers={"Retry-After": "7"})
        transport, _, waits = make(busy, reply())
        transport.request_json("POST", "x", {})
        assert waits == [7.0]

    @pytest.mark.parametrize("zone", ["GMT", "-0000"])
    def test_retry_after_as_a_date_is_honored(self, zone):
        when = datetime.now(timezone.utc) + timedelta(seconds=30)
        header = {"Retry-After": format_datetime(when, usegmt=True)[:-3] + zone}
        transport, _, waits = make(reply(429, headers=header), reply())
        transport.request_json("POST", "x", {})
        assert 25 < waits[0] <= 30

    @pytest.mark.parametrize(
        "value",
        [
            "soon",
            "nan",
            "inf",
            "-5",
            "",
            "Mon, 01 Jan 99999999999999999999 00:00:00 GMT",
        ],
    )
    def test_a_senseless_retry_after_falls_back_to_backoff(self, value):
        transport, _, waits = make(reply(429, headers={"Retry-After": value}), reply())
        transport.request_json("POST", "x", {})
        assert 0 < waits[0] <= 0.5

    @pytest.mark.parametrize("status", [429, 503, 529])
    @pytest.mark.parametrize(
        ("seconds", "wait"),
        [
            ("61", "2 minutes"),
            ("1500", "25 minutes"),
            ("7140", "119 minutes"),
            ("7201", "3 hours"),
        ],
    )
    def test_a_long_retry_after_is_reported_instead_of_slept(
        self, status, seconds, wait
    ):
        busy = reply(status, headers={"Retry-After": seconds})
        transport, adapter, waits = make(busy)
        with pytest.raises(ProviderError) as caught:
            transport.request_json("POST", "x", {})
        assert caught.value.hint.endswith(f" The server asks to wait {wait}.")
        assert (len(adapter.sent), waits) == (1, [])

    def test_the_wait_after_a_rate_limit_can_be_read_from_its_error(self):
        transport, _, _ = make(reply(429, headers={"Retry-After": "3600"}))
        with pytest.raises(RateLimitedError) as caught:
            transport.request_json("POST", "x", {})
        assert caught.value.retry_after == 3600

    def test_only_a_wait_that_is_too_long_is_part_of_the_hint(self):
        busy = reply(503, headers={"Retry-After": "60"})
        transport, adapter, waits = make(busy, busy, busy)
        with pytest.raises(ProviderResponseError) as caught:
            transport.request_json("POST", "x", {})
        assert "asks to wait" not in caught.value.hint
        assert (len(adapter.sent), waits) == (3, [60.0, 60.0])


class TestStreaming:
    def test_yields_lines_including_blank_ones(self):
        transport, adapter, _ = make(reply(200, b"data: a\n\ndata: b\n"))
        assert list(transport.stream_lines("POST", "x", {})) == [
            "data: a",
            "",
            "data: b",
        ]
        assert adapter.sent[0][1]["stream"] is True

    def test_lines_arrive_live_without_chunked_encoding(self):
        class Trickle(Raw):
            """Like urllib3: a read waits until it has the full amount."""

            pieces = [b"a\n", b"b\n", b"c\n"]
            received = 0

            def stream(self, amount, decode_content=False):
                buffer = b""
                while buffer or self.received < len(self.pieces):
                    while len(buffer) < amount and self.received < len(self.pieces):
                        buffer += self.pieces[self.received]
                        self.received += 1
                    yield buffer[:amount]
                    buffer = buffer[amount:]

        response = reply(200)
        response.raw = Trickle(b"")
        transport, _, _ = make(response)
        lines = transport.stream_lines("POST", "x", {})
        assert next(lines) == "a"
        assert response.raw.received == 1
        assert list(lines) == ["b", "c"]

    def test_retries_while_nothing_was_yielded(self):
        dropped = reply(200, b"", error=urllib3.exceptions.ProtocolError("reset"))
        transport, adapter, _ = make(refused(), dropped, reply(200, b"a\n"))
        assert list(transport.stream_lines("POST", "x", {})) == ["a"]
        assert len(adapter.sent) == 3

    @pytest.mark.parametrize(
        "cut", [urllib3.exceptions.ProtocolError, urllib3.exceptions.SSLError]
    )
    def test_never_retries_after_the_first_line(self, cut):
        dropped = reply(200, b"a\nb", error=cut("unexpected end"))
        transport, adapter, waits = make(dropped, reply(200, b"a\nb\n"))
        lines = transport.stream_lines("POST", "x", {})
        assert next(lines) == "a"
        # Not "unavailable": the server works, and the next request may succeed.
        with pytest.raises(ProviderResponseError, match="in the middle of the answer"):
            next(lines)
        assert (len(adapter.sent), waits) == (1, [])

    def test_a_silent_stream_is_a_timeout(self):
        silence = urllib3.exceptions.ReadTimeoutError(None, "/", "read timed out")
        transport, adapter, _ = make(reply(200, b"", error=silence), read_timeout=5)
        with pytest.raises(ProviderTimeout, match="5 seconds") as caught:
            list(transport.stream_lines("POST", "x", {}))
        assert (
            "[general] or, for this provider only, under [providers.work]"
            in caught.value.hint
        )
        assert len(adapter.sent) == 1

    def test_an_error_status_counts_even_if_its_explanation_breaks_off(self):
        cut = urllib3.exceptions.ProtocolError("unexpected end")
        transport, _, _ = make(reply(401, b"no a", error=cut))
        with pytest.raises(AuthenticationError, match="no a"):
            list(transport.stream_lines("POST", "x", {}))

    def test_error_status_is_explained(self):
        transport, _, _ = make(reply(404, {"error": "model 'x' not found"}))
        with pytest.raises(ModelNotFoundError, match="model 'x' not found"):
            list(transport.stream_lines("POST", "x", {}))

    def test_stopping_early_closes_the_response(self):
        response = reply(200, b"a\nb\n")
        transport, _, _ = make(response)
        lines = transport.stream_lines("POST", "x", {})
        next(lines)
        lines.close()
        assert response.raw.closed


class TestEgressHook:
    def test_reports_exact_metadata_of_every_attempt(self):
        records = []
        transport, adapter, _ = make(reply(503), reply(), on_egress=records.append)
        transport.request_json("POST", "x", {"code": "café ☁"})
        assert len(records) == len(adapter.sent) == 2
        for record, (request, _) in zip(records, adapter.sent):
            assert record.host == "localhost"
            assert record.payload_bytes == len(request.body)
            assert record.payload_sha256 == hashlib.sha256(request.body).hexdigest()

    def test_nothing_is_sent_when_the_hook_fails(self):
        def refuse(record):
            raise OSError("audit log is not writable")

        transport, adapter, _ = make(reply(), on_egress=refuse)
        with pytest.raises(OSError):
            transport.request_json("POST", "x", {})
        assert adapter.sent == []


def test_timeouts_are_separate():
    transport, adapter, _ = make(reply(), read_timeout=42, connect_timeout=3)
    transport.request_json("GET", "x")
    assert adapter.sent[0][1]["timeout"] == (3, 42)
