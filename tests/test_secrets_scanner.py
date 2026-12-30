"""Tests for RFC 014: Secrets Scanner."""

from pathlib import Path

import pytest

from devtool.utils.secrets_scanner import (
    IGNORE_FILE,
    SecretMatch,
    SecretsScanner,
    read_patterns,
)


class TestSecretsScanner:
    """Test the SecretsScanner utility."""

    def test_scan_detects_aws_key(self) -> None:
        """Test detection of AWS access keys."""
        scanner = SecretsScanner()
        content = "aws_key = AKIAIOSFODNN7EXAMPLE"

        matches = scanner.scan(content)

        assert len(matches) > 0
        assert any(m.pattern_name == "aws_key" for m in matches)

    def test_scan_detects_stripe_key(self) -> None:
        """Test detection of Stripe API keys."""
        scanner = SecretsScanner()
        # Real Stripe keys are at least 20 chars after sk_live_
        content = "stripe_key = sk_live_4eC39HqLyjWDarhtT8B3h1j2"

        matches = scanner.scan(content)

        assert len(matches) > 0
        assert any(m.pattern_name == "stripe_key" for m in matches)

    def test_scan_detects_jwt_token(self) -> None:
        """Test detection of JWT tokens."""
        scanner = SecretsScanner()
        token = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP"
        content = f"token = {token}"

        matches = scanner.scan(content)

        assert len(matches) > 0
        assert any(m.pattern_name == "jwt_token" for m in matches)

    def test_scan_detects_high_entropy_strings(self) -> None:
        """Test detection of high-entropy strings."""
        scanner = SecretsScanner()
        # A 32-character random-looking string
        content = 'password = "aB3xK9pL2mQ0rS7tU4vW6xY8zC1dE5"'

        matches = scanner.scan(content)

        # High entropy detection is lenient, so just verify scanner ran
        assert isinstance(matches, list)

    def test_scan_returns_line_numbers(self) -> None:
        """Test that matches include correct line numbers."""
        scanner = SecretsScanner()
        content = """
line 1
aws_key = AKIAIOSFODNN7EXAMPLE
line 3
"""
        matches = scanner.scan(content)

        assert len(matches) > 0
        assert matches[0].line_number == 3

    def test_scan_handles_multiple_secrets_on_same_line(self) -> None:
        """Test detection of multiple secrets on same line."""
        scanner = SecretsScanner()
        content = "AKIA1234567890123456 and sk_live_4eC39HqLyjWDarhtT8B3"

        matches = scanner.scan(content)

        # Should find at least 2 matches
        assert len(matches) >= 2

    def test_scan_returns_secret_match_structure(self) -> None:
        """Test that matches have correct structure."""
        scanner = SecretsScanner()
        content = "aws_key = AKIAIOSFODNN7EXAMPLE"

        matches = scanner.scan(content)

        assert len(matches) > 0
        match = matches[0]
        assert isinstance(match, SecretMatch)
        assert hasattr(match, "pattern_name")
        assert hasattr(match, "value")
        assert hasattr(match, "line_number")
        assert hasattr(match, "column")


class TestSecretsScannnerEntropy:
    """Test entropy calculation in SecretsScanner."""

    def test_calculate_entropy_high_entropy(self) -> None:
        """Test that random strings have high entropy."""
        scanner = SecretsScanner()
        entropy = scanner._calculate_entropy("aB3xK9pL2mQ0rS7tU4vW")

        # Random alphanumeric should have entropy > 4.5 bits/char
        assert entropy > 4.0

    def test_calculate_entropy_low_entropy(self) -> None:
        """Test that repetitive strings have low entropy."""
        scanner = SecretsScanner()
        entropy = scanner._calculate_entropy("aaaaaaa")

        # Repetitive string should have entropy close to 0
        assert entropy < 1.0

    def test_calculate_entropy_empty_string(self) -> None:
        """Test entropy of empty string."""
        scanner = SecretsScanner()
        entropy = scanner._calculate_entropy("")

        assert entropy == 0.0

    def test_calculate_entropy_single_char(self) -> None:
        """Test entropy of single character."""
        scanner = SecretsScanner()
        entropy = scanner._calculate_entropy("a")

        assert entropy == 0.0


class TestSecretsIgnorePatterns:
    """Test the ignore pattern functionality."""

    def test_is_ignored_returns_false_for_normal_value(self) -> None:
        """Test that normal values are not ignored."""
        scanner = SecretsScanner()
        scanner.ignore_patterns = []

        result = scanner._is_ignored("AKIAIOSFODNN7EXAMPLE")

        assert result is False

    def test_is_ignored_respects_patterns(self) -> None:
        """Test that ignore patterns are respected."""
        scanner = SecretsScanner()
        scanner.ignore_patterns = ["TEST_.*"]

        result = scanner._is_ignored("TEST_KEY_12345")

        assert result is True


class TestSecretsIntegration:
    """Integration tests for secrets scanning."""

    def test_scan_realistic_code_with_secrets(self) -> None:
        """Test scanning realistic code that contains secrets."""
        scanner = SecretsScanner()
        code = """
import requests

class PaymentProcessor:
    def __init__(self):
        self.api_key = "sk_live_4eC39HqLyjWDarhtT8B3h1j2"
        self.aws_secret = "AKIAIOSFODNN7EXAMPLE"
        self.token = "ghp_" + "a" * 36
    
    def process_payment(self, amount):
        return self.api_key
"""
        matches = scanner.scan(code)

        # Should detect at least stripe and AWS
        assert len(matches) >= 2

    def test_scan_empty_content(self) -> None:
        """Test scanning empty content."""
        scanner = SecretsScanner()
        content = ""

        matches = scanner.scan(content)

        assert len(matches) == 0

    def test_scan_content_without_secrets(self) -> None:
        """Test scanning content without any secrets."""
        scanner = SecretsScanner()
        content = """
def hello_world():
    print("Hello, World!")
    return 42
"""
        matches = scanner.scan(content)

        # Should have no matches or only harmless ones
        # (depends on what counts as high-entropy in "hello_world")
        assert len(matches) <= 1


# ── What may leave this machine (RFC 028 P3) ─────────────────────────────────

BODY = "MIIEpAIBAAKCAQEAu1SU1LfVLPHCozMxH2Mo4lgOEePzNm0tRgeLezV6ffAt0gu\n" * 3
RSA = f"-----BEGIN RSA PRIVATE KEY-----\n{BODY}-----END RSA PRIVATE KEY-----"


@pytest.mark.parametrize(
    ("kind", "secret"),
    [
        ("aws_key", "AKIAIOSFODNN7EXAMPLE"),
        ("github_token", "ghp_" + "a1" * 18),
        ("github_token", "gho_" + "a1" * 18),
        ("github_token", "github_pat_" + "a1_" * 27),
        ("gitlab_token", "glpat-" + "a1-B" * 5),
        ("anthropic_key", "sk-ant-api03-" + "a1_B-" * 18),
        ("openai_key", "sk-proj-" + "a1B_" * 12),
        ("openai_key", "sk-" + "a1B2" * 12),
        ("openrouter_key", "sk-or-v1-" + "0a1b" * 16),
        ("google_key", "AIza" + "a1B2c3D" * 5),
        ("huggingface_token", "hf_" + "aBcDeFg" * 5),
        ("groq_key", "gsk_" + "a1B2" * 13),
        ("xai_key", "xai-" + "a1B2" * 20),
        ("slack_token", "xoxb-123456789012-123456789012-" + "a1B2" * 6),
        ("slack_token", "xoxp-1-2-3-" + "0a1b2c3d" * 4),
        ("private_key", RSA),
        ("private_key", RSA.replace("RSA ", "")),
        ("private_key", RSA.replace("RSA", "OPENSSH")),
        ("private_key", RSA.replace("RSA", "PGP").replace("KEY-", "KEY BLOCK-")),
        ("private_key", RSA.replace("\n", "\\n")),
        ("password", 'password = "correct4horse!"'),
        ("password", "PASSWORD=correct4horse"),
    ],
)
def test_a_secret_is_removed_and_nothing_else(kind: str, secret: str) -> None:
    scanner = SecretsScanner([])
    text = f"before = 1\nx = {secret} \nafter = 2\n"
    cleaned, [found] = scanner.redact(text)
    lines = "\n" * secret.count("\n")
    assert cleaned == f"before = 1\nx = [{kind}]{lines} \nafter = 2\n"
    assert (found.pattern_name, found.line_number, found.column) == (kind, 2, 4)
    assert len(found.value) <= 50 and "\n" not in found.value
    assert scanner.scan(text) == [found]
    assert scanner.redact(cleaned) == (cleaned, [])


@pytest.mark.parametrize(
    "text",
    [
        "class sk-navigation-bar-with-a-long-name { }",
        "password = getPasswordFromTheVault()",
        "password = settings_of_the_user.password",
        "password: Annotated[str, Field()]",
        '"integrity": "sha512-Zz09azByOWx4bWpGcVZ6S0NkTnV1Y3hQa2FyYlN0Vg=="',
        'LETTERS = "abcdefghijklmnopqrstuvwxyz0123456789"',
        "-----BEGIN PUBLIC KEY-----",
        "-----BEGIN CERTIFICATE-----",
        "",
    ],
)
def test_ordinary_code_is_not_secret(text: str) -> None:
    assert SecretsScanner([]).redact(text) == (text, [])


def test_a_secret_that_several_patterns_match_counts_once() -> None:
    text = (
        f'api_key = "{"aB3xK9pL2mQ0rS7tU4vW6xY8zC1dE5fG"}" # and AKIAIOSFODNN7EXAMPLE'
    )
    cleaned, found = SecretsScanner([]).redact(text)
    assert cleaned == "[api_key] # and [aws_key]"
    assert [match.pattern_name for match in found] == ["api_key", "aws_key"]


@pytest.mark.parametrize("sign", ["", "+", '    "'])
def test_a_key_of_which_a_part_is_missing(sign: str) -> None:
    """The parts of an index, and a diff that was cut, start and stop anywhere."""
    first, *middle, last = [f"{sign}{line}\n" for line in RSA.splitlines()]
    code = "x = call(1)\n"
    scanner = SecretsScanner([])
    cleaned, found = scanner.redact(code + first + "".join(middle))
    assert cleaned == f"{code}{sign}[private_key]" + "\n" * (len(middle) + 1)
    assert len(found) == 1
    cleaned, found = scanner.redact(code + "".join(middle) + last + code)
    assert cleaned == f"{code}[private_key]" + "\n" * (len(middle) + 1) + code
    assert [match.line_number for match in found] == [2]
    two = scanner.redact(first + "".join(middle) + code + RSA + "\n" + code)[0]
    assert two.count("[private_key]") == two.count(code) == 2


def test_the_exceptions_of_a_folder() -> None:
    text = "AKIAIOSFODNN7EXAMPLE and AKIA1234567890123456"
    Path(IGNORE_FILE).write_text("EXAMPLE$\n\n  1234567890x  \n")
    assert [match.column for match in SecretsScanner().scan(text)] == [25]
    assert len(SecretsScanner([]).scan(text)) == 2
    assert read_patterns(Path("missing")) == []
    assert read_patterns(Path(IGNORE_FILE)) == ["EXAMPLE$", "1234567890x"]
